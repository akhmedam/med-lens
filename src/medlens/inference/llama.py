"""Local Qwen source selection using the same prompt and tokenizer as MLX."""

from contextlib import ExitStack
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import tempfile
import time

from medlens.request_deadline import RequestBudget
from .llama_server import (BUILD_INFO, MODEL_NAME, MODEL_SHA256, LlamaServerError,
                           request, serve)
from .profiles import canonical, get_profile, load_answer_tokenizer, sha_file
from .qwen import STOP_TOKEN_IDS
from .structured import prepare_schema


MODEL_ID = "ggml-org/Qwen3.5-4B-GGUF"
REVISION = "8d43d974efc48399cb58957ad49c8b26bf5a109c"
SERVER_SHA256 = "4db9c966d0d2b93fde742ad0b8f98f5dd9ccc7203383f6b7db7d1fad5384928d"
CONTEXT = 8192
INPUT_LIMIT = 6500


class LlamaAssetError(RuntimeError):
    """Local engine files or GGUF are missing or differ from the selected build."""


def _digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _server_schema(value):
    """Translate only fixed-length tuples. b13467 rejects boolean items schemas."""
    if isinstance(value, list):
        return [_server_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("items") is False:
        prefix = value.get("prefixItems")
        if (value.get("type") != "array" or not isinstance(prefix, list)
                or not len(prefix) == value.get("minItems") == value.get("maxItems")
                or set(value) != {"type", "items", "prefixItems", "minItems", "maxItems"}):
            raise ValueError("Only exact-length source selection tuples are supported")
        if not prefix:
            return {"const": []}
        # maxItems already excludes every position after the prefix.
        value = {k: v for k, v in value.items() if k != "items"}
    return {k: _server_schema(v) for k, v in value.items()}


def identity(backend, gpu=0):
    if backend not in ("vulkan", "cpu") or type(gpu) is not int or gpu < 0 or (gpu and backend != "vulkan"):
        raise ValueError("Invalid local Qwen device")
    return {"engine": "llama.cpp", "build": BUILD_INFO, "model_id": MODEL_ID,
            "revision": REVISION, "artifact_id": MODEL_SHA256, "answer_model": "4b",
            "quantization": "Q4_K_M", "answer_policy": get_profile("4b")["answer_policy"],
            "device": f"Vulkan{gpu}" if backend == "vulkan" else "cpu",
            "eos_token_ids": list(STOP_TOKEN_IDS), "do_sample": False, "context_tokens": CONTEXT}


def _assets(directory, backend):
    server = directory / backend / "llama-server.exe"
    model = directory / MODEL_NAME
    try:
        if not server.is_file() or sha_file(server) != SERVER_SHA256:
            raise LlamaAssetError(f"Expected b13467 llama-server.exe under {backend}/")
        if not model.is_file() or model.stat().st_size != 3032091584 or sha_file(model) != MODEL_SHA256:
            raise LlamaAssetError("Missing or incorrect " + MODEL_NAME)
    except OSError as exc:
        raise LlamaAssetError("Could not verify local llama.cpp assets") from exc
    return server, model


class LlamaRuntime:
    """Start a pinned server only when the pipeline actually needs Qwen."""

    def __init__(self, root, directory, backend, gpu=0):
        started = time.monotonic()
        budget = RequestBudget(started)
        if "MEDLENS_REQUEST_WORK_DEADLINE" in os.environ:
            deadline = float(os.environ["MEDLENS_REQUEST_WORK_DEADLINE"])
            if not started < deadline < float("inf"):
                raise TimeoutError("No work time left for local inference")
            if deadline < budget.work_deadline:
                budget = RequestBudget(started, seconds=deadline - started,
                                       cleanup_reserve=0, delivery_reserve=0)
        self._deadline = budget.work_deadline
        self.cache_identity = identity(backend, gpu)
        self.answer_policy = self.cache_identity["answer_policy"]
        server, model = _assets(Path(directory), backend)
        self.tokenizer = load_answer_tokenizer(root, "4b")
        self._stack = ExitStack()
        try:
            log = Path(self._stack.enter_context(tempfile.TemporaryDirectory())) / "server.log"
            self._port, self._process, _, layers, self._key = self._stack.enter_context(
                serve(server, model, backend, log, budget, context=CONTEXT, gpu=gpu))
            props = self._request("/props")
            if (props.get("build_info") != BUILD_INFO or props.get("model_path") != str(model)
                    or type(props.get("total_slots")) is not int or props["total_slots"] != 1):
                raise LlamaServerError("Unexpected local server build, model or slot count")
            self.metadata = {**self.cache_identity, "runtime": "llama-server",
                "tokenizer": self.tokenizer._medlens_tokenizer_source,
                "gpu_layers": layers, "load_seconds": time.monotonic() - started,
                "prompt_cache_reuse": False}
        except BaseException:
            self.close()
            raise

    def _request(self, route, payload=None):
        if not self._process.is_running():
            raise LlamaServerError("Local Qwen server exited")
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Local Qwen work deadline exceeded")
        try:
            result = request(self._port, route, remaining, payload, key=self._key)
        except (OSError, HTTPException, ValueError) as exc:
            raise LlamaServerError("Invalid local server response") from exc
        if time.monotonic() > self._deadline:
            raise TimeoutError("Local Qwen work deadline exceeded")
        return result

    def generate(self, prompt, *, max_new_tokens=128):
        if self._key is None:
            raise RuntimeError("Runtime is closed")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 1024:
            raise ValueError("Invalid Qwen output limit")
        messages = prompt["messages"]
        if prompt.get("prompt_sha256") != _digest(messages):
            raise ValueError("Prompt hash changed")
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False)
        if (type(prompt.get("input_tokens")) is not int or len(ids) != prompt["input_tokens"]
                or not 1 <= len(ids) <= INPUT_LIMIT or len(ids) + max_new_tokens > CONTEXT
                or any(type(i) is not int or not 0 <= i < 248320 for i in ids)):
            raise ValueError("Prompt token count or vocabulary mismatch")
        if prompt.get("constraint_kind") != "literal":
            raise ValueError("Local Qwen requires the source selection schema")
        schema, constraint = prepare_schema(prompt["decoding_schema"], "literal", validate_regex=False)
        if prompt.get("schema_sha256") != constraint["original_schema_sha256"]:
            raise ValueError("Source selection schema changed")
        # Feed IDs directly. The server must never apply a second chat template.
        wire_schema = _server_schema(schema)
        constraint["llama_schema_sha256"] = _digest(wire_schema)
        payload = {"prompt": ids, "json_schema": wire_schema, "n_predict": max_new_tokens,
                   "temperature": 0, "seed": 42, "cache_prompt": False, "stream": False,
                   "return_tokens": True}
        started = time.monotonic()
        # Preserve the selector's declared property order in the server grammar.
        result = self._request("/completion", json.dumps(payload, allow_nan=False))
        tokens = result.get("tokens")
        if (result.get("truncated") is not False or result.get("stop") is not True
                or result.get("stop_type") not in ("eos", "limit")
                or type(result.get("tokens_evaluated")) is not int or result["tokens_evaluated"] != len(ids)
                or not isinstance(tokens, list) or not 1 <= len(tokens) <= max_new_tokens
                or type(result.get("tokens_predicted")) is not int or result["tokens_predicted"] != len(tokens)
                or any(type(t) is not int or not 0 <= t < 248320 for t in tokens)
                or any(t in STOP_TOKEN_IDS for t in tokens[:-1])
                or (tokens[-1] in STOP_TOKEN_IDS) != (result["stop_type"] == "eos")):
            raise LlamaServerError("Local Qwen completion failed token or stop checks")
        decoded = self.tokenizer.decode(tokens, skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)
        if decoded != result.get("content"):
            raise LlamaServerError("Generated text differs from pinned tokenizer output")
        return {"text": decoded.strip(), "input_tokens": len(ids), "input_ids_sha256": _digest(ids),
                "output_ids": tokens, "new_tokens": len(tokens), "max_new_tokens": max_new_tokens,
                "hit_output_limit": result["stop_type"] == "limit" or len(tokens) >= max_new_tokens,
                "stopped_on_eos": tokens[-1] in STOP_TOKEN_IDS, "constraint": constraint,
                "runtime_identity": self.cache_identity, "prompt_sha256": prompt["prompt_sha256"],
                "seconds": time.monotonic() - started}

    def close(self):
        self._key = None
        self._stack.close()

"""Exercise the local server protocol without a model, GPU or network."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from medlens.inference import llama, llama_server
from medlens.inference.backends import runtime_factory
from medlens.request_deadline import RequestBudget


def fixed_tuple(*items):
    return {"type": "array", "prefixItems": list(items), "items": False,
            "minItems": len(items), "maxItems": len(items)}


class LlamaRuntimeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / llama.MODEL_NAME
        self.props = {"build_info": llama.BUILD_INFO, "model_path": str(self.model), "total_slots": 1}
        self.completion = {"content": '["E1.Q1"]', "tokens": [10, 248046], "tokens_evaluated": 2,
            "tokens_predicted": 2, "truncated": False, "stop": True, "stop_type": "eos"}
        schema = fixed_tuple({"enum": ["E1.Q1", "E2.Q1"]})
        messages = [{"role": "user", "content": "Select an excerpt."}]
        self.prompt = {"messages": messages, "input_tokens": 2, "prompt_sha256": llama._digest(messages),
            "constraint_kind": "literal", "decoding_schema": schema, "schema_sha256": llama._digest(schema)}
        self.tokenizer = Mock(_medlens_tokenizer_source={"revision": "fixture"})
        self.tokenizer.apply_chat_template.return_value = [1, 2]
        self.tokenizer.decode.return_value = self.completion["content"]
        self.process, self.closed = Mock(), Mock()
        self.request = Mock(side_effect=lambda port, route, *a, **kw:
                            self.props if route == "/props" else self.completion)

    @contextmanager
    def server(self, exe, model, backend, log, budget, *, context, gpu):
        self.assertEqual((model, backend, gpu, context), (self.model, "vulkan", 1, 8192))
        try:
            yield 1234, self.process, 1, 33, "private-key"
        finally:
            self.closed()

    def start(self):
        self.enterContext(patch.object(llama, "_assets", return_value=("server", self.model)))
        self.enterContext(patch.object(llama, "load_answer_tokenizer", return_value=self.tokenizer))
        self.enterContext(patch.object(llama, "serve", self.server))
        self.enterContext(patch.object(llama, "request", self.request))
        make = runtime_factory("vulkan", root=self.root, gpu=1)
        runtime = make()
        self.addCleanup(runtime.close)
        self.assertEqual(runtime.cache_identity, make.identity)
        return runtime

    def test_exact_input_ids_schema_output_limit_and_identity(self):
        runtime = self.start()
        result = runtime.generate(self.prompt, max_new_tokens=768)
        args, kwargs = self.request.call_args
        self.assertEqual((args[0], args[1], kwargs), (1234, "/completion", {"key": "private-key"}))
        payload = json.loads(args[3])
        self.assertEqual(payload["prompt"], [1, 2])
        self.assertEqual(payload["n_predict"], 768)
        self.assertFalse(payload["cache_prompt"])
        self.assertTrue(payload["return_tokens"])
        schema = self.prompt["decoding_schema"]
        self.assertIs(schema["items"], False)
        self.assertEqual(payload["json_schema"], {k: v for k, v in schema.items() if k != "items"})
        self.assertEqual(result["constraint"]["original_schema_sha256"], self.prompt["schema_sha256"])
        self.assertEqual(result["constraint"]["llama_schema_sha256"], llama._digest(payload["json_schema"]))
        self.assertEqual(result["runtime_identity"]["device"], "Vulkan1")
        self.assertEqual(runtime.metadata["gpu_layers"], 33)
        self.assertEqual(result["output_ids"], self.completion["tokens"])
        self.assertTrue(result["stopped_on_eos"])
        self.assertFalse(result["hit_output_limit"])
        self.assertNotIn("private-key", json.dumps([result, runtime.metadata]))
        runtime.close()
        runtime.close()
        self.closed.assert_called_once()
        with self.assertRaises(RuntimeError):
            runtime.generate(self.prompt)

    def test_length_stop_is_visible_to_the_selector(self):
        runtime = self.start()
        self.completion.update(stop_type="limit", tokens=[10], tokens_predicted=1)
        result = runtime.generate(self.prompt, max_new_tokens=1)
        self.assertTrue(result["hit_output_limit"])
        self.assertFalse(result["stopped_on_eos"])

    def test_invalid_prompts_and_caps_stop_before_completion(self):
        runtime = self.start()
        for changes in ({"schema_sha256": "wrong"}, {"prompt_sha256": "wrong"},
                        {"input_tokens": 3}, {"constraint_kind": "draft"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                runtime.generate({**self.prompt, **changes})
        for limit in (True, 0, 1025):
            with self.assertRaises(ValueError):
                runtime.generate(self.prompt, max_new_tokens=limit)
        self.tokenizer.apply_chat_template.return_value = [1] * 6501
        with self.assertRaises(ValueError):
            runtime.generate({**self.prompt, "input_tokens": 6501})
        self.request.assert_called_once()

    def test_inconsistent_server_replies_are_rejected(self):
        runtime = self.start()
        for changes in ({"tokens_evaluated": 1}, {"tokens_predicted": 1}, {"truncated": True},
                        {"tokens_predicted": True, "tokens": [248046]}, {"content": "altered"},
                        {"tokens": [248046, 248046]}, {"tokens": [True, 248046]},
                        {"tokens": [248320, 248046]}, {"stop_type": "limit"}, {"stop": False}):
            with self.subTest(changes=changes), patch.dict(self.completion, changes), \
                    self.assertRaises(llama.LlamaServerError):
                runtime.generate(self.prompt)
        with self.assertRaises(llama.LlamaServerError):
            runtime.generate(self.prompt, max_new_tokens=1)

    def test_reject_wrong_server_before_sending_prompt_and_clean_up(self):
        self.props["build_info"] = "other"
        with self.assertRaises(llama.LlamaServerError):
            self.start()
        self.request.assert_called_once()
        self.closed.assert_called_once()

    def test_no_request_after_process_exit_or_expired_work_budget(self):
        runtime = self.start()
        self.process.is_running.return_value = False
        with self.assertRaises(llama.LlamaServerError):
            runtime.generate(self.prompt)
        self.process.is_running.return_value = True
        with patch.object(llama.time, "monotonic", return_value=runtime._deadline + 1), self.assertRaises(TimeoutError):
            runtime.generate(self.prompt)
        self.request.assert_called_once()

    def test_missing_or_changed_assets_never_start_another_engine(self):
        with patch.object(llama, "serve") as serve, patch.object(llama, "load_answer_tokenizer") as load:
            make = runtime_factory("cpu", root=self.root, llama_dir=self.root)
            self.assertEqual(make.identity["device"], "cpu")
            with self.assertRaises(llama.LlamaAssetError):
                make()
            (self.root / "cpu").mkdir()
            (self.root / "cpu/llama-server.exe").write_bytes(b"other")
            with self.assertRaisesRegex(llama.LlamaAssetError, "server"):
                make()
            with patch.object(llama, "sha_file", return_value=llama.SERVER_SHA256), \
                    self.assertRaisesRegex(llama.LlamaAssetError, "gguf"):
                make()
            serve.assert_not_called()
            load.assert_not_called()

    def test_only_exact_tuples_are_translated(self):
        self.assertEqual(llama._server_schema(fixed_tuple()), {"const": []})
        with self.assertRaises(ValueError):
            llama._server_schema({**fixed_tuple({"const": "E1.Q1"}), "maxItems": 2})

    def test_private_server_log_is_removed_even_without_python_cleanup(self):
        source = str(Path(__file__).resolve().parents[1] / "src")
        code = """
import os, subprocess, sys, tempfile
sys.path.insert(0, sys.argv[1])
from medlens.inference.llama_server import _placement_log
tempfile.tempdir = sys.argv[2]
stream = tempfile.TemporaryFile()
subprocess.run([sys.executable, "-c", "print('Vulkan1 model buffer')"], stdout=stream, check=True)
position = stream.tell()
assert "Vulkan1 model buffer" in _placement_log(stream, None)
assert stream.tell() == position
os._exit(0)
"""
        child = subprocess.run([sys.executable, "-c", code, source, str(self.root)],
                               capture_output=True, text=True, timeout=15)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_wrong_device_reaps_child_and_strips_inherited_server_options(self):
        child = Mock()
        child.poll.return_value = None
        log = self.root / "server.log"
        def ready(*args, **kwargs):
            log.write_text("offloaded 33/33 layers to GPU\nVulkan0 model buffer")
            return {"status": "ok"}
        with patch.dict(os.environ, {"LLAMA_API_KEY": "inherited", "GGML_VK_VISIBLE_DEVICES": "0"}), \
                patch.object(llama_server, "port_number", return_value=1234), \
                patch.object(llama_server, "request", side_effect=ready), \
                patch.object(llama_server.subprocess, "Popen", return_value=child) as launch:
            with self.assertRaises(llama.LlamaServerError), llama_server.serve(
                    "server", self.model, "vulkan", log, RequestBudget(llama.time.monotonic()), gpu=1):
                self.fail("Unexpected device accepted")
        env = launch.call_args.kwargs["env"]
        self.assertNotIn("GGML_VK_VISIBLE_DEVICES", env)
        self.assertNotEqual(env["LLAMA_API_KEY"], "inherited")
        self.assertNotIn(env["LLAMA_API_KEY"], launch.call_args.args[0])
        child.terminate.assert_called_once()
        child.wait.assert_called_once()

"""One authenticated, loopback-only llama.cpp server per model lifetime."""

from contextlib import contextmanager
from http.client import HTTPConnection
import os
import re
import secrets
import socket
import subprocess
import tempfile
from time import monotonic, sleep

import psutil

from .profiles import strict_json


MODEL_SHA256 = "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14"
BUILD = "13467"
BUILD_INFO = "b13467-ef5421c58"
MODEL_NAME = "Qwen3.5-4B-Q4_K_M.gguf"


class LlamaServerError(RuntimeError):
    """Local server startup, device placement or protocol failure."""


def port_number():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(port, route, timeout, body=None, *, key):
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        connection.request("POST" if body else "GET", route, body, headers)
        response = connection.getresponse()
        payload = response.read(2_000_001)
        if len(payload) > 2_000_000:
            raise LlamaServerError("Oversized local server response")
        if response.status == 503 and route == "/health":
            return None
        if response.status != 200:
            raise LlamaServerError(f"Server returned {response.status} on {route}")
        result = strict_json(payload)
        if not isinstance(result, dict):
            raise LlamaServerError("Expected a JSON object from the local server")
        return result
    finally:
        connection.close()


def arguments(exe, model, backend, port, *, context=4096, gpu=0):
    if backend not in ("cpu", "vulkan") or type(gpu) is not int or gpu < 0 or (gpu and backend != "vulkan"):
        raise ValueError("Choose cpu or vulkan and a valid Vulkan device")
    device, layers = (f"Vulkan{gpu}", "all") if backend == "vulkan" else ("none", "0")
    return [str(exe), "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
            "--offline", "--no-webui", "--no-slots", "--parallel", "1", "--verbosity", "4",
            "--device", device, "--gpu-layers", layers, "--fit", "off",
            "--threads", "8", "--threads-batch", "8", "--ctx-size", str(context),
            "--batch-size", "512", "--ubatch-size", "256", "--no-warmup",
            "--no-cache-prompt", "--reasoning", "off"]


def check_device(backend, log, *, gpu=0):
    match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
    offloaded = int(match[1]) if match else 0
    if backend == "vulkan":
        if not offloaded or offloaded != int(match[2]) or not re.search(rf"\bVulkan{gpu}\s+model buffer", log):
            raise LlamaServerError("Could not verify full Vulkan offload.")
    elif backend != "cpu" or offloaded or re.search(r"Vulkan\d+\s+model buffer", log):
        raise LlamaServerError("Expected CPU-only inference")
    return offloaded


def _placement_log(stream, path):
    """Read startup diagnostics without moving the running server's write cursor."""
    if path is not None:
        return path.read_text(encoding="utf-8", errors="replace")
    if os.name == "nt":
        # A second handle to a delete-on-close file must share delete access.
        def shared(name, flags):
            return os.open(name, flags | os.O_TEMPORARY)
        with open(stream.name, "rb", opener=shared) as reader:
            data = reader.read(2_000_000)
    else:
        data = os.pread(stream.fileno(), 2_000_000, 0)
    return data.decode("utf-8", errors="replace")


@contextmanager
def serve(exe, model, backend, log, budget, *, context=4096, gpu=0):
    port = port_number()
    args = arguments(exe, model, backend, port, context=context, gpu=gpu)
    key = secrets.token_urlsafe(32)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
    env["LLAMA_API_KEY"] = key
    if monotonic() >= budget.work_deadline:
        raise TimeoutError("No work time left for local inference")
    # Only the benchmark requests a persistent log. OS-managed temporary
    # handles also disappear when forced cancellation skips Python cleanup.
    with (log.open("xb") if log is not None else tempfile.TemporaryFile()) as file:
        try:
            child = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=file, stderr=file,
                                     env=env)
        except OSError as exc:
            raise LlamaServerError("Could not start the local llama.cpp server") from exc
        try:
            while child.poll() is None:
                remaining = budget.work_deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("Model startup exceeded the work budget")
                try:
                    if request(port, "/health", min(1, remaining), key=key):
                        break
                except (ConnectionError, TimeoutError):
                    pass
                sleep(.05)
            else:
                raise LlamaServerError(f"llama-server exited with {child.returncode} during startup")
            startup = budget.elapsed()
            offload = check_device(backend, _placement_log(file, log), gpu=gpu)
            yield port, psutil.Process(child.pid), startup, offload, key
        finally:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=1)

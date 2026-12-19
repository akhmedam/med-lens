"""Offline checks for comparable inputs, attribution and failure handling."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from medlens.request_deadline import RequestBudget


SPEC = importlib.util.spec_from_file_location("windows_qwen", Path(__file__).resolve().parents[1]
                                              / "scripts" / "benchmark_windows_qwen.py")
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


class WindowsQwenTests(unittest.TestCase):
    def test_device_selection_is_explicit_and_local(self):
        for backend, device, layers in (("cpu", "none", "0"), ("vulkan", "Vulkan0", "all")):
            args = bench.arguments("server", "model.gguf", backend, 2222)
            for key, value in (("--host", "127.0.0.1"), ("--device", device), ("--gpu-layers", layers)):
                self.assertEqual(args[args.index(key) + 1], value)
            for flag in ("--offline", "--no-cache-prompt", "--no-warmup", "--no-webui"):
                self.assertIn(flag, args)

    def test_backend_log_must_prove_vulkan_offload(self):
        cpu = "CPU model buffer"
        gpu = "Vulkan0 model buffer\noffloaded 33/33 layers to GPU"
        self.assertEqual(bench.check_device("cpu", cpu), 0)
        self.assertEqual(bench.check_device("vulkan", gpu), 33)
        for backend, log in (("cpu", gpu), ("vulkan", cpu), ("vulkan", gpu.replace("33/", "8/")),
                             ("vulkan", gpu.replace("Vulkan0", "CUDA0"))):
            with self.subTest(backend=backend, log=log), self.assertRaises(RuntimeError):
                bench.check_device(backend, log)

    def test_inputs_require_one_nonempty_abstract_per_selected_pmid(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "articles.jsonl"
            rows = [json.dumps({"pmid": str(i), "abstract": {"sections": [{"text": str(i)}]}})
                    for i in [1, 2]]
            with patch.object(bench, "CASES", {"example": ("Question?", ("1", "2"))}):
                path.write_text("\n".join(rows))
                self.assertEqual(bench.sources(path), {"1": "1", "2": "2"})
                for bad in ([rows[0]], [*rows, rows[1]], [rows[0], rows[1].replace('"text": "2"', '"text": ""')]):
                    path.write_text("\n".join(bad))
                    with self.assertRaises(ValueError):
                        bench.sources(path)

    def test_plan_rejects_empty_or_repeated_queries_and_unknown_intent(self):
        for intent, queries, valid in (("focused", ["one"], True), ("overview", ["one", "two"], True),
                                       ("other", ["one"], False), ("overview", [], False),
                                       ("overview", ["A", " a "], False)):
            data = json.dumps({"intent": intent, "queries": queries})
            self.assertEqual(bench.validate("plan", data, {}), (valid, []))

    def test_parseable_claims_can_have_invalid_citations(self):
        texts = {"1": "A fictional finding.", "2": "Other words."}
        rows = [{"pmid": pmid, "quote": quote, "claim": "A claim."} for pmid, quote in
                (("1", texts["1"]), ("2", texts["1"]), ("3", texts["1"]), ("1", "Altered."))]
        answer = json.dumps({"status": "partial", "findings": rows, "limitation": "Fictional."})
        self.assertEqual(bench.validate("answer", answer, texts), (True, [True, False, False, False]))

    def test_abstention_and_invalid_outputs(self):
        data = '{"status":"insufficient","findings":[],"limitation":"Missing endpoint."}'
        self.assertEqual(bench.validate("answer", data, {}), (True, []))
        for value in (data[:-1], data.replace("insufficient", "answered"),
                      data.replace('[]', '[],"findings":[]'), "[]", "null"):
            self.assertEqual(bench.validate("answer", value, {}), (False, []))

    def test_one_budget_and_no_hidden_prompt_reuse(self):
        response = {"choices": [{"message": {"content": '{"intent":"focused","queries":["a"]}'},
                                 "finish_reason": "length"}], "usage": {}}
        with patch.object(bench, "request", return_value=response) as post, \
                patch.object(bench, "monotonic", side_effect=[120, 122, 175]):
            budget = RequestBudget(started=0)
            row = bench.completion(8000, budget, "plan", "Question?", {"1": "Secret passage"},
                                   key="test", answer_tokens=512)
            self.assertFalse(row["valid"])
            self.assertEqual(post.call_args.args[2], 55)
            body = post.call_args.args[3]
            self.assertFalse(json.loads(body)["cache_prompt"])
            self.assertNotIn("Secret passage", body)
            with self.assertRaises(TimeoutError):
                bench.completion(8000, budget, "answer", "Question?", {}, key="test", answer_tokens=512)
            post.assert_called_once()


if __name__ == "__main__":
    unittest.main()

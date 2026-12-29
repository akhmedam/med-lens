"""Shipping-policy identity and dependency boundaries, without model execution."""

import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from medlens.api_contract import SearchRequest
from medlens.mvp import (POLICY_ID, ANSWER_STYLE, ANSWER_MODEL, INFERENCE_ENGINE,
                         EMBEDDING_DEVICE, policy_snapshot)
from medlens.request_deadline import RequestBudget


class MVPPolicyTests(unittest.TestCase):
    def test_windows_default_is_vulkan_with_explicit_cpu_and_index_overrides(self):
        from medlens.api_backend import make_local_runner
        with patch.object(sys, "platform", "win32"):
            runner = make_local_runner(".", "cache")
            self.assertEqual(runner.backend, "vulkan")
            policy = runner.policy_snapshot()
            self.assertNotEqual(policy["id"], POLICY_ID)
            self.assertEqual(policy["answer"]["device"], "Vulkan0")
            self.assertEqual(policy["answer"]["engine"], "llama.cpp")
            self.assertEqual(policy["retrieval"]["device"], "cpu")
            self.assertIn("windows-job", policy["request_deadline"]["enforcement"])
            second = make_local_runner(".", "cache", gpu=1)
            self.assertEqual(second.policy_snapshot()["answer"]["device"], "Vulkan1")
            cpu = make_local_runner(".", "cache", backend="cpu")
            self.assertEqual(cpu.policy_snapshot()["answer"]["device"], "cpu")
        with patch.object(sys, "platform", "darwin"):
            self.assertEqual(make_local_runner(".", "cache").policy_snapshot(), policy_snapshot())

    def test_request_deadlines_share_one_three_minute_budget(self):
        policy = policy_snapshot()
        budget = RequestBudget(started=1000.0)
        self.assertEqual(policy['id'], 'medlens-mvp-source-findings-v7')
        self.assertEqual(policy['answer']['verification'], 'citation-and-scope-v1')
        self.assertEqual(policy['answer']['max_model_calls'], 2)
        self.assertEqual(len(policy['answer']['study_fields']), 6)
        self.assertEqual(policy['retrieval']['evidence_selection']['context_article_limit'], 3)
        self.assertEqual(policy['retrieval']['evidence_selection']['source_limits'],
                         {'focused': 3, 'overview': 5, 'ranked_list': 5})
        self.assertEqual(policy['request_deadline']['seconds'], 180)
        self.assertEqual(budget.seconds, policy['request_deadline']['seconds'])
        self.assertEqual(budget.work_deadline, 1175)
        self.assertEqual(budget.cleanup_deadline, 1178)

    def test_snapshot_matches_the_accepted_request_and_fixed_runtime(self):
        snapshot = policy_snapshot()
        request = SearchRequest('What is known about inflammation?')
        self.assertEqual(snapshot['id'], POLICY_ID)
        self.assertEqual(snapshot['source']['candidate_limit']['default'], request.limit)
        self.assertEqual(snapshot['retrieval']['top_k']['default'], request.top_k)
        self.assertEqual(snapshot['answer']['style'], request.answer_style)
        self.assertEqual((ANSWER_STYLE, ANSWER_MODEL, INFERENCE_ENGINE, EMBEDDING_DEVICE),
                         ('source-findings', '4b', 'mlx', 'mps'))
        self.assertFalse(snapshot['answer']['independent_validation'])
        self.assertEqual(json.loads(json.dumps(snapshot, allow_nan=False)), snapshot)

    def test_snapshot_mutation_does_not_change_later_job_policy(self):
        expected = policy_snapshot()
        client_copy = policy_snapshot()
        client_copy['answer']['style'] = 'draft'
        client_copy['source']['candidate_limit']['max'] = 999
        client_copy['retrieval']['evidence_selection']['source_limits']['focused'] = 999
        client_copy['retrieval']['top_k']['default'] = 1
        self.assertEqual(policy_snapshot(), expected)

    def test_isolated_policy_import_does_not_load_pipeline_or_http_dependencies(self):
        root = Path(__file__).resolve().parents[1]
        code = '''import json,sys
sys.path.insert(0, SRC)
from medlens.mvp import policy_snapshot
snapshot=policy_snapshot()
assert snapshot['answer']['style']=='source-findings'
assert snapshot['answer']['independent_validation'] is False
assert not any(name.startswith(('numpy','torch','transformers','mlx','fastapi','uvicorn',
    'medlens.api','medlens.live','medlens.pipeline','medlens.inference')) for name in sys.modules)
print(json.dumps(snapshot,allow_nan=False))
'''.replace('SRC', repr(str(root / 'src')))
        child = subprocess.run([sys.executable, '-I', '-S', '-c', code],
                               capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(json.loads(child.stdout), policy_snapshot())


if __name__ == '__main__':
    unittest.main()

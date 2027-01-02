"""Budget, failure accounting and comparison checks without network or weights."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.benchmark_windows_research import fingerprints, summarize, timings
from medlens.request_deadline import RequestBudget


class ResearchMeasurements(unittest.TestCase):
    def setUp(self):
        self.job = {
            "status": "failed", "error": {"code": "search_timeout", "message": "PRIVATE"},
            "stage": "passage-embeddings", "result": None, "request": {"generate": True},
            "timing": {"terminal_after_cleanup_seconds": 177, "cleanup_confirmed": True,
                       "delivery_observation": {"scope": "cli-output-flushed", "seconds": 179}},
        }
        self.report = {
            "deadline_exceeded": True,
            "request_timing": {"timeout_seconds": 180, "work_allowance_seconds": 175},
            "native_worker_cleanup": {"confirmed": True, "worker_reaped": True, "group_absent": True,
                                      "forced": True, "cleanup_seconds": 2},
        }

    def test_delivery_is_separate_from_work_and_cleanup(self):
        budget = RequestBudget(123)
        self.assertEqual(budget.work_deadline, 123 + 175)
        self.assertEqual(budget.cleanup_deadline - budget.work_deadline, 3)
        self.assertEqual(budget.started + budget.seconds - budget.cleanup_deadline, 2)
        row = timings(self.job, self.report)
        self.assertTrue(row["budget_matches"])
        self.assertTrue(row["timeout"])
        self.assertTrue(row["cleanup_confirmed"])
        self.assertTrue(row["within_180"])
        self.assertFalse(row["within_60"])
        self.report["request_timing"]["work_allowance_seconds"] = 180
        self.report["native_worker_cleanup"]["group_absent"] = False
        self.job["timing"]["delivery_observation"]["seconds"] = 180.01
        row = timings(self.job, self.report)
        for key in ("budget_matches", "cleanup_confirmed", "within_180"):
            self.assertFalse(row[key])

    def test_missing_delivery_never_counts_as_a_fast_response(self):
        del self.job["timing"]["delivery_observation"]
        row = timings(self.job, self.report)
        for key in ("delivery_seconds", "within_60", "within_180"):
            self.assertIsNone(row[key])

    def test_timeout_keeps_checkpoint_timings_without_inventing_generation(self):
        target = Path(self.enterContext(tempfile.TemporaryDirectory()))
        directory = target / "jobs/job"
        (directory / "run").mkdir(parents=True)
        for name, value in [("job.json", self.job), ("worker-outcome.json", self.report),
                            ("run/run.json", {"status": "running", "preparation_timings": {"pubmed_download_seconds": 2}})]:
            (directory / name).write_text(json.dumps(value))
        row = summarize(target)
        self.assertEqual(row["error"], "search_timeout")
        self.assertEqual(row["status"], "failed")
        self.assertEqual(row["pubmed_seconds"], 2)
        self.assertIsNone(row["passage_seconds"])
        self.assertIsNone(row["generation_seconds"])
        self.assertNotIn("PRIVATE", json.dumps(row))
        self.assertNotIn("audit", row)

    def test_equal_counts_do_not_hide_different_sources_order_or_answers(self):
        result = {"search": {"sources": [{"pmid": "1", "text_version_id": "a"}]},
                  "articles": [{"pmid": "1"}, {"pmid": "2"}], "selection": {"context_pmids": ["1"]},
                  "answer": {"claims": [], "synthesis": {"status": "partial"}}}
        before = fingerprints(result)
        result["search"]["retrieved_finished_at"] = "later"
        self.assertEqual(before, fingerprints(result))
        result["search"]["sources"][0]["text_version_id"] = "b"
        result["articles"].reverse()
        result["selection"]["context_pmids"] = ["2"]
        result["answer"]["synthesis"]["status"] = "unavailable"
        after = fingerprints(result)
        self.assertEqual({k for k in before if before[k] != after[k]}, {"sources", "ranked", "context", "synthesis"})

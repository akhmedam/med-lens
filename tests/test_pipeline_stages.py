"""Offline contracts at the boundary between search, evidence and generation."""

from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np

from medlens.api_contract import public_report
from medlens.generation.context import digest
from medlens.pipeline import run_question
from test_h4b_one_article_pipeline import AutomaticSelector, index_fixture
from test_pipeline import Encoder, Tokenizer


QUESTION = "Does agent R reduce pain in adults?"


class PipelineStageTests(TestCase):
    def setUp(self):
        self.index = index_fixture()
        self.events = []
        self.runtime = AutomaticSelector()

    def run_search(self, **options):
        def checkpoint(report):
            if report["runtime_load_count"] and report.get("runtime_closed"):
                self.events.append("closed")
            elif report["status"] == "failed":
                self.events.append("failed")
            else:
                self.events.append(report["stage"])

        def load():
            self.events.append("load")
            return self.runtime

        return run_question(
            self.index, QUESTION, encoder_factory=Encoder, tokenizer=Tokenizer(),
            runtime_factory=load, answer_style="source-findings", checkpoint=checkpoint,
            release_accelerator=lambda: self.events.append("release"), **options,
        )

    def test_search_only_keeps_all_window_scores_but_limits_public_hits(self):
        report = self.run_search(top_k=3)
        self.assertEqual(report["status"], "complete")
        public = public_report(report)
        self.assertEqual([a["pmid"] for a in public["articles"]], ["1", "2", "3"])
        self.assertEqual(public["answer"]["status"], "not_requested")
        self.assertEqual(report["runtime_load_count"], 0)
        self.assertNotIn("load", self.events)
        # The fixture query is the first unit vector. Even off-page windows
        # contribute to the context identity, in the original window order.
        expected = [float(x) for x in self.index.vectors[:, 0]]
        self.assertEqual(report["context"]["scores_sha256"], digest(expected))
        self.assertEqual([s["window_id"] for s in public["evidence"]], ["1-1", "1-0"])
        for source in public["evidence"]:
            position = next(i for i, w in enumerate(self.index.windows)
                            if w["window_id"] == source["window_id"])
            self.assertEqual(source["window_cosine"], expected[position])

    def test_release_precedes_evidence_and_evidence_precedes_generation(self):
        report = self.run_search(generate=True)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(self.events, [
            "retrieval", "release", "retrieval-complete", "context", "context-complete",
            "reranking", "reranking-complete", "answer", "load", "complete", "closed",
        ])
        self.runtime.close.assert_called_once_with()
        self.assertTrue(report["runtime_closed"])
        self.assertEqual(public_report(report)["answer"]["status"], "partial")

    def test_ranking_and_evidence_share_one_matrix_product(self):
        vectors = self.index.vectors
        self.index.vectors = MagicMock()
        self.index.vectors.__matmul__.side_effect = vectors.__matmul__
        report = self.run_search(top_k=1)
        self.assertEqual(report["status"], "complete")
        self.index.vectors.__matmul__.assert_called_once()
        self.assertTrue(report["context"]["sources"])

    def test_invalid_vector_releases_encoder_before_reporting_failure(self):
        with patch.object(Encoder, "encode_queries", return_value=(np.zeros((2, 768)), {})):
            report = self.run_search(generate=True)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["error"]["stage"], "retrieval")
        self.assertEqual(self.events, ["retrieval", "release", "failed"])
        self.assertNotIn("retrieval", report)
        self.assertNotIn("context", report)

    def test_context_failure_preserves_ranking_without_loading_model(self):
        with patch("medlens.pipeline.build_context", side_effect=ValueError("Stale window")):
            report = self.run_search(top_k=1, generate=True)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["error"]["stage"], "context")
        public = public_report(report)
        self.assertEqual([a["pmid"] for a in public["articles"]], ["1"])
        self.assertEqual(public["evidence"], [])
        self.assertNotIn("load", self.events)
        self.assertEqual(self.events.count("release"), 1)

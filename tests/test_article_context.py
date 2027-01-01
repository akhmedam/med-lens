"""Inspect saved data with the normal parser, without any model or network access."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from medlens.api_contract import public_report
from medlens.api_service import JobService, UnknownRequest
from medlens.article_context import UnknownArticle, load_article
from pubmed_helpers import search_json
import test_live
from test_live_selection import TwoStageRuntime, paper
from test_source_integrity import record, xml


def saved_search(case, root, *, generate=True):
    live = test_live.LiveTests()
    live.setUp()
    case.addCleanup(live.doCleanups)
    live.root = root
    live.runtime_factory = TwoStageRuntime
    request_id = "a" * 32
    directory = root / request_id
    first = paper("1", "Fictional findings").replace("</Abstract>",
        '<AbstractText Label="OTHER">  🧪 α  β.\nα\tβ.  </AbstractText></Abstract>').replace("</Article>",
        '<ELocationID EIdType="doi">10.1234/Example</ELocationID>'
        '<ELocationID EIdType="doi" ValidYN="N">10.1234/discard</ELocationID></Article>')
    other = record("2", abstract=None, types=["Retracted Publication"])
    report = live.run_request(directory / "run", [search_json(["1", "2"], 2), xml(first, other)],
                              limit=10, generate=generate, answer_style="source-findings")
    job = {"schema_version": 1, "request_id": request_id, "status": "succeeded",
           "request": {"generate": generate}, "result": public_report(report)}
    (directory / "job.json").write_text(json.dumps(job), encoding="utf-8")
    return directory, job["result"]["search"]


class ArticleTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.directory, self.search = saved_search(self, root)
        self.run_dir = self.directory / "run"
        self.service = JobService(root, self.fail)
        self.addCleanup(self.service.close)

    def test_context_preserves_raw_primary_text_and_omits_ineligible_records(self):
        with patch("socket.socket", side_effect=AssertionError("unexpected network")):
            article = self.service.article(self.directory.name, "1")
            with self.assertRaises(UnknownArticle):
                self.service.article(self.directory.name, "2")
        self.assertEqual(article["doi"], "10.1234/Example")
        self.assertEqual(article["sections"][-1]["text"], "  🧪 α  β.\nα\tβ.  ")
        self.assertEqual(article["text_version_id"], self.search["sources"][0]["text_version_id"])
        self.assertFalse(self.search["sources"][1]["eligible_for_answer"])
        self.assertNotIn("provenance", article)

    def test_omitted_pmid_never_opens_even_if_selected_and_ranked(self):
        path = self.directory / "job.json"
        job = json.loads(path.read_bytes())
        selection = job["result"]["selection"]
        self.assertIn("1", selection["selected_pmids"])
        selection.update(context_pmids=[], omitted_pmids=["1"])
        path.write_text(json.dumps(job), encoding="utf-8")
        with patch("medlens.api_service.load_article", side_effect=AssertionError("unexpected read")):
            with self.assertRaises(UnknownArticle):
                self.service.article(self.directory.name, "1")

    def test_only_job_members_without_path_interpretation(self):
        with self.assertRaises(UnknownRequest):
            self.service.article("../run", "1")
        for pmid in ("3", "01", "١", "../1"):
            with self.subTest(pmid=pmid), self.assertRaises(UnknownArticle):
                self.service.article(self.directory.name, pmid)

    def test_versions_dataset_and_snapshot_must_match(self):
        for key in ("snapshot_id", "dataset_id"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_article(self.run_dir, {**self.search, key: "another"}, "1")
        self.search["sources"][0]["text_version_id"] = "another"
        with self.assertRaises(ValueError):
            load_article(self.run_dir, self.search, "1")

    def test_rejects_modified_bytes_or_linked_storage(self):
        path = self.run_dir / "dataset/articles.jsonl"
        # Windows can spell the same temp directory with a short name and
        # the service's resolved long name. Simulate a link on this file only.
        with patch("medlens.article_context.is_link", side_effect=path.samefile):
            with self.assertRaises(ValueError):
                self.service.article(self.directory.name, "1")
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            self.service.article(self.directory.name, "1")

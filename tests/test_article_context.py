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
from test_source_integrity import record, xml


def saved_search(case, root):
    live = test_live.LiveTests()
    live.setUp()
    case.addCleanup(live.doCleanups)
    live.root = root
    request_id = "a" * 32
    directory = root / request_id
    paper = record("1", abstract="  🧪 α  β.\nα\tβ.  ").replace("</Article>",
        '<ELocationID EIdType="doi">10.1234/Example</ELocationID>'
        '<ELocationID EIdType="doi" ValidYN="N">10.1234/discard</ELocationID></Article>')
    other = record("2", abstract=None, types=["Retracted Publication"])
    report = live.run_request(directory / "run", [search_json(["1", "2"], 2), xml(paper, other)],
                              limit=10, generate=False)
    job = {"schema_version": 1, "request_id": request_id, "status": "succeeded", "result": public_report(report)}
    (directory / "job.json").write_text(json.dumps(job), encoding="utf-8")
    return directory, job["result"]["search"]


class ArticleTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.directory, self.search = saved_search(self, root)
        self.run_dir = self.directory / "run"
        self.service = JobService(root, self.fail)
        self.addCleanup(self.service.close)

    def test_sources_only_preserves_raw_primary_text_and_missing_abstract(self):
        with patch("socket.socket", side_effect=AssertionError("unexpected network")):
            article = self.service.article(self.directory.name, "1")
            excluded = self.service.article(self.directory.name, "2")
        self.assertEqual(article["doi"], "10.1234/Example")
        self.assertEqual(article["sections"][0]["text"], "  🧪 α  β.\nα\tβ.  ")
        self.assertEqual(article["text_version_id"], self.search["sources"][0]["text_version_id"])
        self.assertEqual(excluded["sections"], [])
        self.assertIsNone(excluded["doi"])
        self.assertFalse(self.search["sources"][1]["eligible_for_answer"])
        self.assertNotIn("provenance", article)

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

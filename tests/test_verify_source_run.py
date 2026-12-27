"""Audit public quotations against the original XML, offline and without weights."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from medlens.ingestion.snapshots import download_snapshot, SnapshotError
from medlens.parsing.pubmed import parse_pubmed_xml
from pubmed_helpers import make_client, search_json


SPEC = importlib.util.spec_from_file_location("verify_source_run",
    Path(__file__).resolve().parents[1] / "scripts/verify_source_run.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "job"
        self.root.mkdir()
        self.xml = ("<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>10</PMID>"
                    "<Article><ArticleTitle>Fixture</ArticleTitle><Abstract>"
                    "<AbstractText>A &amp; B: αβγ.</AbstractText></Abstract></Article>"
                    "</MedlineCitation></PubmedArticle></PubmedArticleSet>").encode()
        client, _, _ = make_client([search_json(["10"], 1), self.xml])
        self.snapshot = self.root / "run/snapshot"
        manifest = download_snapshot(client, "fixture", self.snapshot, limit=1)
        record, = parse_pubmed_xml(self.xml)
        self.citation = {"pmid": "10", "section_index": 0, "source_path": record.abstract.sections[0].source_path,
            "text_version_id": record.text_version.text_version_id, "quote": "αβγ",
            "matches": [{"char_start": 7, "char_end": 10}]}
        self.job = {"request_id": self.root.name, "status": "succeeded", "request": {"generate": True},
            "timing": {"cleanup_confirmed": True}, "result": {"search": {"snapshot_id": manifest["snapshot_id"]},
            "answer": {"status": "partial", "claims": [{"citations": [self.citation]}]}}}

    def verify(self, response=None):
        (self.root / "job.json").write_text(json.dumps(self.job))
        return audit.verify(self.root, response)

    def test_audit_unicode_character_offsets_and_http_delivery(self):
        http = self.root / "http.json"
        http.write_text(json.dumps(self.job))
        self.assertEqual(self.verify(http)["verified_quotations"], 1)
        http.write_text(json.dumps({"request_id": "job", "result": {}}))
        with self.assertRaisesRegex(ValueError, "HTTP response"):
            self.verify(http)

    def test_wrong_text_version_position_or_section_fails(self):
        original = deepcopy(self.citation)
        for override in ({"pmid": "9"}, {"text_version_id": "other"}, {"quote": "altered"},
                         {"section_index": -1}, {"source_path": "wrong"}, {"matches": []},
                         {"matches": [{"char_start": 7, "char_end": 100}]},
                         {"matches": [{"char_start": 6, "char_end": 9}]}):
            self.citation.update(original, **override)
            with self.subTest(override=override), self.assertRaises((ValueError, KeyError)):
                self.verify()

    def test_study_audit_checks_complete_sentences_even_without_generation(self):
        self.job["request"]["generate"] = False
        result = self.job["result"]
        result["answer"].update(claims=[], status="not_requested")
        text = "A & B: αβγ."
        row = {"citation_id": "E1", "section_index": 0, "source_path": self.citation["source_path"],
               "section": None, "char_start": 0, "char_end": len(text)}
        passage = {**row, "quote_id": "E1.Q1", "quote": text}
        study = {"pmid": "10", "text_version_id": self.citation["text_version_id"], "passages": [passage]}
        result.update(selection={"context_pmids": ["10"]}, study_evidence={"studies": [study]},
                      evidence=[{**row, "pmid": "10", "text_version_id": study["text_version_id"], "text": text}])
        self.assertEqual(self.verify()["verified_passages"], 1)
        for change in ({"char_start": 7, "quote": "αβγ."}, {"section": "RESULTS"}, {"quote_id": "E1.Q2"}):
            study["passages"] = [{**passage, **change}]
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.verify()
        study["passages"] = []
        with self.assertRaises(ValueError):
            self.verify()

    def test_no_vacuous_success_or_missing_cleanup(self):
        self.job["result"]["answer"].update(claims=[], status="not_requested")
        with self.assertRaisesRegex(ValueError, "No cited findings"):
            self.verify()
        self.job["request"]["generate"] = False
        self.assertEqual(self.verify()["verified_quotations"], 0)
        self.job["timing"]["cleanup_confirmed"] = False
        with self.assertRaisesRegex(ValueError, "cleanup"):
            self.verify()

    def test_reject_modified_snapshot_even_if_quotation_still_matches(self):
        (self.snapshot / "fetch-0001.xml").write_bytes(self.xml + b"\n")
        with self.assertRaises(SnapshotError):
            self.verify()

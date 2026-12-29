"""Exercise both checks through selection, checkpoints, public views and XML replay."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

from medlens.api_contract import public_report
from medlens.cli import export_job
from medlens.cli_output import render_evidence, render_result
from medlens.generation.source_findings import generate_source_findings_answer
from medlens.synthesis_contract import public_synthesis
import test_live_synthesis as live

BROAD = "Top 5 habits for the fictional score"
QUOTE = "The fictional score fell by two points."


def revised(change):
    def generate(prompt):
        call = live.output(prompt)
        packet = json.loads(call["text"])
        change(packet)
        return {**call, "text": json.dumps(packet)}
    return generate


def wrong_finding(packet):
    packet["findings"][0]["text"] = "Scores fell by 99 points in children."


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = live.LiveSynthesisTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.run_case = self.fixture.run_case
        self.root = self.fixture.live.root

    def test_explicit_missing_condition_is_evidence_only(self):
        for code, question in [
                ("age", "Does walking improve the fictional score in adults aged 65 or older?"),
                ("timing", "Does walking improve the fictional score at 12 weeks?"),
                ("comparison", "Does walking compared with placebo improve the fictional score?"),
                ("intervention", "Does exercise improve sleep?")]:
            with self.subTest(code=code):
                report = self.run_case(code, question)
                result = public_report(report)
                answer = result["answer"]
                self.assertEqual(answer["status"], "insufficient_evidence")
                self.assertEqual(answer["claims"], [])
                self.assertLessEqual(len(self.fixture.model.calls), 1)
                self.assertNotIn("synthesis", answer)
                self.assertIn(code, answer["verification"]["excluded"][0]["reasons"])
                job = {"result": result}
                page = (self.root / code / "report.html").read_text(encoding="utf-8")
                export = export_job(job, self.root / (code + ".html")).read_text(encoding="utf-8")
                self.assertNotIn(QUOTE, json.dumps(answer) + render_result(job) + page + export)
                self.assertIn(QUOTE, render_evidence(job))

    def test_unsupported_finding_removes_only_that_finding_and_whole_summary(self):
        report = self.run_case("partial/run", BROAD, broad=True, response=revised(wrong_finding))
        result = public_report(report)
        answer = result["answer"]
        packet = answer["synthesis"]
        self.assertEqual(answer["verification"]["citation_status"], "exact")
        self.assertFalse(answer["verification"]["independent_validation"])
        self.assertFalse(answer["semantic_support_verified"])
        self.assertTrue(answer["generated_factual_prose"])
        self.assertIsNone(packet["summary"])
        self.assertEqual(packet["status"], "partial")
        self.assertCountEqual([r["signal"] for r in packet["findings"]], ["null", "lower"])
        self.assertEqual(len(answer["claims"]), 3)
        self.assertIn("quantity", packet["withheld"][0]["reasons"])
        self.assertIn("unsupported_terms", packet["withheld"][0]["reasons"])
        job = {"request_id": "partial", "status": "succeeded", "request": {"generate": True},
               "timing": {"cleanup_confirmed": True}, "result": result}
        export = export_job(job, self.root / "partial.html").read_text(encoding="utf-8")
        page = (self.root / "partial/run/report.html").read_text(encoding="utf-8")
        for view in (export, page, render_result(job)):
            self.assertIn(QUOTE, view)
            self.assertIn("The second trial reported no change.", view)
            self.assertIn("Finding withheld", view)
            self.assertNotIn("99 points", view)
            self.assertNotIn("The walking trials reported different results.", view)
        self.assertNotIn("99 points", json.dumps(result))
        directory = self.root / "partial"
        verify = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/verify_source_run.py"))["verify"]
        (directory / "job.json").write_text(json.dumps(job), encoding="utf-8")
        self.assertEqual(verify(directory)["synthesis_findings_with_verified_references"], 2)
        answer["claims"][0]["source_article_id"] = "2"
        (directory / "job.json").write_text(json.dumps(job), encoding="utf-8")
        with self.assertRaises(ValueError):
            verify(directory)

    def test_no_passing_prose_retains_verified_quotes_without_summary(self):
        result = public_report(self.run_case("none", response=revised(wrong_finding)))
        answer = result["answer"]
        self.assertEqual(answer["synthesis"]["status"], "insufficient_evidence")
        self.assertEqual(answer["synthesis"]["reason"], "unsupported_claims")
        self.assertFalse(answer["generated_factual_prose"])
        self.assertTrue(answer["claims"])
        self.assertIn(QUOTE, render_result({"result": result}))
        self.assertNotIn("99 points", json.dumps(result))

    def test_conflicting_results_cannot_be_omitted_from_the_summary(self):
        def cherry_pick(packet):
            packet["summary"] = {"text": "The score fell.", "quote_ids": packet["findings"][0]["quote_ids"]}
        result = public_report(self.run_case("conflict", BROAD, broad=True, response=revised(cherry_pick)))
        packet = result["answer"]["synthesis"]
        self.assertEqual(len(packet["findings"]), 3)
        self.assertIsNone(packet["summary"])
        self.assertIn("conflict", packet["withheld"][0]["reasons"])

    def test_malformed_reference_blocks_all_prose_before_any_salvage(self):
        for name, ids in (("invented", ["E100.Q7"]), ("missing", []), ("setup", ["E2.Q1"])):
            def damage(packet):
                wrong_finding(packet)
                packet["findings"][1]["quote_ids"] = ids
            result = public_report(self.run_case(name, BROAD, broad=True, response=revised(damage)))
            answer = result["answer"]
            self.assertEqual(len(answer["claims"]), 3)
            self.assertFalse(answer["generated_factual_prose"])
            self.assertEqual(answer["synthesis"]["reason"], "invalid_references")
            self.assertEqual(answer["synthesis"]["findings"], [])
            self.assertNotIn("99 points", json.dumps(result))

    def test_altered_selection_never_enters_second_prompt_or_public_claims(self):
        def changed(*args, **kwargs):
            answer = generate_source_findings_answer(*args, **kwargs)
            answer["claims"][0]["citations"][0]["window_id"] = "rebound"
            return answer
        with patch("medlens.generation.source_findings.generate_source_findings_answer", changed):
            report = self.run_case("tamper")
        self.assertEqual(len(self.fixture.model.calls), 1)
        answer = public_report(report)["answer"]
        self.assertEqual(answer["status"], "validation_failed")
        self.assertEqual(answer["verification"]["citation_status"], "invalid")
        self.assertFalse(answer["claims"])

    def test_public_projection_rechecks_citation_identity_and_removes_private_fields(self):
        report = self.run_case("projection")
        report["answer"]["verification"]["debug"] = "PRIVATE"
        self.assertNotIn("PRIVATE", json.dumps(public_report(report)))
        for key in ("text", "pmid", "quote", "matches", "source_path", "text_version_id", "quote_id", "citations"):
            edited = deepcopy(report)
            claim = edited["answer"]["claims"][0]
            target = claim if key in ("text", "citations") else claim["citations"][-1]
            target[key] = [] if key in ("matches", "citations") else "PRIVATE"
            with self.subTest(key=key):
                answer = public_report(edited)["answer"]
                self.assertEqual(answer["status"], "validation_failed")
                self.assertNotIn("PRIVATE", json.dumps(answer))

    def test_exclusion_cannot_be_forged_to_display_a_partial_summary(self):
        answer = self.run_case("omitted", BROAD, broad=True, response=revised(wrong_finding))["answer"]
        for entry in ({"quote_ids": ["E99.Q1"]}, {"reasons": ["PRIVATE"]}, {"debug": "PRIVATE"}):
            packet = deepcopy(answer["synthesis"])
            packet["withheld"][0].update(entry)
            self.assertEqual(public_synthesis(packet, answer["claims"])["status"], "unavailable")
        packet = deepcopy(answer["synthesis"])
        packet["withheld"] = []
        self.assertEqual(public_synthesis(packet, answer["claims"])["status"], "unavailable")

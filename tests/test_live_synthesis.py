"""Run live ingestion and selection with scripted local model outputs only."""

import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

from medlens.api_contract import SearchRequest, public_report
from medlens.cli_output import render_result
from medlens.cli import export_job
from medlens.generation.synthesis import admitted_results
from medlens.ingestion.pubmed import PubMedError
from medlens.request_worker import _read_json, _save_quotations
from pubmed_helpers import search_json
import test_live
from test_live_selection import TiedEncoder, paper
from test_h4b_one_article_pipeline import AutomaticSelector
from test_source_integrity import xml
from test_synthesis import finding, narrative


class ScriptedRuntime(AutomaticSelector):
    def __init__(self, response):
        super().__init__()
        self.response = response

    def generate(self, prompt, *, max_new_tokens):
        if prompt["prompt_version"] != "local-synthesis-v1":
            return super().generate(prompt, max_new_tokens=max_new_tokens)
        self.calls.append((prompt, max_new_tokens))
        return self.response(prompt)


def documents():
    first = paper("1", "Walking and the fictional score")
    second = paper("2", "Walking in a second trial").replace(
        "The fictional score fell by two points.", "The fictional score did not change.")
    third = paper("3", "Reading and the fictional score").replace(
        "Randomized Controlled Trial", "Observational Study").replace(
        "Adult participants were randomized to agent R or placebo.", "Adult participants reported reading habits.").replace(
        "The fictional score fell by two points.", "Reading was associated with lower scores.")
    return [first.replace("agent R or placebo", "walking or rest"),
            second.replace("agent R or placebo", "walking or rest"), third]


def output(prompt):
    results = json.loads(prompt["messages"][1]["content"])["results_by_quote_id"]
    rows = []
    for key, result in results.items():
        if result["pmid"] == "1":
            rows.append(finding(key, "The first trial reported a two-point fall in the score.", topic="Walking"))
        elif result["pmid"] == "2":
            rows.append(finding(key, "The second trial reported no change.", topic="Walking", signal="null"))
        else:
            rows.append(finding(key, "Reading was associated with lower scores.", topic="Reading", kind="association"))
    summary = ("The score fell by two points." if len(rows) == 1 else
               "The walking trials reported different results. Reading was associated with lower scores.")
    return {"text": json.dumps(narrative(*rows, text=summary)), "hit_output_limit": False}


class LiveSynthesisTests(unittest.TestCase):
    def setUp(self):
        self.live = test_live.LiveTests()
        self.live.setUp()
        self.addCleanup(self.live.doCleanups)
        self.live.factory = TiedEncoder

    def run_case(self, name, question="Does walking improve the fictional score?", *,
                 response=output, broad=False, failed_search=False, generate=True):
        self.model = ScriptedRuntime(response)
        self.live.runtime_factory = lambda: self.model
        events = [search_json(["1"], 1), xml(documents()[0])]
        if broad:
            events = [search_json(["1", "2", "3"], 3),
                      PubMedError("private") if failed_search else search_json(["2"], 1), xml(*documents())]
        return self.live.run_request(name, events, question=question,
                                     answer_style="source-findings", generate=generate)

    def test_focused_links_one_sentence_in_summary_answer_cli_and_html(self):
        report = self.run_case("focused")
        self.assertEqual(report["status"], "complete", report.get("error"))
        answer = public_report(report)["answer"]
        self.assertEqual(answer["synthesis"]["intent"], "focused")
        self.assertEqual(answer["synthesis"]["summary"]["quote_ids"], ["E1.Q1"])
        self.assertTrue(answer["generated_factual_prose"])
        self.assertFalse(answer["semantic_support_verified"])
        self.assertEqual([r["stage"] for r in report["answer"]["model_calls"]], ["evidence-selection", "synthesis"])
        self.assertEqual([n for _, n in self.model.calls], [768, 768])
        self.assertEqual(report["runtime_load_count"], 1)
        self.model.close.assert_called_once_with()
        self.assertIn("The score fell by two points. [E1.Q1]", render_result({"result": public_report(report)}))
        page = (self.live.root / "focused/report.html").read_text(encoding="utf-8")
        self.assertIn('href="#quote-E1.Q1"', page)
        self.assertEqual(page.count('id="quote-E1.Q1"'), 1)
        self.assertIn("Adult participants were randomized to walking or rest.", page)
        self.assertNotIn("results_by_quote_id", page)
        job = {"result": public_report(report)}
        job["result"]["answer"]["synthesis"]["summary"]["text"] = "Example <script>alert(1)</script>"
        export = export_job(job, self.live.root / "public.html").read_text(encoding="utf-8")
        self.assertIn('href="#quote-E1.Q1"', export)
        self.assertEqual(export.count('id="quote-E1.Q1"'), 1)
        self.assertIn("&lt;script&gt;", export)
        self.assertNotIn("<script>", export)
        self.assertNotIn("results_by_quote_id", export)

    def test_overview_and_list_group_related_results_without_inventing_more_items(self):
        for intent, question in [("overview", "Overview of habits and the fictional score"),
                                 ("ranked_list", "Top 5 habits for the fictional score")]:
            report = self.run_case(intent, question, broad=True, failed_search=True)
            result = public_report(report)
            packet = result["answer"]["synthesis"]
            self.assertEqual(packet["status"], "partial", report.get("error"))
            self.assertEqual(packet["intent"], intent)
            self.assertEqual(packet["topic_count"], 2)
            rows = packet["findings"]
            walking = [i for i, row in enumerate(rows) if row["topic"] == "Walking"]
            self.assertEqual(walking[1] - walking[0], 1)
            self.assertEqual([rows[i]["signal"] for i in walking], ["lower", "null"])
            self.assertEqual([r["kind"] for r in rows if r["topic"] == "Reading"], ["association"])
            self.assertIn("incomplete_search", packet["limitations"])
            self.assertIn("association", packet["limitations"])
            page = (self.live.root / intent / "report.html").read_text(encoding="utf-8")
            self.assertEqual(page.count("<h3>Walking</h3>"), 1)
            self.assertIn("The second trial reported no change.", page)
            if intent == "ranked_list":
                self.assertIn("Covered 2 of 5 requested themes", page)
                self.assertIn("Themes are unranked", render_result({"result": result}))
            else:
                self.assertNotIn("unranked", packet["limitations"])

    def test_failure_after_checkpoint_returns_quotes_without_rejected_prose_or_retry(self):
        for name, response in (
                ("invalid", {"text": '{"summary":"PRIVATE","summary":1}', "hit_output_limit": False}),
                ("limit", {"text": "PRIVATE", "hit_output_limit": True}),
                ("crash", RuntimeError("PRIVATE"))):
            def fail(prompt):
                checkpoint = json.loads((self.live.root / name / "run.json").read_bytes())
                self.assertEqual(checkpoint["stage"], "synthesis")
                self.assertTrue(checkpoint["answer"]["claims"])
                self.assertNotIn("synthesis", checkpoint["answer"])
                path = self.live.root / name / "saved.json"
                _save_quotations(path, SearchRequest(checkpoint["question"]), "nonce", checkpoint)
                self.assertNotIn("model_calls", _read_json(path)["report"]["answer"])
                if isinstance(response, Exception):
                    raise response
                return response
            report = self.run_case(name, response=fail)
            result = public_report(report)
            self.assertEqual(report["status"], "complete", report.get("error"))
            self.assertEqual(result["answer"]["synthesis"]["status"], "unavailable")
            self.assertTrue(result["answer"]["claims"])
            self.assertFalse(result["answer"]["generated_factual_prose"])
            self.assertEqual(len(self.model.calls), 2)
            self.model.close.assert_called_once_with()
            page = (self.live.root / name / "report.html").read_text(encoding="utf-8")
            self.assertIn("The original quotations are available below", page)
            self.assertNotIn("PRIVATE", page + json.dumps(result))

    def test_interrupt_and_deadline_keep_failure_status_and_cleanup(self):
        for name, error in (("interrupted", KeyboardInterrupt()), ("failed", TimeoutError())):
            def stop(prompt):
                raise error
            report = self.run_case(name, response=stop)
            self.assertEqual(report["status"], name)
            self.assertEqual(report["stage"], "synthesis")
            self.assertTrue(public_report(report)["answer"]["claims"])
            self.model.close.assert_called_once_with()

    def test_abstention_and_search_only_do_not_generate_extra_text(self):
        answer = self.run_case("abstain", response=lambda prompt: {
            "text": json.dumps(narrative(text="")), "hit_output_limit": False})["answer"]
        self.assertEqual(answer["synthesis"]["status"], "insufficient_evidence")
        report = self.run_case("search", generate=False)
        self.assertEqual(report["answer"]["status"], "not_requested")
        self.assertNotIn("synthesis", report["answer"])
        self.assertFalse(self.model.calls)

    def test_summary_references_replay_against_xml_and_cannot_switch_to_setup(self):
        report = self.run_case("audit/run", "Top 5 habits for the fictional score", broad=True)
        directory = self.live.root / "audit"
        result = public_report(report)
        job = {"request_id": "audit", "status": "succeeded", "request": {"generate": True},
               "timing": {"cleanup_confirmed": True}, "result": result}
        verify = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/verify_source_run.py"))["verify"]
        path = directory / "job.json"
        path.write_text(json.dumps(job), encoding="utf-8")
        counts = verify(directory)
        self.assertEqual(counts["synthesis_findings_with_verified_references"], 3)
        self.assertEqual(counts["verified_quotations"], 6)
        answer = result["answer"]
        answer["synthesis"]["summary"]["quote_ids"] = [answer["claims"][0]["scope_quote_id"]]
        path.write_text(json.dumps(job), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "references"):
            verify(directory)

    def test_selector_abstention_never_enters_synthesis(self):
        def decline(model, prompt, **kwargs):
            model.calls.append((prompt, kwargs))
            row = {"article_id": "1", "scope_quote_id": None, "finding_quote_ids": [],
                   "applicability": "unrelated"}
            return {"text": json.dumps({"articles": [row], "limitations": []}), "hit_output_limit": False}
        with patch.object(AutomaticSelector, "generate", decline):
            report = self.run_case("decline")
        self.assertEqual(report["answer"]["status"], "insufficient_evidence")
        self.assertEqual(len(self.model.calls), 1)
        self.assertNotIn("synthesis", report["answer"])

    def test_second_prompt_over_budget_never_shrinks_or_retries(self):
        from medlens.generation.answers import AnswerError
        with patch("medlens.generation.synthesis.chat_prompt", side_effect=AnswerError("long", code="input_limit")):
            report = self.run_case("budget")
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(report["answer"]["synthesis"]["reason"], "input_limit")
        self.assertEqual(report["selection"]["context_pmids"], ["1"])

    def test_changed_offsets_cannot_enter_synthesis(self):
        report = self.run_case("altered")
        report["answer"]["claims"][0]["citations"][0]["matches"][0]["char_end"] += 1
        with self.assertRaises(ValueError):
            admitted_results(report["answer"], report["study_evidence"], {"1": {}})

    def test_public_views_do_not_expose_internal_metadata(self):
        report = self.run_case("private")
        report["answer"]["synthesis"]["debug"] = "PRIVATE"
        report["answer"]["model_calls"][1]["text"] = "PRIVATE"
        self.assertNotIn("PRIVATE", json.dumps(public_report(report)))

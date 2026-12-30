"""Exercise selection through the real request and quotation pipeline with fake weights."""

import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import numpy as np

from medlens.api_contract import public_report
from medlens.cli_output import render_evidence, render_result
from medlens.generation.context import build_context
from medlens.ingestion.pubmed import PubMedError
from medlens.inference.llama import _server_schema
from medlens.inference.structured import prepare_schema
from medlens.question_plan import require_plan
from medlens.pipeline import run_question
from pubmed_helpers import search_json
from test_h4b_one_article_pipeline import AutomaticSelector
import test_live
from test_live import Encoder
from test_pipeline import index_fixture, Tokenizer, Encoder as QueryEncoder
from test_source_integrity import record, xml


class TiedEncoder(Encoder):
    def encode(self, rows):
        vectors = np.zeros((len(rows), 768), np.float32)
        vectors[:, 0] = 1
        return vectors, {"encode_seconds": 0.0}


def paper(pmid, title, *, links=()):
    body = record(pmid, title=title, types=["Randomized Controlled Trial"], links=links)
    return (body.replace("<AbstractText>A fictional finding.", '<AbstractText Label="METHODS">'
        'Adult participants were randomized to agent R or placebo.</AbstractText>'
        '<AbstractText Label="RESULTS">The fictional score fell by two points.')
        .replace("<Article>", "<Article><Journal><JournalIssue><PubDate><Year>2022</Year></PubDate></JournalIssue></Journal>")
        .replace("</PubmedArticle>", "<PubmedData><PublicationStatus>epublish</PublicationStatus></PubmedData></PubmedArticle>"))


class TwoStageRuntime(AutomaticSelector):
    """Keep the original one-call fixture unchanged for historical runs."""

    def generate(self, prompt, *, max_new_tokens):
        if prompt["prompt_version"] != "local-synthesis-v1":
            return super().generate(prompt, max_new_tokens=max_new_tokens)
        self.calls.append((prompt, max_new_tokens))
        refs = list(json.loads(prompt["messages"][1]["content"])["results_by_quote_id"])
        summary = {"text": "The fictional score fell.", "quote_ids": refs}
        finding = {**summary, "topic": "Fictional score", "kind": "intervention", "signal": "lower"}
        return {"text": json.dumps({"summary": summary, "findings": [finding], "limitations": []}),
                "hit_output_limit": False}


class SelectionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.live = test_live.LiveTests()
        self.live.setUp()
        self.addCleanup(self.live.doCleanups)
        self.live.factory = TiedEncoder

    def test_selected_order_reaches_both_bounded_calls_and_preserves_every_original_rank(self):
        selector = TwoStageRuntime()
        self.live.runtime_factory = lambda: selector
        def study(pmid, topic, **kwargs):
            return paper(pmid, topic, **kwargs).replace("agent R", topic.lower())
        articles = xml(record("1", abstract=None), study("2", "Exercise"), study("3", "Exercise"),
                       study("4", "Sleep", links=[("ErratumIn", "8")]), study("5", "Diet"))
        r = self.live.run_request("ordered", [search_json(["1", "2", "3", "4", "5"], 5), articles],
            answer_style="source-findings", question="Do exercise, sleep, and diet reduce the fictional score?")
        self.assertEqual(r["status"], "complete", r.get("error"))
        result = public_report(r)
        self.assertEqual([a["pmid"] for a in result["articles"]], ["2", "3", "4", "5"])
        self.assertEqual([a["dense_rank"] for a in result["articles"]], [2, 3, 4, 5])
        self.assertEqual(r["context"]["article_ranking"], ["2", "3", "4", "5"])
        selection = result["selection"]
        self.assertEqual(selection["selected_pmids"], ["2", "4", "5"])
        self.assertEqual(selection["context_pmids"], ["2", "4", "5"])
        self.assertEqual([s["article_rank"] for s in result["evidence"]], [1, 1, 3, 3, 4, 4])
        self.assertEqual(result["search"]["sources"][0]["exclusion_reasons"], ["missing_abstract"])
        self.assertEqual(result["search"]["sources"][3]["occurrences"][0]["rank"], 4)
        self.assertEqual(result["answer"]["warnings"][0]["pmid"], "4")
        self.assertEqual(len(selector.calls), 2)
        self.assertEqual(result["answer"]["synthesis"]["status"], "partial")
        self.assertEqual(r["runtime_load_count"], 1)
        selector.close.assert_called_once_with()
        schema, _ = prepare_schema(selector.calls[0][0]["decoding_schema"], "literal", validate_regex=False)
        self.assertEqual(len(_server_schema(schema)["properties"]["articles"]["prefixItems"]), 3)
        self.assertEqual(result["answer"]["status"], "partial", r["answer"].get("reason"))
        self.assertEqual([claim["source_article_id"] for claim in result["answer"]["claims"]], ["2", "4", "5"])
        self.assertTrue(result["answer"]["quote_identity_verified"])
        self.assertFalse(result["answer"]["semantic_support_verified"])
        for claim in result["answer"]["claims"]:
            self.assertTrue(all(c["pmid"] == claim["source_article_id"] for c in claim["citations"]))
        self.assertLessEqual(r["context"]["evidence_tokens"], 4000)

    def run_with_screening_count(self, name, *, include_result):
        body = paper("1", "Agent R and the fictional score")
        count = "A total of 200 participants from 10 randomized controlled trials were included."
        finding = "The fictional score fell by two points."
        body = body.replace(finding, count + (" " + finding if include_result else ""))
        return self.live.run_request(name, [search_json(["1"], 1), xml(body)],
            question="Does agent R improve the fictional score?", answer_style="source-findings")

    def test_screening_count_in_results_stays_in_evidence_but_not_in_finding_choices(self):
        selector = TwoStageRuntime()
        self.live.runtime_factory = lambda: selector
        report = self.run_with_screening_count("screening", include_result=True)
        passages = report["study_evidence"]["studies"][0]["passages"]
        self.assertEqual([(p["quote_id"], p["role"]) for p in passages[:2]],
                         [("E1.Q1", "study_context"), ("E1.Q2", "result")])
        plan = report["answer"]["selector_menu"]["selection_article_plans"][0]
        self.assertEqual(plan["finding_quote_ids"], ["E1.Q2"])
        self.assertEqual(plan["scope_quote_ids"], ["E2.Q1"])
        prompt = selector.calls[0][0]
        self.assertIn("E1.Q1", prompt["messages"][1]["content"])
        self.assertNotIn("E1.Q1", json.dumps(prompt["decoding_schema"]))
        self.assertEqual(report["answer"]["verification"]["citation_status"], "exact")
        self.assertEqual(report["answer"]["synthesis"]["summary"]["quote_ids"], ["E1.Q2"])

    def test_selector_ignoring_the_screening_filter_still_fails_validation(self):
        self.live.runtime.outputs = iter([{"articles": [{
            "article_id": "1", "scope_quote_id": "E2.Q1",
            "finding_quote_ids": ["E1.Q1", "E1.Q2"], "applicability": "answers_question",
        }], "limitations": []}])
        report = self.run_with_screening_count("invalid-count", include_result=True)
        answer = report["answer"]
        self.assertEqual(answer["status"], "validation_failed")
        self.assertEqual(answer["validation_error"]["code"], "selection_result_role")
        self.assertFalse(answer["claims"])
        self.assertEqual(len(self.live.runtime.calls), 1)

    def test_screening_count_alone_does_not_load_the_model(self):
        report = self.run_with_screening_count("screening-only", include_result=False)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["answer"]["status"], "insufficient_evidence")
        self.assertEqual(report["runtime_load_count"], 0)
        self.assertFalse(report["answer"]["selector_menu"]["article_plans"][0]["finding_quote_ids"])

    def budget_run(self, name):
        events = [search_json(["1", "2", "3"], 3), xml(*(paper(str(i), "Exercise") for i in range(1, 4)))]
        return self.live.run_request(name, events, question="Does agent R improve the fictional score?",
                                     answer_style="source-findings")

    def test_schema_limit_drops_one_tail_at_a_time_before_loading_weights(self):
        selector = TwoStageRuntime()
        loads = []
        def factory():
            loads.append(True)
            return selector
        self.live.runtime_factory = factory
        with patch("medlens.inference.structured.MAX_SCHEMA_BYTES", 2500):
            report = self.budget_run("schema")
        result = public_report(report)
        self.assertEqual((len(loads), len(selector.calls)), (1, 2))
        self.assertEqual(result["answer"]["synthesis"]["summary"]["quote_ids"], ["E1.Q1"])
        self.assertEqual(result["answer"]["status"], "partial")
        self.assertEqual(result["selection"]["selected_pmids"], ["1", "2", "3"])
        self.assertEqual(result["selection"]["context_pmids"], ["1"])
        self.assertEqual(result["selection"]["omitted_pmids"], ["2", "3"])
        self.assertEqual([r["omission_reason"] for r in result["selection"]["candidates"][1:]],
                         ["schema_limit", "schema_limit"])
        self.assertEqual({row["pmid"] for row in result["evidence"]}, {"1"})
        self.assertEqual([s["pmid"] for s in result["study_evidence"]["studies"]], ["1"])
        self.assertEqual(report["study_evidence"]["catalog_sha256"], report["answer"]["quote_catalog_sha256"])
        self.assertIn("PMID 2 · лимит схемы цитат", render_result({"result": result}))
        page = (self.live.root/"schema/report.html").read_text(encoding="utf-8")
        self.assertIn("PMID 3 · Quotation schema limit", page)

    def test_no_model_call_or_partial_quote_when_even_one_source_cannot_fit(self):
        with patch("medlens.inference.structured.MAX_SCHEMA_BYTES", 100):
            report = self.budget_run("too-large")
        self.assertEqual(report["status"], "complete")
        self.assertNotIn("qwen", self.live.loads)
        self.assertEqual(report["answer"]["claims"], [])
        self.assertEqual(public_report(report)["answer"]["reason"], "context-budget-exhausted")
        self.assertEqual(report["context"]["sources"], [])
        self.assertEqual(report["selection"]["omitted_pmids"], ["1", "2", "3"])
        self.assertEqual(report["selection"]["context_pmids"], [])
        self.assertEqual(public_report(report)["study_evidence"]["studies"], [])

    def test_prompt_limit_preserves_dense_results_and_attempts_each_stage_once(self):
        selector = TwoStageRuntime()
        self.live.runtime_factory = lambda: selector
        original = Tokenizer.apply_chat_template
        def longer_prompt(tokenizer, messages, **kwargs):
            if '"article_id":"3"' in messages[1]["content"]:
                return [0] * 6501
            return original(tokenizer, messages, **kwargs)
        with patch.object(Tokenizer, "apply_chat_template", longer_prompt):
            report = self.budget_run("prompt")
        self.assertEqual([h["pmid"] for h in report["retrieval"]["results"]], ["1", "2", "3"])
        self.assertEqual(report["selection"]["context_pmids"], ["1", "2"])
        self.assertEqual(report["selection"]["candidates"][2]["omission_reason"], "input_limit")
        self.assertEqual(len(selector.calls), 2)
        self.assertEqual(report["answer"]["synthesis"]["summary"]["quote_ids"], ["E1.Q1", "E3.Q1"])

    def test_invalid_output_is_never_retried_with_a_smaller_context(self):
        report = self.budget_run("invalid")
        self.assertEqual(report["answer"]["status"], "validation_failed")
        self.assertEqual(report["selection"]["omitted_pmids"], [])
        self.assertEqual(len(self.live.runtime.calls), 1)

    def test_suggested_topics_and_omissions_are_public_during_partial_search(self):
        articles = xml(*(paper(str(i), title) for i, title in enumerate(
            ("Walking", "Walking", "Reading", "Mealtimes", "Relaxation", "Exercise"), 1)))
        r = self.live.run_request("partial", [search_json(["1","2","3","4","5","6"], 6), PubMedError("private"), articles],
            question="Top 5 habits for sleep", answer_style="source-findings", generate=False)
        self.assertEqual(r["status"], "complete", r.get("error"))
        result = public_report(r)
        selection = result["selection"]
        self.assertEqual(selection["source_limit"], 5)
        self.assertEqual(selection["selected_pmids"], ["1", "3", "4", "5", "6"])
        self.assertEqual(selection["context_pmids"], ["1", "3", "4"])
        self.assertEqual([s["pmid"] for s in result["study_evidence"]["studies"]], ["1", "3", "4"])
        self.assertEqual(selection["omitted_pmids"], ["5", "6"])
        self.assertEqual(selection["topic_origin"], "suggested")
        self.assertEqual(selection["coverage_status"], "unknown")
        self.assertEqual(result["search"]["coverage"]["status"], "partial")
        self.assertEqual(result["answer"]["status"], "not_requested")
        self.assertNotIn("qwen", self.live.loads)
        source = result["search"]["sources"][0]
        self.assertEqual((source["publication_date"], source["publication_status"]), ("2022", "epublish"))
        self.assertEqual(source["study_designs"], ["Randomized Controlled Trial"])
        cli = render_result({"result": result})
        for label in ("полнота неизвестна", "За пределами контекста", "Неполный поиск PubMed", "BGE #3",
                      "отбор #2", "Randomized Controlled Trial", "2022", "epublish"):
            self.assertIn(label, cli)
        page = (self.live.root/"partial/report.html").read_text(encoding="utf-8")
        for label in ("System-suggested keywords", "Walking (1)", "completeness unknown", "Selected without excerpts",
                      "BGE #3", "selection #2", "Incomplete PubMed search"):
            self.assertIn(label, page)

    def test_exact_quote_with_unknowns_survives_runtime_failure_and_public_renderers(self):
        def fail():
            raise RuntimeError("PRIVATE")
        self.live.runtime_factory = fail
        article = paper("1", "Exercise").replace('Adult participants were randomized to agent R or placebo.',
                                                 'The protocol was registered.')
        article = article.replace("The fictional score fell by two points.", "Scores did not change &lt;R&gt;.")
        report = self.live.run_request("unknown", [search_json(["1"], 1), xml(article)],
            question="Does exercise improve sleep?", answer_style="source-findings")
        self.assertEqual(report["status"], "failed")
        packet = report["study_evidence"]
        row = packet["studies"][0]["passages"][0]
        row.update(debug="PRIVATE", source_path="/Users/PRIVATE")
        row["fields"].append("PRIVATE")
        packet["studies"].append({"pmid": "999", "diagnostic": "PRIVATE"})
        result = public_report(report)
        self.assertNotIn("PRIVATE", json.dumps(result))
        study, = result["study_evidence"]["studies"]
        self.assertEqual(study["pmid"], "1")
        self.assertIn("population", study["missing_fields"])
        self.assertIn("comparison", study["missing_fields"])
        self.assertTrue(study["passages"][0]["null_language"])
        self.assertEqual(study["passages"][0]["quote"], "Scores did not change <R>.")
        text = render_evidence({"result": result})
        for value in ("Scores did not change <R>.", "Не распознано", "сравнение", "E1.Q1", "PMID 1"):
            self.assertIn(value, text)
        page = (self.live.root/"unknown/report.html").read_text(encoding="utf-8")
        self.assertIn("Not identified in these excerpts", page)
        self.assertIn("Scores did not change &lt;R&gt;.", page)
        self.assertNotIn("<R>", page)

    def test_audit_replays_both_searches_and_verifies_only_context_articles(self):
        body = xml(*(paper(str(i), f"Article {i}") for i in range(1, 6)))
        report = self.live.run_request("audit/run",
            [search_json(["1", "2", "3"], 3), search_json(["4", "5"], 2), body],
            question="Top 5 habits for sleep", answer_style="source-findings", generate=False)
        self.assertEqual(report["status"], "complete", report.get("error"))
        directory = self.live.root / "audit"
        result = public_report(report)
        job = {"request_id": "audit", "status": "succeeded", "request": {"generate": False},
               "timing": {"cleanup_confirmed": True}, "result": result}
        (directory / "job.json").write_text(json.dumps(job), encoding="utf-8")
        verify = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/verify_source_run.py"))["verify"]
        counts = verify(directory)
        self.assertEqual(counts["articles"], 5)
        self.assertEqual(counts["verified_passages"], 6)
        self.assertEqual(counts["verified_quotations"], 0)

    def test_empty_and_insufficient_coverage_are_reported_separately_from_search_completion(self):
        for name, events in (("nothing", [search_json([], 0)]),
                             ("one", [search_json(["1"], 1), xml(paper("1", "Exercise"))])):
            r = self.live.run_request(name, events, question="Do exercise and diet help adults?",
                                      answer_style="source-findings", generate=False)
            result = public_report(r)
            self.assertEqual(result["search"]["coverage"]["status"], "complete")
            self.assertEqual(len(result["study_evidence"]["studies"]), int(name == "one"))
            self.assertEqual(result["selection"]["coverage_status"], "insufficient")
            self.assertIn("diet", result["selection"]["unmatched_topics"])
            self.assertIn("Охват тем недостаточен", render_result({"result": result}))
            self.assertIn("Insufficient topic coverage", (self.live.root/name/"report.html").read_text(encoding="utf-8"))

    def test_projection_and_rendering_never_copy_diagnostics_or_execute_source_markup(self):
        body = xml(paper("1", "&lt;script&gt;"))
        r = self.live.run_request("unsafe", [search_json(["1"], 1), search_json(["1"], 1), body],
                                  question="Top 5 habits for sleep", answer_style="source-findings", generate=False)
        self.assertEqual(r["status"], "complete")
        secret = "/Users/private/SECRET"
        r["selection"].update(debug=secret, omitted_pmids=[secret])
        row = r["selection"]["candidates"][0]
        row.update(reason=secret, prompt=secret)
        row["matches"].append({"topic": secret, "field": "title"})
        r["live"]["sources"][0].update(study_designs=[secret], publication_date=secret, publication_status=secret)
        result = public_report(r)
        self.assertNotIn("SECRET", json.dumps(result))
        page = (self.live.root/"unsafe/report.html").read_text(encoding="utf-8")
        self.assertNotIn("<script>", page)
        self.assertIn("&lt;script&gt;", page)

    def test_evidence_subset_must_be_unique_and_within_the_original_ranking(self):
        index = index_fixture()
        for subset in (["1", "1"], ["2"]):
            with self.assertRaises(ValueError):
                build_context(index.dataset, index.window_manifest, index.windows, ["1"],
                              [0.8] * len(index.windows), Tokenizer(), {}, selected_pmids=subset)

    def test_plan_cannot_be_substituted_for_a_different_question(self):
        with self.assertRaises(ValueError):
            run_question(index_fixture(), "Does walking improve sleep?", encoder_factory=QueryEncoder,
                         tokenizer=Tokenizer(), runtime_factory=None, research_plan=require_plan("Overview of sleep"))

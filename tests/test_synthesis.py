"""Fictional, position-bound test data for the local synthesis contract."""

from copy import deepcopy
import json
import importlib.util
import unittest

from medlens.generation.synthesis import parse_synthesis, synthesis_prompt
from medlens.inference.llama import _server_schema
from medlens.inference.structured import prepare_schema
from medlens.question_plan import require_plan
from medlens.synthesis_contract import public_synthesis
from test_pipeline import Tokenizer


def finding(qid, text, *, topic="Score", signal="lower", kind="intervention"):
    return {"topic": topic, "text": text, "signal": signal, "kind": kind, "quote_ids": [qid]}


def narrative(*rows, text="The two studies reported different outcomes."):
    return {"summary": {"text": text, "quote_ids": list(dict.fromkeys(q for r in rows for q in r["quote_ids"]))},
            "findings": list(rows), "limitations": []}


class SynthesisTests(unittest.TestCase):
    def setUp(self):
        self.plan = require_plan("What are the top 5 habits for sleep?")
        self.results = {
            "E1.Q1": {"pmid": "10", "quote": "The score was lower.", "null_language": False,
                      "design": ["Randomized Controlled Trial"]},
            "E3.Q1": {"pmid": "22", "quote": "The score did not change.", "null_language": True,
                      "design": ["Observational Study"]},
        }
        self.draft = narrative(finding("E1.Q1", "The first trial reported a lower score."),
                               finding("E3.Q1", "The cohort showed no change.", topic="score",
                                       kind="association", signal="null"))
        self.claims = [{"scope_quote_id": "E2.Q1", "citations": [{"quote_id": q}, {"quote_id": "E2.Q1"}]}
                       for q in self.results]

    def parse(self, draft, **options):
        return parse_synthesis(json.dumps(draft), self.plan, self.results,
                               options.get("selection", {}), options.get("answer", {"limitations": []}))

    def test_literal_schema_and_prompt_use_only_result_ids(self):
        prompt = synthesis_prompt(self.plan, self.results, Tokenizer())
        schema, stats = prepare_schema(prompt["decoding_schema"], "literal", validate_regex=False)
        self.assertEqual(prompt["schema_sha256"], stats["original_schema_sha256"])
        self.assertEqual(_server_schema(schema), schema)
        self.assertEqual(json.loads(prompt["messages"][1]["content"])["results_by_quote_id"], self.results)
        self.assertEqual(schema["properties"]["findings"]["items"]["properties"]["quote_ids"]["items"]["enum"],
                         list(self.results))
        self.assertLessEqual(prompt["input_tokens"], 6500)

    @unittest.skipUnless(importlib.util.find_spec("outlines_core"), "Native grammar dependency")
    def test_full_schema_compiles_for_ordered_decoding(self):
        from medlens.generation.synthesis import synthesis_schema
        schema = synthesis_schema([f"E{i}.Q1" for i in range(1, 7)])
        self.assertEqual(prepare_schema(schema, "literal")[0], schema)

    def test_one_theme_keeps_both_observations_uncertainty_and_incomplete_search(self):
        result = self.parse(self.draft, selection={"omitted_pmids": ["4"], "coverage_status": "insufficient"},
                            answer={"limitations": ["population_unclear"],
                                    "warnings": [{"code": "incomplete_pubmed_search"}]})
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["findings"], self.draft["findings"])
        self.assertEqual((result["topic_count"], result["requested_count"]), (1, 5))
        self.assertFalse(result["independent_validation"])
        self.assertTrue({"null_language", "differing_results", "incomplete_topics", "fewer_topics",
                         "population_unclear", "incomplete_search", "context_subset", "unranked",
                         "association"} <= set(result["limitations"]))

    def test_differing_directions_are_not_automatically_called_comparable(self):
        self.results["E3.Q1"].update(quote="The score rose.", null_language=False)
        self.draft["findings"][1].update(text="The second study reported higher scores.", signal="higher")
        result = self.parse(self.draft)
        self.assertIn("differing_results", result["limitations"])
        self.assertNotIn("conflicting_findings", result["limitations"])
        self.draft["limitations"] = ["conflicting_findings"]
        self.assertIn("conflicting_findings", self.parse(self.draft)["limitations"])

    def test_invalid_claims_and_cherry_picking_fail_closed(self):
        for change in ({"quote_ids": []}, {"quote_ids": ["E2.Q1"]}, {"quote_ids": ["E9.Q1"]},
                       {"quote_ids": ["E1.Q1"] * 2}, {"text": "Trial [99]"}, {"text": "PMID 999"},
                       {"text": "The most effective intervention."}, {"text": " "}, {"topic": "1. Best"},
                       {"text": "a" * 421}, {"text": "Embedded\ncontrol"}, {"text": "Leak\u202e"},
                       {"text": "Read https://example.com"}, {"signal": "proven"}, {"kind": "advice"},
                       {"debug": "secret"}, {"text": "The cohort showed no change."}):
            draft = deepcopy(self.draft)
            draft["findings"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.parse(draft)
        self.draft["findings"].pop()
        self.draft["summary"]["quote_ids"] = ["E1.Q1"]
        with self.assertRaisesRegex(ValueError, "Missing selected"):
            self.parse(self.draft)

    def test_summary_needs_visible_citations_and_valid_limitations(self):
        for change in ({"summary": {"text": "Reported scores.", "quote_ids": []}},
                       {"summary": {"text": "Reported scores.", "quote_ids": ["E2.Q1"]}},
                       {"summary": {"text": "", "quote_ids": ["E1.Q1"]}},
                       {"limitations": ["unknown"]}, {"limitations": ["mixed_populations"] * 2},
                       {"findings": []}, {"status": "answered"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.parse({**self.draft, **change})

    def test_observational_design_and_nulls_cannot_be_relabelled(self):
        for change in ({"kind": "intervention"}, {"signal": "higher"}, {"text": "The activity caused a change."}):
            draft = deepcopy(self.draft)
            draft["findings"][1].update(change)
            with self.subTest(change=change):
                result = self.parse(draft)
                self.assertEqual(result["findings"], draft["findings"][:1])
                self.assertIsNone(result["summary"])
                self.assertEqual(result["withheld"][0]["quote_ids"], ["E3.Q1"])
        self.draft["summary"] = {"text": "The activity caused a change.", "quote_ids": ["E3.Q1"]}
        result = self.parse(self.draft)
        self.assertIsNone(result["summary"])
        self.assertEqual(result["findings"], self.draft["findings"])
        self.assertIn("causality", result["withheld"][0]["reasons"])

    def test_topic_limit_does_not_remove_disagreeing_studies(self):
        self.plan = require_plan("Top 1 habit for sleep")
        self.assertEqual(self.parse(self.draft)["topic_count"], 1)
        self.draft["findings"][1]["topic"] = "Unrelated"
        with self.assertRaisesRegex(ValueError, "Too many"):
            self.parse(self.draft)

    def test_public_projection_cannot_publish_private_or_forged_refs(self):
        packet = self.parse(self.draft)
        packet.update(debug="/Users/PRIVATE", independent_validation=True)
        self.assertNotIn("PRIVATE", json.dumps(public_synthesis(packet, self.claims)))
        self.assertFalse(public_synthesis(packet, self.claims)["independent_validation"])
        packet["findings"][0]["quote_ids"] = ["E2.Q1"]
        self.assertEqual(public_synthesis(packet, self.claims)["status"], "unavailable")

    def test_explicit_abstention_has_no_prose(self):
        result = self.parse(narrative(text=""))
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["findings"], [])
        self.assertNotIn("summary", result)

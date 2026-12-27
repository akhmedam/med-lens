"""Replay complete sentence selection, provenance and tokenizer limits."""

from copy import deepcopy
from pathlib import Path
import runpy
import unittest

from medlens.generation.context import ContextConfig
from medlens.generation.quotes import quote_catalog
from medlens.generation.request_contexts import verify_context_sources
from medlens.generation.study_evidence import study_evidence, verify_passage

replay = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/compare_study_evidence.py"))
pack, inputs, tokenizer = replay["pack"], replay["inputs"], replay["CharacterTokenizer"]()


def example(name):
    index, _ = inputs(dict(replay["fixtures"]())[name])
    context = pack(index)
    return index, context, study_evidence(context, index, tokenizer)["studies"]


class StudyEvidenceTests(unittest.TestCase):
    def test_matched_inputs_cover_results_and_setup(self):
        rows = list(replay["compare"]())
        self.assertEqual(len(rows), 4)
        for key, counts in [("targets", [10, 5]), ("day_one", [4, 3]),
                            ("three_windows_policy", [7, 5]), ("study_passages", [10, 5])]:
            self.assertEqual([sum(row[key][role] for row in rows) for role in ("result", "context")], counts)
        self.assertEqual(sum(r["study_passages"]["verified"] for r in rows), 17)

    def test_overlapping_windows_resolve_one_full_null_sentence_without_dropping_adverse_result(self):
        index, ctx, studies = example("overlap")
        self.assertEqual(len(ctx["sources"][0]["window_ids"]), 2)
        self.assertEqual([s["pmid"] for s in studies], ["1", "2", "3"])
        self.assertEqual(studies[0]["missing_fields"], [])
        null, adverse, setup = studies[0]["passages"]
        self.assertTrue(null["null_language"] and null["primary_language"])
        self.assertTrue(null["quote"].startswith("At week 8,"))
        self.assertEqual(adverse["quote"], "Symptoms worsened.")
        self.assertEqual(setup["section"], "METHODS")
        self.assertEqual(setup["role"], "study_context")
        self.assertEqual(len({p["quote_id"] for s in studies for p in s["passages"]}), 6)
        self.assertEqual(pack(index), ctx)

    def test_duplicate_wording_has_two_distinct_offsets_and_no_overlap_duplicates(self):
        _, _, studies = example("repeated")
        first, a, b = studies[0]["passages"]
        self.assertIn("α", first["quote"])
        self.assertEqual(a["quote"], b["quote"])
        self.assertNotEqual(a["quote_id"], b["quote_id"])
        self.assertLess(a["char_end"], b["char_start"])

    def test_context_is_unknown_when_missing_and_no_result_is_invented_for_methods(self):
        _, _, studies = example("missing")
        self.assertTrue(studies[0]["has_result"])
        self.assertIn("population", studies[0]["missing_fields"])
        self.assertIn("comparison", studies[0]["missing_fields"])
        self.assertEqual(studies[1]["passages"][0]["quote"], "Scores declined.")
        self.assertIsNone(studies[1]["passages"][0]["section"])
        self.assertFalse(studies[2]["has_result"])

    def test_long_abstract_retains_late_null_and_population_exclusion(self):
        _, _, studies = example("long")
        rows = studies[0]["passages"]
        self.assertTrue(any(p["null_language"] and p["char_start"] > 5000 for p in rows))
        self.assertEqual([p["quote"] for p in rows if p["exclusion"]], ["Children were excluded."])

    def test_refuse_gap_oversized_sentence_background_and_service_sections(self):
        index, _ = inputs([[("RESULTS", ["The primary outcome did not change."], [(0, 7), (8, None)], {}),
                            ("RESULTS", ["A" * 532 + ".", "Scores rose."], [], {}),
                            ("OBJECTIVES", ["Symptoms improved."], [], {}),
                            ("FUNDING", ["Funding increased."], [], {})]])
        ctx = pack(index)
        self.assertEqual([s["text"] for s in ctx["sources"]], ["Scores rose."])
        self.assertEqual({s["reason"] for s in ctx["skipped"]}, {"incomplete-window-coverage",
            "sentence-too-long", "background-or-objective", "service-section"})

    def test_tokens_count_json_and_quote_ids_and_smaller_alternatives_keep_whole_sentences(self):
        index, _ = inputs([[("RESULTS", ["Scores fell.", "Other details " + "x" * 300 + "."], [], {})]])
        ctx = pack(index, budget=245)
        self.assertEqual([s["text"] for s in ctx["sources"]], ["Scores fell."])
        self.assertLessEqual(ctx["evidence_tokens"], 245)
        tokens = quote_catalog(ctx, tokenizer)["tokens"]
        self.assertLessEqual(tokens, 245)
        self.assertEqual(pack(index, budget=tokens - 1)["sources"], [])
        self.assertEqual(pack(index, budget=tokens)["sources"], ctx["sources"])
        with self.assertRaises(ValueError):
            ContextConfig(selection_mode="study-passages", max_articles=4)

    def test_results_take_precedence_over_extra_context_under_tight_budget(self):
        index, _ = inputs([[("RESULTS", ["Scores fell."], [], {}), ("METHODS", ["Adults enrolled."], [], {})]] * 4)
        ctx = pack(index, budget=600)
        self.assertEqual([s["pmid"] for s in ctx["sources"]], ["1", "2", "3"])
        self.assertEqual({s["section"] for s in ctx["sources"]}, {"RESULTS"})

    def test_tampering_with_support_or_original_text_fails_closed(self):
        index, ctx, _ = example("overlap")
        source = ctx["sources"][0]
        windows = {w["window_id"]: w for w in index.windows}
        for change in ({"window_ids": source["window_ids"][:1]}, {"text_version_id": "stale"},
                       {"section": "METHODS"}, {"char_start": 1}, {"text": "Other words."},
                       {"window_ids": ["w1", "w3"]}, {"pmid": "2"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_passage({**source, **change}, index.articles["1"], windows)
        altered = deepcopy(index)
        altered.articles["1"]["abstract"]["sections"][1]["text"] = "Changed."
        with self.assertRaises(ValueError):
            verify_context_sources(ctx, altered)
        with self.assertRaises(ValueError):
            study_evidence(ctx, altered, tokenizer)

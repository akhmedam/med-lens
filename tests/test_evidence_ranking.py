"""Deterministic evidence selection with no model or external search."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest

from medlens.evidence_ranking import planned_topics, select_evidence
from medlens.question_plan import require_plan

FOCUSED = "Do exercise, sleep, and diet reduce the fictional score?"
OPEN = "Top 5 habits for sleep"


def rows(*titles):
    return {str(i): {"pmid": str(i), "title": title, "abstract_status": "present",
                     "abstract": {"sections": [{"text": "Fictional finding."}]}}
            for i, title in enumerate(titles, 1)}


def hits(*scores):
    return [{"pmid": str(i), "score": score, "rank": i} for i, score in enumerate(scores, 1)]


class RankingTests(unittest.TestCase):
    def test_explicit_terms_include_comparison_and_quoted_compounds(self):
        for question, topics in (
            (FOCUSED, ["exercise", "sleep", "diet"]),
            ("Compare walking and stretching for sleep", ["walking", "stretching"]),
            ('Overview of "diet and exercise" and sleep', ["diet and exercise", "sleep"]),
            ("How does exercise affect sleep and mood?", ["exercise", "sleep", "mood"]),
            ("Overview of exercise, sleep, and diet for depression", ["exercise", "sleep", "diet"]),
            (OPEN, [])):
            with self.subTest(question=question):
                self.assertEqual(planned_topics(require_plan(question)), topics)

    def test_coverage_promotes_a_null_result_without_changing_original_ranks(self):
        papers = rows("Exercise", "Exercise again", "Fictional group", "Diet")
        papers["3"]["abstract"]["sections"][0]["text"] = "Sleep showed no significant difference."
        ranking = hits(.9, .89, .88, .87)
        before = deepcopy((papers, ranking))
        result = select_evidence(require_plan(FOCUSED), ranking, papers)
        self.assertEqual((papers, ranking), before)
        self.assertEqual(result["selected_pmids"], ["1", "3", "4"])
        self.assertEqual(result["coverage_status"], "mentions_found")
        self.assertEqual(result["covered_topics"], ["exercise", "sleep", "diet"])
        third = result["candidates"][2]
        self.assertEqual(third["matches"], [{"topic": "sleep", "field": "abstract"}])
        self.assertEqual((third["reason"], third["dense_rank"], third["selection_rank"]), ("new_topic", 3, 2))
        papers["3"]["abstract"]["sections"][0]["text"] = "Sleep showed an increase."
        self.assertEqual(select_evidence(require_plan(FOCUSED), ranking, papers), result)

    def test_date_design_and_status_cannot_break_ties_or_imply_effect(self):
        papers = rows("Exercise", "Exercise", "Diet", "Sleep")
        papers["2"].update(dates=[{"kind": "journal_issue", "iso_date": "2026"}],
                           publication_types=[{"label": "Systematic Review"}], publication_status="ppublish")
        result = select_evidence(require_plan(FOCUSED), hits(.8, .8, .8, .8), papers)
        self.assertEqual(result["selected_pmids"], ["1", "3", "4"])
        self.assertEqual(result["candidates"][1]["reason"], "source_limit")

    def test_ineligible_leaders_cannot_set_the_score_range(self):
        papers = rows("Exercise", "Sleep", "Notice", "Diet", "Concern", "No text")
        papers["1"].update(abstract_status="missing", abstract=None)
        papers["3"]["publication_links"] = [{"ref_type": "RetractionOf", "pmid": "2"}]
        papers["5"]["publication_links"] = [{"ref_type": "ExpressionOfConcernIn", "pmid": "9"}]
        papers["6"].update(abstract_status="empty")
        result = select_evidence(require_plan(FOCUSED), hits(.99, .98, .97, .68, .67, .66), papers)
        self.assertEqual(result["selected_pmids"], ["4"])
        self.assertEqual(result["coverage_status"], "insufficient")
        self.assertEqual([r["reason"] for r in result["candidates"]],
                         ["missing_abstract", "ineligible", "ineligible", "similarity", "ineligible", "empty_abstract"])

    def test_weak_matches_and_substrings_do_not_fill_missing_topics(self):
        result = select_evidence(require_plan(FOCUSED), hits(.90, .89, .40), rows("Exercise", "Sleepiness", "Diet"))
        self.assertEqual(result["selected_pmids"], ["1", "2"])
        self.assertEqual(result["unmatched_topics"], ["sleep", "diet"])
        self.assertEqual(result["coverage_status"], "insufficient")
        self.assertEqual(result["candidates"][2]["reason"], "score_gap")

    def test_suggestions_use_literal_labels_only_and_cannot_certify_completeness(self):
        papers = rows("Walking", "Walking", "Sleep", "Sleep", "Sleep", "Reading")
        papers["3"]["keywords"] = [{"label": "Meal timing"}]
        papers["4"]["mesh_headings"] = [{"descriptor": {"label": "Exercise", "attributes": {"MajorTopicYN": "Y"}}}]
        papers["5"]["mesh_headings"] = [{"descriptor": {"label": "Humans", "attributes": {}}}]
        result = select_evidence(require_plan(OPEN), hits(.90, .89, .88, .87, .86, .85), papers)
        self.assertEqual(result["source_limit"], 5)
        self.assertEqual(result["selected_pmids"], ["1", "3", "4", "6", "2"])
        self.assertEqual(result["covered_topics"], ["Walking", "Meal timing", "Exercise", "Reading"])
        self.assertEqual(result["topic_origin"], "suggested")
        self.assertEqual(result["coverage_status"], "unknown")
        self.assertEqual(result["candidates"][3]["matches"], [{"topic": "Exercise", "field": "mesh"}])
        self.assertEqual(result["candidates"][2]["matches"][0]["field"], "keyword")

    def test_repeat_counts_are_per_article_and_unique_keywords_survive(self):
        papers = rows("Walking", "Walking", "Diet")
        papers["1"]["keywords"] = [{"label": term} for term in
                                    ("Neighborhood", "Income", "Schedule", "Sleep quality", "Walking", "walking")]
        papers["2"]["keywords"] = [{"label": "WALKING"}, {"label": "sleep quality"}]
        result = select_evidence(require_plan(OPEN), hits(.90, .89, .88), papers)
        self.assertEqual(result["keywords"][:2], [{"topic": "Sleep quality", "article_count": 2},
                                                 {"topic": "Walking", "article_count": 2}])
        self.assertIn({"topic": "Income", "article_count": 1}, result["keywords"])
        self.assertIn({"topic": "Diet", "article_count": 1}, result["keywords"])

    def test_repeated_new_keyword_precedes_singletons_within_the_margin(self):
        result = select_evidence(require_plan(OPEN), hits(.91, .90, .89, .88),
                                 rows("Meals", "Income", "Exercise", "Exercise"))
        self.assertEqual(result["selected_pmids"], ["1", "3", "2", "4"])
        self.assertEqual(result["covered_topics"], ["Exercise", "Meals", "Income"])

    def test_item_count_is_not_the_source_limit_and_absent_topics_stay_unknown(self):
        result = select_evidence(require_plan("Top 1 habit for sleep"), hits(.9, .89), rows("Sleep", None))
        self.assertEqual(result["selected_pmids"], ["1", "2"])
        self.assertEqual(result["topic_origin"], "unavailable")
        self.assertEqual(result["coverage_status"], "unknown")
        self.assertEqual(result["source_limit"], 5)
        self.assertEqual(select_evidence(require_plan(OPEN), [], {})["coverage_status"], "insufficient")

    def test_no_promotion_outside_near_neighbors(self):
        result = select_evidence(require_plan(FOCUSED), hits(.95, .94, .93, .86),
                                 rows("Exercise", "Exercise", "Exercise", "Sleep"))
        self.assertEqual(result["selected_pmids"], ["1", "2", "3"])
        self.assertEqual(result["unmatched_topics"], ["sleep", "diet"])

    def test_unique_pmids_are_required(self):
        ranking = hits(.9)
        with self.assertRaises(ValueError):
            select_evidence(require_plan(OPEN), ranking * 2, rows("Exercise"))

    def test_same_input_replay_reports_coverage_and_precision_separately(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "compare_evidence_selection.py"
        replay = runpy.run_path(str(script))
        results = replay["benchmark"]()
        self.assertEqual(json.loads(json.dumps(results)), results)
        first, dense, selected = (results["totals"][k] for k in ("first_eligible", "dense_same_size", "coverage_aware"))
        self.assertEqual([r["topics_covered"] for r in (first, dense, selected)], [4, 6, 9])
        self.assertEqual([r["precision"] for r in (first, dense, selected)], [1, 12/14, 12/14])
        self.assertEqual(results["cases"][1]["first_eligible"]["pmids"], ["202"])
        self.assertEqual(results["cases"][0]["coverage_aware"]["pmids"], ["101", "104", "105"])
        self.assertTrue(all(c["dense_same_size"]["selected"] == c["coverage_aware"]["selected"]
                            for c in results["cases"]))

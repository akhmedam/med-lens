"""Local search expressions, scope and shared limits without model or network access."""

import unittest
from unittest.mock import patch

from medlens.question_plan import QuestionScopeError, plan_question, require_plan
from medlens.search_plan import plan_search, preview_search, primary_query_plan


BROAD = "What are the top 5 lifestyle habits for improving symptoms of depression?"


class SearchPlanTests(unittest.TestCase):
    def test_presentation_is_local_and_reviews_share_the_same_topic(self):
        for question in (BROAD, "Please list the top five lifestyle habits for improving symptoms of depression, with citations.",
                         "Give me a ranked list of the top 5 lifestyle habits to improve symptoms of depression",
                         "Rank the top 5 lifestyle habits to improve symptoms of depression",
                         "Summarize the top 5 lifestyle habits to improve symptoms of depression (with citations)",
                         "Give a top 5 list of lifestyle habits for improving symptoms of depression in a numbered list",
                         "Show me the top 5 lifestyle habits to improve symptoms of depression, and cite the sources",
                         "Top-5 lifestyle habits to improve symptoms of depression in a table",
                         "What lifestyle habits can improve symptoms of depression?"):
            with self.subTest(question=question), patch("socket.socket", side_effect=AssertionError("network")):
                preview = preview_search(question)
                self.assertEqual(preview["question"], question)
                searches = preview["search_plan"]["queries"]
                self.assertEqual([q["term"] for q in searches], [
                    "lifestyle habits symptoms of depression",
                    "(lifestyle habits symptoms of depression) AND (systematic[sb] OR meta-analysis[pt])"])
                self.assertEqual([q["purpose"] for q in searches], ["topic", "systematic_reviews_and_meta_analyses"])
                self.assertEqual([q["candidate_limit"] for q in searches], [70, 30])

    def test_focused_search_preserves_biomarkers_and_distinguishes_local_timing(self):
        question = "In adults over 65, does TNF-α reduce symptoms after 12 weeks?"
        scope = require_plan(question)
        plan = plan_search(scope)
        self.assertEqual(len(plan["queries"]), 1)
        query = plan["queries"][0]
        self.assertEqual(query["purpose"], "focused")
        self.assertEqual(query["term"], "In adults over 65, TNF-α symptoms")
        self.assertEqual([c["text"] for c in query["preserved_constraints"]], ["over 65"])
        self.assertEqual([c["text"] for c in query["local_only_constraints"]], ["after 12 weeks"])
        self.assertEqual(primary_query_plan(question, None, plan)["submitted_query"], query["term"])
        guarded = preview_search("Does TNF-α reduce symptoms in adults over 65 after 12 weeks?")
        row = guarded["search_plan"]["queries"][0]
        self.assertIn("after 12 weeks", row["term"])
        self.assertEqual([c["text"] for c in row["preserved_constraints"]], ["over 65", "after 12 weeks"])
        other = preview_search("How effective is exercise for depression?")
        self.assertEqual(other["search_plan"]["queries"][0]["term"], "exercise depression")

    def test_both_queries_preserve_ages_negation_and_named_dose(self):
        preview = preview_search("In adults over 65, which doses of melatonin 5 mg do not improve sleep after 12 weeks?")
        queries = preview["search_plan"]["queries"]
        self.assertEqual(len(queries), 2)
        for query in queries:
            self.assertIn("melatonin 5 mg not improve sleep", query["term"])
            self.assertEqual([c["text"] for c in query["preserved_constraints"]], ["over 65", "5 mg", "not"])
            self.assertEqual([c["text"] for c in query["local_only_constraints"]], ["after 12 weeks"])

    def test_explicit_expression_is_verbatim_and_never_expanded(self):
        expression = '  "top 5"[Title] OR sleep[MeSH Terms]  '
        plan = preview_search(BROAD, pubmed_query=expression, limit=9)["search_plan"]
        self.assertEqual(len(plan["queries"]), 1)
        row = plan["queries"][0]
        self.assertEqual((row["purpose"], row["term"], row["candidate_limit"]), ("explicit", expression, 9))
        self.assertEqual(plan["budget"]["max_search_requests"], 1)

    def test_known_study_design_prevents_redundant_or_conflicting_filter(self):
        for question in ("Overview of systematic reviews on sleep", "Top 5 habits for sleep, RCTs only",
                         "Overview of meta-analyses on exercise", "Review of clinical trials on sleep"):
            with self.subTest(question=question):
                rows = preview_search(question)["search_plan"]["queries"]
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["candidate_limit"], 100)
                self.assertNotIn("systematic[sb]", rows[0]["term"])

    def test_quoted_identifier_is_not_a_presentation_instruction(self):
        query = preview_search('What is known about "TOP 5" and TNF-α?')["search_plan"]["queries"][0]
        self.assertEqual(query["term"], '"TOP 5" and TNF-α')

    def test_ambiguous_and_unsupported_never_produce_searches_even_with_override(self):
        for question in ("Is it effective for depression?", "Top 3-5 habits", "Should I take aspirin?"):
            with patch("medlens.search_plan.plan_query", side_effect=AssertionError("should not plan")):
                self.assertIsNone(preview_search(question, pubmed_query="other")["search_plan"])
                with self.assertRaises(QuestionScopeError):
                    plan_search(plan_question(question))

    def test_every_allowed_limit_is_global_and_never_uses_requested_item_count(self):
        scope = require_plan(BROAD)
        for limit in range(1, 301):
            plan = plan_search(scope, limit=limit)
            sizes = [row["candidate_limit"] for row in plan["queries"]]
            self.assertEqual(sum(sizes), limit)
            self.assertTrue(all(size >= 1 for size in sizes))
            self.assertEqual(len(sizes), min(limit, 2))
            self.assertEqual(len({row["term"].casefold() for row in plan["queries"]}), len(sizes))
            budget = plan["budget"]
            self.assertEqual(budget["candidate_limit"], limit)
            self.assertEqual(budget["max_search_requests"], len(sizes))
            self.assertEqual(budget["max_fetch_requests"], 1 if limit <= 200 else 2)
            self.assertEqual(budget["max_http_attempts"], 3 * (len(sizes) + budget["max_fetch_requests"]))
            self.assertEqual((budget["work_seconds"], budget["timeout_seconds"]), (175, 180))
        for invalid in (False, 0, 3.5, 301):
            with self.assertRaises(ValueError):
                plan_search(scope, limit=invalid)

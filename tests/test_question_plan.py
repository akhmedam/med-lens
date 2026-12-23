"""Extractive English question plans. All checks run without models or network."""

import json
import unittest
from unittest.mock import patch

from medlens.question_plan import QuestionScopeError, plan_question, require_plan


class QuestionPlanTests(unittest.TestCase):
    def ready(self, question):
        plan = require_plan(question)
        self.assertEqual(plan["question"], question)
        self.assertEqual(plan["status"], "ready")
        self.assertIsNone(plan["reason"])
        self.assertEqual(json.loads(json.dumps(plan)), plan_question(question))
        fields = [plan[key] for key in ("topic", "population", "comparison", "outcome")]
        for span in fields + plan["constraints"]:
            if span:
                self.assertEqual(question[span["char_start"]:span["char_end"]], span["text"])
        return plan

    def cues(self, plan):
        return [(span["kind"], span["text"]) for span in plan["constraints"]]

    def test_overview_and_ranked_list_keep_the_same_scope(self):
        for prefix, intent, count in (("What", "overview", None), ("List three", "overview", 3),
                                      ("What are the top 5", "ranked_list", 5),
                                      ("Top-five", "ranked_list", 5), ("Rank the", "ranked_list", None)):
            with self.subTest(prefix=prefix):
                plan = self.ready(f"  {prefix} lifestyle habits for improving symptoms of depression?  ")
                self.assertEqual(plan["intent"], intent)
                self.assertEqual(plan["topic"]["text"], "lifestyle habits")
                self.assertEqual(plan["outcome"]["text"], "symptoms of depression")
                self.assertIsNone(plan["population"])
                self.assertIsNone(plan["comparison"])
                self.assertEqual(plan["constraints"], [])
                self.assertEqual(plan["requested_count"], count)
                self.assertEqual(plan["count_policy"], "upper_bound" if count else None)

    def test_overview_does_not_invent_age_comparator_or_outcome(self):
        plan = self.ready("What is known about neuroinflammation?")
        self.assertEqual(plan["intent"], "overview")
        self.assertEqual(plan["topic"]["text"], "neuroinflammation")
        for key in ("population", "comparison", "outcome", "requested_count", "count_policy"):
            self.assertIsNone(plan[key])

    def test_named_intervention_and_comparator_do_not_swap(self):
        for first, second in (("aerobic exercise", "sertraline"), ("sertraline", "aerobic exercise")):
            plan = self.ready(f"In adults aged 18–65 with depression, does {first} compared with {second} "
                              "reduce symptoms after 12 weeks?")
            self.assertEqual(plan["intent"], "focused")
            self.assertEqual(plan["topic"]["text"], first)
            self.assertEqual(plan["comparison"]["text"], second)
            self.assertEqual(plan["population"]["text"], "adults aged 18–65 with depression")
            self.assertEqual(plan["outcome"]["text"], "symptoms")
            self.assertEqual(self.cues(plan), [("age", "aged 18–65"), ("time_window", "after 12 weeks")])

    def test_negated_predicate_and_exclusion_are_not_lost(self):
        for qualifier in ("", "not "):
            plan = self.ready(f"Does metformin {qualifier}reduce HbA1c in adults without obesity?")
            self.assertEqual(plan["topic"]["text"], "metformin")
            self.assertEqual(plan["outcome"]["text"], "HbA1c")
            self.assertEqual(self.cues(plan), ([("negation", "not")] if qualifier else [])
                             + [("negation", "without"), ("exclusion", "without obesity")])

    def test_age_and_follow_up_are_independent(self):
        for population, age in (("children under 5 years", "under 5 years"), ("adults over 65", "over 65"),
                                ("infants aged 6 months", "aged 6 months")):
            for window in ("over 6 months", "after two days", "over 12 weeks", "over two years"):
                plan = self.ready(f"Does melatonin 5 mg improve sleep in {population} {window}?")
                self.assertEqual(plan["population"]["text"], population)
                self.assertEqual(self.cues(plan), [("dose", "5 mg"), ("age", age), ("time_window", window)])
                self.assertIsNone(plan["requested_count"])

    def test_explicit_comparator_and_open_ended_ranking(self):
        comparison = self.ready("Is CBT as effective as fluoxetine for depressive symptoms in adults?")
        self.assertEqual(comparison["comparison"]["text"], "fluoxetine")
        for q, intent, topic in (("How effective is exercise for depression?", "focused", "exercise"),
                                 ("Which habits are most effective for depression?", "ranked_list", "habits")):
            plan = self.ready(q)
            self.assertEqual(plan["intent"], intent)
            self.assertEqual(plan["topic"]["text"], topic)
            self.assertEqual(plan["outcome"]["text"], "depression")
            self.assertIsNone(plan["requested_count"])

    def test_unicode_and_quoted_biomarkers_are_literal(self):
        for name in ("TNF-α", "TNF-β", '"Top 5 versus placebo"', "“NOT-1”"):
            plan = self.ready(f"How does {name} regulate NF-κB signaling in macrophages?")
            self.assertEqual(plan["topic"]["text"], name)
            self.assertEqual(plan["outcome"]["text"], "NF-κB signaling")
            self.assertEqual(plan["population"]["text"], "macrophages")
            self.assertIsNone(plan["comparison"])
            self.assertIsNone(plan["requested_count"])
            self.assertEqual(self.cues(plan), [])

    def test_study_type_and_dates_are_constraints_not_claims(self):
        plan = self.ready("What are the effects of sleep on depression, systematic reviews only, since 2020?")
        self.assertEqual(plan["outcome"]["text"], "depression")
        self.assertEqual(self.cues(plan), [("study_design", "systematic reviews only"), ("date", "since 2020")])

    def test_incomplete_or_conflicting_questions_request_clarification(self):
        for question, reason in (("Is it effective for depression?", "missing_subject"),
                                 ("Does this treatment help?", "missing_subject"),
                                 ("How effective is it?", "missing_subject"),
                                 ("Top 5", "missing_subject"), ("Compare CBT", "missing_comparison"),
                                 ("Top 3–5 habits", "unclear_count"), ("Top 0 habits", "unclear_count"),
                                 ("Does X help? Does Y help?", "multiple_questions")):
            with self.subTest(question=question):
                plan = plan_question(question)
                self.assertEqual((plan["status"], plan["reason"]), ("ambiguous", reason))
                with self.assertRaises(QuestionScopeError) as caught:
                    require_plan(question)
                self.assertEqual(str(caught.exception), plan["message"])
                self.assertNotIn(question, plan["message"])

    def test_unsupported_is_distinct_from_ambiguous_or_malformed(self):
        for question in ("Что такое сон?", "  ???", "What is the weather?", "Should I take aspirin?"):
            self.assertEqual(plan_question(question)["status"], "unsupported")
            with self.assertRaises(QuestionScopeError):
                require_plan(question)
        for question in (None, 42, "", "a\nb", "x" * 8001):
            with self.assertRaises(ValueError):
                plan_question(question)
        self.ready("a" + " " * 7998 + "b")

    def test_inconsistent_internal_plan_cannot_start_retrieval(self):
        q = "Top 5 habits for improving sleep"
        for change in ({"question": "other"}, {"topic": None}, {"requested_count": True},
                       {"count_policy": "quota"}, {"outcome": {"char_start": 0, "char_end": 3, "text": "ABC"}}):
            with patch("medlens.question_plan.plan_question", return_value={**plan_question(q), **change}):
                with self.assertRaises(ValueError):
                    require_plan(q)

"""Synthetic contrasts paired with the original questions. No live medical assertions."""

import json
from pathlib import Path
import unittest

from medlens.generation.claim_scope import prose_gaps, question_gaps
from medlens.question_plan import require_plan

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/experiments/usefulness-research.json"


class QuestionScopeTests(unittest.TestCase):
    def test_archived_questions_with_matching_and_mismatched_paraphrases(self):
        questions = {q["query_id"]: q["question"]
                     for q in json.loads(ARCHIVE.read_bytes())["confirmation"]["queries"]}
        cases = [
            ("v2c03", "Adults with iron deficiency anaemia took oral iron every other day or daily placebo.",
             "Haemoglobin recovery was measured.", "comparison",
             "Adults with iron deficiency anaemia took oral iron every other day or oral iron once a day.",
             "Haemoglobin recovery was measured."),
            ("v2c05", "Women with post-partum haemorrhage received IV tranexamic acid or placebo.",
             "There was no significant difference in adverse events.", "endpoint", None,
             "Mortality due to haemorrhage did not differ significantly."),
            ("v2c14", "Adults with obesity were followed.", "Knee replacements for osteoarthritis were recorded.",
             "endpoint", None, "Incident knee osteoarthritis was recorded."),
            ("v2c17", "Lysosomal autophagy was studied in dopaminergic neurons.",
             "Autophagosomes accumulated.", "endpoint", None, "Alpha-synuclein accumulated."),
        ]
        for key, setup, wrong, reason, matched, right in cases:
            with self.subTest(case=key):
                plan = require_plan(questions[key])
                self.assertIn(reason, question_gaps(plan, setup, wrong))
                self.assertEqual(question_gaps(plan, matched or setup, right), [])

    def test_age_population_intervention_endpoint_comparator_and_time_are_separate(self):
        plan = require_plan("In adults aged 18 to 45, does walking compared with rest improve sleep at 12 weeks?")
        setup = "Adults aged 18-45 years were randomized to walking or rest."
        quote = "Sleep was assessed at week 12."
        self.assertEqual(question_gaps(plan, setup, quote), [])
        for field, a, b in [
                ("age", setup.replace("18-45", "19-45"), quote),
                ("population", setup.replace("Adults", "Children"), quote),
                ("comparison", setup, "Sleep was better compared with placebo after 84 days."),
                ("intervention", setup.replace("walking", "reading"), quote),
                ("endpoint", setup + " Sleep was the primary outcome.", "Mood was assessed after 84 days."),
                ("timing", setup + " Follow-up lasted twelve weeks.", "Sleep was assessed at six weeks."),
                ("timing", setup, "Sleep was assessed before 12 weeks.")]:
            with self.subTest(field=field):
                self.assertIn(field, question_gaps(plan, a, b))

    def test_age_is_not_a_follow_up_or_a_strict_threshold(self):
        plan = require_plan("Does walking improve sleep in adults aged 65 or older?")
        setup = "Adults aged 65+ walked daily."
        self.assertEqual(question_gaps(plan, setup, "Walking improved sleep."), [])
        for age in ("over 65", "after 65 years", "aged 65 or younger"):
            self.assertIn("age", question_gaps(plan, "Adults " + age, "Walking improved sleep."))

    def test_no_direct_comparison_from_separate_placebo_arms(self):
        plan = require_plan("Does walking compared with reading improve sleep?")
        setup = "Participants were randomized to walking, reading or placebo."
        for quote in ("Sleep improved.", "Sleep improved with walking versus placebo."):
            self.assertIn("comparison", question_gaps(plan, setup, quote))
        self.assertEqual(question_gaps(plan, setup, "Sleep improved with walking versus reading."), [])


def source(result, setup="Adults were assigned to walking or rest.", **kwargs):
    return {"quote": result, "setup": setup, "null_language": False, **kwargs}


def gaps(text, *sources, signal="lower", kind="intervention", topic="Walking"):
    return prose_gaps({"text": text, "topic": topic, "signal": signal, "kind": kind}, sources)


class ClaimScopeTests(unittest.TestCase):
    def test_specific_details_must_come_from_the_cited_result(self):
        ref = source("The score fell by two points at six weeks.")
        self.assertEqual(gaps("The score decreased by 2 points after 42 days.", ref), [])
        for reason, text in [
                ("age", "Scores declined in adults aged 80 or older."),
                ("timing", "The score fell at twelve weeks."),
                ("quantity", "The score fell by three points."),
                ("unsupported_terms", "Anxiety scores decreased."),
                ("unsupported_terms", "Children had lower scores."),
                ("unsupported_terms", "Scores were lower compared with placebo."),
                ("direction", "The score rose."),
                ("uncertainty", "The score fell significantly.")]:
            with self.subTest(text=text):
                self.assertIn(reason, gaps(text, ref))
        self.assertIn("unsupported_terms", gaps("The score fell.", ref, topic="Swimming"))

    def test_null_conflict_and_uncertainty_survive_paraphrase(self):
        null = source("The score did not differ significantly.")
        self.assertEqual(gaps("There was no significant difference in scores.", null, signal="null"), [])
        self.assertIn("null_result", gaps("The score fell.", null, signal="null"))
        self.assertIn("uncertainty", gaps("There was no effect.", null, signal="null"))
        self.assertIn("uncertainty", gaps("Scores were lower.", source("Scores may be lower.")))
        down, up = source("Scores fell."), source("Scores increased.")
        self.assertIn("conflict", gaps("Scores fell.", down, up))
        self.assertIn("direction", gaps("Scores fell.", down, signal="higher"))
        self.assertEqual(gaps("Trials reported mixed results.", down, up, signal="mixed"), [])

    def test_no_cross_study_borrowing_or_causal_upgrade(self):
        a = source("The score fell.")
        b = source("The score fell.", setup="Children were assigned to reading.")
        self.assertIn("unsupported_terms", gaps("The score fell in children.", a, b))
        ref = source("Walking was associated with lower scores.", design=["Observational Study"])
        self.assertIn("causality", gaps("Walking reduced scores.", ref, kind="association"))
        self.assertEqual(gaps("Walking was linked to lower scores.", ref, kind="association"), [])

    def test_swapping_arms_keeps_all_words_but_changes_the_result(self):
        ref = source("Scores were lower with walking than with rest.")
        self.assertIn("comparison", gaps("Scores were lower with rest than with walking.", ref))
        self.assertEqual(gaps("Walking scores were lower compared with rest.", ref), [])
        self.assertIn("null_result", gaps("Scores were lower.", source("Scores were not lower.")))

    def test_summary_cannot_move_a_result_to_another_study(self):
        sources = [source("Scores fell."), source("Scores rose.", setup="Adults were assigned to reading.")]
        wrong = {"text": "Scores rose with walking whereas scores fell with reading."}
        right = {"text": "Scores fell with walking whereas scores rose with reading."}
        self.assertIn("unbound_observation", prose_gaps(wrong, sources, summary=True))
        self.assertEqual(prose_gaps(right, sources, summary=True), [])

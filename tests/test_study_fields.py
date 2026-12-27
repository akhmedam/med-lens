"""Literal evidence annotations must preserve polarity and unknowns."""

import unittest

from medlens.generation.study_fields import FIELDS, sentence_details


class StudyFieldTests(unittest.TestCase):
    def test_six_fields_have_textual_cues(self):
        row = sentence_details(
            "At week 8, 120 adults had lower symptom scores than placebo (95% CI -4 to -1).", "results")
        self.assertEqual(row["fields"], list(FIELDS))
        self.assertEqual(row["role"], "result")
        self.assertFalse(row["null_language"])

    def test_null_mixed_and_adverse_results_do_not_become_benefits(self):
        for text in ("There was no statistically significant difference in relapse.",
                     "There were no changes in symptoms.", "The difference did not reach statistical significance.",
                     "Scores improved but the primary outcome did not change.",
                     "Agent Z did not significantly reduce scores.",
                     "The rate remained unchanged.", "It was not associated with remission."):
            with self.subTest(text=text):
                row = sentence_details(text, "unstructured")
                self.assertTrue(row["null_language"])
                self.assertIn("direction", row["fields"])
        row = sentence_details("Scores worsened (p = 0.4).", "results")
        self.assertEqual(row["fields"], ["measured_outcome", "direction", "uncertainty"])
        self.assertFalse(row["null_language"])

    def test_age_is_not_follow_up_and_excluded_people_are_not_the_cohort(self):
        for phrase in ("adults aged 18–45 years", "8-year-old children", "age was 45 years",
                       "adults (aged ≥18 years)"):
            row = sentence_details(phrase, "methods")
            self.assertNotIn("time_frame", row["fields"])
        row = sentence_details("Patients with prior treatment were excluded.", "methods")
        self.assertTrue(row["exclusion"])
        self.assertNotIn("population", row["fields"])
        row = sentence_details("We followed adults aged 18 years for 6 months.", "methods")
        self.assertEqual(row["fields"], ["population", "time_frame"])
        row = sentence_details("Of 325 studies identified, 9 were included.", "results")
        self.assertNotIn("population", row["fields"])
        self.assertEqual(row["role"], "study_context")

    def test_setup_objectives_qualifications_and_unknowns(self):
        row = sentence_details("Adults were randomized to A or B.", "methods")
        self.assertEqual(row["fields"], ["population", "comparison"])
        row = sentence_details("Our objective was to determine whether scores improved.", "unstructured")
        self.assertNotIn("direction", row["fields"])
        self.assertNotEqual(row["role"], "result")
        row = sentence_details("The findings were inconclusive.", "conclusions")
        self.assertEqual(row["role"], "qualification")
        self.assertEqual(row["fields"], ["uncertainty"])
        row = sentence_details("A fictional finding.", "results")
        self.assertEqual(row["fields"], [])
        self.assertEqual(row["role"], "result")

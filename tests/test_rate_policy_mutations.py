"""Regression tests for changes to explicit rates and policy terms."""

import unittest

from agent_eval_gate.models import JudgeCalibrationSample
from agent_eval_gate.mutations import generate_text_mutants, run_mutation_suite


def sample(text, grounded=True):
    return JudgeCalibrationSample("s1", text, (text,), grounded)


def changes(text):
    return {cat: mutant.answer for cat, _, mutant in generate_text_mutants([sample(text)])}


class RateAndPolicyMutationTests(unittest.TestCase):
    def test_shift_only_the_rate(self):
        cases = (
            ("Plan 42 costs 15% less for 30 days.", "Plan 42 costs 1.5% less for 30 days."),
            ("Allow 0.05 percent.", "Allow 0.005 percent."),
            ("A -25 bps change.", "A -2.5 bps change."),
            ("Up 10 basis points.", "Up 1 basis point."),
            ("Up 1 basis point.", "Up 0.1 basis points."),
            ("The fee is .5% or 8%.", "The fee is 0.05% or 8%."),
        )
        for answer, expected in cases:
            with self.subTest(answer=answer):
                self.assertEqual(changes(answer)["rate_drift"], expected)

    def test_invert_one_whole_policy_term(self):
        cases = (
            ("Approval is required.", "Approval is optional."),
            ("Optional coverage.", "Required coverage."),
            ("Tickets are refundable.", "Tickets are non-refundable."),
            ("NON-REFUNDABLE fare.", "REFUNDABLE fare."),
            ("Nonrefundable deposit.", "Refundable deposit."),
        )
        for answer, expected in cases:
            with self.subTest(answer=answer):
                self.assertEqual(changes(answer)["policy_inversion"], expected)

    def test_existing_negation_is_not_counted_twice(self):
        generated = changes("Fees are not refundable.")
        self.assertEqual(generated["negation"], "Fees are refundable.")
        self.assertNotIn("policy_inversion", generated)

    def test_no_applicable_mutation(self):
        for text in ("Plan 15 lasts 7 days.", "0% interest.", "25 Mbps", "15 percentiles",
                     "This is optionally available.", "See pre-required steps.", "CODE15%"):
            with self.subTest(text=text):
                generated = changes(text)
                self.assertNotIn("rate_drift", generated)
                self.assertNotIn("policy_inversion", generated)
        self.assertEqual(generate_text_mutants([sample("10% is refundable.", grounded=False)]), [])

    def test_report_counts_the_two_categories_independently(self):
        original = sample("The 15% fee is refundable.")
        report = run_mutation_suite([original])
        for category in ("rate_drift", "policy_inversion"):
            stats = report.category_stats[category]
            self.assertEqual(stats["total"], 1)
            self.assertEqual(stats["rate_pct"], 100 * stats["detected"])
        self.assertEqual(original.answer, "The 15% fee is refundable.")
        self.assertEqual(len({o.mutant_id for o in report.outcomes}), report.total_mutants)

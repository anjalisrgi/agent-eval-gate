"""Tests ensuring calibration vs held-out evaluation splits stay disjoint and accurate."""

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from agent_eval_gate.dataset import load_calibration_samples  # noqa: E402
from run_benchmark import CORPUS_DIR, run_benchmark  # noqa: E402


class TestSeparatedBenchmarkCorpus(unittest.TestCase):
    def test_splits_are_disjoint_and_proposition_outperforms_lexical(self) -> None:
        cal = load_calibration_samples(CORPUS_DIR / "calibration.json")
        ho = load_calibration_samples(CORPUS_DIR / "heldout_judge_samples.json")
        self.assertEqual(len({s.sample_id for s in cal} & {s.sample_id for s in ho}), 0)
        self.assertEqual(
            len({s.answer for s in cal} & {s.answer for s in ho}),
            0,
        )

        report = run_benchmark()
        self.assertEqual(report["split_protocol"]["heldout_eval_cases"], 240)
        by_name = {j["judge_name"]: j for j in report["judge_comparison_heldout"]}
        self.assertGreater(
            by_name["proposition_aligned"]["cohens_kappa"],
            by_name["heuristic_lexical"]["cohens_kappa"] + 0.30,
        )
        # All 12 failure categories + grounded_positive must be present cleanly.
        cats = report["failure_category_detection"]
        self.assertEqual(cats["grounded_positive"]["passed"], 72)
        self.assertEqual(cats["correct_abstention"]["passed"], 14)
        for fail_cat in (
            "entity_reversal",
            "numerical_attribution",
            "negation",
            "temporal_contradiction",
            "unsupported_conclusion",
            "partial_grounding",
            "retrieval_failure",
            "tool_selection_failure",
            "tool_argument_failure",
            "unnecessary_tool_call",
            "multi_turn_context_failure",
        ):
            self.assertEqual(cats[fail_cat]["flagged_or_failed"], 14, fail_cat)


if __name__ == "__main__":
    unittest.main()

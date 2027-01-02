"""CLI smoke tests for offline commerce and checks for the held-out benchmark corpus."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from run_benchmark import CORPUS_DIR, run_benchmark

from agent_eval_gate.cli import main
from agent_eval_gate.dataset import load_calibration_samples


class TestEcommerceExample(unittest.TestCase):
    def test_offline_release_gate(self) -> None:
        example = REPO_ROOT / "examples" / "ecommerce_v1"

        def run(traces: str, expected_exit: int, *options: str) -> dict:
            args = [
                "run",
                "--dataset", str(example / "dataset.json"),
                "--traces", str(example / traces),
                "--calibration", str(example / "calibration.json"),
                "--format", "json",
                *options,
            ]
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(args), expected_exit)
            return json.loads(output.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            baseline = str(Path(tmp) / "baseline.json")
            report = run("baseline_traces.json", 0, "-o", baseline)
            self.assertTrue(report["passed"])
            self.assertEqual(report["metrics"]["successful_task_count"], 6)

            compare = ["--baseline", baseline, "--baseline-tools", str(example / "tools_v1.json")]
            compatible = ["--candidate-tools", str(example / "tools_v1.json")]
            breaking = ["--candidate-tools", str(example / "tools_v2_breaking.json")]
            candidate = run("candidate_regress_traces.json", 1, *compare, *breaking)
            failures = [t["case_id"] for t in candidate["trials"] if not t["task_completed"]]
            self.assertEqual(failures, ["coupon-exact"])
            codes = {v["code"] for v in candidate["violations"]}
            self.assertIn("AEG005", codes)
            self.assertIn("AEG013", codes)

            # Fixing the contract alone must not hide the coupon regression.
            behavior = run("candidate_regress_traces.json", 1, *compare, *compatible)
            behavior_codes = {v["code"] for v in behavior["violations"]}
            self.assertIn("AEG005", behavior_codes)
            self.assertNotIn("AEG013", behavior_codes)
            contract = run("baseline_traces.json", 1, *compare, *breaking)
            self.assertEqual({v["code"] for v in contract["violations"]}, {"AEG013"})
            restored = run("baseline_traces.json", 0, *compare, *compatible)
            self.assertTrue(restored["passed"])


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

"""Unit and integration tests for metrics aggregation, reliability, and release gating."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval_gate.adapters import CallableAdapter, ReplayAdapter
from agent_eval_gate.checks import check_tool_contracts
from agent_eval_gate.dataset import load_calibration_samples, load_dataset, load_traces
from agent_eval_gate.gate import evaluate_release_gate
from agent_eval_gate.judge import calibrate_judge
from agent_eval_gate.metrics import (
    evaluate_dataset,
    nearest_rank_percentile,
    two_proportion_significance,
)
from agent_eval_gate.models import EvalCase, EvalDataset, GateThresholds

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples" / "rag_agent_v1"


class TestMetricsAndGate(unittest.TestCase):
    def test_nearest_rank_p95(self) -> None:
        samples = [float(i + 1) for i in range(20)]
        self.assertEqual(nearest_rank_percentile(samples, 95.0), 19.0)

    def test_baseline_passes_and_candidate_regressions_block_release(self) -> None:
        dataset = load_dataset(EXAMPLES_DIR / "dataset.json")
        base_traces = load_traces(EXAMPLES_DIR / "baseline_traces.json")
        cand_traces = load_traces(EXAMPLES_DIR / "candidate_regress_traces.json")
        cal = calibrate_judge(load_calibration_samples(EXAMPLES_DIR / "calibration.json"))

        base_metrics, base_trials = evaluate_dataset(
            dataset, ReplayAdapter(base_traces), groundedness_threshold=cal.threshold
        )
        base_report = evaluate_release_gate(
            base_metrics, base_trials, calibration=cal
        )
        self.assertTrue(base_report.passed)
        self.assertEqual(base_report.exit_code, 0)

        cand_metrics, cand_trials = evaluate_dataset(
            dataset, ReplayAdapter(cand_traces), groundedness_threshold=cal.threshold
        )
        base_tools = json.loads((EXAMPLES_DIR / "tools_v1.json").read_text(encoding="utf-8"))
        cand_tools = json.loads(
            (EXAMPLES_DIR / "tools_v2_breaking.json").read_text(encoding="utf-8")
        )

        regress_report = evaluate_release_gate(
            cand_metrics,
            cand_trials,
            baseline=base_metrics,
            baseline_tools=base_tools,
            candidate_tools=cand_tools,
            calibration=cal,
        )
        self.assertFalse(regress_report.passed)
        self.assertEqual(regress_report.exit_code, 1)
        codes = {v.code for v in regress_report.violations}
        self.assertIn("AEG009", codes)  # quality drop vs baseline
        self.assertIn("AEG010", codes)  # token increase
        self.assertIn("AEG011", codes)  # cost increase
        self.assertIn("AEG012", codes)  # p95 latency regression
        self.assertIn("AEG013", codes)  # breaking tool contract change

    def test_multi_trial_reliability_detects_flaky_agent_and_callable_adapter(self) -> None:
        dataset = EvalDataset(
            name="flaky-check",
            version="1.0",
            cases=(
                EvalCase(
                    case_id="c1",
                    prompt="Ping service",
                    expected_tools=("ping",),
                    required_claims=("ok",),
                ),
            ),
        )

        def flaky_agent(case: EvalCase, trial: int) -> dict:
            if trial % 2 == 0:
                return {
                    "answer": "Service status ok",
                    "tool_calls": [{"name": "ping", "arguments": {}}],
                    "input_tokens": 50,
                    "output_tokens": 10,
                }
            return {
                "answer": "Unknown error",
                "tool_calls": [{"name": "fallback_ping", "arguments": {}}],
                "input_tokens": 50,
                "output_tokens": 10,
            }

        metrics, _ = evaluate_dataset(dataset, CallableAdapter(flaky_agent), trials=4)
        self.assertLess(metrics.reliability_consistency, 0.7)
        report = evaluate_release_gate(
            metrics, thresholds=GateThresholds(min_reliability=0.85)
        )
        self.assertFalse(report.passed)
        self.assertTrue(any(v.code == "AEG007" for v in report.violations))

    def test_toolschema_doctor_contract_integration(self) -> None:
        # Ensure sibling toolschema-doctor src is importable in local test if not installed.
        tsd_src = Path(__file__).resolve().parents[2] / "toolschema-doctor" / "src"
        if tsd_src.exists() and str(tsd_src) not in sys.path:
            sys.path.insert(0, str(tsd_src))

        base_tools = json.loads((EXAMPLES_DIR / "tools_v1.json").read_text(encoding="utf-8"))
        cand_tools = json.loads(
            (EXAMPLES_DIR / "tools_v2_breaking.json").read_text(encoding="utf-8")
        )
        changes = check_tool_contracts(base_tools, cand_tools)
        self.assertTrue(
            any(c["code"] == "TSD103" and c["severity"] == "breaking" for c in changes)
        )

    def test_two_proportion_significance_computes_z_and_p(self) -> None:
        sig = two_proportion_significance(95, 100, 60, 100)
        self.assertLess(float(sig["z_stat"]), -4.0)
        self.assertLess(float(sig["p_value"]), 0.001)
        self.assertTrue(sig["significant_at_95"])


if __name__ == "__main__":
    unittest.main()

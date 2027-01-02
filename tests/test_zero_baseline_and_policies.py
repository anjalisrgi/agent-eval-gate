"""Tests for zero baselines, missing values, disabled policies, and paired case comparisons."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval_gate.gate import (
    evaluate_release_gate,
    format_markdown_report,
    format_text_report,
)
from agent_eval_gate.models import (
    AggregateMetrics,
    CalibrationMetrics,
    GateThresholds,
    TrialEvaluation,
)


def _metrics(**overrides) -> AggregateMetrics:
    base = dict(
        dataset_name="unit",
        dataset_version="1.0",
        case_count=10,
        trial_count=10,
        tool_selection_accuracy=0.95,
        argument_correctness=0.95,
        retrieval_recall=0.95,
        retrieval_mrr=0.95,
        groundedness_score=0.95,
        task_completion_rate=0.90,
        tool_call_efficiency=0.90,
        reliability_consistency=0.95,
        total_tokens=1000,
        mean_tokens_per_trial=100.0,
        total_cost_usd=0.10,
        mean_cost_per_trial_usd=0.01,
        p50_latency_ms=100.0,
        p95_latency_ms=200.0,
        successful_task_count=9,
        cost_per_successful_task_usd=0.011111,
    )
    base.update(overrides)
    return AggregateMetrics(**base)


def _trial(case_id: str, completed: bool, trial: int = 0) -> TrialEvaluation:
    return TrialEvaluation(
        case_id=case_id,
        trial=trial,
        tool_selection_score=1.0,
        argument_correctness=1.0,
        retrieval_recall=1.0,
        retrieval_mrr=1.0,
        groundedness_score=1.0 if completed else 0.0,
        task_completed=completed,
        tool_call_efficiency=1.0,
        latency_ms=100.0,
        total_tokens=100,
        cost_usd=0.01,
    )


class TestZeroBaselineAndPolicies(unittest.TestCase):
    def test_zero_to_zero_and_zero_to_positive_with_and_without_absolute_limit(self) -> None:
        base_zero = _metrics(
            mean_tokens_per_trial=0.0,
            mean_cost_per_trial_usd=0.0,
            cost_per_successful_task_usd=0.0,
            p95_latency_ms=0.0,
        )
        # Zero to zero is explicitly recorded, not a violation
        rep_zz = evaluate_release_gate(base_zero, baseline=base_zero)
        self.assertTrue(rep_zz.passed)
        by_m = {d["metric"]: d for d in rep_zz.metric_decisions}
        self.assertEqual(by_m["mean_tokens_per_trial"]["status"], "zero_to_zero")
        self.assertIn("0 -> 0 (undef %)", format_markdown_report(rep_zz))

        # Zero to positive without absolute limit: explicit undefined_zero_baseline
        cand_pos = _metrics(
            mean_tokens_per_trial=50.0,
            mean_cost_per_trial_usd=0.005,
            cost_per_successful_task_usd=0.006,
            p95_latency_ms=120.0,
        )
        rep_undef = evaluate_release_gate(cand_pos, baseline=base_zero)
        self.assertTrue(rep_undef.passed)
        by_u = {d["metric"]: d for d in rep_undef.metric_decisions}
        self.assertEqual(by_u["mean_tokens_per_trial"]["status"], "undefined_zero_baseline")
        self.assertIn("undefined (base=0)", format_markdown_report(rep_undef))
        self.assertIn("[undefined_zero_baseline]", format_text_report(rep_undef))

        # Strict undefined policy blocks
        rep_strict = evaluate_release_gate(
            cand_pos,
            baseline=base_zero,
            thresholds=GateThresholds(fail_on_undefined_baseline=True),
        )
        self.assertFalse(rep_strict.passed)
        self.assertTrue({"AEG010", "AEG011", "AEG012", "AEG015"}.issubset({v.code for v in rep_strict.violations}))

        # Explicit absolute thresholds pass at exact boundary and fail just above
        exact_cfg = GateThresholds(
            max_token_increase_abs=50.0,
            max_cost_increase_abs_usd=0.005,
            max_cost_per_success_abs_usd=0.006,
            max_latency_increase_abs_ms=120.0,
        )
        self.assertTrue(evaluate_release_gate(cand_pos, baseline=base_zero, thresholds=exact_cfg).passed)

        above_cfg = GateThresholds(
            max_token_increase_abs=49.9,
            max_cost_increase_abs_usd=0.0049,
            max_cost_per_success_abs_usd=0.0059,
            max_latency_increase_abs_ms=119.9,
        )
        rep_above = evaluate_release_gate(cand_pos, baseline=base_zero, thresholds=above_cfg)
        self.assertFalse(rep_above.passed)
        self.assertTrue({"AEG010", "AEG011", "AEG012", "AEG015"}.issubset({v.code for v in rep_above.violations}))

    def test_exact_positive_threshold_and_just_above(self) -> None:
        base = _metrics(mean_tokens_per_trial=100.0, mean_cost_per_trial_usd=0.01, p95_latency_ms=200.0, cost_per_successful_task_usd=0.01)
        exact = _metrics(mean_tokens_per_trial=120.0, mean_cost_per_trial_usd=0.012, p95_latency_ms=250.0, cost_per_successful_task_usd=0.0135)
        self.assertTrue(evaluate_release_gate(exact, baseline=base).passed)

        above = _metrics(mean_tokens_per_trial=120.1, mean_cost_per_trial_usd=0.0121, p95_latency_ms=250.2, cost_per_successful_task_usd=0.0136)
        rep_above = evaluate_release_gate(above, baseline=base)
        self.assertFalse(rep_above.passed)
        self.assertTrue({"AEG010", "AEG011", "AEG012", "AEG015"}.issubset({v.code for v in rep_above.violations}))

    def test_missing_values_zero_successes_and_disabled_policy(self) -> None:
        # NaN quality floor must NEVER silently pass
        nan_cand = _metrics(groundedness_score=float("nan"))
        rep_nan = evaluate_release_gate(nan_cand)
        self.assertFalse(rep_nan.passed)
        self.assertIn("AEG004", [v.code for v in rep_nan.violations])

        # Zero successful trials marks cost per success undefined
        base = _metrics(successful_task_count=9, task_completion_rate=0.9)
        zero_ok = _metrics(successful_task_count=0, task_completion_rate=0.0, total_cost_usd=0.2)
        rep_zero_ok = evaluate_release_gate(zero_ok, baseline=base)
        self.assertFalse(rep_zero_ok.passed)
        by_z = {d["metric"]: d for d in rep_zero_ok.metric_decisions}
        self.assertEqual(by_z["cost_per_successful_task_usd"]["status"], "no_successful_trials")
        self.assertIn("AEG015", [v.code for v in rep_zero_ok.violations])

        # Disabled cost-per-success policy records disabled cleanly
        disabled_cfg = GateThresholds(max_cost_per_success_increase_pct=None, max_cost_per_success_abs_usd=None)
        rep_dis = evaluate_release_gate(_metrics(), baseline=base, thresholds=disabled_cfg)
        by_d = {d["metric"]: d for d in rep_dis.metric_decisions}
        self.assertEqual(by_d["cost_per_successful_task_usd"]["status"], "disabled")

    def test_absent_calibration_distinct_from_zero_kappa_and_missing_tools(self) -> None:
        # Absent calibration with default optional policy
        rep_abs = evaluate_release_gate(_metrics())
        self.assertTrue(rep_abs.passed)
        by_abs = {d["metric"]: d for d in rep_abs.metric_decisions}
        self.assertEqual(by_abs["judge_cohens_kappa"]["status"], "absent")
        self.assertEqual(by_abs["tool_contracts"]["status"], "absent")

        # Required calibration and tool contracts block when absent
        req_cfg = GateThresholds(require_calibration=True, require_tool_contracts=True)
        rep_req = evaluate_release_gate(_metrics(), thresholds=req_cfg)
        self.assertFalse(rep_req.passed)
        self.assertTrue({"AEG013", "AEG014"}.issubset({v.code for v in rep_req.violations}))

        # Valid calibration score of 0.0 is evaluated (not absent) and fails floor 0.60
        zero_cal = CalibrationMetrics(
            sample_count=10,
            threshold=0.5,
            precision=0.5,
            recall=0.5,
            f1=0.5,
            accuracy=0.5,
            cohens_kappa=0.0,
            bias=0.0,
        )
        rep_zero_k = evaluate_release_gate(_metrics(), calibration=zero_cal)
        self.assertFalse(rep_zero_k.passed)
        by_k = {d["metric"]: d for d in rep_zero_k.metric_decisions}
        self.assertEqual(by_k["judge_cohens_kappa"]["status"], "regressed")
        self.assertEqual(by_k["judge_cohens_kappa"]["actual"], 0.0)

    def test_paired_case_churn_example_and_mismatched_trial_ids(self) -> None:
        # Example: 100 paired cases — 10 losses + 10 recoveries leave aggregate rate at 80% -> 80%.
        base_trials = tuple(
            [_trial(f"case-{i}", True) for i in range(80)]
            + [_trial(f"case-{i}", False) for i in range(80, 100)]
        )
        cand_trials = tuple(
            [_trial(f"case-{i}", False) for i in range(10)]  # 10 losses
            + [_trial(f"case-{i}", True) for i in range(10, 80)]
            + [_trial(f"case-{i}", True) for i in range(80, 90)]  # 10 recoveries
            + [_trial(f"case-{i}", False) for i in range(90, 100)]
        )
        m = _metrics(case_count=100, trial_count=100, task_completion_rate=0.80, successful_task_count=80)
        rep = evaluate_release_gate(
            m,
            cand_trials,
            baseline=m,
            baseline_trials=base_trials,
            thresholds=GateThresholds(min_task_completion=0.75),
        )
        paired = next(d for d in rep.metric_decisions if d["metric"] == "paired_trials")
        self.assertEqual(paired["status"], "paired")
        self.assertEqual(paired["losses"], 10)
        self.assertEqual(paired["recoveries"], 10)
        self.assertEqual(rep.baseline_deltas["task_completion_rate_delta"], 0.0)

        # Mismatched trial IDs flagged explicitly
        rep_mis = evaluate_release_gate(
            _metrics(),
            (_trial("only-cand", True),),
            baseline=_metrics(),
            baseline_trials=(_trial("only-base", True),),
        )
        paired_mis = next(d for d in rep_mis.metric_decisions if d["metric"] == "paired_trials")
        self.assertEqual(paired_mis["status"], "mismatched_trials")
        self.assertEqual(paired_mis["baseline_only"], ["only-base:0"])
        self.assertEqual(paired_mis["candidate_only"], ["only-cand:0"])

    def test_infinity_metrics_and_nan_thresholds_fail_closed(self) -> None:
        base = _metrics()
        inf_cand = _metrics(p95_latency_ms=float("inf"), mean_cost_per_trial_usd=float("inf"))
        rep_inf = evaluate_release_gate(inf_cand, baseline=base)
        self.assertFalse(rep_inf.passed)
        codes = {v.code for v in rep_inf.violations}
        self.assertTrue({"AEG008", "AEG011", "AEG012"}.issubset(codes))

        nan_thresh = GateThresholds(
            min_groundedness=float("nan"),
            max_p95_latency_ms=float("nan"),
            max_token_increase_pct=float("nan"),
            min_judge_kappa=float("nan"),
        )
        cal = CalibrationMetrics(
            sample_count=10, threshold=0.5, precision=1.0, recall=1.0, f1=1.0, accuracy=1.0, cohens_kappa=1.0, bias=0.0
        )
        rep_nan_t = evaluate_release_gate(_metrics(), baseline=base, thresholds=nan_thresh, calibration=cal)
        self.assertFalse(rep_nan_t.passed)
        t_codes = {v.code for v in rep_nan_t.violations}
        self.assertTrue({"AEG004", "AEG008", "AEG010", "AEG014"}.issubset(t_codes))

        # NaN task_completion_rate in baseline must not crash round()
        nan_base = _metrics(successful_task_count=0, task_completion_rate=float("nan"))
        rep_nb = evaluate_release_gate(_metrics(), baseline=nan_base)
        self.assertIn("completion_regression_p_value", rep_nb.baseline_deltas)


if __name__ == "__main__":
    unittest.main()

"""Baseline comparison, CI release gate evaluation, and regression reporting."""

from __future__ import annotations

import math
from typing import Any

from agent_eval_gate.checks import check_tool_contracts
from agent_eval_gate.metrics import two_proportion_significance
from agent_eval_gate.models import (
    AggregateMetrics,
    CalibrationMetrics,
    GateReport,
    GateThresholds,
    GateViolation,
    TrialEvaluation,
)

_QUALITY_FLOORS: tuple[tuple[str, str, str], ...] = (
    ("AEG001", "tool_selection_accuracy", "min_tool_selection"),
    ("AEG002", "argument_correctness", "min_argument_correctness"),
    ("AEG003", "retrieval_recall", "min_retrieval_recall"),
    ("AEG004", "groundedness_score", "min_groundedness"),
    ("AEG005", "task_completion_rate", "min_task_completion"),
    ("AEG006", "tool_call_efficiency", "min_tool_efficiency"),
    ("AEG007", "reliability_consistency", "min_reliability"),
)


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(float(value))


def _evaluate_relative_metric(
    *,
    code: str,
    metric: str,
    delta_key: str,
    base_val: Any,
    cand_val: Any,
    pct_limit: float | None,
    abs_limit: float | None,
    unit: str,
    fail_on_undefined: bool,
    deltas: dict[str, float],
    violations: list[GateViolation],
    decisions: list[dict[str, Any]],
) -> None:
    if pct_limit is None and abs_limit is None:
        decisions.append({
            "metric": metric,
            "status": "disabled",
            "reason": "Threshold policy disabled (None).",
            "baseline": base_val,
            "candidate": cand_val,
            "pct_change": None,
            "threshold_pct": None,
            "threshold_abs": None,
        })
        return

    if pct_limit is not None and not _is_finite_number(pct_limit):
        reason = f"{metric} percentage threshold is invalid/non-finite ({pct_limit!r})."
        decisions.append({"metric": metric, "status": "missing_data", "reason": reason})
        violations.append(
            GateViolation(code=code, metric=metric, severity="error", message=reason, actual="invalid_threshold", threshold=str(pct_limit))
        )
        return
    if abs_limit is not None and not _is_finite_number(abs_limit):
        reason = f"{metric} absolute threshold is invalid/non-finite ({abs_limit!r})."
        decisions.append({"metric": metric, "status": "missing_data", "reason": reason})
        violations.append(
            GateViolation(code=code, metric=metric, severity="error", message=reason, actual="invalid_threshold", threshold=str(abs_limit))
        )
        return

    if not _is_finite_number(base_val) or not _is_finite_number(cand_val):
        reason = f"{metric} cannot be evaluated because baseline or candidate value is missing/non-finite."
        decisions.append({
            "metric": metric,
            "status": "missing_data",
            "reason": reason,
            "baseline": base_val,
            "candidate": cand_val,
            "pct_change": None,
            "threshold_pct": pct_limit,
            "threshold_abs": abs_limit,
        })
        violations.append(
            GateViolation(
                code=code,
                metric=metric,
                severity="error",
                message=reason,
                actual="missing",
                threshold=pct_limit if pct_limit is not None else (abs_limit or 0.0),
            )
        )
        return

    b = float(base_val)
    c = float(cand_val)

    if b == 0.0:
        if c == 0.0:
            decisions.append({
                "metric": metric,
                "status": "zero_to_zero",
                "reason": f"{metric} unchanged at zero (0 -> 0); percentage change undefined.",
                "baseline": b,
                "candidate": c,
                "pct_change": None,
                "threshold_pct": pct_limit,
                "threshold_abs": abs_limit,
            })
            return
        if abs_limit is not None:
            exceeded = c > abs_limit
            reason = (
                f"{metric} rose from 0 to {c:g}{unit} (percentage undefined); "
                f"{'exceeded' if exceeded else 'within'} absolute limit {abs_limit:g}{unit}."
            )
            decisions.append({
                "metric": metric,
                "status": "regressed" if exceeded else "ok",
                "reason": reason,
                "baseline": b,
                "candidate": c,
                "pct_change": None,
                "threshold_pct": pct_limit,
                "threshold_abs": abs_limit,
            })
            if exceeded:
                violations.append(
                    GateViolation(
                        code=code,
                        metric=metric,
                        severity="error",
                        message=reason,
                        actual=c,
                        threshold=abs_limit,
                    )
                )
            return

        reason = (
            f"{metric} rose from 0 to {c:g}{unit}; percentage increase from zero is undefined "
            "(configure an explicit absolute threshold to evaluate)."
        )
        decisions.append({
            "metric": metric,
            "status": "undefined_zero_baseline",
            "reason": reason,
            "baseline": b,
            "candidate": c,
            "pct_change": None,
            "threshold_pct": pct_limit,
            "threshold_abs": None,
        })
        if fail_on_undefined:
            violations.append(
                GateViolation(
                    code=code,
                    metric=metric,
                    severity="error",
                    message=reason,
                    actual=c,
                    threshold="absolute_threshold_required",
                )
            )
        return

    pct = ((c - b) / b) * 100.0
    deltas[delta_key] = round(pct, 2)
    pct_breach = pct_limit is not None and pct > pct_limit
    abs_breach = abs_limit is not None and (c - b) > abs_limit
    if pct_breach or abs_breach:
        if pct_breach:
            reason = (
                f"{metric} grew by +{pct:.1f}% "
                f"({b:g}{unit} -> {c:g}{unit}, limit +{pct_limit:.1f}%)"
            )
            actual_val: float = round(pct, 2)
            thresh_val: float = pct_limit if pct_limit is not None else 0.0
        else:
            delta_abs = round(c - b, 6)
            reason = (
                f"{metric} grew by +{delta_abs:g}{unit} "
                f"({b:g}{unit} -> {c:g}{unit}, absolute limit +{abs_limit:g}{unit})"
            )
            actual_val = delta_abs
            thresh_val = abs_limit if abs_limit is not None else 0.0
        decisions.append({
            "metric": metric,
            "status": "regressed",
            "reason": reason,
            "baseline": b,
            "candidate": c,
            "pct_change": round(pct, 2),
            "threshold_pct": pct_limit,
            "threshold_abs": abs_limit,
        })
        violations.append(
            GateViolation(
                code=code,
                metric=metric,
                severity="error",
                message=reason,
                actual=actual_val,
                threshold=thresh_val,
            )
        )
    else:
        decisions.append({
            "metric": metric,
            "status": "ok",
            "reason": f"{metric} changed by {pct:+.1f}% ({b:g}{unit} -> {c:g}{unit}).",
            "baseline": b,
            "candidate": c,
            "pct_change": round(pct, 2),
            "threshold_pct": pct_limit,
            "threshold_abs": abs_limit,
        })


def _compare_paired_trials(
    baseline_trials: tuple[TrialEvaluation, ...],
    candidate_trials: tuple[TrialEvaluation, ...],
) -> dict[str, Any]:
    base_map = {(t.case_id, t.trial): t.task_completed for t in baseline_trials}
    cand_map = {(t.case_id, t.trial): t.task_completed for t in candidate_trials}
    base_keys = set(base_map)
    cand_keys = set(cand_map)
    shared = sorted(base_keys & cand_keys)
    losses = sum(1 for k in shared if base_map[k] and not cand_map[k])
    recoveries = sum(1 for k in shared if not base_map[k] and cand_map[k])
    unchanged_pass = sum(1 for k in shared if base_map[k] and cand_map[k])
    unchanged_fail = sum(1 for k in shared if not base_map[k] and not cand_map[k])
    missing_in_cand = sorted(f"{cid}:{tr}" for cid, tr in (base_keys - cand_keys))
    extra_in_cand = sorted(f"{cid}:{tr}" for cid, tr in (cand_keys - base_keys))
    status = "mismatched_trials" if (missing_in_cand or extra_in_cand) else "paired"
    return {
        "metric": "paired_trials",
        "status": status,
        "shared_pairs": len(shared),
        "losses": losses,
        "recoveries": recoveries,
        "unchanged_pass": unchanged_pass,
        "unchanged_fail": unchanged_fail,
        "baseline_only": missing_in_cand,
        "candidate_only": extra_in_cand,
        "reason": (
            f"Paired {len(shared)} trial(s): {losses} loss(es), {recoveries} recovery(ies); "
            f"{len(missing_in_cand)} baseline-only, {len(extra_in_cand)} candidate-only."
        ),
    }


def evaluate_release_gate(
    candidate: AggregateMetrics,
    trials: tuple[TrialEvaluation, ...] = (),
    *,
    thresholds: GateThresholds | None = None,
    baseline: AggregateMetrics | None = None,
    baseline_trials: tuple[TrialEvaluation, ...] | None = None,
    baseline_tools: Any = None,
    candidate_tools: Any = None,
    calibration: CalibrationMetrics | None = None,
) -> GateReport:
    """Compare candidate metrics, baseline regressions, contracts, and judge calibration."""
    cfg = thresholds or GateThresholds()
    violations: list[GateViolation] = []
    deltas: dict[str, float] = {}
    decisions: list[dict[str, Any]] = []

    for code, metric_attr, thresh_attr in _QUALITY_FLOORS:
        raw_actual = getattr(candidate, metric_attr)
        raw_limit = getattr(cfg, thresh_attr)
        if not _is_finite_number(raw_limit):
            reason = f"{metric_attr} floor threshold is invalid/non-finite ({raw_limit!r})."
            decisions.append({"metric": metric_attr, "status": "missing_data", "reason": reason})
            violations.append(
                GateViolation(code=code, metric=metric_attr, severity="error", message=reason, actual="invalid_threshold", threshold=str(raw_limit))
            )
            continue
        limit = float(raw_limit)
        if not _is_finite_number(raw_actual):
            reason = f"{metric_attr} is missing or non-finite; cannot verify floor {limit:.3f}."
            decisions.append({
                "metric": metric_attr,
                "status": "missing_data",
                "reason": reason,
                "candidate": raw_actual,
                "threshold": limit,
            })
            violations.append(
                GateViolation(
                    code=code,
                    metric=metric_attr,
                    severity="error",
                    message=reason,
                    actual="missing",
                    threshold=limit,
                )
            )
            continue
        actual = float(raw_actual)
        if actual < limit:
            violations.append(
                GateViolation(
                    code=code,
                    metric=metric_attr,
                    severity="error",
                    message=f"{metric_attr} ({actual:.3f}) fell below floor {limit:.3f}",
                    actual=actual,
                    threshold=limit,
                )
            )

    if not _is_finite_number(candidate.p95_latency_ms) or not _is_finite_number(cfg.max_p95_latency_ms):
        reason = (
            f"p95_latency_ms ({candidate.p95_latency_ms!r}) or budget "
            f"({cfg.max_p95_latency_ms!r}) is missing or non-finite."
        )
        decisions.append({"metric": "p95_latency_ms_floor", "status": "missing_data", "reason": reason})
        violations.append(
            GateViolation(
                code="AEG008",
                metric="p95_latency_ms",
                severity="error",
                message=reason,
                actual="missing",
                threshold=str(cfg.max_p95_latency_ms),
            )
        )
    elif candidate.p95_latency_ms > cfg.max_p95_latency_ms:
        violations.append(
            GateViolation(
                code="AEG008",
                metric="p95_latency_ms",
                severity="error",
                message=(
                    f"p95 latency ({candidate.p95_latency_ms:.2f} ms) exceeded budget "
                    f"({cfg.max_p95_latency_ms:.2f} ms)"
                ),
                actual=candidate.p95_latency_ms,
                threshold=cfg.max_p95_latency_ms,
            )
        )

    if baseline is not None:
        base_ok = (
            baseline.successful_task_count
            if _is_finite_number(baseline.successful_task_count) and baseline.successful_task_count > 0
            else (
                round(float(baseline.task_completion_rate) * baseline.trial_count)
                if _is_finite_number(baseline.task_completion_rate) and baseline.trial_count > 0
                else 0
            )
        )
        cand_ok = (
            candidate.successful_task_count
            if _is_finite_number(candidate.successful_task_count) and candidate.successful_task_count > 0
            else (
                round(float(candidate.task_completion_rate) * candidate.trial_count)
                if _is_finite_number(candidate.task_completion_rate) and candidate.trial_count > 0
                else 0
            )
        )
        sig = two_proportion_significance(
            base_ok, baseline.trial_count, cand_ok, candidate.trial_count
        )
        deltas["completion_regression_z"] = float(sig["z_stat"])
        deltas["completion_regression_p_value"] = float(sig["p_value"])
        deltas["completion_significant_95"] = 1.0 if sig["significant_at_95"] else 0.0
        for _, metric_attr, _ in _QUALITY_FLOORS:
            cand_raw = getattr(candidate, metric_attr)
            base_raw = getattr(baseline, metric_attr)
            if not _is_finite_number(cand_raw) or not _is_finite_number(base_raw):
                continue
            cand_val = float(cand_raw)
            base_val = float(base_raw)
            delta = round(cand_val - base_val, 4)
            deltas[f"{metric_attr}_delta"] = delta
            if delta < -cfg.max_quality_drop:
                violations.append(
                    GateViolation(
                        code="AEG009",
                        metric=metric_attr,
                        severity="error",
                        message=(
                            f"{metric_attr} regressed by {delta:+.3f} "
                            f"(baseline {base_val:.3f} -> candidate {cand_val:.3f}, "
                            f"max drop {cfg.max_quality_drop:.3f})"
                        ),
                        actual=delta,
                        threshold=-cfg.max_quality_drop,
                    )
                )

        _evaluate_relative_metric(
            code="AEG010",
            metric="mean_tokens_per_trial",
            delta_key="token_increase_pct",
            base_val=baseline.mean_tokens_per_trial,
            cand_val=candidate.mean_tokens_per_trial,
            pct_limit=cfg.max_token_increase_pct,
            abs_limit=cfg.max_token_increase_abs,
            unit=" tok",
            fail_on_undefined=cfg.fail_on_undefined_baseline,
            deltas=deltas,
            violations=violations,
            decisions=decisions,
        )
        _evaluate_relative_metric(
            code="AEG011",
            metric="mean_cost_per_trial_usd",
            delta_key="cost_increase_pct",
            base_val=baseline.mean_cost_per_trial_usd,
            cand_val=candidate.mean_cost_per_trial_usd,
            pct_limit=cfg.max_cost_increase_pct,
            abs_limit=cfg.max_cost_increase_abs_usd,
            unit=" USD",
            fail_on_undefined=cfg.fail_on_undefined_baseline,
            deltas=deltas,
            violations=violations,
            decisions=decisions,
        )

        # Cost per successful task requires checking zero successful trials explicitly.
        if cfg.max_cost_per_success_increase_pct is None and cfg.max_cost_per_success_abs_usd is None:
            decisions.append({
                "metric": "cost_per_successful_task_usd",
                "status": "disabled",
                "reason": "Threshold policy disabled (None).",
                "baseline": baseline.cost_per_successful_task_usd,
                "candidate": candidate.cost_per_successful_task_usd,
                "pct_change": None,
            })
        elif candidate.trial_count > 0 and candidate.successful_task_count == 0 and candidate.task_completion_rate == 0.0:
            reason = (
                "cost_per_successful_task_usd is undefined because candidate completed "
                "0 successful trials."
            )
            decisions.append({
                "metric": "cost_per_successful_task_usd",
                "status": "no_successful_trials",
                "reason": reason,
                "baseline": baseline.cost_per_successful_task_usd,
                "candidate": candidate.cost_per_successful_task_usd,
                "pct_change": None,
            })
            if cfg.fail_on_undefined_baseline or candidate.total_cost_usd > 0:
                violations.append(
                    GateViolation(
                        code="AEG015",
                        metric="cost_per_successful_task_usd",
                        severity="error",
                        message=reason,
                        actual="0_successes",
                        threshold=">=1_success",
                    )
                )
        elif baseline.trial_count > 0 and baseline.successful_task_count == 0 and baseline.task_completion_rate == 0.0:
            reason = (
                "cost_per_successful_task_usd delta is undefined because baseline completed "
                "0 successful trials."
            )
            decisions.append({
                "metric": "cost_per_successful_task_usd",
                "status": "no_successful_trials",
                "reason": reason,
                "baseline": baseline.cost_per_successful_task_usd,
                "candidate": candidate.cost_per_successful_task_usd,
                "pct_change": None,
            })
            if cfg.fail_on_undefined_baseline:
                violations.append(
                    GateViolation(
                        code="AEG015",
                        metric="cost_per_successful_task_usd",
                        severity="error",
                        message=reason,
                        actual="0_baseline_successes",
                        threshold=">=1_success",
                    )
                )
        else:
            _evaluate_relative_metric(
                code="AEG015",
                metric="cost_per_successful_task_usd",
                delta_key="cost_per_success_increase_pct",
                base_val=baseline.cost_per_successful_task_usd,
                cand_val=candidate.cost_per_successful_task_usd,
                pct_limit=cfg.max_cost_per_success_increase_pct,
                abs_limit=cfg.max_cost_per_success_abs_usd,
                unit=" USD",
                fail_on_undefined=cfg.fail_on_undefined_baseline,
                deltas=deltas,
                violations=violations,
                decisions=decisions,
            )

        _evaluate_relative_metric(
            code="AEG012",
            metric="p95_latency_ms",
            delta_key="p95_latency_regression_pct",
            base_val=baseline.p95_latency_ms,
            cand_val=candidate.p95_latency_ms,
            pct_limit=cfg.max_latency_regression_pct,
            abs_limit=cfg.max_latency_increase_abs_ms,
            unit=" ms",
            fail_on_undefined=cfg.fail_on_undefined_baseline,
            deltas=deltas,
            violations=violations,
            decisions=decisions,
        )

    if baseline_trials is not None and trials:
        decisions.append(_compare_paired_trials(baseline_trials, trials))

    contract_changes: list[dict[str, Any]] = []
    if baseline_tools is not None and candidate_tools is not None:
        contract_changes = check_tool_contracts(baseline_tools, candidate_tools, direction="input")
        breaking_contracts = [c for c in contract_changes if c.get("severity") == "breaking"]
        decisions.append({
            "metric": "tool_contracts",
            "status": "regressed" if (cfg.fail_on_breaking_contracts and breaking_contracts) else "evaluated",
            "reason": f"Compared tool contracts ({len(breaking_contracts)} breaking change(s)).",
            "breaking_count": len(breaking_contracts),
        })
        if cfg.fail_on_breaking_contracts and breaking_contracts:
            violations.append(
                GateViolation(
                    code="AEG013",
                    metric="tool_contracts",
                    severity="error",
                    message=(
                        f"Detected {len(breaking_contracts)} breaking tool schema contract change(s): "
                        + "; ".join(
                            f"{c.get('code')} {c.get('tool_name')} ({c.get('json_path')})"
                            for c in breaking_contracts[:3]
                        )
                    ),
                    actual=len(breaking_contracts),
                    threshold=0,
                )
            )
    else:
        reason = "Tool schema comparison skipped because baseline_tools or candidate_tools is absent."
        decisions.append({
            "metric": "tool_contracts",
            "status": "absent",
            "reason": reason,
        })
        if cfg.require_tool_contracts:
            violations.append(
                GateViolation(
                    code="AEG013",
                    metric="tool_contracts",
                    severity="error",
                    message=reason,
                    actual="absent",
                    threshold="baseline_and_candidate_tools_required",
                )
            )

    if calibration is None:
        reason = "Judge calibration data is absent (distinct from a valid kappa score of 0.0)."
        decisions.append({
            "metric": "judge_cohens_kappa",
            "status": "absent",
            "reason": reason,
            "actual": None,
            "threshold": cfg.min_judge_kappa,
        })
        if cfg.require_calibration:
            violations.append(
                GateViolation(
                    code="AEG014",
                    metric="judge_cohens_kappa",
                    severity="error",
                    message=reason,
                    actual="absent",
                    threshold=cfg.min_judge_kappa,
                )
            )
    elif not _is_finite_number(calibration.cohens_kappa) or not _is_finite_number(cfg.min_judge_kappa):
        reason = "Judge calibration kappa or threshold is missing or non-finite."
        decisions.append({
            "metric": "judge_cohens_kappa",
            "status": "missing_data",
            "reason": reason,
            "actual": calibration.cohens_kappa,
            "threshold": cfg.min_judge_kappa,
        })
        violations.append(
            GateViolation(
                code="AEG014",
                metric="judge_cohens_kappa",
                severity="error",
                message=reason,
                actual="missing",
                threshold=str(cfg.min_judge_kappa),
            )
        )
    elif calibration.cohens_kappa < cfg.min_judge_kappa:
        msg = (
            f"Judge calibration kappa ({calibration.cohens_kappa:.3f}) below "
            f"required agreement floor ({cfg.min_judge_kappa:.3f})"
        )
        decisions.append({
            "metric": "judge_cohens_kappa",
            "status": "regressed",
            "reason": msg,
            "actual": calibration.cohens_kappa,
            "threshold": cfg.min_judge_kappa,
        })
        violations.append(
            GateViolation(
                code="AEG014",
                metric="judge_cohens_kappa",
                severity="error",
                message=msg,
                actual=calibration.cohens_kappa,
                threshold=cfg.min_judge_kappa,
            )
        )
    else:
        decisions.append({
            "metric": "judge_cohens_kappa",
            "status": "evaluated",
            "reason": (
                f"Judge calibration kappa ({calibration.cohens_kappa:.3f}) met floor "
                f"({cfg.min_judge_kappa:.3f})."
            ),
            "actual": calibration.cohens_kappa,
            "threshold": cfg.min_judge_kappa,
        })

    passed = not any(v.severity == "error" for v in violations)
    return GateReport(
        passed=passed,
        metrics=candidate,
        trials=trials,
        violations=tuple(violations),
        baseline_deltas=deltas,
        contract_changes=tuple(contract_changes),
        calibration=calibration,
        metric_decisions=tuple(decisions),
    )


def format_text_report(report: GateReport) -> str:
    """Format a concise terminal evaluation and release gate summary."""
    m = report.metrics
    status = "PASS" if report.passed else "BLOCKED"
    lines = [
        f"agent-eval-gate [{status}]: {m.dataset_name} v{m.dataset_version} "
        f"({m.case_count} cases, {m.trial_count} trials)",
        f"  Tool selection: {m.tool_selection_accuracy:.1%} | Args: {m.argument_correctness:.1%} | "
        f"Efficiency: {m.tool_call_efficiency:.1%}",
        f"  Retrieval recall: {m.retrieval_recall:.1%} (MRR {m.retrieval_mrr:.3f}) | "
        f"Groundedness: {m.groundedness_score:.1%}",
        f"  Task completion: {m.task_completion_rate:.1%} "
        f"(95% CI [{m.completion_ci_95_low:.1%}, {m.completion_ci_95_high:.1%}]) | "
        f"Reliability: {m.reliability_consistency:.1%}",
        f"  Cost: ${m.mean_cost_per_trial_usd:.5f}/trial | "
        f"Cost/success: ${m.cost_per_successful_task_usd:.5f} "
        f"(retry ${m.retry_cost_usd:.5f}, extra-tool ${m.unnecessary_tool_cost_usd:.5f}) | "
        f"Tokens: {m.mean_tokens_per_trial:.1f} | "
        f"Latency p50={m.p50_latency_ms:.1f} ms p95={m.p95_latency_ms:.1f} ms",
    ]
    if report.violations:
        lines.append("")
        lines.append("Gate violations:")
        for v in report.violations:
            lines.append(f"  [{v.severity.upper()}] {v.code}: {v.message}")
    notable = [
        d
        for d in report.metric_decisions
        if d.get("status")
        in ("undefined_zero_baseline", "zero_to_zero", "no_successful_trials", "absent", "disabled", "mismatched_trials")
    ]
    if notable:
        lines.append("")
        lines.append("Evaluation decisions:")
        for d in notable:
            lines.append(f"  [{d['status']}] {d['metric']}: {d['reason']}")
    return "\n".join(lines)


def _fmt_delta(deltas: dict[str, float], key: str, decisions: dict[str, dict[str, Any]], metric: str, *, pct: bool = False) -> str:
    if key in deltas:
        return f"{deltas[key]:+.1f}%" if pct else f"{deltas[key]:+.3f}"
    dec = decisions.get(metric)
    if dec is not None:
        status = dec.get("status")
        if status == "zero_to_zero":
            return "0 -> 0 (undef %)"
        if status == "undefined_zero_baseline":
            return "undefined (base=0)"
        if status == "no_successful_trials":
            return "undefined (0 successes)"
        if status == "disabled":
            return "disabled"
        if status == "missing_data":
            return "missing"
    return "N/A"


def format_markdown_report(report: GateReport) -> str:
    """Render a PR-ready Markdown regression gate report."""
    m = report.metrics
    dec_map = {str(d["metric"]): d for d in report.metric_decisions}
    badge = "PASS — Release Gate Met" if report.passed else "BLOCKED — Release Regression Detected"
    lines = [
        f"## Agent Eval Gate: {badge}",
        "",
        f"Dataset: `{m.dataset_name}` (`v{m.dataset_version}`) · {m.case_count} cases · {m.trial_count} trials",
        "",
        "| Metric | Value | Baseline Delta |",
        "|---|---|---|",
        f"| Tool Selection Accuracy | {m.tool_selection_accuracy:.1%} | {_fmt_delta(report.baseline_deltas, 'tool_selection_accuracy_delta', dec_map, 'tool_selection_accuracy')} |",
        f"| Argument Correctness | {m.argument_correctness:.1%} | {_fmt_delta(report.baseline_deltas, 'argument_correctness_delta', dec_map, 'argument_correctness')} |",
        f"| Retrieval Recall (MRR) | {m.retrieval_recall:.1%} ({m.retrieval_mrr:.3f}) | {_fmt_delta(report.baseline_deltas, 'retrieval_recall_delta', dec_map, 'retrieval_recall')} |",
        f"| Groundedness | {m.groundedness_score:.1%} | {_fmt_delta(report.baseline_deltas, 'groundedness_score_delta', dec_map, 'groundedness_score')} |",
        f"| Task Completion | {m.task_completion_rate:.1%} | {_fmt_delta(report.baseline_deltas, 'task_completion_rate_delta', dec_map, 'task_completion_rate')} |",
        f"| Tool Efficiency | {m.tool_call_efficiency:.1%} | {_fmt_delta(report.baseline_deltas, 'tool_call_efficiency_delta', dec_map, 'tool_call_efficiency')} |",
        f"| Reliability | {m.reliability_consistency:.1%} | {_fmt_delta(report.baseline_deltas, 'reliability_consistency_delta', dec_map, 'reliability_consistency')} |",
        f"| Mean Tokens / Trial | {m.mean_tokens_per_trial:.1f} | {_fmt_delta(report.baseline_deltas, 'token_increase_pct', dec_map, 'mean_tokens_per_trial', pct=True)} |",
        f"| Cost / Successful Task | ${m.cost_per_successful_task_usd:.5f} | {_fmt_delta(report.baseline_deltas, 'cost_per_success_increase_pct', dec_map, 'cost_per_successful_task_usd', pct=True)} |",
        f"| p95 Latency (ms) | {m.p95_latency_ms:.2f} | {_fmt_delta(report.baseline_deltas, 'p95_latency_regression_pct', dec_map, 'p95_latency_ms', pct=True)} |",
    ]
    if report.violations:
        lines.extend(["", "### Blocking Violations", ""])
        for v in report.violations:
            lines.append(f"- **{v.code}** (`{v.metric}`): {v.message}")
    if report.metric_decisions:
        notable = [
            d
            for d in report.metric_decisions
            if d.get("status")
            in ("undefined_zero_baseline", "zero_to_zero", "no_successful_trials", "absent", "disabled", "mismatched_trials")
        ]
        if notable:
            lines.extend(["", "### Decision Notes", ""])
            for d in notable:
                lines.append(f"- `{d['metric']}` (`{d['status']}`): {d['reason']}")
    return "\n".join(lines)


def format_github_annotations(report: GateReport) -> str:
    """Render GitHub Actions workflow command annotations for gate violations."""
    if not report.violations:
        return "agent-eval-gate: all release thresholds passed."
    return "\n".join(
        f"::{'error' if v.severity == 'error' else 'warning'}::{v.code} [{v.metric}]: {v.message}"
        for v in report.violations
    )

"""Baseline comparison, CI release gate evaluation, and regression reporting."""

from __future__ import annotations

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


def evaluate_release_gate(
    candidate: AggregateMetrics,
    trials: tuple[TrialEvaluation, ...] = (),
    *,
    thresholds: GateThresholds | None = None,
    baseline: AggregateMetrics | None = None,
    baseline_tools: Any = None,
    candidate_tools: Any = None,
    calibration: CalibrationMetrics | None = None,
) -> GateReport:
    """Compare candidate metrics, baseline regressions, contracts, and judge calibration."""
    cfg = thresholds or GateThresholds()
    violations: list[GateViolation] = []
    deltas: dict[str, float] = {}

    for code, metric_attr, thresh_attr in _QUALITY_FLOORS:
        actual = float(getattr(candidate, metric_attr))
        limit = float(getattr(cfg, thresh_attr))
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

    if candidate.p95_latency_ms > cfg.max_p95_latency_ms:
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
        base_ok = baseline.successful_task_count or round(baseline.task_completion_rate * baseline.trial_count)
        cand_ok = candidate.successful_task_count or round(candidate.task_completion_rate * candidate.trial_count)
        sig = two_proportion_significance(
            base_ok, baseline.trial_count, cand_ok, candidate.trial_count
        )
        deltas["completion_regression_z"] = float(sig["z_stat"])
        deltas["completion_regression_p_value"] = float(sig["p_value"])
        deltas["completion_significant_95"] = 1.0 if sig["significant_at_95"] else 0.0
        for _, metric_attr, _ in _QUALITY_FLOORS:
            cand_val = float(getattr(candidate, metric_attr))
            base_val = float(getattr(baseline, metric_attr))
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

        if baseline.mean_tokens_per_trial > 0:
            tok_pct = (
                (candidate.mean_tokens_per_trial - baseline.mean_tokens_per_trial)
                / baseline.mean_tokens_per_trial
            ) * 100.0
            deltas["token_increase_pct"] = round(tok_pct, 2)
            if tok_pct > cfg.max_token_increase_pct:
                violations.append(
                    GateViolation(
                        code="AEG010",
                        metric="mean_tokens_per_trial",
                        severity="error",
                        message=(
                            f"Token consumption grew by +{tok_pct:.1f}% "
                            f"({baseline.mean_tokens_per_trial:.1f} -> "
                            f"{candidate.mean_tokens_per_trial:.1f}, limit +{cfg.max_token_increase_pct:.1f}%)"
                        ),
                        actual=round(tok_pct, 2),
                        threshold=cfg.max_token_increase_pct,
                    )
                )

        if baseline.mean_cost_per_trial_usd > 0:
            cost_pct = (
                (candidate.mean_cost_per_trial_usd - baseline.mean_cost_per_trial_usd)
                / baseline.mean_cost_per_trial_usd
            ) * 100.0
            deltas["cost_increase_pct"] = round(cost_pct, 2)
            if cost_pct > cfg.max_cost_increase_pct:
                violations.append(
                    GateViolation(
                        code="AEG011",
                        metric="mean_cost_per_trial_usd",
                        severity="error",
                        message=(
                            f"Mean cost per trial grew by +{cost_pct:.1f}% "
                            f"(${baseline.mean_cost_per_trial_usd:.5f} -> "
                            f"${candidate.mean_cost_per_trial_usd:.5f}, "
                            f"limit +{cfg.max_cost_increase_pct:.1f}%)"
                        ),
                        actual=round(cost_pct, 2),
                        threshold=cfg.max_cost_increase_pct,
                    )
                )

        if (
            cfg.max_cost_per_success_increase_pct is not None
            and baseline.cost_per_successful_task_usd > 0
            and candidate.cost_per_successful_task_usd > 0
        ):
            cps_pct = (
                (candidate.cost_per_successful_task_usd - baseline.cost_per_successful_task_usd)
                / baseline.cost_per_successful_task_usd
            ) * 100.0
            deltas["cost_per_success_increase_pct"] = round(cps_pct, 2)
            if cps_pct > cfg.max_cost_per_success_increase_pct:
                violations.append(
                    GateViolation(
                        code="AEG015",
                        metric="cost_per_successful_task_usd",
                        severity="error",
                        message=(
                            f"Cost per successful task grew by +{cps_pct:.1f}% "
                            f"(${baseline.cost_per_successful_task_usd:.5f} -> "
                            f"${candidate.cost_per_successful_task_usd:.5f}, "
                            f"limit +{cfg.max_cost_per_success_increase_pct:.1f}%)"
                        ),
                        actual=round(cps_pct, 2),
                        threshold=cfg.max_cost_per_success_increase_pct,
                    )
                )

        if baseline.p95_latency_ms > 0:
            lat_pct = (
                (candidate.p95_latency_ms - baseline.p95_latency_ms)
                / baseline.p95_latency_ms
            ) * 100.0
            deltas["p95_latency_regression_pct"] = round(lat_pct, 2)
            if lat_pct > cfg.max_latency_regression_pct:
                violations.append(
                    GateViolation(
                        code="AEG012",
                        metric="p95_latency_ms",
                        severity="error",
                        message=(
                            f"p95 latency regressed by +{lat_pct:.1f}% "
                            f"({baseline.p95_latency_ms:.2f} ms -> {candidate.p95_latency_ms:.2f} ms, "
                            f"limit +{cfg.max_latency_regression_pct:.1f}%)"
                        ),
                        actual=round(lat_pct, 2),
                        threshold=cfg.max_latency_regression_pct,
                    )
                )

    contract_changes: list[dict[str, Any]] = []
    if baseline_tools is not None and candidate_tools is not None:
        contract_changes = check_tool_contracts(baseline_tools, candidate_tools, direction="input")
        breaking_contracts = [c for c in contract_changes if c.get("severity") == "breaking"]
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

    if calibration is not None and calibration.cohens_kappa < cfg.min_judge_kappa:
        violations.append(
            GateViolation(
                code="AEG014",
                metric="judge_cohens_kappa",
                severity="error",
                message=(
                    f"Judge calibration kappa ({calibration.cohens_kappa:.3f}) below "
                    f"required agreement floor ({cfg.min_judge_kappa:.3f})"
                ),
                actual=calibration.cohens_kappa,
                threshold=cfg.min_judge_kappa,
            )
        )

    passed = not any(v.severity == "error" for v in violations)
    return GateReport(
        passed=passed,
        metrics=candidate,
        trials=trials,
        violations=tuple(violations),
        baseline_deltas=deltas,
        contract_changes=tuple(contract_changes),
        calibration=calibration,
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
    return "\n".join(lines)


def format_markdown_report(report: GateReport) -> str:
    """Render a PR-ready Markdown regression gate report."""
    m = report.metrics
    badge = "PASS — Release Gate Met" if report.passed else "BLOCKED — Release Regression Detected"
    lines = [
        f"## Agent Eval Gate: {badge}",
        "",
        f"Dataset: `{m.dataset_name}` (`v{m.dataset_version}`) · {m.case_count} cases · {m.trial_count} trials",
        "",
        "| Metric | Value | Baseline Delta |",
        "|---|---|---|",
        f"| Tool Selection Accuracy | {m.tool_selection_accuracy:.1%} | {report.baseline_deltas.get('tool_selection_accuracy_delta', 0.0):+.3f} |",
        f"| Argument Correctness | {m.argument_correctness:.1%} | {report.baseline_deltas.get('argument_correctness_delta', 0.0):+.3f} |",
        f"| Retrieval Recall (MRR) | {m.retrieval_recall:.1%} ({m.retrieval_mrr:.3f}) | {report.baseline_deltas.get('retrieval_recall_delta', 0.0):+.3f} |",
        f"| Groundedness | {m.groundedness_score:.1%} | {report.baseline_deltas.get('groundedness_score_delta', 0.0):+.3f} |",
        f"| Task Completion | {m.task_completion_rate:.1%} | {report.baseline_deltas.get('task_completion_rate_delta', 0.0):+.3f} |",
        f"| Tool Efficiency | {m.tool_call_efficiency:.1%} | {report.baseline_deltas.get('tool_call_efficiency_delta', 0.0):+.3f} |",
        f"| Reliability | {m.reliability_consistency:.1%} | {report.baseline_deltas.get('reliability_consistency_delta', 0.0):+.3f} |",
        f"| Mean Tokens / Trial | {m.mean_tokens_per_trial:.1f} | {report.baseline_deltas.get('token_increase_pct', 0.0):+.1f}% |",
        f"| Cost / Successful Task | ${m.cost_per_successful_task_usd:.5f} | {report.baseline_deltas.get('cost_per_success_increase_pct', 0.0):+.1f}% |",
        f"| p95 Latency (ms) | {m.p95_latency_ms:.2f} | {report.baseline_deltas.get('p95_latency_regression_pct', 0.0):+.1f}% |",
    ]
    if report.violations:
        lines.extend(["", "### Blocking Violations", ""])
        for v in report.violations:
            lines.append(f"- **{v.code}** (`{v.metric}`): {v.message}")
    return "\n".join(lines)


def format_github_annotations(report: GateReport) -> str:
    """Render GitHub Actions workflow command annotations for gate violations."""
    if not report.violations:
        return "agent-eval-gate: all release thresholds passed."
    return "\n".join(
        f"::{'error' if v.severity == 'error' else 'warning'}::{v.code} [{v.metric}]: {v.message}"
        for v in report.violations
    )


def format_sarif_report(report: GateReport, *, artifact_uri: str = "traces.json") -> str:
    """Serialize gate violations as SARIF 2.1.0 JSON for GitHub Code Scanning."""
    import json

    from agent_eval_gate._version import __version__

    rules: dict[str, dict[str, object]] = {}
    results: list[dict[str, object]] = []
    level_by_severity = {"error": "error", "warning": "warning", "info": "note"}

    for v in report.violations:
        rules.setdefault(
            v.code,
            {
                "id": v.code,
                "shortDescription": {"text": v.metric.replace("_", " ").title()},
            },
        )
        results.append(
            {
                "ruleId": v.code,
                "level": level_by_severity.get(v.severity, "warning"),
                "message": {"text": v.message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": artifact_uri},
                        }
                    }
                ],
            }
        )

    payload = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "agent-eval-gate",
                        "version": __version__,
                        "informationUri": "https://github.com/anjalisrgi/agent-eval-gate",
                        "rules": list(rules.values()),
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(payload, indent=2)

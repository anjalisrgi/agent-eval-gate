"""Metrics aggregation, nearest-rank latency percentiles, and evaluation runner."""

from __future__ import annotations

import math
import statistics
from collections import Counter

from agent_eval_gate.adapters import AgentAdapter, ReplayAdapter
from agent_eval_gate.checks import (
    check_argument_correctness,
    check_retrieval_quality,
    check_task_completion,
    check_tool_call_efficiency,
    check_tool_selection,
    extract_tool_schemas,
)
from agent_eval_gate.judge import (
    GroundednessJudge,
    PropositionGroundednessJudge,
    wilson_interval,
)
from agent_eval_gate.models import AggregateMetrics, AgentTrace, EvalDataset, TrialEvaluation


def nearest_rank_percentile(values: list[float], percentile: float) -> float:
    """Compute nearest-rank percentile (0 < percentile <= 100) for non-empty values."""
    if not values:
        return 0.0
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((percentile / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def _evaluate_trial(
    case_obj,
    trace: AgentTrace,
    *,
    schemas_by_name: dict[str, dict],
    judge: GroundednessJudge,
    groundedness_threshold: float,
) -> TrialEvaluation:
    tool_sel, sel_notes = check_tool_selection(case_obj, trace)
    arg_score, arg_notes = check_argument_correctness(case_obj, trace, schemas_by_name)
    ret_recall, ret_mrr, ret_notes = check_retrieval_quality(case_obj, trace)
    efficiency, eff_notes = check_tool_call_efficiency(case_obj, trace)

    if case_obj.expected_doc_ids or trace.retrieved_docs:
        groundedness = judge.score(trace.answer, [d.text for d in trace.retrieved_docs])
    else:
        groundedness = 1.0 if trace.answer.strip() else 0.0

    completed, comp_notes = check_task_completion(case_obj, trace)
    if (case_obj.expected_doc_ids or trace.retrieved_docs) and groundedness < groundedness_threshold:
        completed = False
        comp_notes.append(
            f"Groundedness {groundedness:.2f} below threshold {groundedness_threshold:.2f}"
        )

    notes = tuple([*sel_notes, *arg_notes, *ret_notes, *eff_notes, *comp_notes])
    total_calls = len(trace.tool_calls)
    seen_calls: set[tuple[str, str]] = set()
    retries = 0
    for tc in trace.tool_calls:
        sig = (tc.name, repr(sorted(tc.arguments.items())))
        if not tc.succeeded or sig in seen_calls:
            retries += 1
        seen_calls.add(sig)

    max_allowed = (
        case_obj.max_tool_calls
        if case_obj.max_tool_calls is not None
        else max(len(case_obj.expected_tools), 1)
    )
    unnecessary = max(0, total_calls - max_allowed)
    per_call_cost = (trace.cost_usd / total_calls) if total_calls else 0.0
    retry_cost = round(retries * per_call_cost, 6)
    unnecessary_cost = round(max(0, unnecessary - retries) * per_call_cost, 6)

    return TrialEvaluation(
        case_id=case_obj.case_id,
        trial=trace.trial,
        tool_selection_score=tool_sel,
        argument_correctness=arg_score,
        retrieval_recall=ret_recall,
        retrieval_mrr=ret_mrr,
        groundedness_score=groundedness,
        task_completed=completed,
        tool_call_efficiency=efficiency,
        latency_ms=trace.latency_ms,
        total_tokens=trace.total_tokens,
        cost_usd=trace.cost_usd,
        notes=notes,
        retry_count=retries,
        unnecessary_tool_calls=unnecessary,
        retry_cost_usd=retry_cost,
        unnecessary_tool_cost_usd=unnecessary_cost,
    )


def _compute_reliability(
    trials_by_case: dict[str, list[tuple[TrialEvaluation, tuple[str, ...]]]],
) -> float:
    """Measure cross-trial stability of task completion and tool selection."""
    if not trials_by_case:
        return 0.0

    scores: list[float] = []
    for entries in trials_by_case.values():
        if len(entries) == 1:
            scores.append(1.0 if entries[0][0].task_completed else 0.0)
            continue
        outcomes = Counter(ev.task_completed for ev, _ in entries)
        outcome_agreement = outcomes.most_common(1)[0][1] / len(entries)
        tool_seqs = Counter(seq for _, seq in entries)
        tool_agreement = tool_seqs.most_common(1)[0][1] / len(entries)
        # Penalize flaky passes as well as unstable tool selection across trials.
        scores.append(0.7 * outcome_agreement + 0.3 * tool_agreement)
    return round(sum(scores) / len(scores), 4)


def evaluate_dataset(
    dataset: EvalDataset,
    adapter: AgentAdapter,
    *,
    trials: int | None = None,
    judge: GroundednessJudge | None = None,
    groundedness_threshold: float = 0.55,
) -> tuple[AggregateMetrics, tuple[TrialEvaluation, ...]]:
    """Run evaluation across all dataset cases and aggregate quality, cost, and latency."""
    active_judge = judge or PropositionGroundednessJudge()
    schemas_by_name = extract_tool_schemas(dataset.tool_schemas)

    trial_evals: list[TrialEvaluation] = []
    trials_by_case: dict[str, list[tuple[TrialEvaluation, tuple[str, ...]]]] = {}

    for case in dataset.cases:
        if trials is not None:
            case_traces = [adapter.run(case, trial=idx) for idx in range(trials)]
        elif isinstance(adapter, ReplayAdapter):
            recorded = adapter.trials_for(case.case_id)
            case_traces = recorded if recorded else [adapter.run(case, trial=0)]
        else:
            case_traces = [adapter.run(case, trial=0)]

        for trace in case_traces:
            ev = _evaluate_trial(
                case,
                trace,
                schemas_by_name=schemas_by_name,
                judge=active_judge,
                groundedness_threshold=groundedness_threshold,
            )
            trial_evals.append(ev)
            tool_seq = tuple(tc.name for tc in trace.tool_calls)
            trials_by_case.setdefault(case.case_id, []).append((ev, tool_seq))

    n = len(trial_evals)
    latencies = [t.latency_ms for t in trial_evals]
    total_tokens = sum(t.total_tokens for t in trial_evals)
    total_cost = sum(t.cost_usd for t in trial_evals)
    successful_cnt = sum(1 for t in trial_evals if t.task_completed)
    total_retry_cost = sum(t.retry_cost_usd for t in trial_evals)
    total_unnec_cost = sum(t.unnecessary_tool_cost_usd for t in trial_evals)
    cost_per_success = (total_cost / successful_cnt) if successful_cnt else total_cost
    ci_low, ci_high = wilson_interval(successful_cnt, n)

    agg = AggregateMetrics(
        dataset_name=dataset.name,
        dataset_version=dataset.version,
        case_count=len(dataset.cases),
        trial_count=n,
        tool_selection_accuracy=round(sum(t.tool_selection_score for t in trial_evals) / n, 4) if n else 0.0,
        argument_correctness=round(sum(t.argument_correctness for t in trial_evals) / n, 4) if n else 0.0,
        retrieval_recall=round(sum(t.retrieval_recall for t in trial_evals) / n, 4) if n else 0.0,
        retrieval_mrr=round(sum(t.retrieval_mrr for t in trial_evals) / n, 4) if n else 0.0,
        groundedness_score=round(sum(t.groundedness_score for t in trial_evals) / n, 4) if n else 0.0,
        task_completion_rate=round(successful_cnt / n, 4) if n else 0.0,
        tool_call_efficiency=round(sum(t.tool_call_efficiency for t in trial_evals) / n, 4) if n else 0.0,
        reliability_consistency=_compute_reliability(trials_by_case),
        total_tokens=total_tokens,
        mean_tokens_per_trial=round(total_tokens / n, 2) if n else 0.0,
        total_cost_usd=round(total_cost, 6),
        mean_cost_per_trial_usd=round(total_cost / n, 6) if n else 0.0,
        p50_latency_ms=round(statistics.median(latencies), 2) if latencies else 0.0,
        p95_latency_ms=round(nearest_rank_percentile(latencies, 95.0), 2) if latencies else 0.0,
        successful_task_count=successful_cnt,
        cost_per_successful_task_usd=round(cost_per_success, 6),
        retry_cost_usd=round(total_retry_cost, 6),
        unnecessary_tool_cost_usd=round(total_unnec_cost, 6),
        completion_ci_95_low=ci_low,
        completion_ci_95_high=ci_high,
    )
    return agg, tuple(trial_evals)


def estimate_model_migration_cost(
    traces: list[AgentTrace],
    *,
    source_input_per_1k: float,
    source_output_per_1k: float,
    target_input_per_1k: float,
    target_output_per_1k: float,
) -> dict[str, float]:
    """Compare token-weighted cost across model pricing tiers before migration."""
    in_tok = sum(t.input_tokens for t in traces)
    out_tok = sum(t.output_tokens for t in traces)
    src_cost = (in_tok / 1000.0) * source_input_per_1k + (out_tok / 1000.0) * source_output_per_1k
    dst_cost = (in_tok / 1000.0) * target_input_per_1k + (out_tok / 1000.0) * target_output_per_1k
    pct = ((dst_cost - src_cost) / src_cost * 100.0) if src_cost > 0 else 0.0
    return {
        "input_tokens": float(in_tok),
        "output_tokens": float(out_tok),
        "source_cost_usd": round(src_cost, 6),
        "target_cost_usd": round(dst_cost, 6),
        "cost_delta_pct": round(pct, 2),
    }


def two_proportion_significance(
    base_successes: int,
    base_total: int,
    cand_successes: int,
    cand_total: int,
) -> dict[str, float | bool]:
    """Compute two-proportion z-statistic and two-sided p-value for regression confidence."""
    if base_total <= 0 or cand_total <= 0:
        return {"z_stat": 0.0, "p_value": 1.0, "significant_at_95": False}
    p1 = base_successes / base_total
    p2 = cand_successes / cand_total
    pooled = (base_successes + cand_successes) / (base_total + cand_total)
    se = math.sqrt(max(pooled * (1.0 - pooled) * (1.0 / base_total + 1.0 / cand_total), 0.0))
    if se <= 1e-12:
        return {"z_stat": 0.0, "p_value": 1.0, "significant_at_95": False}
    z = (p2 - p1) / se
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "z_stat": round(z, 4),
        "p_value": round(p_val, 6),
        "significant_at_95": p_val < 0.05,
    }

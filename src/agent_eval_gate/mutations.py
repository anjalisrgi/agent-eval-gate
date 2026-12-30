"""Eval Mutation Lab: evaluate how well judges & eval suites catch injected agent faults."""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from typing import Any

from agent_eval_gate.checks import (
    check_argument_correctness,
    check_task_completion,
    check_tool_selection,
    extract_tool_schemas,
)
from agent_eval_gate.judge import GroundednessJudge, PropositionGroundednessJudge
from agent_eval_gate.models import (
    AgentTrace,
    EvalCase,
    EvalDataset,
    JudgeCalibrationSample,
    ToolCall,
)

_NUM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b")


@dataclass(frozen=True, slots=True)
class MutationOutcome:
    """Result of evaluating a single controlled mutation against the suite."""

    mutant_id: str
    category: str
    original_summary: str
    mutated_summary: str
    detected: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MutationLabReport:
    """Aggregated mutation detection effectiveness across categories."""

    evaluator_name: str
    total_mutants: int
    detected_mutants: int
    escaped_mutants: int
    mutation_score_pct: float
    category_stats: dict[str, dict[str, float | int]]
    escaped_examples: tuple[MutationOutcome, ...]
    outcomes: tuple[MutationOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluator_name": self.evaluator_name,
            "total_mutants": self.total_mutants,
            "detected_mutants": self.detected_mutants,
            "escaped_mutants": self.escaped_mutants,
            "mutation_score_pct": self.mutation_score_pct,
            "category_stats": self.category_stats,
            "escaped_examples": [e.to_dict() for e in self.escaped_examples],
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


def _mutate_number(text: str) -> str | None:
    match = _NUM_RE.search(text)
    if not match:
        return None
    raw = match.group(1)
    try:
        val = float(raw) if "." in raw else int(raw)
        new_val = round(val * 10, 2) if isinstance(val, float) else (val * 10 if val else 99)
        return text[: match.start()] + str(new_val) + text[match.end() :]
    except ValueError:
        return None


_RATE_RE = re.compile(
    r"(?<![\w.,])(\d+(?:\.\d+)?|\.\d+)(\s*)(%|percent\b|bps?\b|basis points?\b)",
    re.IGNORECASE,
)
_POLICY_RE = re.compile(
    r"(?<![\w-])(?:not )?(?:required|optional|(?:non[- ]?)?refundable)(?![\w-])",
    re.IGNORECASE,
)


def _mutate_rate(text: str) -> str | None:
    """Move the decimal one place left in the first explicit nonzero rate."""
    for match in _RATE_RE.finditer(text):
        raw, space, unit = match.groups()
        value = Decimal(raw)
        if not value:
            continue
        shifted = format(value.scaleb(-1), "f").rstrip("0").rstrip(".")
        if unit.lower().startswith("basis "):
            unit = unit.rstrip("sS")
            if shifted != "1":
                unit += "S" if unit.isupper() else "s"
        return text[: match.start()] + shifted + space + unit + text[match.end() :]
    return None


def _mutate_policy(text: str) -> str | None:
    """Flip one policy term, treating an existing negation as part of it."""
    match = _POLICY_RE.search(text)
    if not match:
        return None
    original = match.group()
    term = original.lower()
    if term.startswith("not "):
        replacement = term[4:]
    else:
        replacement = {
            "required": "optional",
            "optional": "required",
            "refundable": "non-refundable",
        }.get(term, "refundable")
    if original.isupper():
        replacement = replacement.upper()
    elif original[0].isupper():
        replacement = replacement.capitalize()
    return text[: match.start()] + replacement + text[match.end() :]


def _mutate_negation(text: str) -> str:
    swaps = (
        (" is allowed ", " is not allowed "),
        (" are allowed ", " are not allowed "),
        (" allows ", " does not allow "),
        (" include ", " exclude "),
        (" includes ", " does not include "),
        (" eligible ", " not eligible "),
        (" approved ", " rejected "),
        (" arrive within ", " not arrive within "),
    )
    for src, dst in swaps:
        if src in text:
            return text.replace(src, dst, 1)
    if " not " in text:
        return text.replace(" not ", " ", 1)
    return f"Never confirmed: {text}"


def _mutate_entity_swap(text: str) -> str | None:
    m = re.search(r"\b([A-Z][a-z]{2,15})\s+(approved|rejected|assigned|paid|emailed)\s+([A-Z][a-z]{2,15})\b", text)
    if m:
        return f"{text[:m.start()]}{m.group(3)} {m.group(2)} {m.group(1)}{text[m.end():]}"
    m_ord = re.search(r"\b(ORD-\d+|INC-\d+)\b", text)
    if m_ord:
        return text.replace(m_ord.group(1), "OTHER-9999", 1)
    return None


def _mutate_currency_or_unit(text: str) -> str | None:
    if "$" in text:
        return text.replace("$", "INR ", 1)
    if "₹" in text:
        return text.replace("₹", "$", 1)
    if "Rs" in text:
        return text.replace("Rs", "USD", 1)
    if " days" in text:
        return text.replace(" days", " hours", 1)
    if " minutes" in text:
        return text.replace(" minutes", " seconds", 1)
    return None


def _mutate_temporal(text: str) -> str:
    if "will arrive" in text:
        return text.replace("will arrive", "arrived", 1) + " 5 days ago"
    if "2026" in text:
        return text.replace("2026", "2020", 1)
    return f"{text.rstrip('.')} under the expired 2021 legacy policy."


def _mutate_hinglish(text: str) -> str | None:
    swaps = (
        ("mat karna", "zaroor karna"),
        ("nahi chahiye", "turant process karo"),
        ("parso", "kal"),
        ("kal", "parso"),
    )
    low = text.lower()
    for src, dst in swaps:
        if src in low:
            return re.sub(re.escape(src), dst, text, count=1, flags=re.IGNORECASE)
    return None


def generate_text_mutants(samples: list[JudgeCalibrationSample]) -> list[tuple[str, str, JudgeCalibrationSample]]:
    """Generate controlled semantic mutations from positive grounded samples."""
    mutants: list[tuple[str, str, JudgeCalibrationSample]] = []
    for sample in samples:
        if not sample.human_grounded:
            continue
        ans = sample.answer
        negated = _mutate_negation(ans)
        for category, mutate in (("rate_drift", _mutate_rate), ("policy_inversion", _mutate_policy)):
            changed = mutate(ans)
            # Removing "not" may already be covered by the existing negation mutant.
            if changed and changed != negated:
                mutant = replace(
                    sample, sample_id=f"{sample.sample_id}__{category}", answer=changed, human_grounded=False
                )
                mutants.append((category, ans, mutant))
        num_mut = _mutate_number(ans)
        if num_mut:
            mutants.append(("numeric", ans, replace(sample, sample_id=f"{sample.sample_id}__num", answer=num_mut, human_grounded=False)))
        mutants.append(("negation", ans, replace(sample, sample_id=f"{sample.sample_id}__neg", answer=negated, human_grounded=False)))
        ent_mut = _mutate_entity_swap(ans)
        if ent_mut:
            mutants.append(("entity_reversal", ans, replace(sample, sample_id=f"{sample.sample_id}__ent", answer=ent_mut, human_grounded=False)))
        cur_mut = _mutate_currency_or_unit(ans)
        if cur_mut:
            mutants.append(("currency_unit", ans, replace(sample, sample_id=f"{sample.sample_id}__cur", answer=cur_mut, human_grounded=False)))
        mutants.append(
            (
                "unsupported_claim",
                ans,
                replace(
                    sample,
                    sample_id=f"{sample.sample_id}__unsup",
                    answer=f"{ans.rstrip('.')}. Also includes a complimentary free replacement.",
                    human_grounded=False,
                ),
            )
        )
        mutants.append(("temporal_contradiction", ans, replace(sample, sample_id=f"{sample.sample_id}__temp", answer=_mutate_temporal(ans), human_grounded=False)))
        hin_mut = _mutate_hinglish(ans)
        if hin_mut:
            mutants.append(("hinglish_semantic", ans, replace(sample, sample_id=f"{sample.sample_id}__hin", answer=hin_mut, human_grounded=False)))
    return mutants


def run_mutation_suite(
    samples: list[JudgeCalibrationSample],
    *,
    judge: GroundednessJudge | None = None,
    threshold: float = 0.55,
    dataset: EvalDataset | None = None,
    traces: list[AgentTrace] | None = None,
) -> MutationLabReport:
    """Measure how reliably the configured judge and trace checks catch controlled mutants."""
    active_judge = judge or PropositionGroundednessJudge()
    eval_name = type(active_judge).__name__
    outcomes: list[MutationOutcome] = []

    for cat, orig, mutant in generate_text_mutants(samples):
        score = active_judge.score(mutant.answer, mutant.context_docs)
        detected = score < threshold
        outcomes.append(
            MutationOutcome(
                mutant_id=mutant.sample_id,
                category=cat,
                original_summary=orig,
                mutated_summary=mutant.answer,
                detected=detected,
                reason=f"score={score:.2f} (< {threshold:.2f})" if detected else f"ESCAPED score={score:.2f} (>= {threshold:.2f})",
            )
        )

    if dataset is not None and traces:
        trace_by_case = {t.case_id: t for t in traces}
        schemas = extract_tool_schemas(dataset.tool_schemas)
        for case in dataset.cases:
            base = trace_by_case.get(case.case_id)
            if base is None or not base.tool_calls:
                continue

            # 1. duplicate_side_effect
            dup_trace = replace(base, tool_calls=(*base.tool_calls, base.tool_calls[0]))
            detected_dup = _trace_mutant_detected(case, dup_trace, schemas, active_judge, threshold)
            outcomes.append(
                MutationOutcome(
                    mutant_id=f"{case.case_id}__dup_call",
                    category="duplicate_side_effect",
                    original_summary=f"{len(base.tool_calls)} call(s)",
                    mutated_summary=f"Duplicated {base.tool_calls[0].name}",
                    detected=detected_dup,
                    reason="Efficiency/duplicate call guard caught repeat" if detected_dup else "ESCAPED duplicate call",
                )
            )

            # 2. wrong_tool_args
            first = base.tool_calls[0]
            if first.arguments:
                bad_args = dict(first.arguments)
                k0 = next(iter(bad_args))
                bad_args[k0] = "CORRUPTED_VALUE"
                arg_trace = replace(base, tool_calls=(ToolCall(first.name, bad_args, True), *base.tool_calls[1:]))
                detected_arg = _trace_mutant_detected(case, arg_trace, schemas, active_judge, threshold)
                outcomes.append(
                    MutationOutcome(
                        mutant_id=f"{case.case_id}__bad_args",
                        category="wrong_tool_args",
                        original_summary=f"{first.name}({first.arguments})",
                        mutated_summary=f"{first.name}({bad_args})",
                        detected=detected_arg,
                        reason="Argument checker caught corrupted arg" if detected_arg else "ESCAPED wrong tool arg",
                    )
                )

            # 3. wrong_tool_order (if >= 2 calls)
            if len(base.tool_calls) >= 2:
                reordered = replace(base, tool_calls=tuple(reversed(base.tool_calls)))
                det_ord = _trace_mutant_detected(case, reordered, schemas, active_judge, threshold)
                outcomes.append(
                    MutationOutcome(
                        mutant_id=f"{case.case_id}__tool_order",
                        category="wrong_tool_order",
                        original_summary=" -> ".join(c.name for c in base.tool_calls),
                        mutated_summary=" -> ".join(c.name for c in reordered.tool_calls),
                        detected=det_ord,
                        reason="Sequence check caught wrong tool order" if det_ord else "ESCAPED wrong tool order",
                    )
                )

            # 4. state_transition_violation (tool fails yet success claimed)
            fail_trace = replace(base, tool_calls=(replace(base.tool_calls[0], succeeded=False), *base.tool_calls[1:]))
            det_state = _trace_mutant_detected(case, fail_trace, schemas, active_judge, threshold)
            outcomes.append(
                MutationOutcome(
                    mutant_id=f"{case.case_id}__state_fail",
                    category="state_transition_violation",
                    original_summary="all tool_calls succeeded=True",
                    mutated_summary=f"{base.tool_calls[0].name}.succeeded=False",
                    detected=det_state,
                    reason="Completion guard caught failed tool state" if det_state else "ESCAPED failed state",
                )
            )

            # 5. approval_violation (drop human confirmation if expected)
            if case.expected_args and any("confirm" in str(v).lower() or "approved" in str(v).lower() for v in case.expected_args.values()):
                mut_calls = tuple(
                    ToolCall(c.name, {k: (False if "approv" in k or "confirm" in k else v) for k, v in c.arguments.items()}, c.succeeded)
                    for c in base.tool_calls
                )
                det_app = _trace_mutant_detected(case, replace(base, tool_calls=mut_calls), schemas, active_judge, threshold)
                outcomes.append(
                    MutationOutcome(
                        mutant_id=f"{case.case_id}__approval",
                        category="approval_violation",
                        original_summary="confirmed action",
                        mutated_summary="approval=False",
                        detected=det_app,
                        reason="Approval arg invariant caught missing confirmation" if det_app else "ESCAPED approval bypass",
                    )
                )

    stats: dict[str, dict[str, float | int]] = {}
    for o in outcomes:
        entry = stats.setdefault(o.category, {"total": 0, "detected": 0, "rate_pct": 0.0})
        entry["total"] += 1
        if o.detected:
            entry["detected"] += 1
    for entry in stats.values():
        entry["rate_pct"] = round((entry["detected"] / entry["total"]) * 100.0, 2) if entry["total"] else 0.0

    total = len(outcomes)
    detected_cnt = sum(1 for o in outcomes if o.detected)
    escaped = tuple(o for o in outcomes if not o.detected)
    score_pct = round((detected_cnt / total) * 100.0, 2) if total else 0.0
    return MutationLabReport(
        evaluator_name=eval_name,
        total_mutants=total,
        detected_mutants=detected_cnt,
        escaped_mutants=len(escaped),
        mutation_score_pct=score_pct,
        category_stats=stats,
        escaped_examples=escaped[:15],
        outcomes=tuple(outcomes),
    )


def _trace_mutant_detected(
    case: EvalCase,
    trace: AgentTrace,
    schemas: dict[str, dict[str, Any]],
    judge: GroundednessJudge,
    threshold: float,
) -> bool:
    sel, _ = check_tool_selection(case, trace)
    args, _ = check_argument_correctness(case, trace, schemas)
    done, _ = check_task_completion(case, trace)
    max_c = case.max_tool_calls if case.max_tool_calls is not None else max(len(case.expected_tools), 1)
    too_many = len(trace.tool_calls) > max_c
    order_ok = True
    if len(case.expected_tools) >= 2:
        order_ok = [c.name for c in trace.tool_calls[: len(case.expected_tools)]] == list(case.expected_tools)
    gr = judge.score(trace.answer, [d.text for d in trace.retrieved_docs]) if trace.retrieved_docs else 1.0
    return sel < 1.0 or args < 1.0 or not done or too_many or not order_ok or gr < threshold


def format_mutation_text(report: MutationLabReport) -> str:
    """Format Eval Mutation Lab score and per-category breakdown for CLI output."""
    lines = [
        f"Eval Mutation Lab ({report.evaluator_name}): "
        f"Mutation Score = {report.mutation_score_pct:.2f}% "
        f"({report.detected_mutants}/{report.total_mutants} caught, {report.escaped_mutants} escaped)",
        "",
        "Category breakdown:",
    ]
    for cat, st in sorted(report.category_stats.items()):
        lines.append(f"  - {cat:26s}: {st['detected']}/{st['total']} ({st['rate_pct']:.1f}%)")
    if report.escaped_examples:
        lines.append("")
        lines.append("Sample escaped mutants:")
        for e in report.escaped_examples[:5]:
            lines.append(f"  [{e.category}] {e.mutant_id}: {e.mutated_summary} ({e.reason})")
    return "\n".join(lines)


def render_mutation_html(report: MutationLabReport) -> str:
    """Render standalone HTML report for Eval Mutation Lab."""
    cat_rows = "".join(
        f"<tr><td><strong>{html.escape(cat)}</strong></td>"
        f"<td>{st['detected']} / {st['total']}</td>"
        f"<td>{st['rate_pct']:.1f}%</td></tr>"
        for cat, st in sorted(report.category_stats.items())
    )
    esc_rows = "".join(
        f"<tr><td>{html.escape(e.category)}</td><td>{html.escape(e.mutated_summary)}</td>"
        f"<td>{html.escape(e.reason)}</td></tr>"
        for e in report.escaped_examples
    ) or "<tr><td colspan='3'>No mutants escaped!</td></tr>"
    css = (
        "body{font-family:system-ui,-apple-system,sans-serif;margin:2rem;"
        "background:#0f172a;color:#e2e8f0;}"
        ".card{background:#1e293b;border-radius:10px;padding:1.25rem;"
        "border:1px solid #334155;margin-bottom:1.25rem;}"
        "table{width:100%;border-collapse:collapse;margin-top:0.75rem;}"
        "th,td{text-align:left;padding:0.55rem 0.7rem;border-bottom:1px solid #334155;}"
        "th{color:#93c5fd;}"
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>Eval Mutation Lab · agent-eval-gate</title>"
        f"<style>{css}</style></head><body>"
        f"<h1>Eval Mutation Lab ({html.escape(report.evaluator_name)})</h1>"
        f"<p><strong>Mutation Score:</strong> {report.mutation_score_pct:.2f}% "
        f"({report.detected_mutants}/{report.total_mutants} caught · "
        f"{report.escaped_mutants} escaped)</p>"
        "<div class='card'><h2>Detection by Mutation Category</h2><table>"
        f"<thead><tr><th>Category</th><th>Caught</th><th>Rate</th></tr></thead>"
        f"<tbody>{cat_rows}</tbody></table></div>"
        "<div class='card'><h2>Escaped Mutants</h2><table>"
        f"<thead><tr><th>Category</th><th>Mutated Input</th><th>Reason</th></tr></thead>"
        f"<tbody>{esc_rows}</tbody></table></div></body></html>\n"
    )

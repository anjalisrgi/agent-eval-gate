"""RAG Evidence Inspector: sentence-level attribution, contradiction tagging, and HTML view."""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass
from typing import Any

from agent_eval_gate.judge import analyze_clause_against_docs
from agent_eval_gate.models import AgentTrace

_CLAIM_SPLIT_RE = re.compile(r"(?<!\d)[.!?]+(?!\d)|[\n;]+")


@dataclass(frozen=True, slots=True)
class EvidenceMapping:
    """Attribution result for a single sentence/claim in an agent answer."""

    claim_index: int
    claim_text: str
    status: str  # "Supported" | "Contradicted" | "Unsupported"
    score: float
    best_doc_id: str
    evidence_excerpt: str
    mismatch_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "mismatch_reasons": list(self.mismatch_reasons)}


@dataclass(frozen=True, slots=True)
class InspectionReport:
    """Claim-by-claim RAG evidence inspection summary for a trace."""

    case_id: str
    answer: str
    mappings: tuple[EvidenceMapping, ...]
    supported_count: int
    contradicted_count: int
    unsupported_count: int
    grounded_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "mappings": [m.to_dict() for m in self.mappings],
        }


def inspect_trace(
    trace: AgentTrace,
    *,
    support_threshold: float = 0.55,
) -> InspectionReport:
    """Map every sentence in ``trace.answer`` against ``trace.retrieved_docs``."""
    docs = [doc.text for doc in trace.retrieved_docs]
    doc_ids = [doc.doc_id for doc in trace.retrieved_docs]
    claims = [c.strip() for c in _CLAIM_SPLIT_RE.split(trace.answer) if c.strip()]

    mappings: list[EvidenceMapping] = []
    supported = contradicted = unsupported = 0

    for idx, claim in enumerate(claims, start=1):
        if not docs:
            status = "Unsupported"
            score, doc_id, excerpt, reasons = 0.0, "", "", ["No retrieved documents available"]
            unsupported += 1
        else:
            score, doc_id, excerpt, reasons = analyze_clause_against_docs(claim, docs, doc_ids)
            conflict_markers = (
                "Numerical attribution mismatch",
                "Entity role reversal",
                "Action polarity contradiction",
                "Negation / polarity conflict",
                "Temporal / policy-validity contradiction",
                "Currency mismatch",
                "Time-unit mismatch",
            )
            has_contradiction = any(any(m in r for m in conflict_markers) for r in reasons)
            if has_contradiction:
                status = "Contradicted"
                contradicted += 1
            elif score >= support_threshold:
                status = "Supported"
                supported += 1
            else:
                status = "Unsupported"
                if not reasons:
                    reasons = [f"Low proposition alignment score ({score:.2f} < {support_threshold:.2f})"]
                unsupported += 1

        mappings.append(
            EvidenceMapping(
                claim_index=idx,
                claim_text=claim,
                status=status,
                score=score,
                best_doc_id=doc_id,
                evidence_excerpt=excerpt,
                mismatch_reasons=tuple(reasons),
            )
        )

    total = len(mappings)
    ratio = round(supported / total, 4) if total else 0.0
    return InspectionReport(
        case_id=trace.case_id,
        answer=trace.answer,
        mappings=tuple(mappings),
        supported_count=supported,
        contradicted_count=contradicted,
        unsupported_count=unsupported,
        grounded_ratio=ratio,
    )


def format_inspector_text(reports: list[InspectionReport]) -> str:
    """Render terminal summary of RAG evidence inspections."""
    lines: list[str] = []
    for rep in reports:
        lines.append(
            f"Case {rep.case_id}: Supported={rep.supported_count} | "
            f"Contradicted={rep.contradicted_count} | Unsupported={rep.unsupported_count} "
            f"(ratio={rep.grounded_ratio:.0%})"
        )
        for m in rep.mappings:
            src = f"{m.best_doc_id}: {m.evidence_excerpt}" if m.evidence_excerpt else "No matching evidence"
            lines.append(f"  [{m.status.upper():12s}] {m.claim_text}")
            lines.append(f"                 Evidence -> {src}")
            for r in m.mismatch_reasons:
                lines.append(f"                 Reason   -> {r}")
    return "\n".join(lines)


def render_inspector_html(reports: list[InspectionReport]) -> str:
    """Render standalone HTML RAG Evidence Inspector dashboard."""
    sections: list[str] = []
    for rep in reports:
        rows: list[str] = []
        for m in rep.mappings:
            cls = (
                "ok"
                if m.status == "Supported"
                else ("bad" if m.status == "Contradicted" else "warn")
            )
            ev_html = (
                f"<strong>{html.escape(m.best_doc_id)}</strong>: {html.escape(m.evidence_excerpt)}"
                if m.evidence_excerpt
                else "<em>No matching evidence</em>"
            )
            reason_html = "; ".join(m.mismatch_reasons) if m.mismatch_reasons else "Grounded"
            rows.append(
                "<tr>"
                f"<td><span class='badge {cls}'>{html.escape(m.status)}</span></td>"
                f"<td>{html.escape(m.claim_text)}</td>"
                f"<td>{ev_html}</td>"
                f"<td>{html.escape(reason_html)}</td>"
                f"<td>{m.score:.2f}</td>"
                "</tr>"
            )
        sections.append(
            f"<section class='card'>"
            f"<h2>{html.escape(rep.case_id)} "
            f"<small>(Supported {rep.supported_count} · Contradicted {rep.contradicted_count} · "
            f"Unsupported {rep.unsupported_count})</small></h2>"
            "<table><thead><tr>"
            "<th>Result</th><th>AI-Generated Claim</th><th>Supporting / Matched Evidence</th>"
            "<th>Diagnostic</th><th>Score</th>"
            "</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></section>"
        )

    css = (
        "body{font-family:system-ui,-apple-system,sans-serif;margin:2rem;"
        "background:#0f172a;color:#e2e8f0;}"
        ".card{background:#1e293b;border-radius:10px;padding:1.25rem;"
        "border:1px solid #334155;margin-bottom:1.25rem;}"
        "table{width:100%;border-collapse:collapse;margin-top:0.75rem;}"
        "th,td{text-align:left;padding:0.55rem 0.7rem;border-bottom:1px solid #334155;"
        "vertical-align:top;}"
        "th{color:#93c5fd;}"
        ".badge{padding:0.15rem 0.55rem;border-radius:999px;font-weight:600;font-size:0.78rem;}"
        ".ok{background:#14532d;color:#86efac;}"
        ".warn{background:#78350f;color:#fde68a;}"
        ".bad{background:#7f1d1d;color:#fca5a5;}"
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>RAG Evidence Inspector · agent-eval-gate</title>"
        f"<style>{css}</style></head><body>"
        "<h1>RAG Evidence Inspector</h1>"
        f"{''.join(sections)}</body></html>\n"
    )

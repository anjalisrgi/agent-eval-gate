"""Dataset, trace, calibration, and threshold loaders for agent-eval-gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_eval_gate.models import (
    AgentTrace,
    EvalCase,
    EvalDataset,
    GateThresholds,
    JudgeCalibrationSample,
    RetrievedDoc,
    ToolCall,
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_dataset(path: Path) -> EvalDataset:
    """Load and validate a versioned JSON evaluation dataset."""
    raw = _read_json(path)
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list):
        raise ValueError(f"Invalid dataset file '{path}': expected object with 'cases' list.")

    cases: list[EvalCase] = []
    for item in raw["cases"]:
        if not isinstance(item, dict) or not item.get("case_id"):
            raise ValueError(f"Each dataset case in '{path}' must specify a non-empty 'case_id'.")
        cases.append(
            EvalCase(
                case_id=str(item["case_id"]),
                prompt=str(item.get("prompt", "")),
                expected_tools=tuple(str(t) for t in item.get("expected_tools", ())),
                expected_args={
                    str(k): dict(v)
                    for k, v in (item.get("expected_args") or {}).items()
                    if isinstance(v, dict)
                },
                expected_doc_ids=tuple(str(d) for d in item.get("expected_doc_ids", ())),
                required_claims=tuple(str(c) for c in item.get("required_claims", ())),
                forbidden_claims=tuple(str(c) for c in item.get("forbidden_claims", ())),
                min_tool_calls=int(item.get("min_tool_calls", 0)),
                max_tool_calls=(
                    int(item["max_tool_calls"])
                    if item.get("max_tool_calls") is not None
                    else None
                ),
                tags=tuple(str(t) for t in item.get("tags", ())),
            )
        )

    return EvalDataset(
        name=str(raw.get("name", path.stem)),
        version=str(raw.get("version", "1.0.0")),
        cases=tuple(cases),
        tool_schemas=tuple(raw.get("tool_schemas", ())),
    )


def load_traces(path: Path) -> list[AgentTrace]:
    """Load recorded agent execution traces from a JSON file."""
    raw = _read_json(path)
    items = raw.get("traces") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError(f"Invalid traces file '{path}': expected list or {{'traces': [...]}}.")

    traces: list[AgentTrace] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("case_id"):
            raise ValueError(f"Each trace in '{path}' must include 'case_id'.")
        tool_calls = tuple(
            ToolCall(
                name=str(tc.get("name", "")),
                arguments=dict(tc.get("arguments") or {}),
                succeeded=bool(tc.get("succeeded", True)),
            )
            for tc in item.get("tool_calls", ())
            if isinstance(tc, dict)
        )
        retrieved_docs = tuple(
            RetrievedDoc(
                doc_id=str(doc.get("doc_id", "")),
                text=str(doc.get("text", "")),
                score=float(doc.get("score", 1.0)),
            )
            for doc in item.get("retrieved_docs", ())
            if isinstance(doc, dict)
        )
        traces.append(
            AgentTrace(
                case_id=str(item["case_id"]),
                trial=int(item.get("trial", 0)),
                answer=str(item.get("answer", "")),
                tool_calls=tool_calls,
                retrieved_docs=retrieved_docs,
                latency_ms=float(item.get("latency_ms", 0.0)),
                input_tokens=int(item.get("input_tokens", 0)),
                output_tokens=int(item.get("output_tokens", 0)),
                cost_usd=float(item.get("cost_usd", 0.0)),
                error=item.get("error"),
            )
        )
    return traces


def load_calibration_samples(path: Path) -> list[JudgeCalibrationSample]:
    """Load human-labeled groundedness calibration samples."""
    raw = _read_json(path)
    items = raw.get("samples") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError(f"Invalid calibration file '{path}': expected list or {{'samples': [...]}}.")
    return [
        JudgeCalibrationSample(
            sample_id=str(item["sample_id"]),
            answer=str(item.get("answer", "")),
            context_docs=tuple(str(d) for d in item.get("context_docs", ())),
            human_grounded=bool(item["human_grounded"]),
        )
        for item in items
    ]


def load_thresholds(path: Path) -> GateThresholds:
    """Load release gate threshold overrides from JSON."""
    raw = _read_json(path)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid thresholds file '{path}': expected JSON object.")
    defaults = GateThresholds()
    kwargs = {k: raw[k] for k in raw if hasattr(defaults, k)}
    return GateThresholds(**kwargs)

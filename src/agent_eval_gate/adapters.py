"""Model and agent adapters for replaying traces or executing live callables/HTTP agents."""

from __future__ import annotations

import json
import time
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from typing import Any, Protocol

from agent_eval_gate.models import AgentTrace, EvalCase, RetrievedDoc, ToolCall


class AgentAdapter(Protocol):
    """Protocol implemented by trace replay, callable, and HTTP agent adapters."""

    def run(self, case: EvalCase, *, trial: int = 0) -> AgentTrace:
        """Execute or replay one evaluation trial for ``case``."""


class ReplayAdapter:
    """Deterministic adapter backed by pre-recorded execution traces."""

    def __init__(self, traces: list[AgentTrace]) -> None:
        self._by_case: dict[str, list[AgentTrace]] = defaultdict(list)
        for trace in traces:
            self._by_case[trace.case_id].append(trace)
        for case_traces in self._by_case.values():
            case_traces.sort(key=lambda t: t.trial)

    def trials_for(self, case_id: str) -> list[AgentTrace]:
        """Return all recorded trials for ``case_id``."""
        return list(self._by_case.get(case_id, ()))

    def run(self, case: EvalCase, *, trial: int = 0) -> AgentTrace:
        entries = self._by_case.get(case.case_id, [])
        for entry in entries:
            if entry.trial == trial:
                return entry
        if trial < len(entries):
            return entries[trial]
        return AgentTrace(
            case_id=case.case_id,
            trial=trial,
            error=f"Missing trace for case '{case.case_id}' trial {trial}.",
        )


class CallableAdapter:
    """Adapter wrapping an in-process Python agent/RAG function with latency timing."""

    def __init__(self, fn: Callable[[EvalCase, int], AgentTrace | dict[str, Any]]) -> None:
        self._fn = fn

    def run(self, case: EvalCase, *, trial: int = 0) -> AgentTrace:
        t0 = time.perf_counter()
        raw = self._fn(case, trial)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(raw, AgentTrace):
            return raw
        return _trace_from_dict(case.case_id, trial, raw, fallback_latency_ms=elapsed_ms)


class HTTPJSONAdapter:
    """Zero-dependency HTTP JSON adapter for external agent endpoints."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._url = endpoint_url
        self._headers = dict(headers or {})
        self._timeout = timeout_seconds

    def run(self, case: EvalCase, *, trial: int = 0) -> AgentTrace:
        payload = json.dumps(
            {"case_id": case.case_id, "trial": trial, "prompt": case.prompt}
        ).encode("utf-8")
        req = urllib.request.Request(
            self._url,
            data=payload,
            headers={"Content-Type": "application/json", **self._headers},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _trace_from_dict(case.case_id, trial, body, fallback_latency_ms=elapsed_ms)


def _trace_from_dict(
    case_id: str,
    trial: int,
    raw: dict[str, Any],
    *,
    fallback_latency_ms: float,
) -> AgentTrace:
    tool_calls = tuple(
        ToolCall(
            name=str(tc.get("name", "")),
            arguments=dict(tc.get("arguments") or {}),
            succeeded=bool(tc.get("succeeded", True)),
        )
        for tc in raw.get("tool_calls", ())
        if isinstance(tc, dict)
    )
    docs = tuple(
        RetrievedDoc(
            doc_id=str(doc.get("doc_id", "")),
            text=str(doc.get("text", "")),
            score=float(doc.get("score", 1.0)),
        )
        for doc in raw.get("retrieved_docs", ())
        if isinstance(doc, dict)
    )
    return AgentTrace(
        case_id=case_id,
        trial=trial,
        answer=str(raw.get("answer", "")),
        tool_calls=tool_calls,
        retrieved_docs=docs,
        latency_ms=float(raw.get("latency_ms", fallback_latency_ms)),
        input_tokens=int(raw.get("input_tokens", 0)),
        output_tokens=int(raw.get("output_tokens", 0)),
        cost_usd=float(raw.get("cost_usd", 0.0)),
        error=raw.get("error"),
    )

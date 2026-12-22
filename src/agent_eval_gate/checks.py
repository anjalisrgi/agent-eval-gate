"""Deterministic evaluation checks and toolschema-doctor contract integration."""

from __future__ import annotations

import json
import re
from typing import Any

from agent_eval_gate.models import AgentTrace, EvalCase

_TYPE_CHECKERS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "may",
        "of",
        "on",
        "or",
        "over",
        "that",
        "the",
        "their",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "was",
        "were",
        "will",
        "with",
        "would",
    }
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _value_matches_schema_type(value: Any, expected_type: str | list[str]) -> bool:
    if isinstance(expected_type, list):
        return any(_value_matches_schema_type(value, t) for t in expected_type)
    checker = _TYPE_CHECKERS.get(expected_type)
    return checker(value) if checker is not None else True


def validate_arguments_against_schema(
    args: dict[str, Any],
    schema: dict[str, Any],
) -> list[str]:
    """Validate tool call arguments against a JSON Schema object."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return errors

    required = schema.get("required") or []
    for req_key in required:
        if req_key not in args:
            errors.append(f"Missing required argument '{req_key}'")

    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    if schema.get("additionalProperties") is False:
        for key in args:
            if key not in props:
                errors.append(f"Unexpected argument '{key}' (additionalProperties: false)")

    for key, val in args.items():
        prop_schema = props.get(key)
        if not isinstance(prop_schema, dict):
            continue
        expected_type = prop_schema.get("type")
        if expected_type is not None and not _value_matches_schema_type(val, expected_type):
            errors.append(
                f"Argument '{key}' has type {type(val).__name__}, expected {expected_type!r}"
            )
        enum_vals = prop_schema.get("enum")
        if isinstance(enum_vals, list) and val not in enum_vals:
            errors.append(f"Argument '{key}'={val!r} not in allowed enum {enum_vals!r}")

    return errors


def extract_tool_schemas(raw_tools: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index tool parameter schemas by tool name across MCP/OpenAI/Claude/Gemini shapes."""
    by_name: dict[str, dict[str, Any]] = {}
    for entry in raw_tools:
        if not isinstance(entry, dict):
            continue
        if entry.get("type") == "function" and isinstance(entry.get("function"), dict):
            fn = entry["function"]
            name = str(fn.get("name", ""))
            schema = fn.get("parameters")
        else:
            name = str(entry.get("name", ""))
            schema = (
                entry.get("inputSchema")
                or entry.get("input_schema")
                or entry.get("parameters")
            )
        if name and isinstance(schema, dict):
            by_name[name] = schema
    return by_name


def check_tool_selection(case: EvalCase, trace: AgentTrace) -> tuple[float, list[str]]:
    """Score whether the agent called the expected tool(s)."""
    actual_names = [tc.name for tc in trace.tool_calls]
    if not case.expected_tools:
        return (1.0, []) if not actual_names else (0.5, ["Called tools when none expected"])

    expected_set = set(case.expected_tools)
    actual_set = set(actual_names)
    hits = len(expected_set & actual_set)
    union = len(expected_set | actual_set)
    score = hits / union if union else 1.0
    notes: list[str] = []
    missing = [t for t in case.expected_tools if t not in actual_set]
    extra = [t for t in actual_names if t not in expected_set]
    if missing:
        notes.append(f"Missing expected tool(s): {', '.join(missing)}")
    if extra:
        notes.append(f"Unexpected tool(s) called: {', '.join(extra)}")
    return round(score, 4), notes


def check_argument_correctness(
    case: EvalCase,
    trace: AgentTrace,
    schemas_by_name: dict[str, dict[str, Any]],
) -> tuple[float, list[str]]:
    """Score schema validity and golden argument match across all tool calls."""
    if not trace.tool_calls:
        if not case.expected_tools and not case.expected_args:
            return 1.0, []
        return 0.0, ["No tool calls recorded to validate arguments"]

    notes: list[str] = []
    scores: list[float] = []
    calls_by_name: dict[str, list[dict[str, Any]]] = {}
    for tc in trace.tool_calls:
        calls_by_name.setdefault(tc.name, []).append(tc.arguments)
        schema = schemas_by_name.get(tc.name)
        schema_errs = validate_arguments_against_schema(tc.arguments, schema) if schema else []
        if schema_errs:
            notes.extend(f"{tc.name}: {err}" for err in schema_errs)
            scores.append(0.0)
        else:
            scores.append(1.0)

    for tool_name, expected_kv in case.expected_args.items():
        observed_list = calls_by_name.get(tool_name, [])
        if not observed_list:
            notes.append(f"Missing tool '{tool_name}' for argument check")
            scores.append(0.0)
            continue
        best_match = 0.0
        for observed in observed_list:
            if not expected_kv:
                best_match = 1.0
                break
            matched = sum(1 for k, v in expected_kv.items() if observed.get(k) == v)
            best_match = max(best_match, matched / len(expected_kv))
        if best_match < 1.0:
            notes.append(
                f"Tool '{tool_name}' arguments did not fully match expected subset {expected_kv!r}"
            )
        scores.append(best_match)

    return round(sum(scores) / len(scores), 4) if scores else 1.0, notes


def check_retrieval_quality(case: EvalCase, trace: AgentTrace) -> tuple[float, float, list[str]]:
    """Compute retrieval recall and Mean Reciprocal Rank (MRR) against expected doc IDs."""
    if not case.expected_doc_ids:
        return 1.0, 1.0, []
    retrieved_ids = [doc.doc_id for doc in trace.retrieved_docs]
    if not retrieved_ids:
        return 0.0, 0.0, ["No documents retrieved"]

    expected_set = set(case.expected_doc_ids)
    hits = len(expected_set & set(retrieved_ids))
    recall = hits / len(expected_set)

    rr = 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in expected_set:
            rr = 1.0 / rank
            break

    notes: list[str] = []
    missing = [d for d in case.expected_doc_ids if d not in retrieved_ids]
    if missing:
        notes.append(f"Missed expected doc(s): {', '.join(missing)}")
    return round(recall, 4), round(rr, 4), notes


def check_tool_call_efficiency(case: EvalCase, trace: AgentTrace) -> tuple[float, list[str]]:
    """Penalize redundant or excessive tool invocations relative to budget."""
    actual_count = len(trace.tool_calls)
    expected_count = len(case.expected_tools)
    max_calls = case.max_tool_calls if case.max_tool_calls is not None else max(expected_count, 1)

    if actual_count == 0 and expected_count == 0:
        return 1.0, []
    if actual_count < case.min_tool_calls:
        return round(actual_count / max(case.min_tool_calls, 1), 4), [
            f"Made {actual_count} tool calls below min_tool_calls={case.min_tool_calls}"
        ]
    if actual_count <= max_calls:
        return 1.0, []
    efficiency = max_calls / actual_count
    return round(efficiency, 4), [
        f"Made {actual_count} tool calls exceeding optimal budget {max_calls}"
    ]


def check_task_completion(case: EvalCase, trace: AgentTrace) -> tuple[bool, list[str]]:
    """Verify execution succeeded, answer is present, and required/forbidden claims hold."""
    notes: list[str] = []
    if trace.error:
        notes.append(f"Trace error: {trace.error}")
        return False, notes
    if any(not tc.succeeded for tc in trace.tool_calls):
        failed = [tc.name for tc in trace.tool_calls if not tc.succeeded]
        notes.append(f"Tool call failure(s): {', '.join(failed)}")
        return False, notes

    norm_answer = _normalize_text(trace.answer)
    if not norm_answer:
        notes.append("Empty agent answer")
        return False, notes

    for claim in case.required_claims:
        if _normalize_text(claim) not in norm_answer:
            notes.append(f"Missing required claim: {claim!r}")
    for forbidden in case.forbidden_claims:
        if _normalize_text(forbidden) in norm_answer:
            notes.append(f"Answer included forbidden claim: {forbidden!r}")

    return len(notes) == 0, notes


def check_tool_contracts(
    baseline_raw: Any,
    candidate_raw: Any,
    *,
    direction: str = "input",
) -> list[dict[str, Any]]:
    """Compare baseline vs candidate tool schemas using toolschema-doctor when available."""
    try:
        from toolschema_doctor import diff_tools, load_tools_from_data
    except ImportError:
        return _fallback_contract_diff(baseline_raw, candidate_raw)

    base_tools, base_diags = load_tools_from_data(baseline_raw, source="baseline_tools.json")
    cand_tools, cand_diags = load_tools_from_data(candidate_raw, source="candidate_tools.json")
    if base_diags or cand_diags:
        return [
            {
                "code": d.code,
                "severity": "breaking" if d.severity == "error" else d.severity,
                "tool_name": d.tool_name,
                "json_path": d.json_path,
                "message": d.message,
            }
            for d in (*base_diags, *cand_diags)
        ]
    report = diff_tools(base_tools, cand_tools, direction=direction)  # type: ignore[arg-type]
    return [c.to_dict() for c in report.changes]


def _unwrap_tool_list(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict):
        for key in ("tools", "functionDeclarations"):
            if isinstance(raw.get(key), list):
                return [x for x in raw[key] if isinstance(x, dict)]
        if isinstance(raw.get("result"), dict) and isinstance(raw["result"].get("tools"), list):
            return [x for x in raw["result"]["tools"] if isinstance(x, dict)]
    return []


def _fallback_contract_diff(baseline_raw: Any, candidate_raw: Any) -> list[dict[str, Any]]:
    """Minimal fallback contract checker when toolschema-doctor is not installed."""
    base_map = extract_tool_schemas(_unwrap_tool_list(baseline_raw))
    cand_map = extract_tool_schemas(_unwrap_tool_list(candidate_raw))
    changes: list[dict[str, Any]] = []
    for name, old_schema in sorted(base_map.items()):
        if name not in cand_map:
            changes.append(
                {
                    "code": "TSD101",
                    "severity": "breaking",
                    "tool_name": name,
                    "json_path": "$",
                    "message": f"Tool '{name}' was removed",
                }
            )
            continue
        new_schema = cand_map[name]
        old_props = old_schema.get("properties") or {}
        new_props = new_schema.get("properties") or {}
        old_req = set(old_schema.get("required") or [])
        new_req = set(new_schema.get("required") or [])
        for prop in sorted(old_props):
            if prop not in new_props:
                changes.append(
                    {
                        "code": "TSD102",
                        "severity": "breaking",
                        "tool_name": name,
                        "json_path": f"$.properties.{prop}",
                        "message": f"Removed property '{prop}'",
                    }
                )
            elif prop not in old_req and prop in new_req:
                changes.append(
                    {
                        "code": "TSD103",
                        "severity": "breaking",
                        "tool_name": name,
                        "json_path": "$.required",
                        "message": f"Optional property '{prop}' became required",
                    }
                )
        for prop in sorted(new_props):
            if prop not in old_props and prop in new_req:
                changes.append(
                    {
                        "code": "TSD103",
                        "severity": "breaking",
                        "tool_name": name,
                        "json_path": f"$.properties.{prop}",
                        "message": f"Added new required property '{prop}'",
                    }
                )
        if json.dumps(old_schema, sort_keys=True) != json.dumps(new_schema, sort_keys=True) and not changes:
            changes.append(
                {
                    "code": "TSD109",
                    "severity": "info",
                    "tool_name": name,
                    "json_path": "$",
                    "message": f"Schema updated for '{name}'",
                }
            )
    return changes


def _stem_token(tok: str) -> str:
    """Apply lightweight suffix normalization for English inflections."""
    if len(tok) <= 4 or any(ch.isdigit() for ch in tok):
        return tok
    for suffix in ("ing", "ies", "ied", "ed", "es", "s", "ly"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            if suffix in ("ies", "ied"):
                return tok[: -len(suffix)] + "y"
            return tok[: -len(suffix)]
    return tok


def tokenize_content(text: str) -> set[str]:
    """Extract normalized non-stopword alphanumeric tokens from prose."""
    return {
        _stem_token(tok)
        for tok in re.findall(r"[a-z0-9_.%-]+", text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }

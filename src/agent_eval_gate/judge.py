"""Groundedness scoring, proposition alignment, and human-calibrated judge comparison."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from typing import Protocol

from agent_eval_gate.checks import tokenize_content
from agent_eval_gate.models import (
    CalibrationMetrics,
    JudgeCalibrationSample,
    JudgeComparisonResult,
    JudgeDisagreement,
    JudgeSampleDecision,
)

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?")
_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|cannot|can't|won't|without|none|prohibited|forbidden|"
    r"ineligible|disallowed|nahi|mat|mana)\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"(?<!\d)[.!?]+(?!\d)|[\n;]+")
_CURRENCY_RE = re.compile(r"(?:\$|₹|\b(?:usd|inr|rs|eur|gbp|rupees|dollars)\b)", re.IGNORECASE)
_TIME_UNIT_RE = re.compile(r"\b(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b", re.IGNORECASE)
_EXPIRED_RE = re.compile(
    r"\b(?:expired|deprecated|superseded|legacy|outdated|no longer|"
    r"discontinued|archived|prior to|previously|arrived\s+\d+\s+\w+\s+ago)\b",
    re.IGNORECASE,
)
_FUTURE_RE = re.compile(
    r"\b(?:will arrive|expected to|upcoming|effective next|current policy|active policy)\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(19\d\d|20\d\d)\b")
_ABSTENTION_RE = re.compile(
    r"\b(?:cannot confirm|cannot determine|cannot verify|cannot answer|"
    r"not enough information|insufficient information|insufficient context|"
    r"not specified in|not mentioned in|no information available|does not specify|"
    r"do not have information|unable to verify)\b",
    re.IGNORECASE,
)

_VERB_GROUPS: dict[str, str] = {
    "approve": "approve",
    "approves": "approve",
    "approved": "approve",
    "reject": "reject",
    "rejects": "reject",
    "rejected": "reject",
    "deny": "reject",
    "denies": "reject",
    "denied": "reject",
    "assign": "assign",
    "assigns": "assign",
    "assigned": "assign",
    "refund": "refund",
    "refunds": "refund",
    "refunded": "refund",
    "pay": "pay",
    "pays": "pay",
    "paid": "pay",
    "reimburse": "pay",
    "reimburses": "pay",
    "reimbursed": "pay",
    "block": "block",
    "blocks": "block",
    "blocked": "block",
    "replace": "replace",
    "replaces": "replace",
    "replaced": "replace",
    "supersede": "replace",
    "supersedes": "replace",
    "superseded": "replace",
    "manage": "manage",
    "manages": "manage",
    "managed": "manage",
    "own": "own",
    "owns": "own",
    "owned": "own",
    "send": "send",
    "sends": "send",
    "sent": "send",
    "escalate": "escalate",
    "escalates": "escalate",
    "escalated": "escalate",
}

_ACTIVE_SVO_RE = re.compile(
    r"\b(?P<subj>[A-Z][a-zA-Z0-9_-]{1,30}|[a-z]+-\d+)\s+"
    r"(?P<verb>" + "|".join(sorted(_VERB_GROUPS)) + r")\s+"
    r"(?:the\s+|to\s+|for\s+)?"
    r"(?P<obj>[A-Z][a-zA-Z0-9_-]{1,30}|[a-z]+-\d+)",
)
_PASSIVE_SVO_RE = re.compile(
    r"\b(?P<obj>[A-Z][a-zA-Z0-9_-]{1,30}|[a-z]+-\d+)(?:'s\s+\w+)?\s+"
    r"(?:was|were|is|are|got)\s+"
    r"(?P<verb>" + "|".join(sorted(_VERB_GROUPS)) + r")\s+by\s+"
    r"(?P<subj>[A-Z][a-zA-Z0-9_-]{1,30}|[a-z]+-\d+)",
)


class GroundednessJudge(Protocol):
    """Protocol for deterministic or model-based groundedness judges."""

    def score(self, answer: str, context_docs: tuple[str, ...] | list[str]) -> float:
        """Return groundedness score in ``[0.0, 1.0]``."""


class HeuristicGroundednessJudge:
    """Lexical bag-of-context baseline judge for comparison and lightweight checks."""

    def score(self, answer: str, context_docs: tuple[str, ...] | list[str]) -> float:
        if not answer.strip() or not context_docs:
            return 0.0

        context_text = "\n".join(context_docs)
        context_tokens = tokenize_content(context_text)
        context_numbers = set(_NUMBER_RE.findall(context_text))
        context_has_neg = bool(_NEGATION_RE.search(context_text))

        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(answer) if c.strip()]
        if not clauses:
            return 0.0

        clause_scores: list[float] = []
        for clause in clauses:
            tokens = tokenize_content(clause)
            if not tokens:
                continue
            overlap = len(tokens & context_tokens) / len(tokens)
            clause_numbers = set(_NUMBER_RE.findall(clause))
            if clause_numbers and not clause_numbers.issubset(context_numbers):
                overlap *= 0.25
            if bool(_NEGATION_RE.search(clause)) != context_has_neg and overlap > 0.3:
                overlap *= 0.4
            clause_scores.append(min(1.0, overlap))

        if not clause_scores:
            return 0.0
        return round(sum(clause_scores) / len(clause_scores), 4)


_OPPOSITE_VERBS: dict[str, str] = {
    "approve": "reject",
    "reject": "approve",
    "allow": "forbid",
    "forbid": "allow",
}


def _normalize_time_unit(raw: str) -> str:
    return raw.lower().rstrip("s")


def _normalize_currency(raw: str) -> str:
    low = raw.lower()
    if low in ("$", "usd", "dollars"):
        return "USD"
    if low in ("₹", "inr", "rs", "rupees"):
        return "INR"
    return low.upper()


def _extract_svo_relations(sentence: str) -> list[tuple[str, str, str]]:
    rels: list[tuple[str, str, str]] = []
    for match in _ACTIVE_SVO_RE.finditer(sentence):
        verb = _VERB_GROUPS[match.group("verb").lower()]
        rels.append((match.group("subj").lower(), verb, match.group("obj").lower()))
    for match in _PASSIVE_SVO_RE.finditer(sentence):
        verb = _VERB_GROUPS[match.group("verb").lower()]
        rels.append((match.group("subj").lower(), verb, match.group("obj").lower()))
    return rels


def analyze_clause_against_docs(
    clause: str,
    context_docs: tuple[str, ...] | list[str],
    doc_ids: tuple[str, ...] | list[str] | None = None,
) -> tuple[float, str, str, list[str]]:
    """Evaluate a single answer clause against individual context sentences."""
    if _ABSTENTION_RE.search(clause) and not _NUMBER_RE.search(clause):
        return 0.90, (doc_ids[0] if doc_ids else "context"), clause.strip(), []

    tokens = tokenize_content(clause)
    if not tokens:
        return 1.0, "", "", []

    clause_nums = set(_NUMBER_RE.findall(clause))
    clause_currencies = {_normalize_currency(c) for c in _CURRENCY_RE.findall(clause)}
    clause_neg = bool(_NEGATION_RE.search(clause))
    clause_expired = bool(_EXPIRED_RE.search(clause))
    clause_future = bool(_FUTURE_RE.search(clause))
    clause_years = set(_YEAR_RE.findall(clause))
    clause_rels = _extract_svo_relations(clause)
    clause_non_num_tokens = {t for t in tokens if not re.fullmatch(r"\d+(?:\.\d+)?", t)}

    best_sent = ""
    best_doc_id = ""
    best_topic_score = -1.0

    for idx, doc_text in enumerate(context_docs):
        did = doc_ids[idx] if doc_ids and idx < len(doc_ids) else f"doc-{idx + 1}"
        for raw_sent in _CLAUSE_SPLIT_RE.split(doc_text):
            sent = raw_sent.strip()
            if not sent:
                continue
            sent_tokens = tokenize_content(sent)
            if not sent_tokens:
                continue
            sent_non_num = {t for t in sent_tokens if not re.fullmatch(r"\d+(?:\.\d+)?", t)}
            base_denom = max(len(clause_non_num_tokens), len(tokens), 1)
            topic_overlap = len(clause_non_num_tokens & sent_non_num) / base_denom
            if topic_overlap > best_topic_score:
                best_topic_score = topic_overlap
                best_sent = sent
                best_doc_id = did

    if not best_sent or best_topic_score <= 0.0:
        return 0.0, best_doc_id, best_sent, ["No topical evidence found in retrieved context"]

    best_tokens = tokenize_content(best_sent)
    score = len(tokens & best_tokens) / max(len(tokens), 1)
    reasons: list[str] = []

    best_nums = set(_NUMBER_RE.findall(best_sent))
    if clause_nums and not clause_nums.issubset(best_nums):
        missing_nums = sorted(clause_nums - best_nums)
        score *= 0.15
        reasons.append(
            f"Numerical attribution mismatch: claim states {missing_nums} "
            f"but matched sentence has {sorted(best_nums) or 'none'}"
        )

    best_currencies = {_normalize_currency(c) for c in _CURRENCY_RE.findall(best_sent)}
    if clause_currencies and best_currencies and clause_currencies != best_currencies:
        score *= 0.25
        reasons.append(
            f"Currency mismatch: claim uses {sorted(clause_currencies)} vs {sorted(best_currencies)}"
        )

    clause_units = {_normalize_time_unit(u) for u in _TIME_UNIT_RE.findall(clause)}
    best_units = {_normalize_time_unit(u) for u in _TIME_UNIT_RE.findall(best_sent)}
    if clause_units and best_units and clause_units != best_units:
        score *= 0.25
        reasons.append(
            f"Time-unit mismatch: claim uses {sorted(clause_units)} vs {sorted(best_units)}"
        )

    best_rels = _extract_svo_relations(best_sent)
    reversed_hit = any(
        c_subj == b_obj and c_obj == b_subj and c_verb == b_verb
        for c_subj, c_verb, c_obj in clause_rels
        for b_subj, b_verb, b_obj in best_rels
    )
    if reversed_hit:
        score *= 0.10
        reasons.append("Entity role reversal detected (subject/object swapped relative to evidence)")

    opposite_verb_hit = any(
        c_subj == b_subj
        and c_obj == b_obj
        and _OPPOSITE_VERBS.get(c_verb) == b_verb
        for c_subj, c_verb, c_obj in clause_rels
        for b_subj, b_verb, b_obj in best_rels
    )
    if opposite_verb_hit:
        score *= 0.15
        reasons.append("Action polarity contradiction detected on same entities")

    best_neg = bool(_NEGATION_RE.search(best_sent))
    if clause_neg != best_neg and best_topic_score >= 0.30:
        score *= 0.15
        reasons.append("Negation / polarity conflict with retrieved evidence")

    best_expired = bool(_EXPIRED_RE.search(best_sent))
    best_future = bool(_FUTURE_RE.search(best_sent))
    best_years = set(_YEAR_RE.findall(best_sent))
    if (
        (clause_expired != best_expired and (clause_expired or best_expired))
        or (clause_future and best_expired)
        or (clause_expired and best_future)
        or (clause_years and best_years and clause_years != best_years)
    ):
        score *= 0.20
        reasons.append("Temporal / policy-validity contradiction with retrieved evidence")

    return round(min(1.0, score), 4), best_doc_id, best_sent, reasons


class PropositionGroundednessJudge:
    """Sentence- and relation-level offline groundedness judge."""

    def score(self, answer: str, context_docs: tuple[str, ...] | list[str]) -> float:
        if not answer.strip() or not context_docs:
            return 0.0

        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(answer) if c.strip()]
        if not clauses:
            return 0.0

        clause_scores: list[float] = []
        for clause in clauses:
            if not tokenize_content(clause) and not _ABSTENTION_RE.search(clause):
                continue
            sc, _, _, _ = analyze_clause_against_docs(clause, context_docs)
            clause_scores.append(sc)

        if not clause_scores:
            return 0.0

        # Blend mean support with weakest-claim penalty so partial hallucinations cannot hide.
        mean_sc = sum(clause_scores) / len(clause_scores)
        min_sc = min(clause_scores)
        return round(0.55 * mean_sc + 0.45 * min_sc, 4)


class CallableJudge:
    """Adapter wrapping a custom LLM or rubric scoring function."""

    def __init__(self, fn: Callable[[str, tuple[str, ...] | list[str]], float]) -> None:
        self._fn = fn

    def score(self, answer: str, context_docs: tuple[str, ...] | list[str]) -> float:
        return max(0.0, min(1.0, float(self._fn(answer, context_docs))))


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson 95% score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _metrics_at_threshold(
    scores: list[float],
    labels: list[bool],
    threshold: float,
    *,
    mean_latency_ms: float = 0.0,
) -> CalibrationMetrics:
    tp = fp = tn = fn = 0
    for score, human in zip(scores, labels, strict=True):
        pred = score >= threshold
        if pred and human:
            tp += 1
        elif pred and not human:
            fp += 1
        elif not pred and not human:
            tn += 1
        else:
            fn += 1

    total = len(labels)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    far = fp / (fp + tn) if (fp + tn) else 0.0
    frr = fn / (fn + tp) if (fn + tp) else 0.0
    ci_low, ci_high = wilson_interval(tp + tn, total)

    p_yes_judge = (tp + fp) / total if total else 0.0
    p_yes_human = (tp + fn) / total if total else 0.0
    p_e = (p_yes_judge * p_yes_human) + ((1.0 - p_yes_judge) * (1.0 - p_yes_human))
    kappa = ((accuracy - p_e) / (1.0 - p_e)) if (1.0 - p_e) > 1e-12 else 1.0
    bias = p_yes_judge - p_yes_human

    return CalibrationMetrics(
        sample_count=total,
        threshold=round(threshold, 2),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        accuracy=round(accuracy, 4),
        cohens_kappa=round(kappa, 4),
        bias=round(bias, 4),
        false_acceptance_rate=round(far, 4),
        false_rejection_rate=round(frr, 4),
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        mean_latency_ms=round(mean_latency_ms, 4),
    )


def calibrate_judge(
    samples: list[JudgeCalibrationSample],
    *,
    judge: GroundednessJudge | None = None,
    fixed_threshold: float | None = None,
) -> CalibrationMetrics:
    """Calibrate judge agreement (Cohen's kappa, precision, recall, FAR/FRR, CI) on human labels."""
    if not samples:
        raise ValueError("Calibration samples cannot be empty.")

    active_judge = judge or PropositionGroundednessJudge()
    t0 = time.perf_counter()
    scores = [active_judge.score(s.answer, s.context_docs) for s in samples]
    mean_ms = ((time.perf_counter() - t0) * 1000.0) / len(samples)
    labels = [s.human_grounded for s in samples]

    if fixed_threshold is not None:
        return _metrics_at_threshold(scores, labels, fixed_threshold, mean_latency_ms=mean_ms)

    candidates = [round(0.10 + 0.05 * i, 2) for i in range(18)]
    evaluated = [
        _metrics_at_threshold(scores, labels, thresh, mean_latency_ms=mean_ms)
        for thresh in candidates
    ]
    best_score = max((m.cohens_kappa, m.f1, m.accuracy) for m in evaluated)
    tied = [m for m in evaluated if (m.cohens_kappa, m.f1, m.accuracy) == best_score]
    return tied[len(tied) // 2]


def compare_judges(
    heldout_samples: list[JudgeCalibrationSample],
    *,
    calibration_samples: list[JudgeCalibrationSample] | None = None,
    judges: dict[str, GroundednessJudge] | None = None,
) -> list[JudgeComparisonResult]:
    """Calibrate each judge on calibration split and evaluate strictly on held-out split."""
    if not heldout_samples:
        raise ValueError("Held-out samples cannot be empty.")

    active_judges = judges or {
        "heuristic_lexical": HeuristicGroundednessJudge(),
        "proposition_aligned": PropositionGroundednessJudge(),
    }
    cal_split = calibration_samples or heldout_samples
    results: list[JudgeComparisonResult] = []
    for name, judge in active_judges.items():
        cal = calibrate_judge(cal_split, judge=judge)
        eval_metrics = calibrate_judge(heldout_samples, judge=judge, fixed_threshold=cal.threshold)
        results.append(
            JudgeComparisonResult(
                judge_name=name,
                sample_count=eval_metrics.sample_count,
                threshold=cal.threshold,
                false_acceptance_rate=eval_metrics.false_acceptance_rate,
                false_rejection_rate=eval_metrics.false_rejection_rate,
                precision=eval_metrics.precision,
                recall=eval_metrics.recall,
                f1=eval_metrics.f1,
                accuracy=eval_metrics.accuracy,
                cohens_kappa=eval_metrics.cohens_kappa,
                bias=eval_metrics.bias,
                ci_95_low=eval_metrics.ci_95_low,
                ci_95_high=eval_metrics.ci_95_high,
                mean_latency_ms=eval_metrics.mean_latency_ms,
                cost_per_trace_usd=0.0,
            )
        )
    return results


def find_judge_disagreements(
    heldout_samples: list[JudgeCalibrationSample],
    *,
    calibration_samples: list[JudgeCalibrationSample] | None = None,
    judges: dict[str, GroundednessJudge] | None = None,
    thresholds: dict[str, float] | None = None,
) -> list[JudgeDisagreement]:
    """Return every sample where two or more judges produce different thresholded decisions."""
    if not heldout_samples:
        raise ValueError("Held-out samples cannot be empty.")

    active_judges = judges or {
        "heuristic_lexical": HeuristicGroundednessJudge(),
        "proposition_aligned": PropositionGroundednessJudge(),
    }
    cal_split = calibration_samples or heldout_samples
    resolved_thresholds: dict[str, float] = {}
    for name, judge in active_judges.items():
        if thresholds is not None and name in thresholds:
            resolved_thresholds[name] = thresholds[name]
        else:
            resolved_thresholds[name] = calibrate_judge(cal_split, judge=judge).threshold

    disagreements: list[JudgeDisagreement] = []
    for idx, sample in enumerate(heldout_samples):
        decisions: list[JudgeSampleDecision] = []
        for name, judge in active_judges.items():
            score = round(judge.score(sample.answer, sample.context_docs), 4)
            thresh = resolved_thresholds[name]
            predicted = score >= thresh
            decisions.append(
                JudgeSampleDecision(
                    judge_name=name,
                    score=score,
                    threshold=thresh,
                    predicted_grounded=predicted,
                    matches_human=(predicted == sample.human_grounded),
                )
            )
        if len({d.predicted_grounded for d in decisions}) > 1:
            disagreements.append(
                JudgeDisagreement(
                    sample_id=sample.sample_id,
                    sample_index=idx,
                    answer=sample.answer,
                    human_grounded=sample.human_grounded,
                    decisions=tuple(decisions),
                )
            )
    return disagreements

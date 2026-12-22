"""Groundedness scoring and human-calibrated judge verification."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol

from agent_eval_gate.checks import tokenize_content
from agent_eval_gate.models import CalibrationMetrics, JudgeCalibrationSample

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?")
_NEGATION_RE = re.compile(r"\b(?:not|never|no|cannot|can't|without|none)\b", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"(?<!\d)[.!?]+(?!\d)|[\n;]+")


class GroundednessJudge(Protocol):
    """Protocol for deterministic or model-based groundedness judges."""

    def score(self, answer: str, context_docs: tuple[str, ...] | list[str]) -> float:
        """Return groundedness score in ``[0.0, 1.0]``."""


class HeuristicGroundednessJudge:
    """Offline claim-support & hallucinated-number judge for RAG groundedness."""

    def score(self, answer: str, context_docs: tuple[str, ...] | list[str]) -> float:
        if not answer.strip():
            return 0.0
        if not context_docs:
            return 0.0

        context_text = "\n".join(context_docs)
        context_tokens = tokenize_content(context_text)
        context_numbers = set(_NUMBER_RE.findall(context_text))
        context_has_neg = bool(_NEGATION_RE.search(context_text))

        clauses = [
            c.strip()
            for c in _CLAUSE_SPLIT_RE.split(answer)
            if c.strip()
        ]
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
                # Penalize polarity flip against retrieved context.
                overlap *= 0.4

            clause_scores.append(min(1.0, overlap))

        if not clause_scores:
            return 0.0
        return round(sum(clause_scores) / len(clause_scores), 4)


class CallableJudge:
    """Adapter wrapping a custom LLM or rubric scoring function."""

    def __init__(self, fn: Callable[[str, tuple[str, ...] | list[str]], float]) -> None:
        self._fn = fn

    def score(self, answer: str, context_docs: tuple[str, ...] | list[str]) -> float:
        return max(0.0, min(1.0, float(self._fn(answer, context_docs))))


def _metrics_at_threshold(
    scores: list[float],
    labels: list[bool],
    threshold: float,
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

    # Cohen's kappa: (p_o - p_e) / (1 - p_e)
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
    )


def calibrate_judge(
    samples: list[JudgeCalibrationSample],
    *,
    judge: GroundednessJudge | None = None,
    fixed_threshold: float | None = None,
) -> CalibrationMetrics:
    """Calibrate judge agreement (Cohen's kappa, precision, recall, bias) against human labels."""
    if not samples:
        raise ValueError("Calibration samples cannot be empty.")

    active_judge = judge or HeuristicGroundednessJudge()
    scores = [active_judge.score(s.answer, s.context_docs) for s in samples]
    labels = [s.human_grounded for s in samples]

    if fixed_threshold is not None:
        return _metrics_at_threshold(scores, labels, fixed_threshold)

    candidates = [round(0.10 + 0.05 * i, 2) for i in range(18)]
    evaluated = [_metrics_at_threshold(scores, labels, thresh) for thresh in candidates]
    best_score = max((m.cohens_kappa, m.f1, m.accuracy) for m in evaluated)
    tied = [
        m for m in evaluated if (m.cohens_kappa, m.f1, m.accuracy) == best_score
    ]
    return tied[len(tied) // 2]

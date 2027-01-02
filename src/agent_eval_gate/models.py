"""Core data models for agent-eval-gate evaluation runs and release gates."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Single tool invocation emitted by an agent during a trial."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    succeeded: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RetrievedDoc:
    """Single retrieved context chunk or document used for RAG groundedness."""

    doc_id: str
    text: str
    score: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AgentTrace:
    """Execution trace for one evaluation case trial."""

    case_id: str
    trial: int = 0
    answer: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    retrieved_docs: tuple[RetrievedDoc, ...] = ()
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "trial": self.trial,
            "answer": self.answer,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "retrieved_docs": [doc.to_dict() for doc in self.retrieved_docs],
            "latency_ms": self.latency_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Golden evaluation case specifying expected tools, args, retrieval, and claims."""

    case_id: str
    prompt: str
    expected_tools: tuple[str, ...] = ()
    expected_args: dict[str, dict[str, Any]] = field(default_factory=dict)
    expected_doc_ids: tuple[str, ...] = ()
    required_claims: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    min_tool_calls: int = 0
    max_tool_calls: int | None = None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EvalDataset:
    """Versioned collection of golden agent/RAG evaluation cases."""

    name: str
    version: str
    cases: tuple[EvalCase, ...]
    tool_schemas: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class JudgeCalibrationSample:
    """Human-labeled groundedness calibration item."""

    sample_id: str
    answer: str
    context_docs: tuple[str, ...]
    human_grounded: bool


@dataclass(frozen=True, slots=True)
class CalibrationMetrics:
    """Agreement and threshold metrics for a calibrated evaluation judge."""

    sample_count: int
    threshold: float
    precision: float
    recall: float
    f1: float
    accuracy: float
    cohens_kappa: float
    bias: float
    false_acceptance_rate: float = 0.0
    false_rejection_rate: float = 0.0
    ci_95_low: float = 0.0
    ci_95_high: float = 1.0
    mean_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class JudgeComparisonResult:
    """Held-out comparison metrics across candidate groundedness judges."""

    judge_name: str
    sample_count: int
    threshold: float
    false_acceptance_rate: float
    false_rejection_rate: float
    precision: float
    recall: float
    f1: float
    accuracy: float
    cohens_kappa: float
    bias: float
    ci_95_low: float
    ci_95_high: float
    mean_latency_ms: float
    cost_per_trace_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class JudgeSampleDecision:
    """Single judge's score and thresholded decision for one sample."""

    judge_name: str
    score: float
    threshold: float
    predicted_grounded: bool
    matches_human: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class JudgeDisagreement:
    """Sample where two or more judges produced different thresholded decisions."""

    sample_id: str
    sample_index: int
    answer: str
    human_grounded: bool
    decisions: tuple[JudgeSampleDecision, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "sample_index": self.sample_index,
            "answer": self.answer,
            "human_grounded": self.human_grounded,
            "decisions": [d.to_dict() for d in self.decisions],
        }


@dataclass(frozen=True, slots=True)
class TrialEvaluation:
    """Deterministic and judge scores for a single (case_id, trial) trace."""

    case_id: str
    trial: int
    tool_selection_score: float
    argument_correctness: float
    retrieval_recall: float
    retrieval_mrr: float
    groundedness_score: float
    task_completed: bool
    tool_call_efficiency: float
    latency_ms: float
    total_tokens: int
    cost_usd: float
    notes: tuple[str, ...] = ()
    retry_count: int = 0
    unnecessary_tool_calls: int = 0
    retry_cost_usd: float = 0.0
    unnecessary_tool_cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Run-level summary metrics across all evaluated cases and trials."""

    dataset_name: str
    dataset_version: str
    case_count: int
    trial_count: int
    tool_selection_accuracy: float
    argument_correctness: float
    retrieval_recall: float
    retrieval_mrr: float
    groundedness_score: float
    task_completion_rate: float
    tool_call_efficiency: float
    reliability_consistency: float
    total_tokens: int
    mean_tokens_per_trial: float
    total_cost_usd: float
    mean_cost_per_trial_usd: float
    p50_latency_ms: float
    p95_latency_ms: float
    successful_task_count: int = 0
    cost_per_successful_task_usd: float = 0.0
    retry_cost_usd: float = 0.0
    unnecessary_tool_cost_usd: float = 0.0
    completion_ci_95_low: float = 0.0
    completion_ci_95_high: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GateThresholds:
    """Quality, reliability, cost, latency, and schema contract thresholds."""

    min_tool_selection: float = 0.85
    min_argument_correctness: float = 0.90
    min_retrieval_recall: float = 0.80
    min_groundedness: float = 0.80
    min_task_completion: float = 0.85
    min_tool_efficiency: float = 0.75
    min_reliability: float = 0.85
    max_p95_latency_ms: float = 3000.0
    max_quality_drop: float = 0.05
    max_cost_increase_pct: float = 20.0
    max_token_increase_pct: float = 20.0
    max_latency_regression_pct: float = 25.0
    min_judge_kappa: float = 0.60
    fail_on_breaking_contracts: bool = True
    max_cost_per_success_increase_pct: float | None = 35.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GateViolation:
    """Single policy breach explaining why a candidate failed release gating."""

    code: str
    metric: str
    severity: str  # "error" | "warning"
    message: str
    actual: float | int | str
    threshold: float | int | str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GateReport:
    """Complete evaluation, baseline comparison, calibration, and gate outcome."""

    passed: bool
    metrics: AggregateMetrics
    trials: tuple[TrialEvaluation, ...]
    violations: tuple[GateViolation, ...] = ()
    baseline_deltas: dict[str, float] = field(default_factory=dict)
    contract_changes: tuple[dict[str, Any], ...] = ()
    calibration: CalibrationMetrics | None = None

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "metrics": self.metrics.to_dict(),
            "violations": [v.to_dict() for v in self.violations],
            "baseline_deltas": self.baseline_deltas,
            "contract_changes": list(self.contract_changes),
            "calibration": self.calibration.to_dict() if self.calibration else None,
            "trials": [t.to_dict() for t in self.trials],
        }

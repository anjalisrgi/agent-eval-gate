"""agent-eval-gate: Regression testing and CI release gating for AI agents and RAG apps."""

from agent_eval_gate._version import __version__
from agent_eval_gate.adapters import AgentAdapter, CallableAdapter, HTTPJSONAdapter, ReplayAdapter
from agent_eval_gate.checks import check_tool_contracts
from agent_eval_gate.dataset import (
    load_calibration_samples,
    load_dataset,
    load_thresholds,
    load_traces,
)
from agent_eval_gate.gate import (
    evaluate_release_gate,
    format_github_annotations,
    format_markdown_report,
    format_text_report,
)
from agent_eval_gate.judge import CallableJudge, HeuristicGroundednessJudge, calibrate_judge
from agent_eval_gate.metrics import evaluate_dataset, nearest_rank_percentile
from agent_eval_gate.models import (
    AggregateMetrics,
    AgentTrace,
    CalibrationMetrics,
    EvalCase,
    EvalDataset,
    GateReport,
    GateThresholds,
    GateViolation,
    JudgeCalibrationSample,
    RetrievedDoc,
    ToolCall,
    TrialEvaluation,
)

__all__ = [
    "AgentAdapter",
    "AgentTrace",
    "AggregateMetrics",
    "CalibrationMetrics",
    "CallableAdapter",
    "CallableJudge",
    "EvalCase",
    "EvalDataset",
    "GateReport",
    "GateThresholds",
    "GateViolation",
    "HTTPJSONAdapter",
    "HeuristicGroundednessJudge",
    "JudgeCalibrationSample",
    "ReplayAdapter",
    "RetrievedDoc",
    "ToolCall",
    "TrialEvaluation",
    "__version__",
    "calibrate_judge",
    "check_tool_contracts",
    "evaluate_dataset",
    "evaluate_release_gate",
    "format_github_annotations",
    "format_markdown_report",
    "format_text_report",
    "load_calibration_samples",
    "load_dataset",
    "load_thresholds",
    "load_traces",
    "nearest_rank_percentile",
]

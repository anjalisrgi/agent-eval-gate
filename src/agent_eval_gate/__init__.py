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
from agent_eval_gate.inspector import (
    EvidenceMapping,
    InspectionReport,
    format_inspector_text,
    inspect_trace,
    render_inspector_html,
)
from agent_eval_gate.judge import (
    CallableJudge,
    HeuristicGroundednessJudge,
    PropositionGroundednessJudge,
    analyze_clause_against_docs,
    calibrate_judge,
    compare_judges,
    wilson_interval,
)
from agent_eval_gate.metrics import (
    estimate_model_migration_cost,
    evaluate_dataset,
    nearest_rank_percentile,
    two_proportion_significance,
)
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
    JudgeComparisonResult,
    RetrievedDoc,
    ToolCall,
    TrialEvaluation,
)
from agent_eval_gate.mutations import (
    MutationLabReport,
    MutationOutcome,
    format_mutation_text,
    generate_text_mutants,
    render_mutation_html,
    run_mutation_suite,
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
    "EvidenceMapping",
    "GateReport",
    "GateThresholds",
    "GateViolation",
    "HTTPJSONAdapter",
    "HeuristicGroundednessJudge",
    "InspectionReport",
    "JudgeCalibrationSample",
    "JudgeComparisonResult",
    "MutationLabReport",
    "MutationOutcome",
    "PropositionGroundednessJudge",
    "ReplayAdapter",
    "RetrievedDoc",
    "ToolCall",
    "TrialEvaluation",
    "__version__",
    "analyze_clause_against_docs",
    "calibrate_judge",
    "check_tool_contracts",
    "compare_judges",
    "estimate_model_migration_cost",
    "evaluate_dataset",
    "evaluate_release_gate",
    "format_github_annotations",
    "format_inspector_text",
    "format_markdown_report",
    "format_mutation_text",
    "format_text_report",
    "generate_text_mutants",
    "inspect_trace",
    "load_calibration_samples",
    "load_dataset",
    "load_thresholds",
    "load_traces",
    "nearest_rank_percentile",
    "render_inspector_html",
    "render_mutation_html",
    "run_mutation_suite",
    "two_proportion_significance",
    "wilson_interval",
]

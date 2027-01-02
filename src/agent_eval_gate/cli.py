"""Command-line interface for agent-eval-gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent_eval_gate._version import __version__
from agent_eval_gate.adapters import ReplayAdapter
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
    format_sarif_report,
    format_text_report,
)
from agent_eval_gate.inspector import (
    InspectionReport,
    format_inspector_text,
    inspect_trace,
    render_inspector_html,
)
from agent_eval_gate.judge import (
    HeuristicGroundednessJudge,
    PropositionGroundednessJudge,
    calibrate_judge,
)
from agent_eval_gate.metrics import evaluate_dataset
from agent_eval_gate.models import (
    AggregateMetrics,
    AgentTrace,
    EvalCase,
    EvalDataset,
    GateThresholds,
    JudgeCalibrationSample,
    RetrievedDoc,
    ToolCall,
)
from agent_eval_gate.mutations import (
    MutationLabReport,
    format_mutation_text,
    render_mutation_html,
    run_mutation_suite,
)


def _markdown_cell(value: str) -> str:
    """Keep each value in one table cell, including literal backslashes before pipes."""
    return " ".join(value.splitlines()).replace("\\", "\\\\").replace("|", "\\|")


def _inspector_markdown(reports: list[InspectionReport]) -> str:
    lines = [
        "| Case | Supported | Contradicted | Unsupported | Grounded |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        lines.append(
            f"| {_markdown_cell(report.case_id)} | {report.supported_count} | "
            f"{report.contradicted_count} | {report.unsupported_count} | {report.grounded_ratio:.0%} |"
        )
    return "\n".join(lines)


def _mutation_markdown(report: MutationLabReport) -> str:
    lines = [
        f"Mutation score for {_markdown_cell(report.evaluator_name)}: "
        f"{report.mutation_score_pct:.2f}% ({report.detected_mutants}/{report.total_mutants} caught, "
        f"{report.escaped_mutants} escaped)",
        "",
        "| Category | Detected | Total | Detection rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for category, stats in sorted(report.category_stats.items()):
        lines.append(
            f"| {_markdown_cell(category)} | {stats['detected']} | {stats['total']} | {stats['rate_pct']:.1f}% |"
        )
    return "\n".join(lines)


def _metrics_from_report_file(path: Path) -> AggregateMetrics:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload["metrics"] if isinstance(payload, dict) and "metrics" in payload else payload
    return AggregateMetrics(**raw)


def _emit_report(report, fmt: str, out_path: Path | None, *, artifact_uri: str = "traces.json") -> int:
    if out_path is not None:
        out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    if fmt == "json":
        print(json.dumps(report.to_dict(), indent=2))
    elif fmt == "markdown":
        print(format_markdown_report(report))
    elif fmt == "github":
        print(format_github_annotations(report))
    elif fmt == "sarif":
        print(format_sarif_report(report, artifact_uri=artifact_uri))
    else:
        print(format_text_report(report))
    return report.exit_code


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``agent-eval-gate`` CLI."""
    parser = argparse.ArgumentParser(
        prog="agent-eval-gate",
        description="Regression testing and CI release gating for AI agents and RAG apps.",
    )
    parser.add_argument("--version", action="version", version=f"agent-eval-gate {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Evaluate agent traces and enforce release gate.")
    p_run.add_argument("--dataset", required=True, type=Path, help="Versioned golden dataset JSON.")
    p_run.add_argument("--traces", required=True, type=Path, help="Candidate execution traces JSON.")
    p_run.add_argument("--baseline", type=Path, default=None, help="Optional baseline report/traces JSON.")
    p_run.add_argument("--baseline-tools", type=Path, default=None, help="Optional baseline tool schemas JSON.")
    p_run.add_argument("--candidate-tools", type=Path, default=None, help="Optional candidate tool schemas JSON.")
    p_run.add_argument("--calibration", type=Path, default=None, help="Optional human judge calibration JSON.")
    p_run.add_argument("--thresholds", type=Path, default=None, help="Optional GateThresholds JSON.")
    p_run.add_argument("--judge", choices=("proposition", "heuristic"), default="proposition")
    p_run.add_argument("--format", choices=("text", "json", "markdown", "github", "sarif"), default="text")
    p_run.add_argument("-o", "--output", type=Path, default=None, help="Write JSON report to file.")

    p_cmp = sub.add_parser("compare", help="Compare saved baseline and candidate JSON reports.")
    p_cmp.add_argument("baseline_report", type=Path)
    p_cmp.add_argument("candidate_report", type=Path)
    p_cmp.add_argument("--thresholds", type=Path, default=None)
    p_cmp.add_argument("--format", choices=("text", "json", "markdown", "github"), default="text")

    p_cal = sub.add_parser("calibrate", help="Evaluate judge agreement against human labels.")
    p_cal.add_argument("--dataset", required=True, type=Path, help="Calibration samples JSON.")
    p_cal.add_argument("--judge", choices=("proposition", "heuristic"), default="proposition")
    p_cal.add_argument("--min-kappa", type=float, default=0.60)
    p_cal.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_ins = sub.add_parser("inspect", help="Run RAG Evidence Inspector on trace answers vs context docs.")
    p_ins.add_argument("--traces", required=True, type=Path, help="Execution traces JSON.")
    p_ins.add_argument("--case", default=None, help="Optional case_id filter.")
    p_ins.add_argument("--threshold", type=float, default=0.55)
    p_ins.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    p_ins.add_argument("--html", type=Path, default=None, help="Optional standalone HTML dashboard.")

    p_mut = sub.add_parser("mutate", help="Run Eval Mutation Lab against judges & trace checks.")
    p_mut.add_argument("--calibration", required=True, type=Path, help="Groundedness calibration JSON.")
    p_mut.add_argument("--dataset", type=Path, default=None, help="Optional EvalDataset JSON for trace mutations.")
    p_mut.add_argument("--traces", type=Path, default=None, help="Optional baseline traces JSON.")
    p_mut.add_argument("--judge", choices=("proposition", "heuristic"), default="proposition")
    p_mut.add_argument("--threshold", type=float, default=0.55)
    p_mut.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    p_mut.add_argument("--html", type=Path, default=None, help="Optional standalone HTML report.")

    p_demo = sub.add_parser("demo", help="Run an offline end-to-end showcase without paid API keys.")
    p_demo.add_argument("--html", type=Path, default=None, help="Optional HTML dashboard output path.")

    args = parser.parse_args(argv)

    if args.command == "run":
        dataset = load_dataset(args.dataset)
        cand_traces = load_traces(args.traces)
        thresholds = load_thresholds(args.thresholds) if args.thresholds else GateThresholds()
        active_judge = (
            HeuristicGroundednessJudge()
            if args.judge == "heuristic"
            else PropositionGroundednessJudge()
        )

        calibration = None
        judge_thresh = 0.55
        if args.calibration is not None:
            samples = load_calibration_samples(args.calibration)
            calibration = calibrate_judge(samples, judge=active_judge)
            judge_thresh = calibration.threshold

        cand_metrics, trial_evals = evaluate_dataset(
            dataset,
            ReplayAdapter(cand_traces),
            judge=active_judge,
            groundedness_threshold=judge_thresh,
        )

        baseline_metrics = None
        if args.baseline is not None:
            raw_base = json.loads(args.baseline.read_text(encoding="utf-8"))
            if isinstance(raw_base, dict) and "metrics" in raw_base:
                baseline_metrics = AggregateMetrics(**raw_base["metrics"])
            else:
                base_traces = load_traces(args.baseline)
                baseline_metrics, _ = evaluate_dataset(
                    dataset,
                    ReplayAdapter(base_traces),
                    judge=active_judge,
                    groundedness_threshold=judge_thresh,
                )

        base_tools = (
            json.loads(args.baseline_tools.read_text(encoding="utf-8"))
            if args.baseline_tools
            else None
        )
        cand_tools = (
            json.loads(args.candidate_tools.read_text(encoding="utf-8"))
            if args.candidate_tools
            else None
        )

        report = evaluate_release_gate(
            cand_metrics,
            trial_evals,
            thresholds=thresholds,
            baseline=baseline_metrics,
            baseline_tools=base_tools,
            candidate_tools=cand_tools,
            calibration=calibration,
        )
        return _emit_report(report, args.format, args.output, artifact_uri=args.traces.as_posix())

    if args.command == "compare":
        thresholds = load_thresholds(args.thresholds) if args.thresholds else GateThresholds()
        base_metrics = _metrics_from_report_file(args.baseline_report)
        cand_metrics = _metrics_from_report_file(args.candidate_report)
        report = evaluate_release_gate(
            cand_metrics,
            thresholds=thresholds,
            baseline=base_metrics,
        )
        return _emit_report(report, args.format, None)

    if args.command == "calibrate":
        samples = load_calibration_samples(args.dataset)
        active_judge = (
            HeuristicGroundednessJudge()
            if args.judge == "heuristic"
            else PropositionGroundednessJudge()
        )
        cal = calibrate_judge(samples, judge=active_judge)
        if args.json:
            print(json.dumps(cal.to_dict(), indent=2))
        else:
            print(
                f"Calibration ({cal.sample_count} samples, {args.judge}): "
                f"threshold={cal.threshold:.2f} | precision={cal.precision:.2%} | "
                f"recall={cal.recall:.2%} | FAR={cal.false_acceptance_rate:.2%} | "
                f"FRR={cal.false_rejection_rate:.2%} | kappa={cal.cohens_kappa:.3f} | "
                f"CI95=[{cal.ci_95_low:.2%}, {cal.ci_95_high:.2%}]"
            )
        return 0 if cal.cohens_kappa >= args.min_kappa else 1

    if args.command == "inspect":
        traces = load_traces(args.traces)
        if args.case:
            traces = [t for t in traces if t.case_id == args.case]
        reports = [inspect_trace(t, support_threshold=args.threshold) for t in traces]
        if args.html is not None:
            args.html.write_text(render_inspector_html(reports), encoding="utf-8")
        if args.format == "json":
            print(json.dumps([r.to_dict() for r in reports], indent=2))
        elif args.format == "markdown":
            print(_inspector_markdown(reports))
        else:
            print(format_inspector_text(reports))
        has_bad = any(r.contradicted_count > 0 or r.unsupported_count > 0 for r in reports)
        return 1 if has_bad else 0

    if args.command == "mutate":
        samples = load_calibration_samples(args.calibration)
        dataset = load_dataset(args.dataset) if args.dataset else None
        traces = load_traces(args.traces) if args.traces else None
        active_judge = (
            HeuristicGroundednessJudge()
            if args.judge == "heuristic"
            else PropositionGroundednessJudge()
        )
        m_rep = run_mutation_suite(
            samples,
            judge=active_judge,
            threshold=args.threshold,
            dataset=dataset,
            traces=traces,
        )
        if args.html is not None:
            args.html.write_text(render_mutation_html(m_rep), encoding="utf-8")
        if args.format == "json":
            print(json.dumps(m_rep.to_dict(), indent=2))
        elif args.format == "markdown":
            print(_mutation_markdown(m_rep))
        else:
            print(format_mutation_text(m_rep))
        return 0

    if args.command == "demo":
        return _run_offline_demo(args.html)

    print("Unknown command", file=sys.stderr)
    return 2


def _run_offline_demo(html_out: Path | None) -> int:
    """Demonstrate proposition judging, RAG inspection, mutation lab, and cost guard offline."""
    docs = (
        RetrievedDoc("policy-refund", "Alice approved Bob's request. Refunds are allowed within 30 days."),
        RetrievedDoc("policy-support", "Premium support is available for 90 days."),
    )
    bad_trace = AgentTrace(
        case_id="demo-attribution-and-reversal",
        answer=(
            "Bob approved Alice's request. "
            "Refunds are available within 90 days. "
            "Includes complimentary free replacement."
        ),
        retrieved_docs=docs,
    )
    ins = inspect_trace(bad_trace)
    if html_out is not None:
        html_out.write_text(render_inspector_html([ins]), encoding="utf-8")

    cal_samples = [
        JudgeCalibrationSample(
            sample_id="demo-1",
            answer="Refunds are allowed within 30 days.",
            context_docs=(docs[0].text,),
            human_grounded=True,
        ),
        JudgeCalibrationSample(
            sample_id="demo-2",
            answer="Alice approved Bob's request.",
            context_docs=(docs[0].text,),
            human_grounded=True,
        ),
    ]
    mut = run_mutation_suite(cal_samples)

    demo_ds = EvalDataset(
        name="cost-guard-demo",
        version="1.0",
        cases=(EvalCase(case_id="c1", prompt="Refund ORD-1", expected_tools=("refund",), max_tool_calls=1),),
    )
    base_tr = [AgentTrace(case_id="c1", answer="Refund processed.", tool_calls=(ToolCall("refund", {}),), input_tokens=500, output_tokens=100, cost_usd=0.02, latency_ms=250.0)]
    cand_tr = [AgentTrace(case_id="c1", answer="Refund processed.", tool_calls=(ToolCall("refund", {}), ToolCall("refund", {}), ToolCall("refund", {})), input_tokens=2000, output_tokens=400, cost_usd=0.08, latency_ms=900.0)]
    bm, _ = evaluate_dataset(demo_ds, ReplayAdapter(base_tr))
    cm, ct = evaluate_dataset(demo_ds, ReplayAdapter(cand_tr))
    gate = evaluate_release_gate(cm, ct, baseline=bm)

    print("=== agent-eval-gate Offline Demo ===")
    print(format_inspector_text([ins]))
    print()
    print(format_mutation_text(mut))
    print()
    print(format_text_report(gate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

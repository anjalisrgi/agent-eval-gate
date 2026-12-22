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
    format_text_report,
)
from agent_eval_gate.judge import calibrate_judge
from agent_eval_gate.metrics import evaluate_dataset
from agent_eval_gate.models import AggregateMetrics, GateThresholds


def _metrics_from_report_file(path: Path) -> AggregateMetrics:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload["metrics"] if isinstance(payload, dict) and "metrics" in payload else payload
    return AggregateMetrics(**raw)


def _emit_report(report, fmt: str, out_path: Path | None) -> int:
    if out_path is not None:
        out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    if fmt == "json":
        print(json.dumps(report.to_dict(), indent=2))
    elif fmt == "markdown":
        print(format_markdown_report(report))
    elif fmt == "github":
        print(format_github_annotations(report))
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
    p_run.add_argument("--format", choices=("text", "json", "markdown", "github"), default="text")
    p_run.add_argument("-o", "--output", type=Path, default=None, help="Write JSON report to file.")

    p_cmp = sub.add_parser("compare", help="Compare saved baseline and candidate JSON reports.")
    p_cmp.add_argument("baseline_report", type=Path)
    p_cmp.add_argument("candidate_report", type=Path)
    p_cmp.add_argument("--thresholds", type=Path, default=None)
    p_cmp.add_argument("--format", choices=("text", "json", "markdown", "github"), default="text")

    p_cal = sub.add_parser("calibrate", help="Evaluate judge agreement against human labels.")
    p_cal.add_argument("--dataset", required=True, type=Path, help="Calibration samples JSON.")
    p_cal.add_argument("--min-kappa", type=float, default=0.60)
    p_cal.add_argument("--json", action="store_true", help="Emit JSON output.")

    args = parser.parse_args(argv)

    if args.command == "run":
        dataset = load_dataset(args.dataset)
        cand_traces = load_traces(args.traces)
        thresholds = load_thresholds(args.thresholds) if args.thresholds else GateThresholds()

        calibration = None
        judge_thresh = 0.55
        if args.calibration is not None:
            samples = load_calibration_samples(args.calibration)
            calibration = calibrate_judge(samples)
            judge_thresh = calibration.threshold

        cand_metrics, trial_evals = evaluate_dataset(
            dataset,
            ReplayAdapter(cand_traces),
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
        return _emit_report(report, args.format, args.output)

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
        cal = calibrate_judge(samples)
        if args.json:
            print(json.dumps(cal.to_dict(), indent=2))
        else:
            print(
                f"Calibration ({cal.sample_count} samples): threshold={cal.threshold:.2f} | "
                f"precision={cal.precision:.2%} | recall={cal.recall:.2%} | "
                f"kappa={cal.cohens_kappa:.3f} | bias={cal.bias:+.3f}"
            )
        return 0 if cal.cohens_kappa >= args.min_kappa else 1

    print("Unknown command", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

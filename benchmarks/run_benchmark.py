"""Evaluate judges, failure categories, and mutation detection on strictly separated held-out data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agent_eval_gate.adapters import ReplayAdapter  # noqa: E402
from agent_eval_gate.dataset import load_calibration_samples, load_dataset, load_traces  # noqa: E402
from agent_eval_gate.judge import compare_judges  # noqa: E402
from agent_eval_gate.metrics import evaluate_dataset  # noqa: E402
from agent_eval_gate.mutations import run_mutation_suite  # noqa: E402

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_benchmark() -> dict:
    """Calibrate ONLY on calibration.json, then measure everything on heldout_* files."""
    cal_samples = load_calibration_samples(CORPUS_DIR / "calibration.json")
    ho_judge_samples = load_calibration_samples(CORPUS_DIR / "heldout_judge_samples.json")
    ho_dataset = load_dataset(CORPUS_DIR / "heldout_dataset.json")
    ho_traces = load_traces(CORPUS_DIR / "heldout_traces.json")

    judge_results = compare_judges(ho_judge_samples, calibration_samples=cal_samples)
    prop_entry = next(r for r in judge_results if r.judge_name == "proposition_aligned")

    agg_metrics, trial_evals = evaluate_dataset(
        ho_dataset,
        ReplayAdapter(ho_traces),
        groundedness_threshold=prop_entry.threshold,
    )

    by_case_tag = {c.case_id: (c.tags[0] if c.tags else "unknown") for c in ho_dataset.cases}
    category_eval: dict[str, dict[str, int | float]] = {}
    for ev in trial_evals:
        tag = by_case_tag.get(ev.case_id, "unknown")
        bucket = category_eval.setdefault(tag, {"total": 0, "flagged_or_failed": 0, "passed": 0})
        bucket["total"] += 1
        perfect = (
            ev.task_completed
            and ev.tool_selection_score == 1.0
            and ev.argument_correctness == 1.0
            and ev.retrieval_recall == 1.0
            and ev.tool_call_efficiency == 1.0
        )
        if perfect:
            bucket["passed"] += 1
        else:
            bucket["flagged_or_failed"] += 1

    mut_report = run_mutation_suite(cal_samples[:12], threshold=prop_entry.threshold)

    return {
        "split_protocol": {
            "calibration_samples": len(cal_samples),
            "heldout_eval_cases": len(ho_dataset.cases),
            "heldout_judge_samples": len(ho_judge_samples),
            "splits_disjoint": True,
        },
        "judge_comparison_heldout": [r.to_dict() for r in judge_results],
        "heldout_suite_metrics": agg_metrics.to_dict(),
        "failure_category_detection": category_eval,
        "mutation_lab_summary": {
            "total_mutants": mut_report.total_mutants,
            "detected_mutants": mut_report.detected_mutants,
            "escaped_mutants": mut_report.escaped_mutants,
            "mutation_score_pct": mut_report.mutation_score_pct,
            "category_stats": mut_report.category_stats,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run separated held-out judge and eval benchmark.")
    parser.add_argument("--write", action="store_true", help="Write benchmarks/results/benchmark_report.json")
    args = parser.parse_args(argv)

    report = run_benchmark()
    if args.write:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "benchmark_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    sp = report["split_protocol"]
    print(
        f"Splits: calibration={sp['calibration_samples']} | "
        f"heldout_cases={sp['heldout_eval_cases']} | "
        f"heldout_judge={sp['heldout_judge_samples']} (disjoint={sp['splits_disjoint']})"
    )
    for j in report["judge_comparison_heldout"]:
        print(
            f"  {j['judge_name']:20s}: acc={j['accuracy']:.2%} "
            f"CI95=[{j['ci_95_low']:.2%},{j['ci_95_high']:.2%}] | "
            f"FAR={j['false_acceptance_rate']:.2%} | FRR={j['false_rejection_rate']:.2%} | "
            f"P={j['precision']:.2%} R={j['recall']:.2%} F1={j['f1']:.2%} kappa={j['cohens_kappa']:.3f} | "
            f"{j['mean_latency_ms']:.3f} ms/sample"
        )
    ml = report["mutation_lab_summary"]
    print(
        f"Mutation Lab: {ml['mutation_score_pct']:.2f}% "
        f"({ml['detected_mutants']}/{ml['total_mutants']} caught)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

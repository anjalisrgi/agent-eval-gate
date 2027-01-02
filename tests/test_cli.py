"""CLI end-to-end tests for agent-eval-gate."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval_gate.cli import main

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples" / "rag_agent_v1"


class TestCLI(unittest.TestCase):
    def test_inspect_markdown_escapes_case_id_and_preserves_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            trace = {
                "case_id": "first|second\r\nthird",
                "answer": "Bob approved Alice.",
                "retrieved_docs": [{"doc_id": "d1", "text": "Alice approved Bob."}],
            }
            path.write_text(json.dumps([trace]), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["inspect", "--traces", str(path), "--format", "markdown"])
            self.assertEqual(rc, 1)
            header, separator, row = buf.getvalue().splitlines()
            self.assertIn("| Case | Supported |", header)
            self.assertTrue(separator.startswith("| --- |"))
            self.assertEqual(row, r"| first\|second third | 0 | 1 | 0 | 0% |")

    def test_mutate_markdown_matches_json_counts(self) -> None:
        args = ["mutate", "--calibration", str(EXAMPLES_DIR / "calibration.json")]
        raw, markdown = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(raw):
            self.assertEqual(main([*args, "--format", "json"]), 0)
        with contextlib.redirect_stdout(markdown):
            self.assertEqual(main([*args, "--format", "markdown"]), 0)
        report = json.loads(raw.getvalue())
        output = markdown.getvalue()
        self.assertIn(f"{report['mutation_score_pct']:.2f}%", output)
        self.assertIn("| Category | Detected | Total | Detection rate |", output)
        self.assertTrue(report["category_stats"])
        for name, stats in report["category_stats"].items():
            self.assertIn(
                f"| {name} | {stats['detected']} | {stats['total']} | {stats['rate_pct']:.1f}% |",
                output,
            )

    def test_cli_run_pass_and_regression_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_out = Path(tmp) / "baseline_report.json"

            buf_pass = io.StringIO()
            with contextlib.redirect_stdout(buf_pass):
                rc_pass = main(
                    [
                        "run",
                        "--dataset",
                        str(EXAMPLES_DIR / "dataset.json"),
                        "--traces",
                        str(EXAMPLES_DIR / "baseline_traces.json"),
                        "--calibration",
                        str(EXAMPLES_DIR / "calibration.json"),
                        "--format",
                        "text",
                        "-o",
                        str(base_out),
                    ]
                )
            self.assertEqual(rc_pass, 0)
            self.assertIn("[PASS]", buf_pass.getvalue())
            self.assertTrue(base_out.exists())

            buf_md = io.StringIO()
            with contextlib.redirect_stdout(buf_md):
                rc_fail = main(
                    [
                        "run",
                        "--dataset",
                        str(EXAMPLES_DIR / "dataset.json"),
                        "--traces",
                        str(EXAMPLES_DIR / "candidate_regress_traces.json"),
                        "--baseline",
                        str(base_out),
                        "--baseline-tools",
                        str(EXAMPLES_DIR / "tools_v1.json"),
                        "--candidate-tools",
                        str(EXAMPLES_DIR / "tools_v2_breaking.json"),
                        "--calibration",
                        str(EXAMPLES_DIR / "calibration.json"),
                        "--format",
                        "markdown",
                    ]
                )
            self.assertEqual(rc_fail, 1)
            md_out = buf_md.getvalue()
            self.assertIn("BLOCKED", md_out)
            self.assertIn("AEG013", md_out)

            buf_gh = io.StringIO()
            with contextlib.redirect_stdout(buf_gh):
                rc_cmp = main(
                    [
                        "compare",
                        str(base_out),
                        str(base_out),
                        "--format",
                        "github",
                    ]
                )
            self.assertEqual(rc_cmp, 0)
            self.assertIn("all release thresholds passed", buf_gh.getvalue())

    def test_cli_calibrate_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(
                [
                    "calibrate",
                    "--dataset",
                    str(EXAMPLES_DIR / "calibration.json"),
                    "--min-kappa",
                    "0.6",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertGreaterEqual(payload["cohens_kappa"], 0.6)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for SARIF 2.1.0 output on `agent-eval-gate run --format sarif`."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import unittest

from agent_eval_gate.cli import main

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "examples" / "support_policy_v1"


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(argv)
    return code, buf.getvalue()


class TestSarifOutput(unittest.TestCase):
    def test_passing_run_emits_empty_sarif_results(self) -> None:
        code, out = _run_cli(
            [
                "run",
                "--dataset",
                str(FIXTURE_DIR / "dataset.json"),
                "--traces",
                str(FIXTURE_DIR / "baseline_traces.json"),
                "--format",
                "sarif",
            ]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["version"], "2.1.0")
        self.assertEqual(payload["runs"][0]["tool"]["driver"]["name"], "agent-eval-gate")
        self.assertEqual(payload["runs"][0]["results"], [])

    def test_regression_run_emits_sarif_rules_and_results(self) -> None:
        code, out = _run_cli(
            [
                "run",
                "--dataset",
                str(FIXTURE_DIR / "dataset.json"),
                "--traces",
                str(FIXTURE_DIR / "candidate_regress_traces.json"),
                "--baseline",
                str(FIXTURE_DIR / "baseline_traces.json"),
                "--format",
                "sarif",
            ]
        )
        self.assertEqual(code, 1)
        payload = json.loads(out)
        self.assertEqual(payload["version"], "2.1.0")
        run = payload["runs"][0]
        rules = {r["id"] for r in run["tool"]["driver"]["rules"]}
        results = run["results"]
        self.assertGreater(len(results), 0)
        for item in results:
            self.assertIn(item["ruleId"], rules)
            self.assertIn(item["level"], ("error", "warning", "note"))
            self.assertTrue(item["message"]["text"])
            uri = item["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
            self.assertTrue(uri.endswith("candidate_regress_traces.json"))


if __name__ == "__main__":
    unittest.main()

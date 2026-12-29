"""Unit tests for PropositionGroundednessJudge, RAG Inspector, Mutation Lab, and Cost Guard."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval_gate.adapters import ReplayAdapter
from agent_eval_gate.cli import main
from agent_eval_gate.gate import evaluate_release_gate
from agent_eval_gate.inspector import inspect_trace, render_inspector_html
from agent_eval_gate.judge import (
    HeuristicGroundednessJudge,
    PropositionGroundednessJudge,
    compare_judges,
)
from agent_eval_gate.metrics import estimate_model_migration_cost, evaluate_dataset
from agent_eval_gate.models import (
    AgentTrace,
    EvalCase,
    EvalDataset,
    GateThresholds,
    JudgeCalibrationSample,
    RetrievedDoc,
    ToolCall,
)
from agent_eval_gate.mutations import render_mutation_html, run_mutation_suite


class TestPropositionJudgeInspectorMutationsCost(unittest.TestCase):
    def test_proposition_judge_catches_entity_reversal_and_number_misattribution(self) -> None:
        heur = HeuristicGroundednessJudge()
        prop = PropositionGroundednessJudge()

        ctx_rev = ("Alice approved Bob's request.",)
        sc_heur_rev = heur.score("Bob approved Alice's request.", ctx_rev)
        sc_prop_rev = prop.score("Bob approved Alice's request.", ctx_rev)
        self.assertGreater(sc_heur_rev, 0.7)  # Bag-of-words baseline fooled by identical vocab
        self.assertLess(sc_prop_rev, 0.3)

        ctx_num = (
            "Refunds are available within 30 days. "
            "Premium support is available for 90 days.",
        )
        sc_heur_num = heur.score("Refunds are available within 90 days.", ctx_num)
        sc_prop_num = prop.score("Refunds are available within 90 days.", ctx_num)
        self.assertGreaterEqual(sc_heur_num, 0.8)  # Global numbers set fooled across sentences
        self.assertLess(sc_prop_num, 0.3)

        grounded_num = prop.score("Refunds are available within 30 days.", ctx_num)
        self.assertGreater(grounded_num, 0.85)

    def test_rag_evidence_inspector_classification_and_html(self) -> None:
        trace = AgentTrace(
            case_id="rag-inspect-1",
            answer=(
                "Refunds are allowed within 30 days. "
                "Alice rejected Bob's request. "
                "Free lifetime shipping is always included."
            ),
            retrieved_docs=(
                RetrievedDoc("doc-policy", "Refunds are allowed within 30 days."),
                RetrievedDoc("doc-auth", "Alice approved Bob's request."),
            ),
        )
        report = inspect_trace(trace)
        statuses = [m.status for m in report.mappings]
        self.assertEqual(statuses, ["Supported", "Contradicted", "Unsupported"])
        html_out = render_inspector_html([report])
        self.assertIn("RAG Evidence Inspector", html_out)
        self.assertIn("Contradicted", html_out)

    def test_eval_mutation_lab_generates_and_evaluates_categories(self) -> None:
        samples = [
            JudgeCalibrationSample(
                sample_id="m1",
                answer="Alice approved Bob's request for 30 days.",
                context_docs=("Alice approved Bob's request for 30 days.",),
                human_grounded=True,
            ),
            JudgeCalibrationSample(
                sample_id="m2",
                answer="Order ORD-101 refund nahi chahiye, replace karo.",
                context_docs=("Order ORD-101 refund nahi chahiye, replace karo.",),
                human_grounded=True,
            ),
        ]
        ds = EvalDataset(
            name="mut-ds",
            version="1.0",
            cases=(
                EvalCase(
                    case_id="c1",
                    prompt="Verify and refund ORD-1",
                    expected_tools=("verify", "refund"),
                    expected_args={"refund": {"order_id": "ORD-1", "approved": True}},
                    max_tool_calls=2,
                ),
            ),
        )
        traces = [
            AgentTrace(
                case_id="c1",
                answer="Refunded ORD-1.",
                tool_calls=(
                    ToolCall("verify", {"order_id": "ORD-1"}),
                    ToolCall("refund", {"order_id": "ORD-1", "approved": True}),
                ),
            )
        ]
        rep = run_mutation_suite(samples, dataset=ds, traces=traces)
        self.assertGreaterEqual(rep.total_mutants, 12)
        self.assertIn("entity_reversal", rep.category_stats)
        self.assertIn("wrong_tool_order", rep.category_stats)
        self.assertIn("duplicate_side_effect", rep.category_stats)
        self.assertIn("approval_violation", rep.category_stats)
        self.assertGreater(rep.mutation_score_pct, 60.0)
        self.assertIn("Mutation Score", render_mutation_html(rep))

    def test_ai_cost_regression_guard_and_migration_cost(self) -> None:
        ds = EvalDataset(
            name="cost-test",
            version="1.0",
            cases=(
                EvalCase(
                    case_id="c1",
                    prompt="Refund ORD-1",
                    expected_tools=("refund",),
                    max_tool_calls=1,
                ),
            ),
        )
        base_traces = [
            AgentTrace(
                case_id="c1",
                answer="Refunded.",
                tool_calls=(ToolCall("refund", {"id": "1"}),),
                input_tokens=400,
                output_tokens=100,
                cost_usd=0.02,
            )
        ]
        cand_traces = [
            AgentTrace(
                case_id="c1",
                answer="Refunded.",
                tool_calls=(
                    ToolCall("refund", {"id": "1"}, succeeded=False),
                    ToolCall("refund", {"id": "1"}),
                    ToolCall("refund", {"id": "1"}),
                ),
                input_tokens=1600,
                output_tokens=400,
                cost_usd=0.08,
            )
        ]
        bm, _ = evaluate_dataset(ds, ReplayAdapter(base_traces))
        cm, ct = evaluate_dataset(ds, ReplayAdapter(cand_traces))
        self.assertAlmostEqual(bm.cost_per_successful_task_usd, 0.02, places=4)
        self.assertGreater(cm.retry_cost_usd, 0.0)
        report = evaluate_release_gate(
            cm,
            ct,
            baseline=bm,
            thresholds=GateThresholds(min_tool_efficiency=0.0, max_quality_drop=1.0),
        )
        self.assertFalse(report.passed)
        codes = {v.code for v in report.violations}
        self.assertIn("AEG015", codes)

        mig = estimate_model_migration_cost(
            base_traces,
            source_input_per_1k=0.005,
            source_output_per_1k=0.015,
            target_input_per_1k=0.001,
            target_output_per_1k=0.004,
        )
        self.assertLess(mig["cost_delta_pct"], 0.0)

    def test_compare_judges_and_cli_inspect_mutate(self) -> None:
        cal = [
            JudgeCalibrationSample(
                sample_id="c1",
                answer="Refunds allowed within 30 days.",
                context_docs=("Refunds allowed within 30 days.",),
                human_grounded=True,
            ),
            JudgeCalibrationSample(
                sample_id="c2",
                answer="Refunds allowed within 90 days.",
                context_docs=("Refunds allowed within 30 days. Support for 90 days.",),
                human_grounded=False,
            ),
        ]
        res = compare_judges(cal, calibration_samples=cal)
        self.assertEqual(len(res), 2)
        by_name = {r.judge_name: r for r in res}
        self.assertGreater(
            by_name["proposition_aligned"].accuracy,
            by_name["heuristic_lexical"].accuracy,
        )

        with tempfile.TemporaryDirectory() as tmp:
            t_path = Path(tmp) / "traces.json"
            c_path = Path(tmp) / "cal.json"
            h_ins = Path(tmp) / "inspect.html"
            h_mut = Path(tmp) / "mutate.html"
            t_path.write_text(
                json.dumps(
                    [
                        {
                            "case_id": "t1",
                            "answer": "Bob approved Alice.",
                            "retrieved_docs": [{"doc_id": "d1", "text": "Alice approved Bob."}],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            c_path.write_text(
                json.dumps(
                    {
                        "samples": [
                            {
                                "sample_id": "s1",
                                "answer": "Alice approved Bob.",
                                "context_docs": ["Alice approved Bob."],
                                "human_grounded": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_ins = main(["inspect", "--traces", str(t_path), "--html", str(h_ins)])
            self.assertEqual(rc_ins, 1)
            self.assertTrue(h_ins.exists())

            with contextlib.redirect_stdout(buf):
                rc_mut = main(["mutate", "--calibration", str(c_path), "--html", str(h_mut)])
            self.assertEqual(rc_mut, 0)
            self.assertTrue(h_mut.exists())


if __name__ == "__main__":
    unittest.main()

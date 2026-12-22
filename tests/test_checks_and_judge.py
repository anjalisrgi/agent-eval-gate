"""Unit tests for deterministic checks and human-calibrated groundedness judge."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval_gate.checks import (
    check_argument_correctness,
    check_retrieval_quality,
    check_task_completion,
    check_tool_call_efficiency,
    check_tool_selection,
    extract_tool_schemas,
)
from agent_eval_gate.dataset import load_calibration_samples, load_dataset
from agent_eval_gate.judge import HeuristicGroundednessJudge, calibrate_judge
from agent_eval_gate.models import AgentTrace, EvalCase, RetrievedDoc, ToolCall

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples" / "rag_agent_v1"


class TestChecksAndJudge(unittest.TestCase):
    def test_tool_selection_arguments_retrieval_and_efficiency(self) -> None:
        dataset = load_dataset(EXAMPLES_DIR / "dataset.json")
        schemas = extract_tool_schemas(dataset.tool_schemas)
        case = dataset.cases[0]  # refund-window

        good_trace = AgentTrace(
            case_id="refund-window",
            answer="Order ORD-402 is eligible for refund within 30 days.",
            tool_calls=(
                ToolCall("lookup_order", {"order_id": "ORD-402"}),
                ToolCall("search_kb", {"query": "refund window", "top_k": 3}),
            ),
            retrieved_docs=(
                RetrievedDoc("other", "Unrelated text"),
                RetrievedDoc("policy-refund-v2", "Refunds allowed within 30 days for ORD-402."),
            ),
        )
        sel, _ = check_tool_selection(case, good_trace)
        args, _ = check_argument_correctness(case, good_trace, schemas)
        recall, mrr, _ = check_retrieval_quality(case, good_trace)
        eff, _ = check_tool_call_efficiency(case, good_trace)
        ok, _ = check_task_completion(case, good_trace)

        self.assertEqual(sel, 1.0)
        self.assertEqual(args, 1.0)
        self.assertEqual(recall, 1.0)
        self.assertEqual(mrr, 0.5)
        self.assertEqual(eff, 1.0)
        self.assertTrue(ok)

    def test_invalid_arguments_forbidden_claims_and_excess_calls_are_penalized(self) -> None:
        dataset = load_dataset(EXAMPLES_DIR / "dataset.json")
        schemas = extract_tool_schemas(dataset.tool_schemas)
        case = dataset.cases[2]  # tier2-escalation

        bad_trace = AgentTrace(
            case_id="tier2-escalation",
            answer="Escalated ticket INC-881.",
            tool_calls=(
                ToolCall("escalate_ticket", {"ticket_id": "INC-881", "priority": "urgent"}),
                ToolCall("search_kb", {"query": "extra"}),
            ),
        )
        args, notes = check_argument_correctness(case, bad_trace, schemas)
        eff, _ = check_tool_call_efficiency(case, bad_trace)
        self.assertLess(args, 1.0)
        self.assertTrue(any("enum" in n for n in notes))
        self.assertEqual(eff, 0.5)

    def test_groundedness_judge_penalizes_hallucinated_numbers_and_negations(self) -> None:
        judge = HeuristicGroundednessJudge()
        ctx = ("Standard policy allows refunds within 30 days of purchase.",)
        grounded = judge.score("Refunds are allowed within 30 days of purchase.", ctx)
        hallucinated_num = judge.score("Refunds are allowed within 90 days of purchase.", ctx)
        polarity_flip = judge.score("Refunds are never allowed within 30 days.", ctx)

        self.assertGreater(grounded, 0.7)
        self.assertLess(hallucinated_num, grounded)
        self.assertLess(polarity_flip, grounded)

    def test_judge_calibration_computes_kappa_precision_recall_and_bias(self) -> None:
        samples = load_calibration_samples(EXAMPLES_DIR / "calibration.json")
        cal = calibrate_judge(samples)
        self.assertEqual(cal.sample_count, 6)
        self.assertGreaterEqual(cal.cohens_kappa, 0.65)
        self.assertGreaterEqual(cal.precision, 0.75)
        self.assertGreaterEqual(cal.recall, 0.75)


if __name__ == "__main__":
    unittest.main()

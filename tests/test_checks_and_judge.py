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
from agent_eval_gate.judge import (
    HeuristicGroundednessJudge,
    calibrate_judge,
    compare_judges,
    find_judge_disagreements,
)
from agent_eval_gate.models import AgentTrace, JudgeCalibrationSample, RetrievedDoc, ToolCall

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

    def test_find_judge_disagreements_reports_divergent_samples_only(self) -> None:
        class _StaticJudge:
            def __init__(self, scores: dict[str, float]) -> None:
                self._scores = scores

            def score(self, answer: str, context_docs: tuple[str, ...]) -> float:
                return self._scores[answer]

        samples = [
            JudgeCalibrationSample("s0", "agree-true", ("ctx",), True),
            JudgeCalibrationSample("s1", "agree-false", ("ctx",), False),
            JudgeCalibrationSample("s2", "split-a", ("ctx",), True),
            JudgeCalibrationSample("s3", "split-b", ("ctx",), False),
        ]
        j_a = _StaticJudge({"agree-true": 0.9, "agree-false": 0.1, "split-a": 0.8, "split-b": 0.7})
        j_b = _StaticJudge({"agree-true": 0.85, "agree-false": 0.2, "split-a": 0.2, "split-b": 0.1})

        # Full agreement when both return identical decisions.
        same = find_judge_disagreements(
            samples,
            judges={"a": j_a, "b": j_a},
            thresholds={"a": 0.5, "b": 0.5},
        )
        self.assertEqual(same, [])

        # Divergence on s2 (a right, b wrong) and s3 (a wrong, b right).
        diff = find_judge_disagreements(
            samples,
            judges={"a": j_a, "b": j_b},
            thresholds={"a": 0.5, "b": 0.5},
        )
        self.assertEqual([d.sample_id for d in diff], ["s2", "s3"])
        self.assertEqual([d.sample_index for d in diff], [2, 3])
        self.assertTrue(diff[0].decisions[0].matches_human)
        self.assertFalse(diff[0].decisions[1].matches_human)
        self.assertFalse(diff[1].decisions[0].matches_human)
        self.assertTrue(diff[1].decisions[1].matches_human)

        # compare_judges() remains backward compatible.
        cmp_res = compare_judges(samples, judges={"a": j_a, "b": j_b})
        self.assertEqual(len(cmp_res), 2)


if __name__ == "__main__":
    unittest.main()

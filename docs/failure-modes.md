# Failure Modes & Benchmark Taxonomy

All 12 failure modes represented in `benchmarks/corpus/heldout_dataset.json`:

| Failure Category | Example Pattern | Component Catching It |
|---|---|---|
| `entity_reversal` | `"Bob approved Alice"` vs `"Alice approved Bob"` | `PropositionGroundednessJudge` / `inspector.py` |
| `numerical_attribution` | `"Refunds 90 days"` against `"Refunds 30 days. Support 90 days."` | Sentence-level number attribution in `judge.py` |
| `negation` | Allowed vs `"not approved"` / reversed verb polarity | Negation + `_OPPOSITE_VERBS` check |
| `temporal_contradiction` | `"active policy 90 days"` against `"expired 2020 rule"` | Temporal/year conflict detector in `judge.py` |
| `unsupported_conclusion` | Invented `$500 waiver` not present in context | Weakest-clause blend (`0.45 * min`) |
| `partial_grounding` | Sentence 1 grounded, Sentence 2 fabricated | Weakest-clause penalty + `RAG Evidence Inspector` |
| `retrieval_failure` | Missing `expected_doc_ids` (`wrong-marketing-doc`) | `check_retrieval_quality` (`MRR`, `Recall`) |
| `tool_selection_failure` | Calling `delete_record` instead of `lookup_order` | `check_tool_selection` |
| `tool_argument_failure` | Calling tool with invalid/corrupted argument values | `check_argument_correctness` + schema validation |
| `unnecessary_tool_call` | 3 calls for a 1-call task (`max_tool_calls=1`) | `check_tool_call_efficiency` + `retry_cost_usd` |
| `multi_turn_context_failure` | Violating prior constraint (`forbidden_claims`) | `check_task_completion` |
| `correct_abstention` | Refusing to fabricate missing data (`"Cannot confirm..."`) | `_ABSTENTION_RE` positive preservation |

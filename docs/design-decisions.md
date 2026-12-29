# Architecture Decision Records (ADRs)

## ADR-001: Proposition & Entity-Relation Alignment over Bag-of-Words Overlap

- **Context:** Lexical overlap judges scored `"Bob approved Alice's request"` high against `"Alice approved Bob's request"` and passed `"Refunds are available within 90 days"` when `"30 days"` and `"90 days"` appeared in separate sentences of the same context.
- **Decision:** Keep `HeuristicGroundednessJudge` strictly as an ablation baseline, and make `PropositionGroundednessJudge` default. Context documents are evaluated per sentence, extracting `(subject, verb_group, object)` triples, per-sentence numeric sets, currency/time units, polarity, temporal validity markers, and explicit abstentions.
- **Consequences:** Held-out benchmark comparison on disjoint curated cases improved Cohen's kappa from `0.505` (`FAR = 33.33%`) to `1.000` (`FAR = 0.00%`) at ~`0.5 ms/sample` with zero external dependencies.

## ADR-002: Disjoint Calibration vs. Held-Out Evaluation Splits

- **Context:** Tuning groundedness classification thresholds and reporting accuracy on the same dataset inflates reported reliability.
- **Decision:** Store threshold tuning data in `benchmarks/corpus/calibration.json` (48 samples) and final evaluation cases in `benchmarks/corpus/heldout_dataset.json` (240 cases) and `heldout_judge_samples.json` (170 samples), enforcing zero sample-ID or answer overlap in tests (`test_benchmark_corpus.py`).
- **Consequences:** Prevents threshold leakage during judge comparisons and CI regression gates.

## ADR-003: Cost per Successful Task & Retry Attribution (`AEG015`)

- **Context:** Raw cost per trial hides retry amplification and quality-neutral token bloat (e.g., `+1%` accuracy at `+300%` retry cost).
- **Decision:** Compute `cost_per_successful_task_usd = total_cost_usd / successful_task_count`, attribute repeated/failed tool call costs into `retry_cost_usd` and excess calls into `unnecessary_tool_cost_usd`, and block regressions with `AEG015`.
- **Consequences:** Makes quality-vs-cost trade-offs explicit in PR summaries.

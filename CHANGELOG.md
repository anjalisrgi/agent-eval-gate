# Changelog

All notable changes to `agent-eval-gate` are documented in this file.

## [Unreleased]

## [0.2.1] - 2026-12-29

### Added
- **Statistical regression confidence (`two_proportion_significance`)**: computes baseline-vs-candidate two-proportion z-statistic, two-sided p-value, and 95% confidence flag (`completion_regression_z`, `completion_regression_p_value`) in `AggregateMetrics` baseline deltas (`gate.py`).

## [0.2.0] - 2026-12-29

### Added
- **Proposition-level groundedness judge (`PropositionGroundednessJudge`)**: sentence- and relation-aligned offline judge detecting entity reversal, cross-sentence numerical misattribution, currency/time-unit shifts, negation/opposite-verb contradictions, expired/temporal conflicts, and safe abstentions (`compare_judges()` benchmarks against `HeuristicGroundednessJudge`).
- **RAG Evidence Inspector (`agent-eval-gate inspect`)**: claim-by-claim `Supported` / `Contradicted` / `Unsupported` diagnostics with matching document excerpts and standalone HTML dashboard (`--html`).
- **Eval Mutation Lab (`agent-eval-gate mutate`)**: injects controlled text and agent-trace mutations (`numeric`, `negation`, `entity_reversal`, `currency_unit`, `unsupported_claim`, `temporal_contradiction`, `hinglish_semantic`, `wrong_tool_order`, `duplicate_side_effect`, `wrong_tool_args`, `approval_violation`, `state_transition_violation`) and measures Mutation Score (%).
- **AI Cost Regression Guard (`AEG015`)**: tracks `cost_per_successful_task_usd`, attributes `retry_cost_usd` & `unnecessary_tool_cost_usd`, adds `estimate_model_migration_cost()`, and reports Wilson 95% completion confidence intervals.
- **Disjoint benchmark corpus (`benchmarks/corpus/` & `benchmarks/run_benchmark.py`)**: strictly separated 48-sample calibration split, 170-sample held-out judge split, and 240-case held-out agent suite covering 12 failure modes.
- **Zero-key `demo` command + `docs/` engineering guides** (`architecture.md`, `design-decisions.md` ADRs, `failure-modes.md`, `benchmark-methodology.md`, `limitations.md`, `release-policy.md`).

## [0.1.0] - 2026-12-22

### Added
- Versioned golden evaluation dataset loader (`dataset.py`), deterministic replay/callable/HTTP adapters (`adapters.py`), and multi-trial runner (`metrics.py`).
- Deterministic checks for tool selection, JSON Schema + subset argument correctness, retrieval recall/MRR, task completion, tool-call efficiency, and cross-trial reliability (`checks.py`).
- Groundedness judge and human-labeled calibration metrics including precision, recall, F1, Cohen's kappa, and bias (`judge.py`).
- Baseline comparison and CI release gate (`gate.py`) blocking regressions across quality, cost, tokens, nearest-rank `p95` latency, judge kappa, and breaking tool schema changes via `toolschema-doctor` (`TSD101`–`TSD105`).
- CLI (`run`, `compare`, `calibrate`) with `text`, `json`, `markdown`, and `github` outputs, GitHub Action (`action.yml`), and example RAG/agent regression suite (`examples/rag_agent_v1/`).

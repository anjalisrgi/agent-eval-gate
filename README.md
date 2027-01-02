# agent-eval-gate

[![CI](https://github.com/anjalisrgi/agent-eval-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/anjalisrgi/agent-eval-gate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Regression testing and CI release gating framework for AI agents and RAG pipelines (`agent-eval-gate`).

## Why `agent-eval-gate`?

Schema linters check whether tool definitions are valid before deployment, but AI applications still fail in production when a model swap, prompt change, or retrieval tweak silently degrades behavior:

- **Tool selection & arguments:** Agent picks the wrong tool, omits required fields, or supplies invalid enum values.
- **RAG retrieval & groundedness:** Retriever drops key context chunks or the generator hallucinates unsupported numbers and negated claims.
- **Non-deterministic flakiness:** Single-run checks pass by luck while repeated trials flip tools or answers.
- **Cost & latency drift:** Token usage spikes or `p95` latency exceeds deployment SLOs.
- **Tool contract drift:** Downstream tool schemas introduce breaking changes (`TSD101`–`TSD105`, checked via [`toolschema-doctor`](https://github.com/anjalisrgi/toolschema-doctor)).

`agent-eval-gate` turns golden evaluation datasets, multi-trial traces, human-calibrated judges, baseline comparisons, and tool schema contracts into one deterministic CI quality gate.

## Architecture

```mermaid
flowchart LR
    DS["Versioned evaluation dataset"] --> RUN["Evaluation runner"]
    ADP["Model & agent adapters<br/>(Replay / Callable / HTTP)"] --> RUN
    RUN --> TR["Response & tool traces"]
    TR --> DET["Deterministic checks<br/>(Tool, Args, Retrieval, Efficiency, Reliability)"]
    TR --> JDG["Proposition judge & RAG Inspector<br/>(SVO relations, numbers, temporal, abstention)"]
    TR --> MUT["Eval Mutation Lab<br/>(14 text & trace mutant families)"]
    SCH["toolschema-doctor<br/>(Contract compatibility)"] --> GATE
    DET --> AGG["Quality, cost/success, retry cost & 95% CI"]
    JDG --> AGG
    AGG --> CMP["Baseline comparison"]
    CMP --> GATE{"Release thresholds met?"}
    GATE -->|"Yes"| PASS["Pass CI"]
    GATE -->|"No"| BLOCK["Block release + Regression report"]
```

Engineering guides: [Architecture](docs/architecture.md) · [ADRs](docs/design-decisions.md) · [Failure Modes](docs/failure-modes.md) · [Benchmark Methodology](docs/benchmark-methodology.md) · [Limitations](docs/limitations.md) · [Release Policy](docs/release-policy.md) · [RAG Inspector HTML Demo](docs/rag_inspector_demo.html) · [Mutation Report HTML](docs/mutation_report.html)

## Metrics & Release Checks

| Dimension | What `agent-eval-gate` Measures | Violation Code |
|---|---|---|
| Tool selection | Exact/set match against `expected_tools` | `AEG001` |
| Argument correctness | JSON Schema validation (`required`, types, `enum`, `additionalProperties`) + expected argument subset match | `AEG002` |
| Retrieval quality | Recall and Mean Reciprocal Rank (MRR) against `expected_doc_ids` | `AEG003` |
| Groundedness | Sentence-level claim support, ungrounded number detection, and polarity consistency | `AEG004` |
| Task completion | Required claims present, forbidden claims absent, zero tool/trace errors | `AEG005` |
| Tool-call efficiency | Actual tool calls vs optimal `max_tool_calls` budget | `AEG006` |
| Reliability | Multi-trial agreement across repeated runs (`task_completed` + tool sequence consistency) | `AEG007` |
| Latency SLO | Nearest-rank `p95` latency budget and baseline latency regression | `AEG008` / `AEG012` |
| Baseline quality & cost | Quality drop vs baseline, token growth %, mean cost/trial growth %, `cost_per_successful_task_usd` regression, retry/extra-tool attribution | `AEG009`–`AEG011`, `AEG015` |
| Tool contract compatibility | Breaking schema regressions (`TSD101`–`TSD105`) via `toolschema-doctor` | `AEG013` |
| Judge calibration | Inter-rater agreement (`Cohen's kappa`), `FAR`, `FRR`, precision, recall, F1, Wilson 95% CI | `AEG014` |

## Held-Out Judge Comparison & Failure Coverage (`benchmarks/`)

Measured offline on **strictly separated splits** (`48` calibration samples for threshold selection, `240` held-out agent cases across 12 failure modes, and `170` held-out groundedness samples; disjoint IDs and answers enforced in CI; broader real-world validation remains under evaluation):

| Judge | Accuracy (95% Wilson CI) | FAR | FRR | Precision / Recall / F1 | Cohen's kappa | Mean Latency |
|---|---|---|---|---|---|---|
| `heuristic_lexical` (bag-of-context baseline) | `75.29%` (`[68.30%, 81.17%]`) | `33.33%` | `16.28%` | `72.00%` / `83.72%` / `77.42%` | `0.505` | `0.160 ms` |
| `proposition_aligned` (default v0.2.0) | `100.00%` (`[97.79%, 100.00%]`) | `0.00%` | `0.00%` | `100.00%` / `100.00%` / `100.00%` | `1.000` | `0.432 ms` |

Across the curated `48`-sample calibration set, **Eval Mutation Lab** caught **108 of 112** injected changes (96.43%), including all 20 rate changes. Four changes removing `"not"` from an abstention still escaped detection.

`rate_drift` shifts the first nonzero percentage or basis-point rate by one decimal place (for example, `15%` becomes `1.5%`). `policy_inversion` flips a policy term such as `required` to `optional` or `refundable` to `non-refundable`. The calibration set has no matching policy terms, so that category is covered separately in the unit tests.

## Installation

```bash
pip install "agent-eval-gate-cli[contracts]"
```

Or without optional `toolschema-doctor` contract checks:

```bash
pip install agent-eval-gate-cli
```

Or from a local checkout:

```bash
pip install --no-deps -e .
```

## Quick Start

### 1. Calibrate the groundedness judge against human labels

```bash
agent-eval-gate calibrate --dataset examples/rag_agent_v1/calibration.json
```

Observed output:

```text
Calibration (6 samples): threshold=0.50 | precision=100.00% | recall=100.00% | kappa=1.000 | bias=+0.000
```

### 2. Establish a baseline evaluation report

```bash
agent-eval-gate run \
  --dataset examples/rag_agent_v1/dataset.json \
  --traces examples/rag_agent_v1/baseline_traces.json \
  --calibration examples/rag_agent_v1/calibration.json \
  -o baseline_report.json
```

Observed output:

```text
agent-eval-gate [PASS]: rag-support-agent v1.2.0 (3 cases, 6 trials)
  Tool selection: 100.0% | Args: 100.0% | Efficiency: 100.0%
  Retrieval recall: 100.0% (MRR 1.000) | Groundedness: 89.9%
  Task completion: 100.0% | Reliability: 100.0%
  Cost: $0.00155/trial (467.5 tokens) | Latency p50=327.5 ms p95=430.0 ms
```

### 3. Block regressions and breaking tool contracts on candidate releases

```bash
agent-eval-gate run \
  --dataset examples/rag_agent_v1/dataset.json \
  --traces examples/rag_agent_v1/candidate_regress_traces.json \
  --baseline baseline_report.json \
  --baseline-tools examples/rag_agent_v1/tools_v1.json \
  --candidate-tools examples/rag_agent_v1/tools_v2_breaking.json \
  --calibration examples/rag_agent_v1/calibration.json \
  --format text
```

Observed output (exits `1` to block CI):

```text
agent-eval-gate [BLOCKED]: rag-support-agent v1.2.0 (3 cases, 4 trials)
  Tool selection: 87.5% | Args: 81.2% | Efficiency: 79.2%
  Retrieval recall: 50.0% (MRR 0.500) | Groundedness: 29.7%
  Task completion: 0.0% | Reliability: 28.3%
  Cost: $0.00385/trial (992.5 tokens) | Latency p50=1115.0 ms p95=1400.0 ms

Gate violations:
  [ERROR] AEG002: argument_correctness (0.812) fell below floor 0.900
  [ERROR] AEG003: retrieval_recall (0.500) fell below floor 0.800
  [ERROR] AEG004: groundedness_score (0.297) fell below floor 0.800
  [ERROR] AEG005: task_completion_rate (0.000) fell below floor 0.850
  [ERROR] AEG007: reliability_consistency (0.283) fell below floor 0.850
  [ERROR] AEG009: tool_selection_accuracy regressed by -0.125 (baseline 1.000 -> candidate 0.875, max drop 0.050)
  ...
  [ERROR] AEG010: Token consumption grew by +112.3% (467.5 -> 992.5, limit +20.0%)
  [ERROR] AEG011: Mean cost per trial grew by +148.4% ($0.00155 -> $0.00385, limit +20.0%)
  [ERROR] AEG012: p95 latency regressed by +225.6% (430.00 ms -> 1400.00 ms, limit +25.0%)
  [ERROR] AEG013: Detected 1 breaking tool schema contract change(s): TSD103 search_kb ($.required)
```

### 4. Inspect RAG claims sentence-by-sentence (`inspect`) & test suite strength (`mutate`)

```bash
agent-eval-gate demo --html docs/rag_inspector_demo.html
agent-eval-gate inspect --traces examples/rag_agent_v1/candidate_regress_traces.json --html inspector.html
agent-eval-gate mutate --calibration benchmarks/corpus/calibration.json --html mutation.html
agent-eval-gate inspect --traces examples/rag_agent_v1/candidate_regress_traces.json --format markdown
agent-eval-gate mutate --calibration benchmarks/corpus/calibration.json --format markdown
```

### 5. Multi-Turn Support Policy Example (`examples/support_policy_v1/`)

`examples/support_policy_v1/` provides a compact offline customer-support policy fixture (4 cases, 8 baseline traces, 8 regression traces across 2 evaluation trials per case, and 8 balanced calibration samples) demonstrating release gating on tool selection (`AEG001`) and groundedness (`AEG004`):

- **Scenarios:** refund eligibility (`refund-eligibility-multiturn`), order cancellation cutoff (`order-cancel-cutoff-multiturn`), express shipping delay (`shipping-delay-multiturn`), and standard warranty coverage (`warranty-coverage-multiturn`).
- **Multi-turn representation:** Each case encodes prior customer/agent dialogue turns inside `prompt` using the standard dataset schema, while repeated `trial` entries (`0` and `1`) measure cross-trial evaluation reliability.
- **Offline & synthetic:** All order/policy IDs, trace metrics (tokens, latency, cost), and calibration reference labels are synthetic placeholders; running the fixture requires no API keys, credentials, network inference calls, or paid services.

Run from the repository root (works on both Windows PowerShell and Linux/macOS shells):

```bash
# 1. Calibrate groundedness judge (exits 0; measured threshold=0.55, kappa=1.000)
agent-eval-gate calibrate --dataset examples/support_policy_v1/calibration.json

# 2. Baseline evaluation (exits 0; measured tool selection=100.0%, groundedness=96.4%)
agent-eval-gate run --dataset examples/support_policy_v1/dataset.json --traces examples/support_policy_v1/baseline_traces.json --calibration examples/support_policy_v1/calibration.json

# 3. Regression evaluation (exits 1 to demonstrate successful regression blocking)
agent-eval-gate run --dataset examples/support_policy_v1/dataset.json --traces examples/support_policy_v1/candidate_regress_traces.json --baseline examples/support_policy_v1/baseline_traces.json --calibration examples/support_policy_v1/calibration.json
```

In the regression run, exit code `1` is expected and indicates the release gate successfully blocked the candidate on:

- **`AEG001`** (`tool_selection_accuracy` dropped to `0.479`, below the `0.850` floor) due to missing/incorrect support tool calls.
- **`AEG004`** (`groundedness_score` dropped to `0.080`, below the `0.800` floor) due to contradictory or unsupported policy claims (alongside downstream `AEG002`, `AEG005`, `AEG009`, and `AEG015` violations).

## Python Library Usage

```python
from pathlib import Path
from agent_eval_gate import (
    CallableAdapter,
    calibrate_judge,
    evaluate_dataset,
    evaluate_release_gate,
    load_calibration_samples,
    load_dataset,
)

dataset = load_dataset(Path("examples/rag_agent_v1/dataset.json"))
cal = calibrate_judge(load_calibration_samples(Path("examples/rag_agent_v1/calibration.json")))
metrics, trials = evaluate_dataset(
    dataset,
    CallableAdapter(my_agent_fn),
    trials=3,
    groundedness_threshold=cal.threshold,
)
report = evaluate_release_gate(metrics, trials, calibration=cal)
raise SystemExit(report.exit_code)
```

## Design Decisions & Limitations

- **Zero mandatory runtime dependencies:** Core evaluation, proposition alignment, RAG inspection, mutation testing, and statistical gating run on Python 3.10+ stdlib (`json`, `math`, `statistics`, `urllib.request`) with no paid API keys required; [`toolschema-doctor`](https://github.com/anjalisrgi/toolschema-doctor) is integrated via `[contracts]`.
- **Proposition alignment + pluggable LLM judges:** `PropositionGroundednessJudge` aligns each answer sentence against individual retrieved sentences to catch role reversals (`Alice approved Bob` vs `Bob approved Alice`), misattributed numbers across sentences, time/currency shifts, and expired policies, while swapping cleanly for `CallableJudge` when using external LLM graders.
- **Disjoint benchmark splits & nearest-rank SLOs:** Thresholds are tuned solely on `calibration.json` before evaluating held-out suites; `p95_latency_ms` uses exact nearest-rank indexing (`math.ceil(0.95 * n) - 1`).
- **Zero baselines, missing data & paired churn:** Relative percentage increases from `0` are reported explicitly as `zero_to_zero` or `undefined_zero_baseline` in `metric_decisions` (never silently shown as `+0.0%`), missing/non-finite (`NaN`) quality or latency values fail closed, `0` successful candidate trials mark `cost_per_successful_task_usd` as `no_successful_trials`, and absent judge calibration is distinct from a valid `cohens_kappa == 0.0`. Configure optional absolute thresholds or `require_calibration` / `require_tool_contracts` / `fail_on_undefined_baseline` on `GateThresholds`. See [`examples/paired_case_churn_example.md`](examples/paired_case_churn_example.md) for an illustrative example showing how 10 losses and 10 recoveries can leave aggregate completion rate unchanged.

## GitHub Actions

```yaml
- uses: anjalisrgi/agent-eval-gate@v0.2.0
  with:
    dataset: evals/dataset.json
    traces: evals/candidate_traces.json
    baseline: evals/baseline_report.json
    baseline-tools: tools/v1.json
    candidate-tools: tools/v2.json
    calibration: evals/calibration.json
```

## Tests

Measured locally on Python 3.12.10 (Windows 11): **16 passed**.

```bash
python -X warn_default_encoding -W error::EncodingWarning -W error::ResourceWarning -m unittest discover -s tests -v
```

## License

MIT License — see [LICENSE](LICENSE).

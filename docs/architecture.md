# Architecture

`agent-eval-gate` provides an offline-capable release-gating, RAG verification, mutation analysis, and cost governance pipeline for agentic systems:

```mermaid
flowchart LR
    DS["EvalDataset + Traces"] --> AD["Adapters (Replay / Callable / HTTP)"]
    AD --> CHK["checks.py (tools, args, retrieval, efficiency, completion)"]
    AD --> JDG["judge.py (PropositionGroundednessJudge vs Heuristic)"]
    CHK --> MET["metrics.py (Wilson 95% CI, Cost/Success, Retry Cost)"]
    JDG --> INS["inspector.py (RAG Evidence Inspector + HTML)"]
    JDG --> MUT["mutations.py (Eval Mutation Lab + Mutation Score)"]
    MET --> GATE["gate.py (AEG001-AEG015 Policy & Baseline Deltas)"]
    CONT["toolschema-doctor diff"] --> GATE
```

## Module Map

- `models.py`: Dataclasses for traces, golden cases, calibration metrics (`FAR`, `FRR`, `95% CI`), judge comparisons, trial evaluations (retry/unnecessary-tool attribution), aggregate metrics (`cost_per_successful_task_usd`), and release violations.
- `judge.py`: Sentence- and relation-aligned `PropositionGroundednessJudge` plus legacy lexical `HeuristicGroundednessJudge`, Wilson score confidence intervals, calibration threshold tuning, and disjoint held-out judge comparison (`compare_judges`).
- `inspector.py`: Claim-to-evidence mapper classifying sentences as `Supported`, `Contradicted`, or `Unsupported` with diagnostic reasons and HTML dashboards.
- `mutations.py`: Controlled semantic and trace fault injector (**Eval Mutation Lab**) measuring escape rates across numeric, negation, entity reversal, currency/unit, temporal, Hinglish, tool-order, duplicate side-effect, wrong-arg, state-transition, and approval bypass mutations.
- `metrics.py` & `gate.py`: Release gate comparing quality, reliability consistency, schema contract compatibility, `cost_per_successful_task_usd`, retry/redundant-tool cost, and `p95` latency (`AEG001`–`AEG015`).

# Changelog

All notable changes to `agent-eval-gate` are documented in this file.

## [Unreleased]

## [0.1.0] - 2026-12-22

### Added
- Versioned golden evaluation dataset loader (`dataset.py`), deterministic replay/callable/HTTP adapters (`adapters.py`), and multi-trial runner (`metrics.py`).
- Deterministic checks for tool selection, JSON Schema + subset argument correctness, retrieval recall/MRR, task completion, tool-call efficiency, and cross-trial reliability (`checks.py`).
- Groundedness judge and human-labeled calibration metrics including precision, recall, F1, Cohen's kappa, and bias (`judge.py`).
- Baseline comparison and CI release gate (`gate.py`) blocking regressions across quality, cost, tokens, nearest-rank `p95` latency, judge kappa, and breaking tool schema changes via `toolschema-doctor` (`TSD101`–`TSD105`).
- CLI (`run`, `compare`, `calibrate`) with `text`, `json`, `markdown`, and `github` outputs, GitHub Action (`action.yml`), and example RAG/agent regression suite (`examples/rag_agent_v1/`).

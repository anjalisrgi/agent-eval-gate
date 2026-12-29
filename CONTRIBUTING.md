# Contributing to `agent-eval-gate`

Contributions are welcome — especially new **Eval Mutation Lab** mutant generators, agent/framework adapters, RAG groundedness test fixtures, and benchmark cases!

## Quick Dev Setup

```bash
pip install --no-deps -e .
python -X warn_default_encoding -W error::EncodingWarning -W error::ResourceWarning -m unittest discover -s tests -v
python benchmarks/run_benchmark.py
```

## Ideas for Good First Contributions

1. **New Eval Mutation Lab Mutants (`src/agent_eval_gate/mutations.py`):** Add realistic semantic corruptions (e.g., unit/percentage drift, partial tool argument mismatches) along with tests and negative controls.
2. **Framework & HTTP Agent Adapters (`src/agent_eval_gate/adapters.py`):** Add trace capture wrappers or retry-aware adapters compatible with `AgentAdapter`.
3. **Held-Out RAG / Agent Failure Fixtures (`benchmarks/` / `examples/`):** Contribute cleanly separated synthetic failure traces paired with regression gates.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).

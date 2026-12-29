---
name: Good first issue / enhancement
about: Propose a new mutation generator, agent adapter, or benchmark fixture
title: ""
labels: ["good first issue", "help wanted"]
---

## Goal

Describe the Eval Mutation Lab operator, adapter, or evaluation check to add.

## Acceptance criteria

- Zero mandatory runtime dependencies (Python 3.10+ stdlib only)
- Tests added in `tests/` passing under `python -X warn_default_encoding -W error::EncodingWarning -W error::ResourceWarning -m unittest discover -s tests -v`
- Benchmark scripts continue to enforce disjoint splits

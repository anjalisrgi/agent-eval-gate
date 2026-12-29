# Scope & Limitations

1. **Offline Structural NLP vs. Frontier LLM Judges:** `PropositionGroundednessJudge` uses deterministic regex/SVO triple extraction, number/unit binding, negation, and year/expiry checks so CI suites remain reproducible with zero paid API keys. Deep paraphrase entailment or multi-hop implicit reasoning may still require plugging a frontier model via `CallableJudge`.
2. **Abstention Pattern Heuristic:** Abstention detection (`_ABSTENTION_RE`) assumes explicit refusal phrases without invented numeric values; overly terse refusals outside the pattern library can be customized or routed to a `CallableJudge`.
3. **Benchmark Provenance:** The 48-sample calibration and 240-case held-out corpus are author-constructed adversarial templates covering 12 failure modes rather than production enterprise logs.
4. **Mutation Scope:** `Eval Mutation Lab` mutates English/Hinglish claims and structured `ToolCall` traces deterministically rather than rewriting full multi-file application source code (for Python source AST mutation testing, use companion tool [`testtruth`](https://github.com/anjalisrgi/testtruth)).

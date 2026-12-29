# Benchmark Methodology

`benchmarks/run_benchmark.py` measures evaluation judge accuracy, failure detection across 12 taxonomies, and mutation detection without external LLM calls:

1. **Strict Split Isolation:**
   - **Calibration split:** `benchmarks/corpus/calibration.json` (`48` labeled samples). Used exclusively to select optimal classification thresholds (`argmax cohens_kappa`).
   - **Held-out split:** `benchmarks/corpus/heldout_dataset.json` (`240` cases across 72 clean passes + 14 cases per 12 failure modes) and `heldout_judge_samples.json` (`170` labeled groundedness items). Disjointness is asserted in CI (`test_benchmark_corpus.py`).
2. **Metrics Reported:**
   - False Acceptance Rate (`FAR = FP / (FP + TN)`)
   - False Rejection Rate (`FRR = FN / (FN + TP)`)
   - Precision, Recall, F1, Accuracy, Cohen's kappa, Systematic Bias
   - Wilson 95% binomial score confidence interval (`ci_95_low`, `ci_95_high`)
   - Mean evaluation latency (`ms/sample`) and Mutation Score (%)
3. **Provenance Statement:** All corpus scenarios are curated domain templates authored to stress specific structural failure classes. External multi-domain human annotation studies remain ongoing work.

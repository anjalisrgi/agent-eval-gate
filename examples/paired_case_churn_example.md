# Example: Paired Case Churn vs Overall Pass Rate

> **Illustrative example (synthetic):** This example demonstrates why aggregate
> pass rate alone can hide real regressions on paired evaluation IDs.

Suppose a 100-case evaluation suite runs identically keyed `(case_id, trial)`
items before and after a prompt/model change:

- **Baseline:** 80 passed (`case-0`..`case-79`), 20 failed (`case-80`..`case-99`) -> **80.0%**
- **Candidate:** 10 baseline passes regressed (`case-0`..`case-9` -> **10 losses**), while 10 baseline failures recovered (`case-80`..`case-89` -> **10 recoveries**) -> **80.0%**

Aggregate `task_completion_rate_delta` is **`0.0`**, so an aggregate-only check
sees zero change. Passing `baseline_trials` alongside `trials` to
`evaluate_release_gate()` surfaces the exact paired breakdown in
`metric_decisions`:

```json
{
  "metric": "paired_trials",
  "status": "paired",
  "shared_pairs": 100,
  "losses": 10,
  "recoveries": 10,
  "unchanged_pass": 70,
  "unchanged_fail": 10,
  "baseline_only": [],
  "candidate_only": []
}
```

The existing two-proportion z-test (`two_proportion_significance`) is preserved
unchanged for aggregate statistical reporting.

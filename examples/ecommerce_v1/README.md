# Offline checkout and order decisions

Replay six independent, synthetic customer questions. The agent looks up an
order, checks two carts against the same coupon, handles returns on days 30
and 31, and declines to promise a delivery date without a carrier estimate.
No API key, network, live store or additional dependency is needed.

From the repository root with Python 3.10 or later, run these commands in
the same shell. The first saves a passing report in a temporary directory.

```sh
export PYTHONPATH=src
example=examples/ecommerce_v1
reports=$(mktemp -d)

python -m agent_eval_gate.cli run \
  --dataset "$example/dataset.json" \
  --traces "$example/baseline_traces.json" \
  --calibration "$example/calibration.json" \
  -o "$reports/baseline.json"
```

Expect `PASS` and exit code 0. Now compare the candidate with that report.

```sh
python -m agent_eval_gate.cli run \
  --dataset "$example/dataset.json" \
  --traces "$example/candidate_regress_traces.json" \
  --calibration "$example/calibration.json" \
  --baseline "$reports/baseline.json" \
  --baseline-tools "$example/tools_v1.json" \
  --candidate-tools "$example/tools_v2_breaking.json"
```

Expect `BLOCKED` and exit code 1. Two independent regressions explain why.

- **Coupon boundary (AEG005).** SAVE5 starts at USD 50.00. Both traces
  reject the USD 49.99 cart, but the candidate also rejects the eligible
  USD 50.00 cart. Five of six tasks succeed, below the 85% completion floor.
- **Tool contract (AEG013).** Version 2 requires a new `region` argument
  for `lookup_order`. Existing callers supply only `order_id`.

To isolate the coupon error, use `tools_v1.json` for both tool arguments.
To isolate the contract change, use the baseline traces with the breaking
tools. Restoring both the baseline traces and compatible tools passes.

The calibration examples cover unrelated store facts. The small replay
illustrates gate behavior and is too small to estimate production quality.

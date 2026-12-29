# Release Policy

- Follows Semantic Versioning (`MAJOR.MINOR.PATCH`).
- Every tagged release must pass:
  - Full `unittest` suite with `-W error::EncodingWarning -W error::ResourceWarning` across Python 3.10–3.13 on Ubuntu and Windows.
  - `benchmarks/run_benchmark.py` verifying calibration/held-out split separation and judge kappa thresholds.
  - End-to-end release-gate regression blocking check in `.github/workflows/ci.yml` (`agent-eval-gate run` failing with exit code `1` on injected regression).

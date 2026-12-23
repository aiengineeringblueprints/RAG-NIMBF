# Blueprint regression reference runs and holdout result (issue #69)

Date: 2026-12-23

## Summary
Ran the baseline (twice) and current best on the dev split and both once on
holdout. Current best was not confirmed, and the measured run-to-run noise was
above `min_improvement`, which is now 0.03. Numbers and run directories:
[Blueprint Regression Benchmark](../blueprint-regression-benchmark.md#reference-runs-69).

## Changes
- `experiments/blueprint-regression/criteria.yaml`: `min_improvement` 0.02 ->
  0.03; threshold rationale updated with the measured noise. Guardrails
  unchanged.
- `experiments/blueprint-regression/current-best.yaml`: header marks the config
  as provisional / not confirmed (comment only).
- `tests/test_regression_benchmark.py`: the committed criteria must not accept
  the measured noise (+0.0204 `answer_correctness`).
- `doc/blueprint-regression-benchmark.md`: reference-run results, verdicts,
  threshold rationale; `doc/00-README.md` index entry.

## Behaviour changes and migration
`compare` now needs a gain of at least 0.03 in the primary metric to accept,
including the `bert_score_f1` fallback used by RAGAS-free screening. Re-running
`compare` on older runs can turn an `accept` into `inconclusive`. Records in
`doc/radar/verdicts.json` are not rewritten.

## Verification
- Full test suite: 1478 passed.
- Spark runs: 3 x 500 dev and 2 x 200 holdout questions, all completed,
  `config_check: ok` for all three comparisons.
- Comparisons re-run with the new criteria: current best `reject` on dev and
  holdout (latency), baseline repeat `inconclusive`.

## Follow-ups
- The noise floor rests on a single repeat pair, on dev only.
- December sweeps (`doc/ragas-runtime.md`) suggest query refinement off is a
  better candidate than current best. Confirming it would use holdout again.
- The latency difference between dev (+76 %) and holdout (+44 %) is unexplained.

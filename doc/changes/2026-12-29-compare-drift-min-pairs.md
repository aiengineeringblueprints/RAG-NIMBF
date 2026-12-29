# Judge drift needs at least 30 identical pairs

Date: 2026-12-29

## Summary
`compare` estimated the judge drift (#161) from any number of pairs with
identical judge input. In a Blueprint hybrid comparison two such pairs differed
by +0.34 in `answer_correctness`, which turned a measured +0.065 into "−0.278
without drift". The drift is now estimated only from 30 identical pairs on.

## Changes
- `MIN_DRIFT_PAIRS = 30` in `benchmark/regression/metrics.py`.
- `benchmark/regression/compare.py`: below the minimum, `judge_drift[...].drift`
  is `null`, no `drift_corrected` entry is written and the verdict is not
  checked against a drift. Identical pairs still share one judgment.
- `benchmark/regression/report.py`: the report says how many identical pairs
  there were and how many are needed.
- Guide: `doc/blueprint-regression-benchmark.md`, section "Judge drift".

The threshold is a rule of thumb, not derived from a power analysis. The reranker
pilot, where the drift was first seen, had 281–430 identical pairs per arm.

## Behaviour changes and migration
Comparisons with fewer than 30 identical pairs can change from `inconclusive` to
the verdict as scored. Rerun `compare`; no rescoring is needed. A change that
rewrites nearly every answer has no protection against drift, as before when it
had no identical pair at all: judge such runs in the same session.

## Verification
New test `test_too_few_identical_pairs_give_no_drift_estimate` (29 pairs,
failed before the fix); existing drift tests scaled to 30 pairs. Full suite: 1543
passed.

## Follow-ups
- Recompute the Blueprint comparisons of 2026-12-28 (hybrid, reranker) with this
  rule and record them with the other presentation evidence runs.

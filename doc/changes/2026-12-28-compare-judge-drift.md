# compare: judge drift between rescore sessions no longer decides a verdict

Date: 2026-12-28

## Summary
Issue #161. RAGAS scores of the same input drift between judging sessions
(up to +0.026 `answer_correctness` in the
[reranker pilot](2026-12-28-reranker-pilot-results.md)), which is close to
`min_improvement` 0.03. `compare` now gives identical inputs one judgment and
accepts or rejects only when the verdict survives the measured drift.

## Changes
- `benchmark/regression/compare.py`: pairs with identical judge input take the
  reference run's score (`answer_correctness`: same answer; `faithfulness`:
  same answer and recorded contexts). `judge_drift` holds per RAGAS metric the
  number of such pairs and the mean score difference the judge gave them.
  `drift_corrected` (delta, CI) subtracts it from the other pairs. When the
  decision differs between the two, the verdict is `inconclusive`.
- `benchmark/regression/report.py`: "Judge drift" block per comparison.
- No new config knob, no change to the rescorer, no new judge calls: existing
  sidecars work.

## Behaviour changes and migration
RAGAS deltas, CIs and candidate means of earlier comparisons change when
re-run, and some `accept` / `reject` verdicts become `inconclusive`.
The Qwen3 screening record in `doc/radar/verdicts.json` changed from
`accepted` to `inconclusive`.

## Verification
Six tests in `tests/test_regression_benchmark.py` (shared judgment, accept
with and without drift, faithfulness contexts, report). The fixtures in
`tests/test_radar_protocol.py` gave baseline and candidate the same answer with
different scores; the candidate now answers differently.

The reranker pilot sidecars compared again (`answer_correctness` delta vs
baseline):

| Arm | Identical pairs | Drift on them | Delta | Delta without drift | Verdict (before) |
|---|---|---|---|---|---|
| MiniLM | 300 | -0.004 | +0.012 | +0.013 | inconclusive (inconclusive) |
| bge | 302 | +0.018 | +0.010 | +0.003 | inconclusive (inconclusive) |
| Qwen3 | 281 | +0.020 | +0.034 | +0.026 | inconclusive (accept) |
| mxbai | 430 | +0.026 | +0.010 | +0.006 | inconclusive (accept) |

mxbai also has 277 identical `faithfulness` pairs: drift +0.070, delta without
drift -0.002, so its earlier faithfulness gain of +0.068 was the judge.

## Follow-ups
- A candidate with no identical pair (e.g. another generator) has no drift
  estimate and no protection.
- Sharing works on pairs scored in both runs. A judgment missing on one side
  is not taken from the other, so it still counts against coverage, and a
  metric below the threshold reports no drift.
- One drift value is assumed for changed and unchanged answers.
- `faithfulness` has no drift estimate for MiniLM, bge and Qwen3: a reranker
  changes the context set of every question. Their faithfulness deltas
  (Qwen3 +0.118) may contain a shift like the +0.070 seen for mxbai. Judging
  reference and candidate in one session would remove it.

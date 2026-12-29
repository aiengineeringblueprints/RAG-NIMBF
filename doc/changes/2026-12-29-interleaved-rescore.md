# Judge compared runs in one mixed queue

Date: 2026-12-29

## Summary
`scripts/rescore_ragas.py --interleave` judges several runs together. Judging
them one after the other let a moving judge level look like a candidate effect:
the Qwen3 reranker test (#141) measured `answer_correctness` +0.035 in one
session and -0.007 in the repeat.

## Changes
- `scripts/rescore_ragas.py`: `rescore_interleaved()` and the flags
  `--interleave`, `--batch-size`. Samples are queued by sample index, runs in
  random order within an index, and judged in batches; every batch rewrites the
  sidecars, and a rerun judges only the missing scores. The sidecar format is
  unchanged, so `compare` needs no change.
- `doc/blueprint-regression-benchmark.md`: section "Judge drift".

## Behaviour changes and migration
None without the flag. Verdicts from runs judged one after the other can rest
on judge drift; rejudge them mixed before quoting a quality delta.

## Verification
- `tests/test_rescore_ragas_script.py`: 4 new tests (mixed batches, resume
  after a failed batch, no judge mixing, CLI).
- Why it was needed: the same baseline config judged twice. 368 identical
  answers, same judge `openai:deepseek-v4-flash`: mean `answer_correctness`
  0.446 (judged 2026-12-28) vs 0.563 (2026-12-29); mean absolute difference per
  answer 0.171.

| reranker vs baseline, judged one after the other | run 1 | repeat |
|---|---|---|
| `answer_correctness` delta (95% CI) | +0.035 (0.021..0.049) | -0.007 (-0.026..0.013) |
| `false_refusal` delta | -0.097 | -0.092 |
| `total_seconds` | +80 % | +133 % |
| verdict | reject (latency) | reject (latency) |

## Follow-ups
- Record the mixed rejudge of the four reranker runs and the holdout pair
  (running on the Spark).
- Latencies were measured on a shared machine; re-measure on a free one.

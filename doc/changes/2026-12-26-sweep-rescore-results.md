# Critic rescore of the TechQA and EManual no-RAGAS sweeps

Date: 2026-12-26

## Summary
The sweeps `sweep-norag` (rounds 1 and 2) and `transfer-emanual-sweep` were run
without RAGAS. They have now been rescored with the pinned critic
(`openai:deepseek-v4-flash`, metrics `answer_correctness`, `faithfulness`,
`context_recall`). No swept setting raises `answer_correctness` in a way that is
clearly separable from noise.

## Changes
- Results recorded here; pointers added to `doc/ragas-runtime.md` and
  `doc/changes/2026-12-03-emanual-sweep-results.md`. No code or manifest changes.

### Method
- Sidecars: `results/Enterprise-RAG/<run>/ragas_rescore/openai_deepseek-v4-flash/`
  on the DGX Spark, produced by `python -m benchmark.reporting.ragas_rescore`.
- 16 run directories, 500 questions per cell, queue finished 2026-12-26 15:44
  with `failed: none`.
- 637 critic jobs failed (587 `OutputParserException`, 50
  `LLMDidNotFinishException`), roughly 1.4 %. Every metric has at least 95 %
  valid scores in every cell.
- Deltas are paired by `sample_id`, over questions both cells scored, with a 95 %
  bootstrap CI that resamples by question
  (`benchmark.regression.compare.Paired.bootstrap_ci`, 10 000 resamples,
  seed 0).
- About 40 comparisons x 3 metrics were made without a multiple-testing
  correction, so a few intervals exclude zero by chance.

`*` marks an interval that excludes zero.

### TechQA: query refinement off vs on (block E)

| Metric | On | Off | Delta (off - on) |
|---|---|---|---|
| `answer_correctness` | 0.552 | 0.575 | +0.021 [-0.000, +0.042] |
| `faithfulness` | 0.865 | 0.825 | -0.038 [-0.063, -0.013] * |
| `context_recall` | 0.630 | 0.618 | -0.012 [-0.040, +0.017] |

Means are over each cell's valid scores; deltas are over paired scores only.

### TechQA: noise floor
The current-best cell ran five times (refinement on). Against the block E run,
no repeat differs on any metric with an interval excluding zero; the largest
`answer_correctness` delta is +0.017 (mean range 0.547-0.567).

### TechQA round 2 vs the refinement-off base

| Cell | `answer_correctness` | `context_recall` |
|---|---|---|
| chunk size 3072 | -0.004 | +0.019 |
| chunk size 4096 | -0.006 | +0.035 * |
| top-k 15 | +0.009 | +0.033 * |
| top-k 20 | +0.006 | +0.038 * |
| hybrid alpha 0 (BM25) | -0.010 | +0.025 |
| hybrid alpha 0.1 | +0.002 | +0.025 |
| hybrid alpha 0.2 | -0.003 | +0.028 |
| Qwen3-Embedding-4B, alpha 0.3 | -0.003 | +0.026 |
| Qwen3-Embedding-4B, alpha 0.5 | +0.003 | +0.020 |
| dense only (`similarity`) | -0.005 | -0.041 * |
| guardrails off | -0.007 | +0.015 |

No `answer_correctness` or `faithfulness` interval in round 2 excludes zero.

### TechQA round 1 vs current-best of the same block
- Lower `answer_correctness`: `cs1024/co128` (-0.023 *), alpha 0.3 (-0.022 *),
  alpha 0.7 (-0.026 *). The block C current-best cell was the highest of the five
  repeats (0.567), so the two alpha deltas are probably overstated.
- Lower `context_recall`: `cs1024/co64` (-0.047 *), top-k 5 (-0.028 *).

### EManual vs the guardrails-off cell
That cell gives the same answers as the `transfer-emanual` baseline (see the
2026-12-03 sweep results), which was not rescored itself.

| Cell | `answer_correctness` | `context_recall` |
|---|---|---|
| hybrid alpha 0 (BM25) | -0.030 * | -0.075 * |
| hybrid alpha 0.3 | -0.010 | -0.012 |
| Qwen3-Embedding-4B, alpha 0.3 | -0.003 | -0.018 |
| chunk size 3072 | +0.001 | +0.011 |
| top-k 20 | +0.007 | +0.023 |

The retrieval gain of chunk size 3072 (hit@10 +6.2 pp) does not show up in
`answer_correctness`.

## Behaviour changes and migration
None.

## Verification
Numbers come from the rescore sidecars listed above; no benchmark or generation
was re-run.

## Follow-ups
- The EManual best cell (`cs3072`, top-k 20, `transfer-emanual-confirm`) is being
  rescored (started 2026-12-26 19:15, log
  `logs/rescore-emanual-confirm-20261226.log` on the Spark). Its scores are not
  in this record yet.
- Whether `current-best` should turn query refinement off is open: the
  `answer_correctness` gain is not clearly separable from zero, is below the
  regression `min_improvement` of 0.03, and comes with lower `faithfulness`.

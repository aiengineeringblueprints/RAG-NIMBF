# EManual top-k 20: critic rescore and drift control

Date: 2026-12-27

> **Superseded in part (2027-01-01):** judged mixed, top-k 20 vs. 10 differs by
> only -0.008 (-0.025..0.009); the correctness loss below is not confirmed. See
> [the mixed rejudge](2027-01-01-mixed-rejudge-results.md).

## Summary
The EManual cell `cs3072/co64`, top-k 20 (`transfer-emanual-confirm`) has been
rescored with the pinned critic. Its `answer_correctness` is lower than that of
the top-k 10 cell, and a drift control shows that most of the gap is not caused
by the critic. The [confirmation run](2026-12-03-emanual-confirm.md) preferred
top-k 20 on `bert_score_f1`; that gain comes from fewer refusals only.

## Changes
- Results recorded here; pointers added to
  [the sweep rescore](2026-12-26-sweep-rescore-results.md),
  [the confirmation run](2026-12-03-emanual-confirm.md) and
  `doc/blueprint-regression-benchmark.md` (screening funnel). No code or
  manifest changes.

### Method
- Cells: top-k 10 from `transfer-emanual-sweep-c-chunk-size`, top-k 20 from
  `transfer-emanual-confirm`; 500 questions each, generated 2026-12-03. The
  top-k 10 cell of the confirmation run itself has not been rescored.
- Critic `openai:deepseek-v4-flash`. The top-k 20 cell was rescored 2026-12-26
  19:15-20:18.
- Drift control: `answer_correctness` of the top-k 10 cell scored a second time,
  2026-12-26 21:35-22:10, on the same answers. Sidecar on the DGX Spark:
  `tmp/rescore-staging/drift-control/ragas_rescore/openai_deepseek-v4-flash/`
  (`tmp/` is gitignored), log `logs/rescore-drift-control-20261226.log`.
- Deltas are paired by `sample_id`, over questions both sides scored, with a 95 %
  bootstrap CI (`Paired.bootstrap_ci`, 10 000 resamples, seed 0). `*` marks an
  interval that excludes zero.

### Top-k 10 vs top-k 20

| Metric | k10 | k20 | Delta (k20 - k10) |
|---|---|---|---|
| `answer_correctness` | 0.651 | 0.597 | -0.054 [-0.069, -0.038] * |
| `faithfulness` | 0.822 | 0.820 | -0.003 [-0.022, +0.016] |
| `context_recall` | 0.819 | 0.845 | +0.027 [+0.005, +0.050] * |

Against the guardrails-off cell, the reference of the EManual table in the
[sweep rescore](2026-12-26-sweep-rescore-results.md), the deltas are
`answer_correctness` -0.054 *, `faithfulness` -0.005 and `context_recall`
+0.039 *.

### Drift control (`answer_correctness`)

| Comparison | First | Second | Delta |
|---|---|---|---|
| k10 original -> k10 scored again | 0.650 | 0.636 | -0.014 [-0.028, +0.001] |
| k10 scored again -> k20 | 0.636 | 0.596 | -0.040 [-0.054, -0.026] * |

- The same answers score 0.014 lower the second time, which is not clearly
  separable from zero. A single question moves by 0.12 on average.
- The top-k 20 loss remains against the control, scored the same evening.
- The control covers `answer_correctness` only.

### Why `bert_score_f1` pointed the other way

Refusals get `bert_score_f1 = 0.0` (`benchmark/custom_metrics.py`).

| Cell | `bert_score_f1` | Zeros | Mean without zeros |
|---|---|---|---|
| k10 (sweep) | 0.936 | 17 | 0.969 |
| k10 (confirm) | 0.936 | 17 | 0.969 |
| k20 (confirm) | 0.959 | 5 | 0.969 |

On the 482 questions both cells answered, `bert_score_f1` is unchanged (0.969 vs
0.969) while `answer_correctness` falls by 0.045 [-0.058, -0.032] (479 scored,
against the drift control).

## Behaviour changes and migration
None in code. Conclusions drawn from earlier records change:
- `cs3072/co64` with top-k 20 should not be treated as better than top-k 10.
- A `bert_score_f1` gain that comes with fewer zeros is not evidence of better
  answers. This applies to every judge-free screening run.

## Verification
All numbers were recomputed from the rescore sidecars and sample files on the
Spark. No benchmark or generation was re-run.

## Follow-ups
- The later chunk-size confirmation and the EManual MCP blocks
  ([2026-12-04](2026-12-04-emanual-mcp-blocks.md)) use top-k 20 with
  `cs8192/co64`. Top-k 10 has not been tested at that chunk size, and those
  cells have not been rescored.
- A shift of 0.014 between two scorings is about half of the regression
  `min_improvement` of 0.03. Close candidates should be rescored together with
  their reference. One control run is not an estimate of the critic noise floor.
- Screening runs, including the reranker pilot, should get an
  `answer_correctness` rescore before a verdict is recorded.

# Presentation evidence runs and mixed rejudge

Date: 2027-01-01

## Summary
Records the evidence runs for the 13 January 2027 presentation and the mixed
rejudge of every RAGAS comparison shown in it. Judging runs one after the other
had produced wrong results: with the runs of a comparison
[judged mixed](2026-12-29-interleaved-rescore.md), several quality gains and one
`accept` verdict disappear.

## Changes
- `experiments/presentation-2026-12/`: manifests of the evidence runs,
  `queue.sh` (runs them in blocks on the DGX Spark) and `check_smoke.py` (stops
  a block whose 5-question smoke run is broken).
- Results recorded here, with pointers added to
  [the EManual drift control](2026-12-27-emanual-k20-drift-control.md) and
  [the interleaved rescore](2026-12-29-interleaved-rescore.md). No code changes.

## Method
- Judge `openai:deepseek-v4-flash`, `nomic-embed-text:latest`,
  `scripts/rescore_ragas.py --interleave`, two passes (the second judges only
  missing scores). Outputs on the Spark in
  `results/Enterprise-RAG/*-mixed-r1/`; the original runs were not changed.
- Deltas are paired per sample, 95 % bootstrap CI resampled by question.
  Refusals and latency do not depend on the judge.
- Runs: `answer_correctness` and `faithfulness` are means over all scored
  answers, refusals included, unless stated otherwise.

## Results, judged mixed

### Blueprint, TechQA

| comparison | `answer_correctness` (95 % CI) | `faithfulness` | `total_seconds` | verdict |
|---|---|---|---|---|
| hybrid vs. baseline, dev 500 | +0.006 (-0.015..0.029) | +0.004 | +103 % | reject (latency) |
| refinement off vs. baseline, dev 500 | +0.017 (-0.004..0.037) | -0.034 | -18 % | reject (faithfulness) |
| refinement off vs. baseline, holdout 200 | +0.034 (0.000..0.069) | -0.002 | -21 % | reject (abstained) |
| refinement off, run 8 (2048/64, k10, hybrid) | +0.015 (-0.006..0.036) | -0.035 (-0.063..-0.007) | faster | none |
| current best vs. baseline, holdout 200 | +0.019 (-0.013..0.052) | — | +44 % | reject (latency) |
| Qwen3 reranker, dev 500, run 1 | +0.025 (0.005..0.045) | +0.023 | +80 % | reject (latency) |
| Qwen3 reranker, dev 500, repeat | +0.013 (-0.007..0.034) | — | +133 % | reject (latency) |

- Judged one after the other, refinement off had +0.083 on dev and was
  **accepted**; hybrid had +0.065. Neither gain exists when judged mixed.
- The holdout refinement verdict rests on `abstained` 0.94 → 0.81 on 16
  questions, which is weak evidence.
- Run 8 faithfulness on questions both variants answer: -0.015
  (-0.043..0.012).
- Retrieval effects hold: hybrid `hit@5` 0.794 → 0.883 and `false_refusal`
  -0.054; the reranker reduces `false_refusal` from about 0.29 to 0.20.

### Prompts

| comparison | `answer_correctness` | `faithfulness` |
|---|---|---|
| `answer_partial` vs. `concise`, MultiHop-RAG 1000 | +0.096 (0.075..0.117) | +0.002 (-0.025..0.030) |
| `detailed` vs. `concise`, MultiHop-RAG 1000 | -0.082 (-0.103..-0.061) | +0.292 (0.266..0.316) |
| `answer_partial` vs. `concise`, TechQA 500 | -0.021 (-0.047..0.004) | -0.060 (-0.107..-0.011) |

The prompt finding is stable. Means over answered questions: faithfulness
`concise` 0.83, `detailed` 0.91, `answer_partial` 0.74; correctness over all
questions 0.61 / 0.53 / 0.71.

### EManual top-k 20 vs. 10

`answer_correctness` 0.657 → 0.649, -0.008 (-0.025..0.009). The loss of -0.054
(-0.040 after the drift control) in
[the EManual record](2026-12-27-emanual-k20-drift-control.md) is **not
confirmed**. Top-k 20 still shows no correctness gain.

### Agentic search, MultiHop-RAG 1000

| retrieval unit | `answer_correctness` fixed → agentic | delta (95 % CI) | `faithfulness` delta |
|---|---|---|---|
| chunks (`b`) | 0.559 → 0.547 | -0.012 (-0.035..0.011) | +0.496 |
| hybrid (`f`) | 0.535 → 0.547 | +0.012 (-0.011..0.034) | +0.487 |
| whole documents (`e`) | 0.609 → 0.537 | -0.072 (-0.092..-0.051) | +0.239 |

The significant hybrid gain of +0.075 from the sequential rejudge is gone.
Refusal counts are unchanged (answerable wrongly refused 563→7, 543→12, 284→5;
unanswerable rightly refused 116→26, 27, 21 of 117).

## Runs without a judge

- MCP host, 1000 self-built questions, Qwen3.6-35B, answer matching: 241 → 727
  correct (repeat 725); tool questions 0 → 470 of 600, document questions
  241 → 257 of 400.
- MCP trust, 210 questions: 136 → 151 correct (+0.071, -0.019..0.162).
  `freshness` 0 → 35 of 50, `permission` and `unanswerable` 50 → 38 of 50 each,
  `robustness` 36 → 40 of 60. The decline detection is a phrase list and missed
  a real decline, so the `permission` and `unanswerable` numbers are **not**
  reliable enough to present. Re-judged on
  [2027-01-02](2027-01-02-rejudge-declines.md): 136 → 192.

## Behaviour changes and migration
None. Sequentially judged RAGAS deltas in earlier records should not be quoted
without a mixed rejudge.

## Verification
- Both judging streams finished without errors in any judge log.
- Manifests were run as committed (all `worker plan` counts checked before the
  queue started).
- Slides were updated to these values and rebuilt.

## Follow-ups
- Other comparisons that were judged one after the other (the TechQA and EManual
  sweeps, MCP search-as-tool on MultiHop-RAG 500) have not been rejudged.
- Latencies were measured on a shared machine.
- The MCP manifests in `experiments/enterprise-rag-mcp-{host,trust}.yaml` do
  not pin `retrieval_strategy`, so an `.env` value can break them.

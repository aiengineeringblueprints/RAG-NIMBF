# Judge-free metrics live

Date: 2026-12-20

## Summary
Three LLM-free metric families now run live next to the custom metrics when
enabled: extractive copy ceiling, embedding-based evidence attribution and
answerability (issue #137, slice 02 of spec #133). They give cheap,
repeatable diagnostics without a critic model. All are off by default; the
regression and lineage compare show them when runs record them.

## Changes

### Metrics
- New `benchmark/judge_free_metrics.py`: `compute_copy_ceiling_metrics`,
  `compute_evidence_attribution_metrics`, `compute_answerability_metrics`,
  returning `JudgeFreeMetricsResult` (means, per-sample scores, valid counts,
  skipped samples, metadata). Formulas and limits:
  [judge-free-metrics.md](../judge-free-metrics.md).
- `benchmark/custom_metrics.py`: the token-overlap of `answer_in_context` is
  now the public helper `answer_in_context_support(text, contexts)`. The
  answerability sufficiency check reuses it. The custom metric itself is
  unchanged.

### Configuration
- `config.py`: `copy_ceiling_enabled`, `copy_ceiling_max_window_sentences`,
  `evidence_attribution_enabled`, `evidence_attribution_threshold`,
  `answerability_enabled`, `answerability_sufficiency_threshold`. Each has an
  env fallback (`COPY_CEILING_ENABLED`, …) and validation (window ≥ 1,
  thresholds in (0, 1]). `benchmark/orchestration/matrix.py` parses them from
  manifests. Documented in [env-vars.md](../env-vars.md#evaluation).

### Live wiring
- `benchmark/orchestration/runner.py`: `_with_judge_free_metrics` merges the
  enabled families into the custom metrics after `relevant_sentence_recall`,
  on every adapter path. `custom_metrics_enabled` is the master switch, as
  spec #133 asks ("next to the other custom metrics under
  `custom_metrics_enabled`"). Stage
  timing is `judge_free_metrics`. Categories come from the run lineage.
  Evidence attribution builds the run's embedder (`get_embedding_model`) and
  uses `embed_documents`. If the embedder fails, only that family is skipped,
  with a warning.
- `benchmark/lineage/experiment.py`: the scorer identity records the
  settings of the enabled families as `judge_free_metrics`, including the
  attribution embedder (`<provider>/<model>`). The block is left out while all
  families (or the custom metrics) are off, so the settings of existing runs do not change.
  `judge_free_metrics.py` is added to the hashed evaluator sources.

### Compare
- `benchmark/regression/metrics.py`: `JUDGE_FREE_METRICS` names become
  per-sample compare metrics when a run recorded them. `unattributed_ratio`
  and `false_miss_rate` are added to `LOWER_IS_BETTER`. `summarize_run` adds
  the dimension `judge_free` only for runs that have the scores. Criteria
  may name them; the default `criteria.yaml` does not, and there is no
  default guardrail.
- `RUN_SELECTED_RATES` (`false_miss_rate`, `abstention_precision`) are rates
  over samples the run itself selects. A paired compare on the samples both
  runs scored drops exactly the samples whose behaviour changed (review
  repro: real abstention precision 0.5 → 0.0, paired delta 0). They are
  therefore reported per run in the `judge_free` dimension only, and
  `benchmark/lineage/runs.py:per_sample_metrics` leaves them out too.
- [blueprint-regression-benchmark.md](../blueprint-regression-benchmark.md)
  lists them in the evaluation dimensions table.

## Behaviour changes and migration
None for existing manifests: every family is off by default, and default
runs produce the same metrics and verdicts. The evaluator source hash in the
scorer identity changes because `custom_metrics.py` changed and
`judge_free_metrics.py` is now hashed. Lineage compare therefore marks
runs scored before this change as not comparable with newer ones, as it does
for any evaluator code change.

## Verification
- `tests/test_judge_free_metrics.py` (new): hand-computable cases (full copy
  gives 1.0, unrelated context about 0, one of two supported sentences gives
  recall 0.5), refusals, empty answer, empty context, duplicate chunks,
  threshold boundary, missing embedder, batched embedding.
- `tests/test_config.py`: defaults, env, manifest and validation of the new
  fields.
- `tests/test_run_path_uniformity.py`: live run through
  `run_single_benchmark` with a stub embedder; default run has no
  judge-free scores; `custom_metrics_enabled=false` turns them off; a
  failing attribution embedder skips only attribution.
- `tests/test_lineage_compare.py`: scorer identity with and without enabled
  families.
- `tests/test_regression_benchmark.py`: per-sample extraction, default runs
  without judge-free metrics, lower-is-better direction, guardrail on
  `unattributed_ratio`, `judge_free` summary dimension, run-selected rates
  kept out of the paired compare and reported per run.
- Full suite: see PR.

## Follow-ups
- Post-hoc rescoring of finished runs, optional local judge, and noise
  measurement are later slices of spec #133.
- Embedding inputs are cut at 8,000 characters (documented limit).
- No run on a real dataset yet; thresholds (0.75 cosine, 0.8 sufficiency)
  are spec defaults, not calibrated.

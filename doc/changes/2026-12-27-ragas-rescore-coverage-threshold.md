# RAGAS rescore: retry missing scores and accept 95 % coverage

Date: 2026-12-27

## Summary

A single failed judge call used to discard the whole RAGAS rescore sidecar of
a run, and rerunning the rescore did not retry it (issue #158). The rescore
script now judges the missing scores on a rerun, and `compare` uses a RAGAS
metric when at least 95 % of the judgeable samples are scored in both runs.

## Changes

**Retry** (`scripts/rescore_ragas.py`)

- A config already in the sidecar is completed instead of skipped. Each row
  is judged only for the metrics it misses; empty answers and complete rows
  cause no judge call. Rows whose context could not be rebuilt are tried again.
- Only valid new scores are written. A recorded score is never judged again
  or replaced, and a failing critic leaves the entry as it was.
- The retry is refused when the recorded judge (or none), the chunking of the
  rebuilt contexts, or the samples differ. Other configs and run directories
  are still processed; the command exits with code 1.
- Sidecars without `per_sample` rows are left alone with a hint to use
  `--out-name`.

**Coverage threshold** (`benchmark/regression/`)

- `metrics.py`: `MIN_RAGAS_COVERAGE = 0.95`, a constant and not a config knob.
- `compare.py`: `compare_runs` returns `ragas_coverage` per metric
  (`judgeable`, `scored`, `left_out`, `empty`, `scored_baseline`,
  `scored_candidate`, `used`). A metric below the threshold is left out of the
  comparison, and the fallback reason names the numbers.
- `rescore.py`: `merge_rescore` merges per metric, so a gap in faithfulness
  does not discard `answer_correctness`. A metric below 95 % of its own run is
  not merged. Its scores go to `ragas_scores_unused`, only to report the gap.
- `cli.py`: rescore judges are compared per merged metric.
- `report.py`, `verdict.py`, `verdict.schema.json`: the report and the verdict
  record (`ragas_coverage`) state the samples left out per metric. The verdict
  stays `pending` while the preferred RAGAS primary is below the threshold,
  unless a guardrail vetoes.

Guide: "RAGAS as an optional closing criterion" in
`doc/blueprint-regression-benchmark.md`.

## Behaviour changes and migration

- Incomplete sidecars that were ignored may now decide a verdict. Rerun
  `compare` on such runs to see the effect; stored reports do not change.
- The threshold also applies to **in-run** RAGAS scores, which had no minimum
  before. The #69 reference runs have 475 of 500 (dev) and 190 of 200
  (holdout) `answer_correctness` pairs, exactly 95 %: they still pass, with
  no margin.
- A merged sidecar metric replaces the in-run scores of that metric on every
  sample. Before, in-run scores stayed on samples the sidecar did not score.
- Sidecar status `merged` now means "at least one metric merged"; see
  `ragas_rescore.<run>.metrics` for which.
- `ragas_coverage` is optional in the verdict schema: existing records and
  `comparison.json` files stay valid (`schema_version` unchanged).

## Verification

- New tests in `tests/test_rescore_ragas_script.py` (retry) and
  `tests/test_radar_protocol.py` (threshold at 38 of 40, paired versus per-run
  coverage, one-sided sidecar, empty answers, verdict status, old records).
- `test_compare_ignores_a_sidecar_whose_judge_failed_on_some_samples` was
  rewritten: it asserted the old all-or-nothing rule.
- Full suite: 1511 passed.
- Not run against a live critic or the real sidecars on the Spark.

## Follow-ups

- When one run has in-run RAGAS and the other a rescore sidecar, their judges
  are not compared with each other (unchanged by this work).

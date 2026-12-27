# RAGAS rescore: retry missing scores and accept 95 % coverage

Date: 2026-12-27

## Summary

A single failed judge call used to discard the whole RAGAS rescore sidecar of
a run, and rerunning the rescore did not retry it (issue #158). The rescore
script now judges the missing scores on a rerun, and `compare` uses a RAGAS
metric when at least 95 % of the judgeable samples are scored in both runs.
The script can now also rescore internal-pipeline runs, which it could not
before (`no samples with rebuildable contexts`).

## Changes

**Stored contexts** (`scripts/rescore_ragas.py`)

- A run that stored its context texts (`contexts` table plus `context_ids` in
  `*.samples.json.gz`) is judged on exactly those. Contexts are rebuilt from
  the corpus only for runs that stored none. The choice is made per run: a
  sample without contexts in a run that stored them retrieved nothing.
- `--corpus` is optional and only needed for rebuilding; without it, a run
  that stored no contexts gets an `error` entry and exit code 1. The chunk
  settings have no effect on stored contexts.
- Each sidecar entry records `contexts`: `{"source": "stored"}` or
  `{"source": "rebuilt", "chunk_size": ..., "chunk_overlap": ...}`. This
  replaces the file-level `chunking` key, which is still read from older files.

**Retry** (`scripts/rescore_ragas.py`)

- A config already in the sidecar is completed instead of skipped. Each row
  is judged only for the metrics it misses; empty answers and complete rows
  cause no judge call. Rows whose context could not be rebuilt are tried again.
- Only valid new scores are written. A recorded score is never judged again
  or replaced, and a failing critic leaves the entry as it was.
- The retry is refused when the recorded judge (or none), the chunking of the
  rebuilt contexts, or the samples differ. Other configs and run directories
  are still processed; the command exits with code 1.
- A retry uses the context source of the recorded scores. An older sidecar
  scored on rebuilt contexts is completed on rebuilt contexts even if the run
  stored its own; the script prints a note.
- Sidecars without `per_sample` rows are left alone with a hint to use
  `--out-name`.

**Coverage threshold** (`benchmark/regression/`)

- `metrics.py`: `MIN_RAGAS_COVERAGE = 0.95`, a constant and not a config knob.
- `compare.py`: `compare_runs` returns `ragas_coverage` per metric
  (`judgeable`, `scored`, `left_out`, `empty`, `scored_baseline`,
  `scored_candidate`, `used`). A metric below the threshold is left out of the
  comparison, and the fallback reason names the numbers. A metric that was
  attempted without a single successful score is listed with `scored: 0`.
- `compare.py`: a pair with an empty answer in either run is not judgeable,
  also when a judge scored it (in-run RAGAS judges empty answers). It counts
  as `empty` and stays out of the RAGAS metric comparison. Other metrics still
  compare all pairs.
- `rescore.py`: `merge_rescore` merges per metric, so a gap in faithfulness
  does not discard `answer_correctness`. A metric below 95 % of its own run is
  not merged. Its scores go to `ragas_scores_unused`, only to report the gap.
- `cli.py`: the judges behind the scores are compared per metric, candidate
  against each reference run, as soon as one side was rescored. Scores come
  from the sidecar judge when the metric was merged and from the in-run judge
  of the run config otherwise. Different judges: `compare` refuses. A judge
  that is not recorded: `unverified`, no verdict record. Two in-run scored
  runs are covered by the run config check as before. `ollama:x` and `x` are
  the same model.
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
  no margin, provided that they contain no empty answers (next point).
- **Empty answers that in-run RAGAS scored no longer count.** This changes
  coverage, `n`, means and possibly the verdict of in-run comparisons with
  empty answers; without empty answers nothing changes. For the #69 runs this
  was not checked: their files are only on the Spark. Because they sit exactly
  on the threshold, one empty pair with a score is enough to drop the metric
  (474 of 499) if none of the unscored pairs is empty. In general they pass
  while there are at most 19 scored empty pairs per unscored empty pair.
  Rerun `compare` with a new `--out` and read `empty` in `ragas_coverage`.
- Empty answers no longer lower a run's RAGAS comparison. A candidate that
  fails to answer more often shows up in `empty`, not in `answer_correctness`.
- `compare` now refuses a rescored run against in-run scores of another judge.
  It compared them before. Rescore all runs with the same judge.
- A merged sidecar metric replaces the in-run scores of that metric on every
  sample. Before, in-run scores stayed on samples the sidecar did not score.
- Sidecar status `merged` now means "at least one metric merged"; see
  `ragas_rescore.<run>.metrics` for which.
- `ragas_coverage` is optional in the verdict schema: existing records and
  `comparison.json` files stay valid (`schema_version` unchanged).

## Verification

- New tests in `tests/test_rescore_ragas_script.py` (retry) and
  `tests/test_radar_protocol.py` (threshold at 38 of 40, paired versus per-run
  coverage, one-sided sidecar, empty answers, verdict status, old records,
  in-run versus rescore judge, zero successful scores).
- Pilot smoke run (internal adapter, 5 questions), copied and rescored with a
  fake critic and no `--corpus`: all 5 rows judged with their 12 stored
  contexts each; a rerun judged only the one score made to fail.
- `test_compare_ignores_a_sidecar_whose_judge_failed_on_some_samples` was
  rewritten: it asserted the old all-or-nothing rule.
- Full suite: 1527 passed.
- Not run against a live critic or the real sidecars on the Spark.

## Follow-ups

- Check the #69 comparisons on the Spark for empty answers (see above).
- `compare` does not check that both runs were judged on the same context
  source. Stored against rebuilt contexts biases faithfulness; the source is
  recorded in the sidecar.
- When in-run RAGAS fails as a whole, the run stores no per-sample scores, so
  it cannot be told apart from a run without RAGAS and shows no coverage.

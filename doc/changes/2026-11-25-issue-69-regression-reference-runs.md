# 2026-11-25 — Blueprint regression: holdout manifests + v1 hash re-pin (issue #69, prep)

## What

Preparation for the Blueprint regression reference runs
(`doc/blueprint-regression-benchmark.md`, issue #69):

- `experiments/blueprint-regression/baseline-holdout.yaml` (new) and
  `experiments/blueprint-regression/current-best-holdout.yaml` (new): the
  baseline and current-best manifests on the holdout split (200 rows), to
  confirm the provisional current best on questions it was not selected on.
- `datasets/blueprint_regression/v1/manifest.json`: sha256 of the dev and
  holdout split files re-pinned; doc table updated.

## Why

Issue #69: no reference runs exist yet, so `compare` has nothing to judge
candidates against and `current-best.yaml` is still provisional (selected on
the same dev questions it is scored on, run7 grid). The holdout manifests are
needed for that confirmation.

The hashes changed because PR #65's lineage stamping adds
`metadata.dataset_rows` / `dataset_split` to every row, which changes the
split files' serialization without changing questions, references, labels or
corpus (verified by stripping the two keys and re-hashing). No run existed
against v1, so the hashes were re-pinned in place instead of opening a v2.
Without the re-pin, `python -m benchmark.regression verify` fails on a freshly
built v1.

## Migration

None. Rebuild the question set and run `verify` before the first reference
run.

## Verification

- `python -m benchmark.regression verify --question-set
  datasets/blueprint_regression/v1` → dev/holdout ok on the DGX Spark.
- No code changes; manifests load via the regular manifest validation.

## Open

The reference runs themselves (baseline twice for noise, current-best, both
holdout manifests), `criteria.yaml` recalibration and the verdict in
`doc/blueprint-regression-benchmark.md` follow in a separate change.

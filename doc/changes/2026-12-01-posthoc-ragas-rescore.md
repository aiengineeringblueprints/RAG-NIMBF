# Post-hoc RAGAS scoring of finished runs

Date: 2026-12-01

## Summary
New CLI `python -m benchmark.reporting.ragas_rescore results/runN` scores the
stored answers and contexts of a finished run with RAGAS, without repeating
retrieval or generation. This lets fast sweeps run with `ragas_enabled: false`
and be judged later, or re-judge a run with another critic or metric set.
Worker resume could not do this because it skips completed configs by name.

## Changes
- `benchmark/reporting/ragas_rescore.py` (new):
  - `rescore_run(run_dir, config, *, label, metric_names, evaluate=evaluate_results) -> dict`
    reads every config report in `run_dir/configs/` via `load_json_report`
    (split `*.samples.json.gz` layout included; `*_qa.json` /
    `*_checkpoint.json` sidecars skipped because they have no `results`
    list), calls `evaluate_results` with the same critic kwargs as the
    runner, and writes `run_dir/ragas_rescore/<label>/<config>.json`
    (`metric_means`, `previous_metric_means`, `samples_with_valid_scores`,
    critic tokens, `critic_llm`, per-sample scores with `sample_id`). Writes
    are atomic (temp file + rename). Returns a per-config status:
    `scored`, `already_scored`, `no_answers`, `error: <msg>`.
  - `main(argv, *, rescore=rescore_run) -> int`: critic and metrics from
    `--manifest` (via `load_experiment_spec` / `build_configs_from_spec`, so
    `.env` fills omitted fields) or from `.env`; `--critic` / `--metrics`
    override; result validated with `validate_benchmark_config`; unknown
    metrics and run dirs without `configs/` exit with code 2; any
    `error:` status exits with code 1. `--label` defaults to the critic
    name with unsafe characters replaced by `_`.
- `benchmark/evaluation.py`: new `critic_kwargs_from_config(config) -> dict`
  maps a `BenchmarkConfig` onto the model/critic/metric kwargs of
  `evaluate_results`. `benchmark/orchestration/runner.py` now uses it instead
  of its inline 17-kwarg mapping, so live runs and rescoring cannot drift
  apart when a new `eval_critic_*` knob is added.
- Rescore guards: a critic result whose per-sample score count differs from
  the sample count is reported as `error: ...` (no output written), so
  scores can never be attached to the wrong `sample_id`; missing sample
  fields are sent as empty strings instead of raising.
- The manifest is optional for this command (critic from `.env` otherwise),
  a deliberate exception to ADR-002 for post-hoc reporting passes, matching
  `scripts/judge_answers.py`. With a `matrix:` only the first combination
  supplies the critic settings.
- Docs: new section 4 in `doc/ragas-runtime.md`, pointer in
  `doc/results-and-mlflow.md`, index entries in `doc/00-README.md`.

## Behaviour changes and migration
None for users. Run reports are only read; outputs go to a new `ragas_rescore/`
folder inside the run directory. No new config fields or env vars.

## Verification
- `tests/test_evaluation.py`: `critic_kwargs_from_config` only produces
  `evaluate_results` parameters and maps critic fields.
- `tests/test_ragas_rescore.py` (11 tests, fake `evaluate` / fake `rescore`
  at the two seams): stored inputs reach the critic, output layout,
  previous means, per-label resume, sidecar and no-answer skipping, critic
  errors and score-count mismatches write nothing, manifest vs `.env` vs flag precedence, unknown
  metric rejection, missing `configs/`, exit code on failure.
- Full suite on the DGX Spark: 1194 passed, 1 failed
  (`tests/test_storage_cleanup.py::test_results_dir_is_git_ignored`, which
  needs `git check-ignore` and fails only because the synced test copy has
  no `.git`; unrelated).
- No live critic run yet.

## Follow-ups
- Tidy-ups left from review: status values are plain strings (`scored`,
  `error: ...`); config reports are parsed twice (sidecar check, then
  `load_json_report`).
- Log rescore results to MLflow (agreed as a separate step).
- Rescore configs whose working files were already removed by
  `benchmark.cleanup`, from MLflow's `per_sample_results.csv`.

# 2026-12-03 — MLflow GenAI evaluation datasets + per-sample code scorers (issue #50)

## What

Implements issue #50: MLflow evaluation datasets and `mlflow.genai.evaluate`
over per-sample traces, with deterministic code scorers on by default.

- **Code scorers** (`benchmark/mlflow_scorers.py`): three deterministic
  scorers — `gold_doc_hit` (1.0 when at least one gold document was
  retrieved), `gold_doc_recall` (fraction of gold documents retrieved) and
  `answer_match` (normalized reference contained in normalized answer). They
  read the #43 trace expectations and the RETRIEVER span; no LLM involved.
  Traces missing the needed expectation get an errored assessment (skipped
  by the mean, not scored 0).
- **Default-on scoring step**: new config knob `mlflow_code_scorers`
  (default `("gold_doc_hit", "gold_doc_recall", "answer_match")`, env
  `MLFLOW_CODE_SCORERS`, blank = off). `score_config_run` now early-returns
  for untraced configs, otherwise scores with the union of code scorers and
  LLM judges (deduplicated), under the existing `mlflow_judge_<name>_mean`
  metrics / `mlflow_scorers` tags. LLM judges stay opt-in via
  `mlflow_scorers`.
- **Evaluation datasets** (`benchmark/mlflow_eval_dataset.py`): new knob
  `mlflow_eval_dataset_enabled` (env `MLFLOW_EVAL_DATASET_ENABLED`, default
  off). When enabled, the worker registers the dataset slice once per sweep
  as a GenAI evaluation dataset (`mlflow.genai.datasets.create_dataset` +
  `merge_records`), named `benchmark_<dataset>_<subset>_n<size>`, tagged with
  dataset name/subset/sample size plus a question digest; identical slices
  reuse the existing dataset. Every config run gets the
  `mlflow_eval_dataset` tag.
- **Re-score CLI**: `python -m benchmark.mlflow_scorers RUN_ID [...] --scorers
  a,b [--manifest p]` scores stored traces of finished runs without re-running
  the pipeline; code scorers need no critic LLM.
- **Folded the old API path**: removed the deprecated `log_genai_eval()`
  (`mlflow.evaluate`) from `benchmark/tracking.py`; the GenAI evaluation path
  is now `mlflow.genai.evaluate` in `mlflow_scorers.py` only.

## Why

The ticket asks for per-sample, question-comparable scores across configs,
dataset-level lineage in the MLflow UI, and a cheap default scoring layer:
code scorers cost nothing and run for every traced config, while LLM judges
remain gated. The dataset registration gives each run a durable link to the
exact sample slice it evaluated.

## Migration

- `log_genai_eval` was unused in production code; callers (if any scripts
  imported it) should move to `benchmark.mlflow_scorers.score_run_traces`.
- Traced configs now score by default (three code scorers). Set
  `MLFLOW_CODE_SCORERS=` (blank) to restore the old "no scoring" behavior.
- `mlflow_code_scorers` accepts a YAML list or comma string like
  `mlflow_scorers`.

## Verification

- `tests/test_mlflow_code_scorers.py` — unit tests for the three scorers +
  a seam test running `score_run_traces` (real `mlflow.genai.evaluate`) over
  a finished traced run.
- `tests/test_mlflow_eval_dataset.py` — dataset registration/reuse/tags,
  digest-mismatch versioning (changed questions/expectations register a
  `_v<digest8>` variant) against a real SQLite MLflow store.
- `tests/test_mlflow_scorers_cli.py` — re-score CLI (run routing, unknown
  scorer, manifest resolution via flag and `BENCHMARK_CONFIG_FILE`).
- `tests/test_worker_mlflow_eval_50.py` — worker wiring: dataset registered
  once per sweep, config runs tagged, traced configs score with default code
  scorers.
- `tests/test_config.py` — knob + env fallback tests per the config-knob rule.
- Local suite: 1275 passed; remote Spark (141.39.193.218): 1275 passed in
  214 s. Spark smoke run (`experiments/mlflow-tracing-smoke.yaml`, code
  scorers only, `MLFLOW_EVAL_DATASET_ENABLED=true`): both config runs tagged
  `mlflow_scorers=logged` with `mlflow_judge_gold_doc_hit_mean=1.0`,
  `gold_doc_recall_mean=1.0`, `answer_match_mean=0.667` (~1.2–1.6 s judge
  time, code scorers only); dataset `benchmark_squad__n3` created with 3
  records and all `benchmark.*` tags.

## Follow-ups

- Native trace↔dataset-record association in `mlflow.genai.evaluate` (runs
  are currently linked to the dataset via the `mlflow_eval_dataset` tag).
- The `answer_match` code scorer is whole-word exact matching; fuzzy or
  LLM-judged semantic matching stays with the gated LLM judges.

# 2026-12-03: Shared MLflow tracking URI resolution (issue #77)

## What

Added `resolve_tracking_uri() -> str` in `benchmark/tracking.py` and made both
`setup_mlflow()` (`benchmark/tracking.py`) and `setup_tracing()`
(`benchmark/tracing.py`) use it.

Behavior of the helper:

- Only `http://` / `https://` URIs are probed (`GET {uri}/api/2.0/mlflow/experiments/search`,
  timeout 2 s). On failure the URI falls back to `sqlite:///mlflow.db` with a warning.
- Every other URI (`sqlite:`, `file:`, `postgresql://`, `mysql://`, `databricks`, ...)
  is returned as-is without any probe. This subsumes the `sqlite` guard from #76.

The previously duplicated probe/fallback blocks were removed; `tracing.py` now
imports the helper from `benchmark.tracking`. `setup_mlflow()` still calls
`mlflow.set_tracking_uri()` when the fallback kicks in, preserving its old behavior.

## Why

Fixes aiengineeringblueprints/RAG-NIMBF#77: non-HTTP tracking URIs (e.g.
`file:./mlruns`, `postgresql://...`) failed the HTTP probe and were silently
replaced by the repo-root `mlflow.db`, so runs logged to the wrong store. The
duplicated probe logic had already diverged (`tracing.py` warned, `tracking.py`
fell back silently).

## Migration

None. Configurations using an HTTP MLflow server or an explicit SQLite URI
behave exactly as before. Configurations with `file:`, `postgresql://`,
`mysql://` or `databricks` URIs now actually use the configured store instead
of silently falling back to `sqlite:///mlflow.db`.

## Verification

- New tests: `tests/test_resolve_tracking_uri.py`
  (fallback + warning for unreachable HTTP; `sqlite`/`file`/`postgresql`/
  `mysql`/`databricks` used as-is without probe; reachable HTTP kept).
- Existing tests unchanged and passing:
  `tests/test_tracking.py`, `tests/test_env_isolation.py`,
  `tests/test_mlflow_tracing.py`, full suite: 1229 passed.

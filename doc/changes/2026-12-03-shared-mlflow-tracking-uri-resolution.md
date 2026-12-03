# Shared MLflow tracking URI resolution (issue #77)

Date: 2026-12-03

## Summary

`setup_mlflow()` and `setup_tracing()` duplicated an HTTP probe of the MLflow
tracking URI and silently replaced every non-HTTP URI with
`sqlite:///mlflow.db`, so stores like `file:./mlruns` or `postgresql://…`
never received the runs. Both now use a shared
`benchmark.tracking.resolve_tracking_uri()` that probes only `http(s)://` URIs
and passes every other scheme through unchanged.

## Changes

- `benchmark/tracking.py`: added `resolve_tracking_uri() -> str` plus the
  constants `_FALLBACK_TRACKING_URI` (`sqlite:///mlflow.db`) and
  `_DEFAULT_TRACKING_URI` (`http://localhost:5000`). Only `http://`/`https://`
  URIs are probed (`GET {uri}/api/2.0/mlflow/experiments/search`, 2 s timeout);
  on failure they fall back to `_FALLBACK_TRACKING_URI` with a warning.
  `setup_mlflow()` delegates to the helper and still calls
  `mlflow.set_tracking_uri()` when the fallback kicked in.
- `benchmark/tracing.py`: `setup_tracing()` now imports and calls the helper;
  its duplicated probe/fallback block (the one that already logged the
  warning) is removed.
- `tests/test_resolve_tracking_uri.py`: new tests at the helper seam.
- `doc/results-and-mlflow.md`: new "Tracking URI resolution" section
  documenting the scheme-dependent behavior.

## Behaviour changes and migration

- HTTP MLflow server URIs and explicit `sqlite:` URIs behave exactly as
  before (the new check subsumes the `sqlite` guard from #76).
- Configurations with `file:`, `postgresql://`, `mysql://` or `databricks`
  tracking URIs now use the configured store instead of silently falling back
  to `sqlite:///mlflow.db`. If you relied on that silent fallback, remove the
  non-HTTP `MLFLOW_TRACKING_URI` or point it at a reachable server.

## Verification

- New tests: `tests/test_resolve_tracking_uri.py` (7 tests): unreachable HTTP
  → fallback + warning; reachable HTTP → unchanged; `sqlite:`/`file:`/
  `postgresql://`/`mysql://`/`databricks` → unchanged with no probe.
- Existing tests unchanged: `tests/test_tracking.py`,
  `tests/test_env_isolation.py`, `tests/test_mlflow_tracing.py` all pass;
  full suite: 1229 passed, 0 failed.

## Follow-ups

None.

"""Tests for the shared MLflow tracking-URI resolution helper (issue #77)."""
import logging

import pytest
import requests

from benchmark.tracking import resolve_tracking_uri


def _unreachable(*args, **kwargs):
    raise AssertionError("must not probe a non-HTTP tracking URI")


def test_http_uri_unreachable_falls_back_to_sqlite_with_warning(monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise requests.ConnectionError("no server")

    monkeypatch.setattr(requests, "get", fail)
    monkeypatch.setattr(requests, "head", fail)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    with caplog.at_level(logging.WARNING, logger="benchmark.tracking"):
        uri = resolve_tracking_uri()

    assert uri == "sqlite:///mlflow.db"
    assert any(
        "falling back" in record.message.lower() for record in caplog.records
    )


@pytest.mark.parametrize(
    "configured",
    [
        "sqlite:///path/to/db.db",
        "file:./mlruns",
        "postgresql://user:pw@localhost/mlflow",
        "mysql://user:pw@localhost/mlflow",
        "databricks",
    ],
)
def test_non_http_uris_are_used_asis_without_probe(monkeypatch, caplog, configured):
    monkeypatch.setattr(requests, "get", _unreachable)
    monkeypatch.setattr(requests, "head", _unreachable)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", configured)

    with caplog.at_level(logging.WARNING, logger="benchmark.tracking"):
        uri = resolve_tracking_uri()

    assert uri == configured
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)


def test_reachable_http_uri_is_kept(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **kw: None)
    monkeypatch.setattr(requests, "head", lambda *a, **kw: None)
    configured = "http://localhost:5000"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", configured)

    assert resolve_tracking_uri() == configured

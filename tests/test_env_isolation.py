"""The test suite must not depend on the machine-local `.env` or shell env (#60)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import config

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_config_dotenv_loading_does_not_leak_into_tests(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("RETRIEVAL_STRATEGY=mmr\n")

    config.load_dotenv(env_file)

    assert "RETRIEVAL_STRATEGY" not in os.environ


def test_env_matrix_uses_code_defaults():
    (cfg,) = config.get_all_combinations()

    assert cfg.retrieval_strategy == "similarity"


def test_benchmark_vars_are_absent_inside_tests():
    # Run standalone this is trivially true; the subprocess test below runs it
    # with the variables exported to prove the suite clears them.
    assert "RETRIEVAL_STRATEGY" not in os.environ
    assert "LLM_MODELS" not in os.environ
    # Read via config helper (_env_bool) and outside config.py (benchmark/).
    assert "ENTERPRISE_RAG_MCP_ENABLED" not in os.environ
    assert "ELECTRICITY_PRICE_EUR_PER_KWH" not in os.environ


def test_shell_exported_benchmark_vars_are_cleared_per_test():
    env = {
        **os.environ,
        "RETRIEVAL_STRATEGY": "mmr",
        "LLM_MODELS": "leaky:1b",
        "ENTERPRISE_RAG_MCP_ENABLED": "false",
        "ELECTRICITY_PRICE_EUR_PER_KWH": "9.99",
    }

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/test_env_isolation.py::test_benchmark_vars_are_absent_inside_tests",
        ],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_mlflow_tracking_is_pinned_to_a_throwaway_sqlite_db():
    # Without a reachable MLflow server, tracking/tracing fall back to the
    # repo-root mlflow.db; tests must use an isolated per-test DB instead.
    uri = os.environ["MLFLOW_TRACKING_URI"]
    assert uri.startswith("sqlite:///")
    assert "/mlflow-test.db" in uri
    assert str(PROJECT_ROOT / "mlflow.db") not in uri


@pytest.mark.parametrize(
    ("module_name", "setup_name"),
    [("benchmark.tracking", "setup_mlflow"), ("benchmark.tracing", "setup_tracing")],
)
def test_configured_sqlite_tracking_uri_is_used_without_server_probe(
    monkeypatch, tmp_path, module_name, setup_name
):
    import importlib

    import mlflow
    import requests

    def unreachable(*args, **kwargs):
        raise AssertionError("must not probe an MLflow server for a sqlite URI")

    monkeypatch.setattr(requests, "get", unreachable)
    monkeypatch.setattr(mlflow, "set_experiment", lambda name: None)
    configured = f"sqlite:///{tmp_path / 'configured.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", configured)

    setup = getattr(importlib.import_module(module_name), setup_name)

    assert setup() == configured


def test_set_tracking_uri_in_one_test_sets_the_mlflow_global():
    # Helper for the subprocess test below: leaves MLflow's process-global
    # tracking URI pointing somewhere other than this test's env var.
    import mlflow

    mlflow.set_tracking_uri("sqlite:///leaked-from-previous-test.db")


def test_mlflow_global_tracking_uri_does_not_leak_into_next_test():
    import mlflow

    assert mlflow.get_tracking_uri() == os.environ["MLFLOW_TRACKING_URI"]


def test_mlflow_tracking_uri_is_reset_between_tests():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/test_env_isolation.py::test_set_tracking_uri_in_one_test_sets_the_mlflow_global",
            "tests/test_env_isolation.py::test_mlflow_global_tracking_uri_does_not_leak_into_next_test",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stdout + result.stderr

"""Worker wiring for issue #50: post-run code scorers + eval dataset tag.

The scoring seam itself (``mlflow.genai.evaluate`` over real traces) is
covered in ``test_mlflow_code_scorers.py``; these tests pin the worker's
routing: code scorers run for traced configs by default, dataset
registration runs once per sweep when enabled, and config runs are tagged
with the dataset name.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import pytest

from benchmark.adapters import (
    AdapterCapabilities,
    AdapterGenerationResult,
    PreparedTarget,
    RetrievalResult,
    RetrievedChunk,
    register_rag_adapter,
)
from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec
from benchmark.orchestration.worker import ExperimentWorker, WorkerOptions

SAMPLES = [
    {
        "question": "Where is the Eiffel Tower?",
        "ground_truth": "Paris, France",
        "metadata": {},
    }
]

STUB_ADAPTER_NAME = "stub-mlflow-eval-50"


class _StubAdapter:
    """Minimal managed adapter returning a deterministic answer."""

    name = STUB_ADAPTER_NAME

    def __init__(self, config):
        pass

    def capabilities(self):
        return AdapterCapabilities(
            ingestion=True,
            retrieval=True,
            generation=True,
            token_usage=True,
            cleanup=True,
        )

    def prepare(self, config, data, corpus=None):
        return PreparedTarget(target_id="stub-target", metadata={"chunk_count": 1})

    def retrieve(self, target, sample, config):
        return RetrievalResult(
            chunks=(RetrievedChunk(text="Paris", rank=1),),
            total_seconds=0.01,
        )

    def generate(self, target, sample, config, retrieval=None):
        retrieval = retrieval or self.retrieve(target, sample, config)
        return AdapterGenerationResult(
            answer="Paris",
            retrieval=retrieval,
            ttft_seconds=0.01,
            total_seconds=0.02,
            input_tokens=1,
            output_tokens=1,
        )

    def cleanup(self, target, config):
        pass


register_rag_adapter(STUB_ADAPTER_NAME, _StubAdapter)


def _one_cell_configs(**settings):
    spec = ExperimentSpec(
        name="mlflow-eval-50",
        dataset={},
        settings={
            "rag_system_adapter": STUB_ADAPTER_NAME,
            "ragas_enabled": False,
            "custom_metrics_enabled": False,
            **settings,
        },
        matrix={},
    )
    return build_configs_from_spec(spec)


@pytest.fixture
def stubbed_data(monkeypatch):
    import benchmark.orchestration.worker as worker_module

    monkeypatch.setattr(
        worker_module, "_load_data_once", lambda config: (SAMPLES, None, 0.01)
    )


@pytest.fixture
def fake_tracking(monkeypatch):
    """No real MLflow: log_benchmark_run yields a fake run id."""
    import mlflow

    import benchmark.orchestration.worker as worker_module

    ids: list[str] = []

    @contextmanager
    def fake_start_run(*args, **kwargs):
        yield None

    def fake_log_run(result, reproducibility_dir=None, nested=None):
        run_id = f"run-{len(ids) + 1}"
        ids.append(run_id)
        return run_id

    monkeypatch.setattr(worker_module, "log_benchmark_run", fake_log_run)
    monkeypatch.setattr(
        worker_module, "log_aggregate_artifacts_to_mlflow", lambda *a, **k: None
    )
    monkeypatch.setattr(mlflow, "start_run", fake_start_run)
    return ids


@pytest.fixture
def recorded_dataset(monkeypatch):
    import benchmark.orchestration.worker as worker_module

    calls: list[dict] = []

    def fake_register(config, data, experiment_id=None):
        calls.append({"experiment_id": experiment_id, "samples": len(data)})
        return "benchmark_stub_ds"

    monkeypatch.setattr(worker_module, "register_eval_dataset", fake_register)
    return calls


@pytest.fixture
def recorded_tags(monkeypatch):
    import benchmark.orchestration.worker as worker_module

    tags: list[tuple[str, str, str]] = []

    class _FakeClient:
        def set_tag(self, run_id, key, value):
            tags.append((run_id, key, value))

    monkeypatch.setattr(worker_module.mlflow, "MlflowClient", _FakeClient)
    return tags


def test_worker_registers_eval_dataset_and_tags_config_runs(
    tmp_path, monkeypatch, stubbed_data, fake_tracking, recorded_dataset, recorded_tags
):
    configs = _one_cell_configs(mlflow_eval_dataset_enabled=True)

    ExperimentWorker(
        configs, WorkerOptions(run_dir=tmp_path / "run1", experiment_name="mlflow-eval-50")
    ).run()

    assert recorded_dataset == [{"experiment_id": None, "samples": len(SAMPLES)}]
    assert ("run-1", "mlflow_eval_dataset", "benchmark_stub_ds") in recorded_tags


def test_worker_skips_dataset_registration_when_disabled(
    tmp_path, monkeypatch, stubbed_data, fake_tracking, recorded_dataset
):
    ExperimentWorker(
        _one_cell_configs(),
        WorkerOptions(run_dir=tmp_path / "run1", experiment_name="mlflow-eval-50"),
    ).run()

    assert recorded_dataset == []


def test_worker_scores_traced_config_with_default_code_scorers(
    tmp_path, monkeypatch, stubbed_data, fake_tracking
):
    import benchmark.orchestration.worker as worker_module

    scored: list[tuple[str, object]] = []

    def fake_score(run_id, config):
        scored.append((run_id, tuple(config.mlflow_code_scorers)))
        return {}

    monkeypatch.setattr(worker_module, "score_config_run", fake_score)
    configs = _one_cell_configs(mlflow_tracing_enabled=True)

    ExperimentWorker(
        configs, WorkerOptions(run_dir=tmp_path / "run1", experiment_name="mlflow-eval-50")
    ).run()

    assert scored and scored[0][1]  # default code scorers are non-empty

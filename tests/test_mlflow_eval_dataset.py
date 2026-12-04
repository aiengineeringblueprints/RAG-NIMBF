"""MLflow GenAI evaluation dataset registration (issue #50).

Each benchmark dataset is registered once as an MLflow GenAI evaluation
dataset (``mlflow.genai.datasets``) with the sample questions as inputs and
the #43 ground truth as expectations, so per-sample scores stay comparable
between config runs in the UI. Registration is idempotent: the second call
reuses the existing dataset.
"""

from __future__ import annotations

import pytest
from mlflow.exceptions import MlflowException
from benchmark.mlflow_eval_dataset import (
    evaluation_dataset_name,
    register_eval_dataset,
)
from test_config import _make_config

SAMPLES = [
    {
        "question": "Where is the Eiffel Tower?",
        "ground_truth": "Paris",
        "context": "The Eiffel Tower is in Paris.",
        "metadata": {"gold_doc_id": "doc-a"},
    },
    {
        "question": "Who built the Eiffel Tower?",
        "ground_truth": "Gustave Eiffel",
        "metadata": {"gold_doc_ids": ["doc-b", "doc-c"]},
    },
]


@pytest.fixture
def tracking_store(tmp_path, monkeypatch):
    import mlflow

    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment_id = mlflow.set_experiment("RAG-Benchmark").experiment_id
    yield experiment_id
    mlflow.set_tracking_uri(previous_uri)


def _config(**overrides):
    return _make_config(
        dataset_name="t2-ragbench",
        dataset_subset="FinQA",
        dataset_sample_size=50,
        mlflow_eval_dataset_enabled=True,
        **overrides,
    )


class TestDatasetName:
    def test_encodes_dataset_subset_and_sample_size(self):
        name = evaluation_dataset_name(_config())
        assert name == "benchmark_t2-ragbench_FinQA_n50"

    def test_full_dataset_is_marked_all(self):
        config = _make_config(dataset_sample_size=0)
        assert evaluation_dataset_name(config).endswith("_nall")

    def test_non_alnum_characters_are_sanitized(self):
        config = _make_config(dataset_name="hot pot", dataset_subset="QA/set")
        assert evaluation_dataset_name(config) == "benchmark_hot_pot_QA_set_n50"


class TestRegisterEvalDataset:
    def test_creates_dataset_with_expectations_and_tags(self, tracking_store):
        from mlflow.genai.datasets import get_dataset

        name = register_eval_dataset(_config(), SAMPLES, experiment_id=tracking_store)

        dataset = get_dataset(name)
        records = dataset.to_df().to_dict(orient="records")
        assert len(records) == 2
        by_question = {r["inputs"]["question"]: r["expectations"] for r in records}
        first = by_question["Where is the Eiffel Tower?"]
        assert first["expected_response"] == "Paris"
        assert first["expected_retrieved_context"] == [
            {"doc_uri": "doc-a", "content": "The Eiffel Tower is in Paris."}
        ]
        second = by_question["Who built the Eiffel Tower?"]
        assert second["expected_response"] == "Gustave Eiffel"
        assert second["expected_retrieved_context"] == [
            {"doc_uri": "doc-b"},
            {"doc_uri": "doc-c"},
        ]
        assert dataset.tags["benchmark.dataset_name"] == "t2-ragbench"
        assert dataset.tags["benchmark.dataset_subset"] == "FinQA"
        assert dataset.tags["benchmark.dataset_sample_size"] == "50"

    def test_reuses_existing_dataset_without_duplicating(self, tracking_store):
        name = register_eval_dataset(_config(), SAMPLES, experiment_id=tracking_store)
        name_again = register_eval_dataset(
            _config(), SAMPLES, experiment_id=tracking_store
        )

        assert name == name_again

    def test_disabled_config_is_a_noop(self, tracking_store):
        from mlflow.genai.datasets import search_datasets

        name = register_eval_dataset(
            _make_config(
                dataset_name="t2-ragbench",
                dataset_subset="FinQA",
                dataset_sample_size=50,
            ),
            SAMPLES,
            experiment_id=tracking_store,
        )
        assert name is None
        assert search_datasets() == []

    def test_missing_dataset_raises_does_not_exist(self, tracking_store):
        from mlflow.genai.datasets import get_dataset

        with pytest.raises(MlflowException) as excinfo:
            get_dataset("benchmark_missing")
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"

    def test_changed_content_registers_versioned_dataset(self, tracking_store):
        from mlflow.genai.datasets import search_datasets

        config = _make_config(
            dataset_name="t2-ragbench",
            dataset_subset="FinQA",
            dataset_sample_size=2,
            mlflow_eval_dataset_enabled=True,
        )
        first = register_eval_dataset(config, SAMPLES, experiment_id=tracking_store)
        changed = [{**SAMPLES[0], "ground_truth": "a different answer"}, *SAMPLES[1:]]
        second = register_eval_dataset(config, changed, experiment_id=tracking_store)
        assert first != second
        assert second.startswith(first + "_v")
        names = {d.name for d in search_datasets()}
        assert {first, second} <= names

    def test_same_content_reuses_base_dataset(self, tracking_store):
        from mlflow.genai.datasets import search_datasets

        config = _make_config(
            dataset_name="t2-ragbench",
            dataset_subset="FinQA",
            dataset_sample_size=2,
            mlflow_eval_dataset_enabled=True,
        )
        first = register_eval_dataset(config, SAMPLES, experiment_id=tracking_store)
        again = register_eval_dataset(config, SAMPLES, experiment_id=tracking_store)
        assert again == first
        assert len(search_datasets()) == 1

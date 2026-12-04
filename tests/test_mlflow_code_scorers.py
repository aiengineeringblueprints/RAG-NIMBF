"""Deterministic code scorers over per-sample traces (issue #50).

The code scorers judge traces without any LLM: gold-document hit/recall
compare the RETRIEVER span's document ids against the gold
``expected_retrieved_context`` expectations (issue #43), and
``answer_match`` compares the answer against ``expected_response`` with the
shared answer normalization and whole-word matching (from
``benchmark/answer_match.py``). They run through the same
``mlflow.genai.evaluate`` path as the LLM judges (``score_run_traces``).
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import mlflow
import pytest

from benchmark.mlflow_scorers import (
    answer_match,
    build_scorers,
    gold_doc_hit,
    gold_doc_recall,
    retrieved_doc_ids,
    score_config_run,
    score_run_traces,
)
from config import MLFLOW_CODE_SCORER_NAMES
from test_mlflow_tracing import (  # noqa: F401 - pytest fixtures
    CORPUS,
    SAMPLES,
    _inject,
    _traced,
    tracking_store,
)

def _value(feedback):
    """Direct scorer calls return the raw value; error paths a Feedback."""
    return getattr(feedback, "value", feedback)


def _error(feedback):
    return getattr(feedback, "error", None)


ENDPOINT = SimpleNamespace(
    model_uri="openai:/judge",
    base_url="http://localhost:11434/v1",
    api_key="not-needed",
    inference_params={},
)


def _trace_with_docs(doc_ids: list[str]) -> SimpleNamespace:
    retriever = SimpleNamespace(
        span_type="RETRIEVER",
        outputs=[{"id": doc_id, "page_content": "text"} for doc_id in doc_ids],
    )
    return SimpleNamespace(data=SimpleNamespace(spans=[retriever]))


class TestRetrievedDocIds:
    def test_reads_ids_from_the_retriever_span(self):
        assert retrieved_doc_ids(_trace_with_docs(["doc-a", "doc-b"])) == [
            "doc-a",
            "doc-b",
        ]

    def test_trace_without_retriever_span_yields_nothing(self):
        empty = SimpleNamespace(data=SimpleNamespace(spans=[]))
        assert retrieved_doc_ids(empty) == []


class TestGoldDocHit:
    def test_scores_one_when_a_gold_doc_was_retrieved(self):
        trace = _trace_with_docs(["doc-x", "doc-a"])
        feedback = gold_doc_hit(trace=trace, expectations={"expected_retrieved_context": [{"doc_uri": "doc-a"}]})
        assert _value(feedback) == 1.0

    def test_scores_zero_when_no_gold_doc_was_retrieved(self):
        trace = _trace_with_docs(["doc-x", "doc-y"])
        feedback = gold_doc_hit(trace=trace, expectations={"expected_retrieved_context": [{"doc_uri": "doc-a"}]})
        assert _value(feedback) == 0.0

    def test_error_without_gold_expectations(self):
        trace = _trace_with_docs(["doc-a"])
        feedback = gold_doc_hit(trace=trace, expectations={})
        assert _error(feedback) is not None


class TestGoldDocRecall:
    def test_fraction_of_gold_docs_retrieved(self):
        trace = _trace_with_docs(["doc-a", "doc-x"])
        feedback = gold_doc_recall(
            trace=trace,
            expectations={
                "expected_retrieved_context": [{"doc_uri": "doc-a"}, {"doc_uri": "doc-b"}]
            },
        )
        assert _value(feedback) == 0.5

    def test_error_without_gold_expectations(self):
        feedback = gold_doc_recall(trace=_trace_with_docs([]), expectations={})
        assert _error(feedback) is not None


class TestAnswerMatch:
    def test_reference_contained_in_answer_scores_one(self):
        feedback = answer_match(
            outputs={"response": "The tower is in Paris, France."},
            expectations={"expected_response": "Paris"},
        )
        assert _value(feedback) == 1.0

    def test_partial_word_or_number_does_not_match(self):
        # "Paris" must not match "Parisian"; "5" must not match "50".
        assert _value(answer_match(
            outputs={"response": "The Parisian tower."},
            expectations={"expected_response": "Paris"},
        )) == 0.0
        assert _value(answer_match(
            outputs={"response": "It cost 50 million."},
            expectations={"expected_response": "5"},
        )) == 0.0

    def test_missing_reference_scores_zero(self):
        feedback = answer_match(
            outputs={"response": "somewhere else"},
            expectations={"expected_response": "Paris"},
        )
        assert _value(feedback) == 0.0

    def test_error_without_expected_response(self):
        feedback = answer_match(outputs={"response": "x"}, expectations={})
        assert _error(feedback) is not None


class TestFactoryRegistration:
    def test_code_scorers_build_without_an_endpoint(self):
        scorers = build_scorers(MLFLOW_CODE_SCORER_NAMES, ENDPOINT)
        assert set(scorers) == set(MLFLOW_CODE_SCORER_NAMES)


class _PlainLLM:
    """Like _FollowupLLM but with the attributes generation.py reads."""

    def invoke(self, messages, config=None):
        return SimpleNamespace(content="tower built 1889 company", additional_kwargs={})


@pytest.fixture
def finished_run_with_gold(monkeypatch, tracking_store):
    """A traced config run whose samples carry gold_doc_id expectations."""
    samples = [
        {**sample, "metadata": {"gold_doc_id": "doc-a"}} for sample in SAMPLES
    ]
    # The seam runs the real generate_answer, so the fake chat model needs
    # every attribute generation.py touches (reasoning_content etc.).
    import test_mlflow_tracing

    monkeypatch.setattr(test_mlflow_tracing, "_FollowupLLM", _PlainLLM)
    _inject(monkeypatch)
    # The chunker reads doc ids from metadata["doc_id"] (the shape every
    # loader produces); the shared CORPUS uses the legacy "id" key, so map it.
    corpus = [{**doc, "metadata": {"doc_id": doc["id"]}} for doc in CORPUS]
    with mlflow.start_run(run_name="parent"):
        from benchmark.orchestration.runner import run_single_benchmark
        from benchmark.tracking import log_benchmark_run

        result = run_single_benchmark(_traced(), samples, corpus=corpus)
        run_id = log_benchmark_run(result, nested=True)
    return run_id


class TestScoreRunTracesSeam:
    def test_code_scorers_log_means_on_a_finished_run(self, finished_run_with_gold):
        metrics = score_run_traces(
            finished_run_with_gold, MLFLOW_CODE_SCORER_NAMES, ENDPOINT
        )

        assert metrics["mlflow_judge_gold_doc_hit_mean"] == 1.0
        assert metrics["mlflow_judge_gold_doc_recall_mean"] == 1.0
        assert "mlflow_judge_answer_match_mean" in metrics
        run = mlflow.get_run(finished_run_with_gold)
        assert run.data.tags["mlflow_scorers"] == "logged"

    def test_score_config_run_uses_code_scorers_by_default(
        self, finished_run_with_gold, monkeypatch
    ):
        from test_config import _make_config

        config = _make_config(mlflow_tracing_enabled=True)
        metrics = score_config_run(finished_run_with_gold, config)

        assert metrics["mlflow_judge_gold_doc_hit_mean"] == 1.0

    def test_score_config_run_noop_without_tracing(self, monkeypatch):
        from test_config import _make_config

        config = _make_config()  # mlflow_tracing_enabled defaults to False
        assert score_config_run("deadbeef", config) == {}

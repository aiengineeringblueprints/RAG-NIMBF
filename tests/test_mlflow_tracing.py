"""MLflow Tracing through the run seam (issue #42).

Every sample run by ``run_single_benchmark`` must produce exactly one trace
with exactly one RETRIEVER span whose documents are the contexts the
generator actually saw — independent of the adapter (internal pipeline,
HTTP, MCP-style ``answer()`` adapters) and of the retrieval strategy
(multi-hop, hybrid, rerank). Traces are read back from a throwaway SQLite
tracking store.
"""

from __future__ import annotations

import io
import json
from dataclasses import replace
from types import SimpleNamespace

import mlflow
import pytest
from conftest import StubEmbedder
from test_run_path_uniformity import UniformityConfig

import benchmark.adapters.components as components_module
import benchmark.adapters.http as http_module
import benchmark.generation
from benchmark.adapters import (
    RAG_ADAPTER_REGISTRY,
    RagSystemOutput,
    register_rag_adapter,
)
from benchmark.adapters.components import ComponentBundle
from benchmark.orchestration.runner import run_single_benchmark

DOCS = {
    "doc-a": "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
    "doc-b": "Gustave Eiffel's company designed and built the tower in 1889.",
    "doc-c": "The Colosseum is an ancient amphitheatre in the centre of Rome.",
}
CORPUS = [
    {"id": doc_id, "context": text, "question": "q", "ground_truth": "a"}
    for doc_id, text in DOCS.items()
]
SAMPLES = [
    {"question": "Where is the Eiffel Tower?", "ground_truth": "Paris"},
    {"question": "Who built the Eiffel Tower?", "ground_truth": "Gustave Eiffel"},
]


class _FollowupLLM:
    """Chat-model stand-in: always proposes a follow-up multi-hop query."""

    def invoke(self, messages, config=None):
        return SimpleNamespace(content="tower built 1889 company")


class _ReversingReranker:
    def rerank(self, query, documents, top_k):
        return list(reversed(documents))[:top_k]


@pytest.fixture
def tracking_store(tmp_path):
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    # Same experiment the worker and log_benchmark_run use in production.
    experiment_id = mlflow.set_experiment("RAG-Benchmark").experiment_id
    yield experiment_id
    mlflow.set_tracking_uri(previous_uri)


@pytest.fixture
def generator_calls(monkeypatch):
    """Stub the generator and record the contexts it was handed."""
    calls: list[list[str]] = []

    def _generate(llm, question, contexts, **kwargs):
        calls.append(list(contexts))
        return benchmark.generation.GenerationResult(
            answer=f"answer to: {question}",
            ttft_seconds=0.01,
            total_seconds=0.05,
            token_count=3,
            tokens_per_second=60.0,
            gpu_usage=None,
            raw_content=f"answer to: {question}",
        )

    monkeypatch.setattr(benchmark.generation, "generate_answer", _generate)
    return calls


def _inject(monkeypatch, **slots):
    monkeypatch.setattr(
        components_module,
        "build_components",
        lambda config, accepts=None: ComponentBundle(
            embedder=StubEmbedder(), llm=_FollowupLLM(), **slots
        ),
    )


def _traces(experiment_id):
    traces = mlflow.search_traces(
        locations=[experiment_id], return_type="list"
    )
    return sorted(traces, key=_sample_index)


def _sample_index(trace):
    (root,) = [span for span in trace.data.spans if span.parent_id is None]
    return root.attributes["benchmark.sample_index"]


def _spans_of_type(trace, span_type):
    return [span for span in trace.data.spans if span.span_type == span_type]


def _retriever_contents(trace):
    (span,) = _spans_of_type(trace, "RETRIEVER")
    return [doc["page_content"] for doc in span.outputs]


def _traced(**overrides):
    config = UniformityConfig(**{"retrieval_top_k": 2, **overrides})
    config.extra["mlflow_tracing_enabled"] = True
    return config


def _assert_one_trace_per_sample_matching(experiment_id, result, contexts_seen):
    traces = _traces(experiment_id)
    assert len(traces) == len(SAMPLES)
    assert list(result.trace_ids) == [t.info.trace_id for t in traces]
    for trace, contexts in zip(traces, contexts_seen):
        assert len(_spans_of_type(trace, "RETRIEVER")) == 1
        assert _retriever_contents(trace) == contexts
        assert contexts, "generator must have seen at least one context"


def test_generate_answer_llm_span_carries_token_usage_and_model(
    tracking_store, monkeypatch
):
    """The internal pipeline's LLM span fills the UI Tokens column (#48)."""
    import benchmark.generation as gen

    def _fake_streaming(llm, messages, callbacks):
        return "Paris", 0.01, 0.05, {"input_tokens": 10, "output_tokens": 5}, None

    monkeypatch.setattr(gen, "_call_with_streaming", _fake_streaming)
    _inject(monkeypatch)

    result = run_single_benchmark(_traced(), SAMPLES, corpus=CORPUS)

    traces = _traces(tracking_store)
    assert len(traces) == len(SAMPLES)
    for trace in traces:
        (llm_span,) = [s for s in trace.data.spans if s.name == "generate_answer"]
        usage = llm_span.attributes["mlflow.chat.tokenUsage"]
        if isinstance(usage, str):
            usage = json.loads(usage)
        assert usage == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        assert llm_span.attributes["mlflow.llm.model"] == "stub-llm"


def test_internal_similarity_one_trace_per_sample(
    tracking_store, generator_calls, monkeypatch
):
    _inject(monkeypatch)

    result = run_single_benchmark(_traced(), SAMPLES, corpus=CORPUS)

    _assert_one_trace_per_sample_matching(tracking_store, result, generator_calls)


def test_internal_multihop_emits_single_retriever_span(
    tracking_store, generator_calls, monkeypatch
):
    _inject(monkeypatch)
    config = _traced(retrieval_multihop=True, retrieval_top_k=3)

    result = run_single_benchmark(config, SAMPLES, corpus=CORPUS)

    _assert_one_trace_per_sample_matching(tracking_store, result, generator_calls)
    for trace in _traces(tracking_store):
        searches = [s for s in trace.data.spans if s.name == "vector_search"]
        assert len(searches) >= 2, "multi-hop must run several search rounds"


def test_internal_hybrid_emits_single_retriever_span(
    tracking_store, generator_calls, monkeypatch
):
    _inject(monkeypatch)

    result = run_single_benchmark(
        _traced(retrieval_strategy="hybrid"), SAMPLES, corpus=CORPUS
    )

    _assert_one_trace_per_sample_matching(tracking_store, result, generator_calls)


def test_internal_rerank_records_reranked_contexts(
    tracking_store, generator_calls, monkeypatch
):
    _inject(monkeypatch, reranker=_ReversingReranker())
    config = _traced(retrieval_top_k=3)
    config.extra["reranker_top_k"] = 2

    result = run_single_benchmark(config, SAMPLES, corpus=CORPUS)

    _assert_one_trace_per_sample_matching(tracking_store, result, generator_calls)
    for trace in _traces(tracking_store):
        assert len(_spans_of_type(trace, "RERANKER")) == 1


class _PlainStringAdapter:
    """MCP-style legacy adapter: ``answer()`` with bare string contexts."""

    name = "plain-strings"

    def __init__(self, config):
        pass

    def prepare(self, config, data, corpus=None):
        return None

    def answer(self, sample, config):
        return RagSystemOutput(
            answer="Paris",
            contexts=[DOCS["doc-a"], DOCS["doc-b"]],
            input_tokens=7,
            output_tokens=3,
        )


def _usage_of(span):
    usage = span.attributes["mlflow.chat.tokenUsage"]
    return json.loads(usage) if isinstance(usage, str) else usage


def test_external_adapter_tokens_land_on_the_generate_span(tracking_store):
    """Adapter-reported tokens fill the generate span's tokenUsage (#48).

    External adapters call their LLM remotely; the client-side
    ``adapter.generate`` span is the trace's token carrier.
    """
    register_rag_adapter("plain-strings", _PlainStringAdapter)
    try:
        result = run_single_benchmark(
            _traced(rag_system_adapter="plain-strings"), SAMPLES, corpus=CORPUS
        )
    finally:
        RAG_ADAPTER_REGISTRY.pop("plain-strings", None)

    traces = _traces(tracking_store)
    assert len(traces) == len(SAMPLES)
    for trace in traces:
        (generate_span,) = [s for s in trace.data.spans if s.name == "adapter.generate"]
        assert generate_span.span_type == "LLM"
        assert _usage_of(generate_span) == {
            "input_tokens": 7, "output_tokens": 3, "total_tokens": 10,
        }


def test_internal_tokens_are_not_duplicated_onto_the_generate_span(
    tracking_store, monkeypatch
):
    """The internal pipeline's LLM span is the only tokenUsage carrier.

    MLflow sums tokenUsage across a trace's spans; recording the internal
    adapter's usage on adapter.generate too would double-count (#48).
    """
    import benchmark.generation as gen

    monkeypatch.setattr(
        gen, "_call_with_streaming",
        lambda llm, messages, callbacks: ("Paris", 0.01, 0.05,
                                          {"input_tokens": 10, "output_tokens": 5}, None),
    )
    _inject(monkeypatch)

    run_single_benchmark(_traced(), SAMPLES, corpus=CORPUS)

    for trace in _traces(tracking_store):
        (generate_span,) = [s for s in trace.data.spans if s.name == "adapter.generate"]
        assert "mlflow.chat.tokenUsage" not in generate_span.attributes
        (llm_span,) = [s for s in trace.data.spans if s.name == "generate_answer"]
        assert "mlflow.chat.tokenUsage" in llm_span.attributes


def test_tracing_failures_never_fail_the_benchmark(tracking_store, monkeypatch):
    """A broken trace write after a successful generation is swallowed."""
    import benchmark.generation as gen

    class _BrokenSpan:
        def set_attributes(self, attributes):
            if "mlflow.chat.tokenUsage" in (attributes or {}):
                raise RuntimeError("tracing backend exploded")

    monkeypatch.setattr(
        gen.mlflow, "get_current_active_span", lambda: _BrokenSpan()
    )
    monkeypatch.setattr(
        gen, "_call_with_streaming",
        lambda llm, messages, callbacks: ("Paris", 0.01, 0.05,
                                          {"input_tokens": 10, "output_tokens": 5}, None),
    )
    _inject(monkeypatch)

    result = run_single_benchmark(_traced(), SAMPLES, corpus=CORPUS)

    assert len(result.per_sample) == len(SAMPLES)
    assert all(s.answer for s in result.per_sample)


def test_plain_string_contexts_become_documents(tracking_store):
    register_rag_adapter("plain-strings", _PlainStringAdapter)
    try:
        result = run_single_benchmark(
            _traced(rag_system_adapter="plain-strings"), SAMPLES, corpus=CORPUS
        )
    finally:
        RAG_ADAPTER_REGISTRY.pop("plain-strings", None)

    expected = [[DOCS["doc-a"], DOCS["doc-b"]]] * len(SAMPLES)
    _assert_one_trace_per_sample_matching(tracking_store, result, expected)


def test_http_adapter_traced_client_side(tracking_store, monkeypatch):
    response = {
        "answer": "Paris",
        "contexts": [DOCS["doc-c"], DOCS["doc-a"]],
        "metadata": [{"doc_id": "doc-c"}, {"doc_id": "doc-a"}],
    }
    monkeypatch.setattr(
        http_module.urllib.request,
        "urlopen",
        lambda req, timeout=None: io.BytesIO(json.dumps(response).encode()),
    )
    config = _traced(rag_system_adapter="http")
    config.extra.update(
        rag_http_endpoint_url="http://rag.invalid/answer",
        rag_http_headers="",
        rag_http_auth_header="",
        rag_http_auth_value="",
        rag_http_timeout_seconds=5.0,
        rag_http_answer_field="answer",
        rag_http_contexts_field="contexts",
        rag_http_metadata_field="metadata",
        rag_http_timings_field="timings",
    )

    result = run_single_benchmark(config, SAMPLES, corpus=CORPUS)

    expected = [[DOCS["doc-c"], DOCS["doc-a"]]] * len(SAMPLES)
    _assert_one_trace_per_sample_matching(tracking_store, result, expected)
    (span,) = _spans_of_type(_traces(tracking_store)[0], "RETRIEVER")
    assert [doc["id"] for doc in span.outputs] == ["doc-c", "doc-a"]


def test_tracing_off_records_no_traces(tracking_store, generator_calls, monkeypatch):
    _inject(monkeypatch)
    config = replace(_traced(retrieval_multihop=True), extra={})

    result = run_single_benchmark(config, SAMPLES, corpus=CORPUS)

    assert _traces(tracking_store) == []
    assert result.trace_ids == ()


def test_traces_are_tagged_with_config_dataset_and_sample(tracking_store):
    """Trace filters in the UI need config/dataset/sample identity (#48)."""
    register_rag_adapter("plain-strings", _PlainStringAdapter)
    try:
        config = _traced(rag_system_adapter="plain-strings")
        run_single_benchmark(config, SAMPLES, corpus=CORPUS)
    finally:
        RAG_ADAPTER_REGISTRY.pop("plain-strings", None)

    for index, trace in enumerate(_traces(tracking_store)):
        (root,) = [s for s in trace.data.spans if s.parent_id is None]
        assert root.attributes["benchmark.config_name"] == "uniformity"
        assert root.attributes["benchmark.dataset_name"] == "unit-test"
        assert root.attributes["benchmark.sample_index"] == index
        # Trace tags are what the UI's trace search filters on:
        assert trace.info.tags["benchmark.config_name"] == "uniformity"
        assert trace.info.tags["benchmark.dataset_name"] == "unit-test"
        assert trace.info.tags["benchmark.sample_index"] == str(index)


def test_traces_are_linked_to_the_config_run(
    tracking_store, generator_calls, monkeypatch
):
    from benchmark.tracking import log_benchmark_run

    _inject(monkeypatch)
    with mlflow.start_run(run_name="parent"):
        result = run_single_benchmark(_traced(), SAMPLES, corpus=CORPUS)
        run_id = log_benchmark_run(result, nested=True)

    linked = mlflow.search_traces(
        locations=[tracking_store], run_id=run_id, return_type="list"
    )
    assert sorted(t.info.trace_id for t in linked) == sorted(result.trace_ids)
    assert len(linked) == len(SAMPLES)


def test_real_mcp_agentic_adapter_traces_contexts_and_model_calls(tracking_store):
    from langchain_core.messages import AIMessage
    from test_mcp_adapter import FakeAgentModel, _adapter, _call, _evidence

    def _rounds(answer):
        return [
            AIMessage(content="", tool_calls=[_call("search", "1", query="tower")]),
            AIMessage(content="", tool_calls=[_call("lookup", "2", query="builder")]),
            AIMessage(content=answer),
        ]

    adapter, _ = _adapter(
        _evidence("first A"), _evidence("first B"),
        _evidence("second A"), _evidence("second B"),
        result_mode="context",
        result_field="contexts",
        execution_mode="agentic",
        tools=("search", "lookup"),
    )
    adapter.llm = FakeAgentModel(_rounds("Paris") + _rounds("Gustave Eiffel"))
    register_rag_adapter("mcp-agentic-test", lambda config: adapter)
    try:
        result = run_single_benchmark(
            _traced(rag_system_adapter="mcp-agentic-test"), SAMPLES, corpus=CORPUS
        )
    finally:
        RAG_ADAPTER_REGISTRY.pop("mcp-agentic-test", None)

    expected = [["first A", "first B"], ["second A", "second B"]]
    _assert_one_trace_per_sample_matching(tracking_store, result, expected)
    for trace in _traces(tracking_store):
        # adapter.generate + 3 agent_model_call rounds (adapter.generate is an
        # LLM span since #48: it carries the remote LLM's token usage).
        assert len(_spans_of_type(trace, "LLM")) == 4


# ---------------------------------------------------------------------------
# Ground-truth expectations (issue #43)
# ---------------------------------------------------------------------------


def _expectations(trace):
    return {
        assessment.name: assessment.value
        for assessment in trace.info.assessments
        if assessment.expectation is not None
    }


def test_every_trace_carries_the_reference_answer(
    tracking_store, generator_calls, monkeypatch
):
    _inject(monkeypatch)

    run_single_benchmark(_traced(), SAMPLES, corpus=CORPUS)

    traces = _traces(tracking_store)
    assert [_expectations(t)["expected_response"] for t in traces] == [
        "Paris",
        "Gustave Eiffel",
    ]


def test_gold_context_and_doc_ids_become_expected_retrieved_context(
    tracking_store, generator_calls, monkeypatch
):
    _inject(monkeypatch)
    samples = [
        # Single gold document: its id and text (the sample's context).
        {
            "question": "Where is the Eiffel Tower?",
            "ground_truth": "Paris",
            "context": DOCS["doc-a"],
            "metadata": {"gold_doc_id": "doc-a"},
        },
        # Multi-hop: several gold ids, context mixes in distractors -> ids only.
        {
            "question": "Who built the tower in Paris?",
            "ground_truth": "Gustave Eiffel",
            "context": "\n\n".join(DOCS.values()),
            "metadata": {"gold_doc_ids": ["doc-a", "doc-b"]},
        },
        # No gold annotation at all: reference answer only.
        {"question": "What is in Rome?", "ground_truth": "The Colosseum"},
        # Blank reference answer: nothing to score against.
        {"question": "Unanswerable?", "ground_truth": "   "},
    ]

    run_single_benchmark(_traced(), samples, corpus=CORPUS)

    first, second, third, fourth = (_expectations(t) for t in _traces(tracking_store))
    assert first["expected_retrieved_context"] == [
        {"doc_uri": "doc-a", "content": DOCS["doc-a"]}
    ]
    assert second["expected_retrieved_context"] == [
        {"doc_uri": "doc-a"},
        {"doc_uri": "doc-b"},
    ]
    assert "expected_retrieved_context" not in third
    assert third["expected_response"] == "The Colosseum"
    assert fourth == {}


def test_run_traces_are_scoreable_without_rerunning(
    tracking_store, generator_calls, monkeypatch
):
    """A config run's traces hold everything an offline judge needs."""
    from benchmark.tracking import log_benchmark_run

    _inject(monkeypatch)
    with mlflow.start_run(run_name="parent"):
        result = run_single_benchmark(_traced(), SAMPLES, corpus=CORPUS)
        run_id = log_benchmark_run(result, nested=True)

    linked = mlflow.search_traces(
        locations=[tracking_store], run_id=run_id, return_type="list"
    )
    assert len(linked) == len(SAMPLES)
    for trace in sorted(linked, key=_sample_index):
        sample = SAMPLES[_sample_index(trace)]
        (root,) = [s for s in trace.data.spans if s.parent_id is None]
        assert root.inputs == {"question": sample["question"]}
        assert root.outputs == {"response": f"answer to: {sample['question']}"}
        assert _retriever_contents(trace)
        assert _expectations(trace)["expected_response"] == sample["ground_truth"]


class _FailsOnSecondSampleAdapter:
    """Answers the first sample, then raises — a run that dies mid-loop."""

    name = "fails-second"

    def __init__(self, config):
        pass

    def prepare(self, config, data, corpus=None):
        return None

    def answer(self, sample, config):
        if sample["question"] != SAMPLES[0]["question"]:
            raise RuntimeError("adapter crashed")
        return RagSystemOutput(answer="Paris", contexts=[DOCS["doc-a"]])


def test_traces_written_before_a_crash_still_get_expectations(tracking_store):
    register_rag_adapter("fails-second", _FailsOnSecondSampleAdapter)
    try:
        with pytest.raises(RuntimeError, match="adapter crashed"):
            run_single_benchmark(
                _traced(rag_system_adapter="fails-second"), SAMPLES, corpus=CORPUS
            )
    finally:
        RAG_ADAPTER_REGISTRY.pop("fails-second", None)

    first = next(t for t in _traces(tracking_store) if _sample_index(t) == 0)
    assert _expectations(first)["expected_response"] == "Paris"

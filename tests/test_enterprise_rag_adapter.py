"""Smoke test for the Enterprise_RAG_Blueprint reference adapter.

Mocks the Blueprint imports (chain.retriever, chain.load_chain,
chain.prompts.promt_manager) so the test does not require the full
Blueprint codebase, Chroma, or any LLM/embedding backend.

Verifies the adapter:
1. Declares expected capability flags (embedder + llm only).
2. Routes bundle.embedder -> create_retriever(existing_embeddings=).
3. Routes bundle.llm -> load_chain(model=).
4. Reads config.retrieval_top_k -> create_retriever(returned_docs=).
5. Normalizes rag_chain tuple output -> RagSystemOutput with contexts.
"""
import sys
import types
from enum import Enum
from unittest.mock import MagicMock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel


class _FakePromptKey(str, Enum):
    SOURCE = "rag_source"
    SUMMARY = "rag_summary"


@pytest.fixture
def fake_blueprint(monkeypatch):
    """Inject fake `chain.*` modules that mimic Blueprint API."""
    chain_pkg = types.ModuleType("chain")
    retriever_mod = types.ModuleType("chain.retriever")
    load_chain_mod = types.ModuleType("chain.load_chain")
    prompts_pkg = types.ModuleType("chain.prompts")
    promt_manager_mod = types.ModuleType("chain.prompts.promt_manager")

    fake_retriever = MagicMock(name="fake_retriever")
    retriever_mod.create_retriever = MagicMock(return_value=fake_retriever)

    fake_chain = MagicMock(name="fake_chain")
    load_chain_mod.load_chain = MagicMock(return_value=fake_chain)
    load_chain_mod.rag_chain = MagicMock(
        return_value=(
            "Paris is the capital of France.",
            [
                "wiki_france->Paris is the capital of France.",
                "wiki_eu->France is in Europe.",
            ],
        )
    )

    promt_manager_mod.PromptKey = _FakePromptKey
    prompts_pkg.promt_manager = promt_manager_mod

    chain_pkg.retriever = retriever_mod
    chain_pkg.load_chain = load_chain_mod
    chain_pkg.prompts = prompts_pkg

    monkeypatch.setitem(sys.modules, "chain", chain_pkg)
    monkeypatch.setitem(sys.modules, "chain.retriever", retriever_mod)
    monkeypatch.setitem(sys.modules, "chain.load_chain", load_chain_mod)
    monkeypatch.setitem(sys.modules, "chain.prompts", prompts_pkg)
    monkeypatch.setitem(sys.modules, "chain.prompts.promt_manager", promt_manager_mod)

    return {
        "retriever": fake_retriever,
        "create_retriever": retriever_mod.create_retriever,
        "chain": fake_chain,
        "load_chain": load_chain_mod.load_chain,
        "rag_chain": load_chain_mod.rag_chain,
    }


def test_supports_components(fake_blueprint):
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter
    adapter = EnterpriseRagAdapter(MagicMock())
    caps = adapter.supports_components()
    assert caps["embedder"] is True
    assert caps["llm"] is True
    assert caps["chunker"] is True
    assert caps["retriever"] is False
    assert caps["reranker"] is False
    assert caps["prompt"] is False


def test_prepare_routes_bundle_and_config(fake_blueprint):
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

    cfg = MagicMock()
    cfg.retrieval_top_k = 7
    cfg.retriever_similarity_threshold = 0.4

    adapter = EnterpriseRagAdapter(cfg)
    adapter._replace_blueprint_index = MagicMock()
    adapter.set_components(ComponentBundle(
        chunker="FAKE_CHUNKER",
        embedder="FAKE_EMBEDDER",
        llm="FAKE_LLM",
    ))
    adapter.prepare(cfg, data=[], corpus=[{"context": "doc1"}])

    adapter._replace_blueprint_index.assert_called_once_with(
        cfg, data=[], corpus=[{"context": "doc1"}]
    )

    # create_retriever received embedder + top_k from config
    fake_blueprint["create_retriever"].assert_called_once()
    _, kwargs = fake_blueprint["create_retriever"].call_args
    assert kwargs["existing_embeddings"] == "FAKE_EMBEDDER"
    assert kwargs["returned_docs"] == 7
    assert kwargs["similarity_threshold"] == 0.4

    # load_chain received bundle.llm + retriever
    fake_blueprint["load_chain"].assert_called_once()
    _, kwargs = fake_blueprint["load_chain"].call_args
    assert kwargs["model"] == "FAKE_LLM"
    assert kwargs["context"] is fake_blueprint["retriever"]


def test_prepare_defaults_top_k_when_missing(fake_blueprint):
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter
    cfg = MagicMock()
    cfg.retrieval_top_k = None
    cfg.retriever_similarity_threshold = None
    adapter = EnterpriseRagAdapter(cfg)
    adapter._replace_blueprint_index = MagicMock()
    adapter.prepare(cfg, data=[])
    _, kwargs = fake_blueprint["create_retriever"].call_args
    assert kwargs["returned_docs"] == 3
    assert kwargs["similarity_threshold"] == 0.5


def test_answer_normalizes_tuple_output(fake_blueprint):
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

    adapter = EnterpriseRagAdapter(MagicMock())
    adapter._replace_blueprint_index = MagicMock()
    adapter.prepare(MagicMock(), data=[])
    out = adapter.answer({"question": "What is the capital of France?"}, MagicMock())

    assert out.answer == "Paris is the capital of France."
    assert out.contexts == [
        "Paris is the capital of France.",
        "France is in Europe.",
    ]
    assert {"source": "wiki_france", "doc_id": "wiki_france"} in out.metadata
    assert {"source": "wiki_eu", "doc_id": "wiki_eu"} in out.metadata
    assert out.total_seconds >= 0


def test_answer_returns_invalid_output_on_chain_failure(fake_blueprint):
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

    fake_blueprint["rag_chain"].side_effect = RuntimeError("upstream timeout")
    adapter = EnterpriseRagAdapter(MagicMock())
    adapter._replace_blueprint_index = MagicMock()
    adapter.prepare(MagicMock(), data=[])

    out = adapter.answer({"question": "x"}, MagicMock())

    assert out.answer == ""
    assert out.answer_valid is False
    assert out.metadata[0]["error_type"] == "RuntimeError"
    assert "upstream timeout" in out.metadata[0]["error"]


def test_failed_sample_keeps_accrued_token_usage(fake_blueprint, monkeypatch):
    """If answer generation fails after query refinement already consumed
    tokens, that usage still appears on the failed sample (#71)."""
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

    monkeypatch.setenv("LLM_INPUT_COST_PER_1M_USD", "1.0")
    monkeypatch.setenv("LLM_OUTPUT_COST_PER_1M_USD", "2.0")
    def _refine_then_fail(*args, **kwargs):
        # Query refinement (counted), then answer generation blows up.
        adapter._token_counter.invoke("refine")
        raise RuntimeError("upstream timeout")

    fake_blueprint["rag_chain"].side_effect = _refine_then_fail
    adapter = EnterpriseRagAdapter(MagicMock())
    adapter._replace_blueprint_index = MagicMock()
    adapter.set_components(ComponentBundle(llm=_UsageChatModel()))
    adapter.prepare(MagicMock(), data=[])

    out = adapter.answer({"question": "x"}, MagicMock())

    assert out.answer_valid is False
    assert out.input_tokens == 10
    assert out.output_tokens == 5
    assert out.total_tokens == 15
    assert out.estimated_cost_usd == pytest.approx(10 / 1e6 * 1.0 + 5 / 1e6 * 2.0)


def test_answer_raises_if_not_prepared(fake_blueprint):
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter
    adapter = EnterpriseRagAdapter(MagicMock())
    with pytest.raises(RuntimeError, match="prepare\\(\\) was not called"):
        adapter.answer({"question": "x"}, MagicMock())


def test_documents_from_dataset_uses_stamped_gold_doc_ids_as_source():
    """Framework gold IDs (issue 16) must match the source IDs the Blueprint
    adapter writes when indexing per-sample-context datasets."""
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

    data = [
        {
            "context": "doc zero",
            "metadata": {"doc_id": "dataset-doc-0", "gold_doc_id": "dataset-doc-0"},
        },
        {
            "context": "doc one",
            "metadata": {"doc_id": "dataset-doc-1", "gold_doc_id": "dataset-doc-1"},
        },
    ]

    docs = EnterpriseRagAdapter._documents_from_dataset(data)

    assert [d.metadata["source"] for d in docs] == [
        "dataset-doc-0",
        "dataset-doc-1",
    ]
    assert [d.metadata["doc_id"] for d in docs] == [
        "dataset-doc-0",
        "dataset-doc-1",
    ]


# ── End-to-end contract: adapter output → gold retrieval metrics ────


class TestGoldDocIdEndToEnd:
    """Adapter output metadata must resolve to the same document IDs the
    dataset stamped as gold, across every adapter path (issue #16 review)."""

    @staticmethod
    def _compute(gold, retrieved_metadata):
        from benchmark.gold_retrieval_metrics import (
            compute_gold_doc_retrieval_metrics,
        )

        return compute_gold_doc_retrieval_metrics(
            [gold],
            [retrieved_metadata],
            k_values=[1, 3, 5, 10],
        )

    def test_blueprint_string_sources_score_against_gold(self, fake_blueprint):
        """String "src->content" sources carry a doc_id the gold metric
        recognizes; a correct hit is no longer scored as a miss."""
        from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

        fake_blueprint["rag_chain"].return_value = (
            "Paris is the capital of France.",
            [
                "dataset-doc-0->Paris is the capital of France.",
                "dataset-doc-1->France is in Europe.",
            ],
        )
        adapter = EnterpriseRagAdapter(MagicMock())
        adapter._replace_blueprint_index = MagicMock()
        adapter.prepare(MagicMock(), data=[])
        out = adapter.answer(
            {"question": "What is the capital of France?"}, MagicMock()
        )

        result = self._compute("dataset-doc-0", out.metadata)

        assert result.skipped_samples == 0
        assert result.per_sample[0]["hit@1"] == 1.0

    def test_blueprint_indexing_and_gold_ids_stay_identical(self):
        """Indexed source IDs equal the IDs assign_gold_doc_ids stamped,
        including path-like, dotted, empty and None values."""
        from benchmark.dataset import assign_gold_doc_ids
        from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

        data = [
            {"context": "a", "metadata": {"source": "/docs/manual.pdf"}},
            {"context": "b", "metadata": {}},
            {"context": "c", "metadata": {"source": ""}},
            {"context": "d", "metadata": {"source": None, "doc_id": "dotted.id"}},
            {"context": "e", "metadata": {"source": "release.v1.pdf"}},
        ]
        data = assign_gold_doc_ids(data)
        docs = EnterpriseRagAdapter._documents_from_dataset(data)

        assert [d.metadata["source"] for d in docs] == [
            d["metadata"]["gold_doc_id"] for d in data
        ]
        # Path-like sources keep the full normalised path (collision-free);
        # empty/None fall back to dataset-doc-{index} on both sides.
        assert docs[0].metadata["doc_id"] == "/docs/manual.pdf"
        assert docs[1].metadata["doc_id"] == "dataset-doc-1"
        assert docs[2].metadata["doc_id"] == "dataset-doc-2"
        # Explicit dotted doc_ids pass through unchanged.
        assert docs[3].metadata["doc_id"] == "dotted.id"
        # Only known document suffixes are stripped; "release.v1" stays.
        assert docs[4].metadata["doc_id"] == "release.v1"

    def test_shared_corpus_ids_pass_through_unchanged(self, fake_blueprint):
        """Indexing via the actual corpus path must keep existing
        shared-corpus IDs verbatim (no canonicalisation)."""
        from examples.enterprise_rag_plugin.adapter import (
            EnterpriseRagAdapter,
            replace_blueprint_index,
        )

        bundle = MagicMock(name="bundle")
        bundle.embedder = MagicMock(name="embedder")
        bundle.chunker = None

        corpus = [
            {
                "context": "report one content",
                "metadata": {
                    "doc_id": "Report.v1",
                    "source_id": "Report.v1",
                    "source_name": "Report.v1.md",
                },
            },
            {"context": "bare content", "metadata": {}},
        ]

        documents = EnterpriseRagAdapter._documents_from_dataset(
            corpus, per_sample_context=False
        )
        assert [d.metadata["source"] for d in documents] == [
            "Report.v1",
            "dataset-doc-1",
        ]
        assert [d.metadata["doc_id"] for d in documents] == [
            "Report.v1",
            "dataset-doc-1",
        ]

    def test_stale_doc_id_from_blueprint_is_overwritten(self, fake_blueprint):
        """A non-canonical doc_id already present in returned Document
        metadata must not shadow the canonical ID."""
        from langchain_core.documents import Document

        from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

        fake_blueprint["rag_chain"].return_value = (
            "answer",
            [
                Document(
                    page_content="content",
                    metadata={
                        "source": "/docs/manual.pdf",
                        "doc_id": "/docs/manual.pdf",
                    },
                ),
            ],
        )
        adapter = EnterpriseRagAdapter(MagicMock())
        adapter._replace_blueprint_index = MagicMock()
        adapter.prepare(MagicMock(), data=[])

        out = adapter.answer({"question": "q"}, MagicMock())

        assert out.metadata[0]["doc_id"] == "/docs/manual.pdf"
        result = self._compute("/docs/manual.pdf", out.metadata)
        assert result.per_sample[0]["hit@1"] == 1.0

    def test_mcp_path_source_and_gold_ids_match(self):
        """MCP retrieval metadata canonicalizes path-like sources the same way
        the dataset side does — full path preserved, no stem collapse."""
        from benchmark.adapters.mcp import _as_metadata
        from benchmark.dataset import assign_gold_doc_ids

        samples = assign_gold_doc_ids(
            [
                {
                    "question": "q",
                    "ground_truth": "a",
                    "context": "doc",
                    "metadata": {"source": "/docs/manual.pdf"},
                }
            ]
        )
        gold = samples[0]["metadata"]["gold_doc_id"]

        metadata = _as_metadata(
            [{"source": "/docs/manual.pdf", "text": "irrelevant"}],
            1,
            "query_documents",
            "stdio",
        )

        assert metadata[0]["doc_id"] == gold == "/docs/manual.pdf"
        result = self._compute(gold, metadata)
        assert result.per_sample[0]["hit@1"] == 1.0

    def test_mcp_stale_doc_id_is_overwritten(self):
        """A contradictory doc_id in the tool payload is replaced by the
        canonical ID."""
        from benchmark.adapters.mcp import _as_metadata

        metadata = _as_metadata(
            [{"source": "/docs/manual.pdf", "doc_id": "wrong-id", "text": "t"}],
            1,
            "query_documents",
            "stdio",
        )

        assert metadata[0]["doc_id"] == "/docs/manual.pdf"

    def test_internal_pipeline_chunk_metadata_scores_against_gold(self):
        """The internal pipeline copies sample metadata (incl. doc_id) onto
        chunks; gold metrics must score those chunks correctly."""
        from benchmark.dataset import assign_gold_doc_ids

        samples = assign_gold_doc_ids(
            [
                {"question": "q", "ground_truth": "a", "context": "doc", "metadata": {}},
            ]
        )
        gold = samples[0]["metadata"]["gold_doc_id"]
        # Chunk metadata as produced by the internal pipeline (sample
        # metadata copied onto the retrieved chunk).
        chunk_metadata = [{"doc_id": gold, "chunk_index": 0}]

        result = self._compute(gold, chunk_metadata)

        assert result.per_sample[0]["hit@1"] == 1.0
        assert result.metric_means["hit@10"] == 1.0


# ── Token usage reporting (issue #71) ────────────────────────────────


class _UsageChatModel(BaseChatModel):
    """Fake chat model whose responses carry usage_metadata."""

    usage: dict = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}

    @property
    def _llm_type(self) -> str:
        return "fake-usage"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(content="ans", usage_metadata=dict(self.usage))
                )
            ]
        )


def test_prepare_wraps_chat_llm_in_token_counter(fake_blueprint):
    """A Framework chat LLM is handed to load_chain wrapped in a token
    counter, so every Blueprint LLM call (incl. query refinement) is counted."""
    from benchmark.adapters.components import ComponentBundle
    from benchmark.providers import _TokenCountingChatModel
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

    llm = _UsageChatModel()
    adapter = EnterpriseRagAdapter(MagicMock())
    adapter._replace_blueprint_index = MagicMock()
    adapter.set_components(ComponentBundle(chunker=None, embedder=None, llm=llm))
    adapter.prepare(MagicMock(), data=[])

    _, kwargs = fake_blueprint["load_chain"].call_args
    wrapped = kwargs["model"]
    assert isinstance(wrapped, _TokenCountingChatModel)
    assert wrapped._wrapped is llm


def test_prepare_keeps_non_chat_llm_unwrapped(fake_blueprint):
    """Non-chat placeholder LLMs (as in older tests) pass through unchanged."""
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

    adapter = EnterpriseRagAdapter(MagicMock())
    adapter._replace_blueprint_index = MagicMock()
    adapter.set_components(ComponentBundle(llm="FAKE_LLM"))
    adapter.prepare(MagicMock(), data=[])

    _, kwargs = fake_blueprint["load_chain"].call_args
    assert kwargs["model"] == "FAKE_LLM"


def test_answer_reports_token_usage_and_cost(fake_blueprint, monkeypatch):
    """Tokens accumulated across every model call inside one answer are
    reported on the RagSystemOutput, incl. estimated cost (#71)."""
    from benchmark.costing import estimate_cost_usd
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

    monkeypatch.setenv("LLM_INPUT_COST_PER_1M_USD", "1.0")
    monkeypatch.setenv("LLM_OUTPUT_COST_PER_1M_USD", "2.0")

    llm = _UsageChatModel()
    adapter = EnterpriseRagAdapter(MagicMock())
    adapter._replace_blueprint_index = MagicMock()
    adapter.set_components(ComponentBundle(llm=llm))
    cfg = MagicMock()
    adapter.prepare(cfg, data=[])

    # Simulate the Blueprint calling the model twice (answer + query refinement)
    wrapped = fake_blueprint["load_chain"].call_args.kwargs["model"]
    fake_blueprint["rag_chain"].side_effect = lambda **_: (
        wrapped.invoke("q"),
        [str(wrapped.invoke("q"))],
    )

    out = adapter.answer({"question": "q"}, cfg)

    assert out.input_tokens == 20
    assert out.output_tokens == 10
    assert out.total_tokens == 30
    assert out.token_count == 10
    assert out.estimated_cost_usd == pytest.approx(
        estimate_cost_usd(model_name=None, input_tokens=20, output_tokens=10)
    )


def test_answer_resets_usage_between_samples(fake_blueprint):
    """Token counters reset per answer, so usage is per sample."""
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

    llm = _UsageChatModel()
    adapter = EnterpriseRagAdapter(MagicMock())
    adapter._replace_blueprint_index = MagicMock()
    adapter.set_components(ComponentBundle(llm=llm))
    adapter.prepare(MagicMock(), data=[])

    wrapped = fake_blueprint["load_chain"].call_args.kwargs["model"]
    fake_blueprint["rag_chain"].side_effect = lambda **_: (
        wrapped.invoke("q"),
        None,
    )

    first = adapter.answer({"question": "q"}, MagicMock())
    second = adapter.answer({"question": "q"}, MagicMock())

    assert first.total_tokens == 15
    assert second.total_tokens == 15


def test_answer_without_usage_keeps_tokens_zero(fake_blueprint):
    """A Blueprint LLM that reports no usage keeps token fields at 0 and
    cost at None (regression dimension stays 'unavailable', not '0')."""
    from benchmark.adapters.components import ComponentBundle
    from examples.enterprise_rag_plugin.adapter import EnterpriseRagAdapter

    class _NoUsage(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "fake-no-usage"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            from langchain_core.messages import AIMessage
            from langchain_core.outputs import ChatGeneration, ChatResult

            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="ans"))]
            )

    adapter = EnterpriseRagAdapter(MagicMock())
    adapter._replace_blueprint_index = MagicMock()
    adapter.set_components(ComponentBundle(llm=_NoUsage()))
    adapter.prepare(MagicMock(), data=[])

    out = adapter.answer({"question": "q"}, MagicMock())

    assert out.total_tokens == 0
    assert out.input_tokens == 0
    assert out.output_tokens == 0
    assert out.estimated_cost_usd is None


def test_replace_blueprint_index_batches_above_chroma_max_batch_size(tmp_path, monkeypatch):
    """A corpus larger than Chroma's max batch size must still index fully."""
    import chromadb
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from examples.enterprise_rag_plugin.adapter import replace_blueprint_index

    monkeypatch.setenv("VECTORDB_DIR", str(tmp_path))
    monkeypatch.setenv("INDEX_NAME", "batch-test")
    max_batch = chromadb.PersistentClient(path=str(tmp_path)).get_max_batch_size()
    corpus = [{"context": f"document {i}"} for i in range(max_batch + 1)]
    bundle = types.SimpleNamespace(
        embedder=DeterministicFakeEmbedding(size=4),
        chunker=types.SimpleNamespace(split_documents=lambda docs: docs),
    )

    replace_blueprint_index(bundle, MagicMock(), data=[], corpus=corpus)

    collection = chromadb.PersistentClient(path=str(tmp_path)).get_collection("batch-test")
    assert collection.count() == max_batch + 1

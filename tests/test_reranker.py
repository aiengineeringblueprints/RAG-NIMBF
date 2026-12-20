"""Tests for benchmark.reranker — reranker factory and CrossEncoderReranker."""

import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from langchain_core.documents import Document

from benchmark.reranker import CrossEncoderReranker, get_reranker


# ---------------------------------------------------------------------------
# get_reranker factory
# ---------------------------------------------------------------------------

class TestGetReranker:
    @patch("sentence_transformers.CrossEncoder")
    def test_huggingface_prefix(self, mock_ce_cls):
        mock_ce_cls.return_value = MagicMock()
        reranker = get_reranker("huggingface:cross-encoder/ms-marco-MiniLM-L-6-v2")
        assert isinstance(reranker, CrossEncoderReranker)
        mock_ce_cls.assert_called_once_with("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def test_none_returns_none(self):
        assert get_reranker(None) is None

    def test_empty_string_returns_none(self):
        assert get_reranker("") is None

    def test_unsupported_provider_raises(self):
        with pytest.raises(ValueError, match="Unsupported reranker provider 'ollama'"):
            get_reranker("ollama:some-model")


# ---------------------------------------------------------------------------
# CrossEncoderReranker
# ---------------------------------------------------------------------------

class TestCrossEncoderReranker:
    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_sorts_by_score(self, mock_ce_cls):
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.1, 0.9, 0.5])
        mock_ce_cls.return_value = mock_model

        reranker = CrossEncoderReranker("test-model")
        docs = [
            Document(page_content="low"),
            Document(page_content="high"),
            Document(page_content="mid"),
        ]
        result = reranker.rerank("query", docs, top_k=3)

        assert len(result) == 3
        assert result[0].page_content == "high"
        assert result[1].page_content == "mid"
        assert result[2].page_content == "low"

    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_respects_top_k(self, mock_ce_cls):
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.1, 0.9, 0.5, 0.8, 0.3])
        mock_ce_cls.return_value = mock_model

        reranker = CrossEncoderReranker("test-model")
        docs = [Document(page_content=f"doc{i}") for i in range(5)]
        result = reranker.rerank("query", docs, top_k=2)

        assert len(result) == 2
        assert result[0].page_content == "doc1"
        assert result[1].page_content == "doc3"

    @patch("sentence_transformers.CrossEncoder")
    def test_rerank_empty_docs(self, mock_ce_cls):
        mock_ce_cls.return_value = MagicMock()
        reranker = CrossEncoderReranker("test-model")
        result = reranker.rerank("query", [], top_k=3)
        assert result == []


# ---------------------------------------------------------------------------
# Provider registry (#139)
# ---------------------------------------------------------------------------

class _StubReranker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def rerank(self, query, documents, top_k):
        return list(reversed(documents))[:top_k]


class TestRerankerRegistry:
    def test_builtin_huggingface_provider_is_registered(self):
        from benchmark.reranker import reranker_providers

        assert "huggingface" in reranker_providers()

    def test_registered_provider_is_selected_by_prefix(self):
        from benchmark.reranker import register_reranker_provider, unregister_reranker_provider

        register_reranker_provider("stubrank", _StubReranker)
        try:
            reranker = get_reranker("stubrank:some/model")
        finally:
            unregister_reranker_provider("stubrank")
        assert isinstance(reranker, _StubReranker)
        assert reranker.model_name == "some/model"

    def test_registering_an_existing_prefix_twice_fails(self):
        from benchmark.reranker import register_reranker_provider

        with pytest.raises(ValueError, match="already registered"):
            register_reranker_provider("huggingface", _StubReranker)

    def test_unknown_provider_lists_supported_providers(self):
        with pytest.raises(ValueError, match=r"Unsupported reranker provider 'cohere'.*'huggingface'"):
            get_reranker("cohere:rerank-v3")

    def test_unprefixed_model_is_rejected(self):
        with pytest.raises(ValueError, match=r"provider prefix.*'huggingface'"):
            get_reranker("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def test_validate_reranker_model_checks_without_loading_weights(self):
        from benchmark.reranker import validate_reranker_model

        with patch("sentence_transformers.CrossEncoder") as mock_ce_cls:
            validate_reranker_model("huggingface:BAAI/bge-reranker-v2-m3")
            mock_ce_cls.assert_not_called()
        with pytest.raises(ValueError, match="Unsupported reranker provider 'ollama'"):
            validate_reranker_model("ollama:some-model")
        validate_reranker_model(None)


class TestCrossEncoderRevision:
    @patch("sentence_transformers.CrossEncoder")
    def test_revision_suffix_pins_the_weights(self, mock_ce_cls):
        get_reranker("huggingface:BAAI/bge-reranker-v2-m3@953dc6f")
        mock_ce_cls.assert_called_once_with("BAAI/bge-reranker-v2-m3", revision="953dc6f")

    @patch("sentence_transformers.CrossEncoder")
    def test_ties_keep_the_retrieval_order(self, mock_ce_cls):
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.5, 0.9, 0.5, 0.5])
        mock_ce_cls.return_value = mock_model
        docs = [Document(page_content=f"doc{i}") for i in range(4)]

        result = CrossEncoderReranker("m").rerank("q", docs, top_k=4)

        assert [d.page_content for d in result] == ["doc1", "doc0", "doc2", "doc3"]

"""Tests for config.py — BenchmarkConfig and get_all_combinations."""

import json
import os
import pytest
from unittest.mock import patch

from config import (
    MLFLOW_CODE_SCORER_NAMES,
    BenchmarkConfig,
    get_all_combinations,
    validate_benchmark_config,
    _parse_list,
    _parse_int_list,
    _validate_positive_int,
    _chunk_parameter_pairs_for_strategy,
)


# ---------------------------------------------------------------------------
# _parse_list
# ---------------------------------------------------------------------------

class TestParseList:
    def test_single_value(self):
        assert _parse_list("gemma3:4b") == ["gemma3:4b"]

    def test_comma_separated(self):
        assert _parse_list("a, b, c") == ["a", "b", "c"]

    def test_trailing_commas_ignored(self):
        assert _parse_list("a,,b,") == ["a", "b"]

    def test_empty_string(self):
        assert _parse_list("") == []


# ---------------------------------------------------------------------------
# _parse_int_list
# ---------------------------------------------------------------------------

class TestParseIntList:
    def test_single_value(self):
        assert _parse_int_list("1000", "TEST") == [1000]

    def test_multiple_values(self):
        assert _parse_int_list("100, 200, 300", "TEST") == [100, 200, 300]

    def test_invalid_int_raises(self):
        with pytest.raises(ValueError, match="Invalid integer value 'abc'"):
            _parse_int_list("100, abc", "TEST_VAR")


# ---------------------------------------------------------------------------
# _validate_positive_int
# ---------------------------------------------------------------------------

class TestValidatePositiveInt:
    def test_positive_passes(self):
        _validate_positive_int(1, "test")  # no error

    def test_zero_raises(self):
        with pytest.raises(ValueError, match="must be a positive non-zero integer"):
            _validate_positive_int(0, "test")

    def test_negative_raises(self):
        with pytest.raises(ValueError, match="must be a positive non-zero integer"):
            _validate_positive_int(-5, "test")


# ---------------------------------------------------------------------------
# BenchmarkConfig
# ---------------------------------------------------------------------------

def _make_config(**overrides) -> BenchmarkConfig:
    defaults = dict(
        llm_model="gemma3:4b",
        llm_provider="ollama",
        embedding_model="nomic-embed-text:latest",
        chunk_size=1000,
        chunk_overlap=200,
        chunking_strategy="recursive",
        retrieval_top_k=5,
        retrieval_strategy="similarity",
        retrieval_fetch_k=None,
        retrieval_mmr_lambda=0.5,
        retrieval_use_hyde=False,
        max_new_tokens=256,
        ollama_base_url="http://localhost:11434",
        ollama_api_key=None,
        openai_compat_base_url=None,
        openai_compat_api_key=None,
        llm_ollama_base_url=None,
        llm_ollama_api_key=None,
        llm_openai_compat_base_url=None,
        llm_openai_compat_api_key=None,
        eval_critic_ollama_base_url=None,
        eval_critic_ollama_api_key=None,
        eval_critic_openai_compat_base_url=None,
        eval_critic_openai_compat_api_key=None,
        embedding_ollama_base_url=None,
        embedding_ollama_api_key=None,
        eval_critic_max_tokens=4096,
        dataset_name="t2-ragbench",
        dataset_subset="FinQA",
        dataset_sample_size=50,
        eval_critic_llm="gemma3:12b",
        eval_critic_embedding="nomic-embed-text:latest",
        reranker_model=None,
        reranker_top_k=3,
        prompt_template="concise",
        llm_answer_strip_mode="tags_only",
        llm_answer_value_fallback=True,
        semantic_breakpoint_type="percentile",
        semantic_breakpoint_amount=95,
    )
    defaults.update(overrides)
    return BenchmarkConfig(**defaults)


def test_rag_vs_mcp_manifest_enforces_shared_corpus(tmp_path):
    from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    spec = ExperimentSpec(
        name="fairness",
        dataset={"name": "jsonl-shared", "corpus_path": str(corpus)},
        settings={
            "mcp_command": "python",
            "mcp_corpus_path": str(corpus),
        },
        matrix={"rag_system_adapter": ["internal", "mcp"]},
    )

    configs = build_configs_from_spec(spec, base_configs=[_make_config()])

    assert {config.rag_system_adapter for config in configs} == {"internal", "mcp"}


def test_rag_vs_mcp_manifest_rejects_dataset_that_ignores_corpus_path(tmp_path):
    # With dataset "jsonl" the internal pipeline indexes only the sampled
    # questions' own contexts, while the MCP server searches corpus_path:
    # identical paths, different corpora.
    from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    spec = ExperimentSpec(
        name="silently-unfair",
        dataset={"name": "jsonl", "corpus_path": str(corpus)},
        settings={
            "mcp_command": "python",
            "mcp_corpus_path": str(corpus),
        },
        matrix={"rag_system_adapter": ["internal", "mcp"]},
    )

    with pytest.raises(ValueError, match="jsonl-shared"):
        build_configs_from_spec(spec, base_configs=[_make_config()])


def test_rag_vs_mcp_manifest_rejects_corpus_mismatch(tmp_path):
    from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

    rag_corpus = tmp_path / "rag"
    mcp_corpus = tmp_path / "mcp"
    rag_corpus.mkdir()
    mcp_corpus.mkdir()
    spec = ExperimentSpec(
        name="unfair",
        dataset={"name": "jsonl-shared", "corpus_path": str(rag_corpus)},
        settings={
            "mcp_command": "python",
            "mcp_corpus_path": str(mcp_corpus),
        },
        matrix={"rag_system_adapter": ["internal", "mcp"]},
    )

    with pytest.raises(ValueError, match="corpus mismatch"):
        build_configs_from_spec(spec, base_configs=[_make_config()])


class TestBenchmarkConfig:
    def test_name_property(self):
        cfg = _make_config()
        assert cfg.name == "recursive_cs1000_co200_nomic-embed-text:latest_gemma3:4b_concise"

    def test_name_property_paragraph_omits_chunk_sizes(self):
        cfg = _make_config(chunking_strategy="paragraph")
        assert cfg.name == "paragraph_nomic-embed-text:latest_gemma3:4b_concise"
        assert f"_cs{cfg.chunk_size}" not in cfg.name
        assert f"_co{cfg.chunk_overlap}" not in cfg.name

    def test_frozen(self):
        cfg = _make_config()
        with pytest.raises(AttributeError):
            cfg.llm_model = "other"

    def test_llm_base_url_ollama(self):
        cfg = _make_config(ollama_base_url="http://server:11434")
        assert cfg.llm_base_url() == "http://server:11434"

    def test_llm_base_url_openai(self):
        cfg = _make_config(
            llm_provider="openai",
            openai_compat_base_url="https://api.example.com/v1",
        )
        assert cfg.llm_base_url() == "https://api.example.com/v1"

    def test_llm_base_url_openai_fallback_empty(self):
        cfg = _make_config(llm_provider="openai", openai_compat_base_url=None)
        assert cfg.llm_base_url() == ""

    def test_llm_api_key_ollama(self):
        cfg = _make_config(ollama_api_key="super")
        assert cfg.llm_api_key() == "super"

    def test_llm_api_key_ollama_none(self):
        cfg = _make_config(ollama_api_key=None)
        assert cfg.llm_api_key() is None

    def test_llm_api_key_openai(self):
        cfg = _make_config(
            llm_provider="openai",
            openai_compat_api_key="sk-test",
        )
        assert cfg.llm_api_key() == "sk-test"

    def test_reranker_model_none_by_default(self):
        cfg = _make_config()
        assert cfg.reranker_model is None
        assert cfg.reranker_top_k == 3

    def test_name_includes_reranker(self):
        cfg = _make_config(reranker_model="huggingface:cross-encoder/ms-marco-MiniLM-L-6-v2")
        assert "rerank-" in cfg.name
        assert "cross-encoder" in cfg.name

    def test_name_excludes_reranker_when_none(self):
        cfg = _make_config()
        assert "rerank" not in cfg.name

    def test_embedding_provider_ollama_default(self):
        cfg = _make_config(embedding_model="nomic-embed-text:latest")
        assert cfg.embedding_provider == "ollama"

    def test_embedding_provider_huggingface(self):
        cfg = _make_config(embedding_model="huggingface:BAAI/bge-small-en-v1.5")
        assert cfg.embedding_provider == "huggingface"

    def test_retrieval_defaults(self):
        cfg = _make_config()
        assert cfg.retrieval_strategy == "similarity"
        assert cfg.retrieval_fetch_k is None
        assert cfg.retrieval_mmr_lambda == 0.5
        assert cfg.retrieval_use_hyde is False

    def test_name_includes_mmr_when_set(self):
        cfg = _make_config(retrieval_strategy="mmr", retrieval_mmr_lambda=0.7)
        assert "_mmr-l0.7" in cfg.name

    def test_name_excludes_mmr_when_similarity(self):
        cfg = _make_config(retrieval_strategy="similarity")
        assert "mmr" not in cfg.name

    def test_name_includes_hyde_when_enabled(self):
        cfg = _make_config(retrieval_use_hyde=True)
        assert "_hyde" in cfg.name

    def test_name_excludes_hyde_when_disabled(self):
        cfg = _make_config(retrieval_use_hyde=False)
        assert "hyde" not in cfg.name

    def test_semantic_defaults(self):
        cfg = _make_config()
        assert cfg.semantic_breakpoint_type == "percentile"
        assert cfg.semantic_breakpoint_amount == 95

    def test_semantic_name_uses_breakpoint_not_size_overlap(self):
        cfg = _make_config(
            chunking_strategy="semantic", chunk_size=None, chunk_overlap=None
        )
        assert (
            cfg.name
            == "semantic_bppercentile95_nomic-embed-text:latest_gemma3:4b_concise"
        )
        assert "_cs" not in cfg.name
        assert "_coNone" not in cfg.name

    def test_name_includes_external_adapter(self):
        cfg = _make_config(rag_system_adapter="http")
        assert cfg.name.endswith("_http")

    def test_valid_mcp_config(self):
        cfg = _make_config(
            rag_system_adapter="mcp",
            mcp_transport="stdio",
            mcp_command="python",
            mcp_args_json='["server.py"]',
            mcp_tool_name="search",
            mcp_result_mode="context",
        )

        assert validate_benchmark_config(cfg) is cfg
        assert "_mcp_" in cfg.name

    def test_mcp_config_requires_transport_target(self):
        cfg = _make_config(
            rag_system_adapter="mcp",
            mcp_transport="streamable_http",
            mcp_server_url=None,
        )

        with pytest.raises(ValueError, match="mcp_server_url"):
            validate_benchmark_config(cfg)

    def test_mcp_args_must_be_string_array(self):
        cfg = _make_config(
            rag_system_adapter="mcp",
            mcp_command="python",
            mcp_args_json='{"server": "server.py"}',
        )

        with pytest.raises(ValueError, match="JSON array of strings"):
            validate_benchmark_config(cfg)

    def test_rag_adapter_accepts_defaults_to_empty(self):
        cfg = _make_config()
        assert cfg.rag_adapter_accepts == ""

    def test_llm_performance_defaults(self):
        cfg = _make_config()
        assert cfg.llm_performance_enabled is False
        assert cfg.llm_performance_call_counts == (1, 3, 6, 10)
        assert cfg.llm_performance_warmup is True
        assert cfg.llm_performance_source == "generation"


class TestChunkParameterPairs:
    def test_semantic_ignores_size_and_overlap_grid(self):
        assert _chunk_parameter_pairs_for_strategy(
            "semantic", [500, 1000], [100, 200]
        ) == [(None, None)]

    def test_non_semantic_keeps_size_overlap_grid(self):
        assert _chunk_parameter_pairs_for_strategy(
            "recursive", [500, 1000], [100, 200]
        ) == [
            (500, 100),
            (500, 200),
            (1000, 100),
            (1000, 200),
        ]

# ---------------------------------------------------------------------------
# get_all_combinations
# ---------------------------------------------------------------------------

class TestGetAllCombinations:
    @patch.dict(os.environ, {
        "LLM_MODELS": "ollama:gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
    }, clear=False)
    def test_single_config(self):
        configs = get_all_combinations()
        assert len(configs) == 1
        assert configs[0].llm_provider == "ollama"
        assert configs[0].llm_model == "gemma3:4b"
        assert configs[0].vector_db_backend == "chroma"
        assert configs[0].benchmark_stage == "all"
        assert configs[0].rag_system_adapter == "internal"

    @patch.dict(os.environ, {
        "RAG_SYSTEM_ADAPTER": "http",
        "RAG_HTTP_ENDPOINT_URL": "http://rag.local/query",
        "RAG_HTTP_ANSWER_FIELD": "result.answer",
        "RAG_HTTP_CONTEXTS_FIELD": "result.contexts",
    }, clear=False)
    def test_http_adapter_config(self):
        configs = get_all_combinations()
        assert configs[0].rag_system_adapter == "http"
        assert configs[0].rag_http_endpoint_url == "http://rag.local/query"
        assert configs[0].rag_http_answer_field == "result.answer"
        assert configs[0].rag_http_contexts_field == "result.contexts"

    @pytest.mark.parametrize(
        ("env_value", "expected"),
        [(None, False), ("false", False), ("true", True)],
    )
    def test_http_send_ground_truth_is_opt_in(self, monkeypatch, env_value, expected):
        monkeypatch.setenv("LLM_MODELS", "ollama:gemma3:4b")
        monkeypatch.setenv("EMBEDDING_MODELS", "nomic-embed-text:latest")
        if env_value is not None:
            monkeypatch.setenv("RAG_HTTP_SEND_GROUND_TRUTH", env_value)

        configs = get_all_combinations()

        assert configs[0].rag_http_send_ground_truth is expected

    @patch.dict(os.environ, {
        "RAG_SYSTEM_ADAPTER": "http",
        "RAG_HTTP_ENDPOINT_URL": "",
    }, clear=False)
    def test_http_adapter_requires_endpoint(self):
        with pytest.raises(ValueError, match="RAG_HTTP_ENDPOINT_URL is required"):
            get_all_combinations()

    @patch.dict(os.environ, {
        "LLM_MODELS": "ollama:gpt-oss:20b,openai:Qwen/Qwen3-32B-AWQ",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "OPENAI_COMPAT_BASE_URL": "https://api.example.com/v1",
        "OPENAI_COMPAT_API_KEY": "test-key",
    }, clear=False)
    def test_mixed_providers(self):
        configs = get_all_combinations()
        assert len(configs) == 2
        providers = {c.llm_provider for c in configs}
        assert providers == {"ollama", "openai"}

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "emb1, emb2",
        "CHUNK_SIZES": "500, 1000",
        "CHUNK_OVERLAPS": "50",
        "CHUNKING_STRATEGIES": "recursive, character",
    }, clear=False)
    def test_cartesian_product(self):
        configs = get_all_combinations()
        # 1 llm x 2 emb x 2 sizes x 1 overlap x 2 strategies = 8
        assert len(configs) == 8

    @patch.dict(os.environ, {
        "LLM_MODELS": "ollama:gpt-oss:20b",
        "OLLAMA_BASE_URL": "http://example.local/ollama",
        "OLLAMA_API_KEY": "super",
        "OPENAI_COMPAT_BASE_URL": "https://optimaise.ddnss.de/v1",
        "OPENAI_COMPAT_API_KEY": "",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
    }, clear=False)
    def test_api_keys_loaded(self):
        configs = get_all_combinations()
        assert configs[0].ollama_api_key == "super"
        # empty string becomes None
        assert configs[0].openai_compat_api_key is None

    @patch.dict(os.environ, {
        "LLM_MODELS": "test",
        "EMBEDDING_MODELS": "emb",
        "CHUNK_SIZES": "200",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
    }, clear=False)
    def test_overlap_ge_size_raises(self):
        with pytest.raises(ValueError, match="chunk_overlap"):
            get_all_combinations()

    @patch.dict(os.environ, {
        "LLM_MODELS": "test",
        "EMBEDDING_MODELS": "emb",
        "CHUNK_SIZES": "0",
        "CHUNK_OVERLAPS": "0",
        "CHUNKING_STRATEGIES": "recursive",
    }, clear=False)
    def test_chunk_size_zero_whole_document_allowed(self):
        # chunk_size 0 is the whole-document sentinel (mirrors corpus_mcp_server
        # --chunk-size 0): allowed with overlap 0, and the config name records it.
        configs = get_all_combinations()
        assert configs[0].chunk_size == 0
        assert configs[0].chunk_overlap == 0
        assert "_cs0_co0" in configs[0].name

    @patch.dict(os.environ, {
        "LLM_MODELS": "test",
        "EMBEDDING_MODELS": "emb",
        "CHUNK_SIZES": "0",
        "CHUNK_OVERLAPS": "64",
        "CHUNKING_STRATEGIES": "recursive",
    }, clear=False)
    def test_chunk_size_zero_with_overlap_raises(self):
        # Whole documents cannot overlap — only overlap 0 is valid with size 0.
        with pytest.raises(ValueError, match="chunk_overlap"):
            get_all_combinations()


class TestManifestWholeDocumentChunking:
    def test_manifest_chunk_size_zero_expands(self):
        # The whole-document sentinel must survive the manifest path too:
        # matrix-level validation (build_configs_from_spec) mirrors the
        # env-grid rules, so block-e-style manifests expand to both cells.
        from types import SimpleNamespace

        from benchmark.orchestration.matrix import build_configs_from_spec

        spec = SimpleNamespace(
            name="whole-doc",
            dataset={"name": "jsonl-shared"},
            matrix={
                "chunking_strategies": ["recursive"],
                "chunk_sizes": [0],
                "chunk_overlaps": [0],
                "mcp_execution_mode": ["fixed", "agentic"],
            },
            settings={},
        )
        configs = build_configs_from_spec(spec)
        assert len(configs) == 2
        assert all(c.chunk_size == 0 and c.chunk_overlap == 0 for c in configs)
        assert all("_cs0_co0" in c.name for c in configs)

    def test_manifest_chunk_size_zero_with_overlap_raises(self):
        from types import SimpleNamespace

        from benchmark.orchestration.matrix import build_configs_from_spec

        spec = SimpleNamespace(
            name="whole-doc-overlap",
            dataset={"name": "jsonl-shared"},
            matrix={
                "chunking_strategies": ["recursive"],
                "chunk_sizes": [0],
                "chunk_overlaps": [64],
            },
            settings={},
        )
        with pytest.raises(ValueError, match="chunk_overlap"):
            build_configs_from_spec(spec)

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "RERANKER_MODELS": "huggingface:cross-encoder/ms-marco-MiniLM-L-6-v2",
    }, clear=False)
    def test_reranker_in_combinations(self):
        configs = get_all_combinations()
        assert len(configs) == 1
        assert configs[0].reranker_model == "huggingface:cross-encoder/ms-marco-MiniLM-L-6-v2"

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "RERANKER_MODELS": "",
    }, clear=False)
    def test_no_reranker_same_count(self):
        configs = get_all_combinations()
        assert len(configs) == 1
        assert configs[0].reranker_model is None

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "LLM_ANSWER_STRIP_MODE": "bogus",
    }, clear=False)
    def test_invalid_strip_mode_raises(self):
        with pytest.raises(ValueError, match="LLM_ANSWER_STRIP_MODE"):
            get_all_combinations()

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "RETRIEVAL_STRATEGY": "invalid",
    }, clear=False)
    def test_invalid_retrieval_strategy_raises(self):
        with pytest.raises(ValueError, match="RETRIEVAL_STRATEGY"):
            get_all_combinations()

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "RETRIEVAL_MMR_LAMBDA": "1.5",
    }, clear=False)
    def test_invalid_mmr_lambda_raises(self):
        with pytest.raises(ValueError, match="RETRIEVAL_MMR_LAMBDA"):
            get_all_combinations()

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "SEMANTIC_BREAKPOINT_TYPE": "invalid",
    }, clear=False)
    def test_invalid_breakpoint_type_raises(self):
        with pytest.raises(ValueError, match="SEMANTIC_BREAKPOINT_TYPE"):
            get_all_combinations()

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "RETRIEVAL_STRATEGY": "mmr",
        "RETRIEVAL_FETCH_K": "25",
        "RETRIEVAL_MMR_LAMBDA": "0.7",
    }, clear=False)
    def test_mmr_config_loaded(self):
        configs = get_all_combinations()
        assert len(configs) == 1
        assert configs[0].retrieval_strategy == "mmr"
        assert configs[0].retrieval_fetch_k == 25
        assert configs[0].retrieval_mmr_lambda == 0.7

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "RETRIEVAL_USE_HYDE": "true",
    }, clear=False)
    def test_hyde_config_loaded(self):
        configs = get_all_combinations()
        assert configs[0].retrieval_use_hyde is True

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "RETRIEVAL_MULTIHOP": "true",
        "RETRIEVAL_MULTIHOP_ROUNDS": "3",
    }, clear=False)
    def test_multihop_config_loaded(self):
        configs = get_all_combinations()
        assert configs[0].retrieval_multihop is True
        assert configs[0].retrieval_multihop_rounds == 3

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "RETRIEVAL_MULTIHOP": "false",
        "RETRIEVAL_MULTIHOP_ROUNDS": "1",
    }, clear=False)
    def test_multihop_defaults_off(self):
        configs = get_all_combinations()
        assert configs[0].retrieval_multihop is False
        assert configs[0].retrieval_multihop_rounds == 1

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "RETRIEVAL_STRATEGY": "hybrid",
        "RETRIEVAL_HYBRID_ALPHA": "0.7",
    }, clear=False)
    def test_hybrid_config_loaded(self):
        configs = get_all_combinations()
        assert configs[0].retrieval_strategy == "hybrid"
        assert configs[0].retrieval_hybrid_alpha == 0.7

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
    }, clear=False)
    def test_hybrid_defaults(self):
        configs = get_all_combinations()
        assert configs[0].retrieval_strategy == "similarity"
        assert configs[0].retrieval_hybrid_alpha == 0.5

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "VECTOR_DB_BACKEND": "lancedb",
        "LANCEDB_PATH": ".test-lancedb",
        "BENCHMARK_STAGE": "query",
    }, clear=False)
    def test_backend_and_stage_loaded(self):
        configs = get_all_combinations()
        assert configs[0].vector_db_backend == "lancedb"
        assert configs[0].lancedb_path == ".test-lancedb"
        assert configs[0].benchmark_stage == "query"

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "VECTOR_DB_BACKEND": "bogus",
    }, clear=False)
    def test_invalid_vector_db_backend_raises(self):
        with pytest.raises(ValueError, match="VECTOR_DB_BACKEND"):
            get_all_combinations()

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "RETRIEVAL_MODE": "direct",
        "BENCHMARK_STAGE": "index",
    }, clear=False)
    def test_index_stage_requires_retrieval_mode(self):
        with pytest.raises(ValueError, match="BENCHMARK_STAGE=index"):
            get_all_combinations()


    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "CUSTOM_RETRIEVAL_METRICS_MODE": "gold_doc",
    }, clear=False)
    def test_custom_retrieval_metrics_mode_loaded(self):
        configs = get_all_combinations()
        assert configs[0].custom_retrieval_metrics_mode == "gold_doc"

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "CUSTOM_RETRIEVAL_METRICS_MODE": "bogus",
    }, clear=False)
    def test_invalid_custom_retrieval_metrics_mode_raises(self):
        with pytest.raises(ValueError, match="CUSTOM_RETRIEVAL_METRICS_MODE"):
            get_all_combinations()

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "500",
        "CHUNK_OVERLAPS": "100",
        "CHUNKING_STRATEGIES": "recursive",
        "PROMPT_TEMPLATES": "concise,answer_partial",
        "RERANKER_MODELS": "",
    }, clear=False)
    def test_answer_partial_template_selectable(self):
        configs = get_all_combinations()
        assert {c.prompt_template for c in configs} == {"concise", "answer_partial"}

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "500,1000",
        "CHUNK_OVERLAPS": "100,200",
        "CHUNKING_STRATEGIES": "semantic",
        "PROMPT_TEMPLATES": "detailed,concise",
        "RERANKER_MODELS": "",
    }, clear=False)
    def test_semantic_combinations_ignore_size_overlap_grid(self):
        configs = get_all_combinations()
        assert len(configs) == 2
        assert {c.prompt_template for c in configs} == {"detailed", "concise"}
        assert {c.chunk_size for c in configs} == {None}
        assert {c.chunk_overlap for c in configs} == {None}
        assert all("_cs" not in c.name and "_coNone" not in c.name for c in configs)

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "500,1000",
        "CHUNK_OVERLAPS": "100,200",
        "CHUNKING_STRATEGIES": "recursive,semantic",
        "RERANKER_MODELS": "",
    }, clear=False)
    def test_mixed_chunking_only_collapses_semantic_grid(self):
        configs = get_all_combinations()
        recursive = [c for c in configs if c.chunking_strategy == "recursive"]
        semantic = [c for c in configs if c.chunking_strategy == "semantic"]
        assert len(recursive) == 4
        assert len(semantic) == 1
        assert semantic[0].chunk_size is None
        assert semantic[0].chunk_overlap is None

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "200",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "semantic",
        "RERANKER_MODELS": "",
    }, clear=False)
    def test_semantic_only_allows_ignored_overlap_equal_size(self):
        configs = get_all_combinations()
        assert len(configs) == 1
        assert configs[0].chunk_size is None
        assert configs[0].chunk_overlap is None

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "RAG_SYSTEM_ADAPTER": "custom",
    }, clear=False)
    def test_registered_rag_adapter_is_allowed(self):
        from benchmark.adapters import RAG_ADAPTER_REGISTRY, register_rag_adapter

        original_registry = RAG_ADAPTER_REGISTRY.copy()
        try:
            register_rag_adapter("custom", lambda config: None)
            configs = get_all_combinations()
            assert configs[0].rag_system_adapter == "custom"
        finally:
            RAG_ADAPTER_REGISTRY.clear()
            RAG_ADAPTER_REGISTRY.update(original_registry)

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "VECTOR_DB_BACKEND": "custom",
    }, clear=False)
    def test_registered_vector_backend_is_allowed(self):
        import benchmark.retrieval as ret_mod

        class CustomBackend:
            name = "custom"

            def build(self, context):
                return None

        original_backends = ret_mod._VECTOR_STORE_BACKENDS.copy()
        try:
            ret_mod.register_vector_store_backend("custom", CustomBackend())
            configs = get_all_combinations()
            assert configs[0].vector_db_backend == "custom"
        finally:
            ret_mod._VECTOR_STORE_BACKENDS.clear()
            ret_mod._VECTOR_STORE_BACKENDS.update(original_backends)


def test_local_dataset_and_metric_toggle_config_loaded():
    with patch.dict(os.environ, {
        "DATASET_NAME": "jsonl",
        "DATASET_PATH": "examples/sample_dataset.jsonl",
        "DATASET_QUESTION_FIELD": "q",
        "DATASET_GROUND_TRUTH_FIELD": "a",
        "DATASET_CONTEXT_FIELD": "ctx",
        "DATASET_METADATA_FIELD": "meta",
        "RAGAS_ENABLED": "false",
        "CUSTOM_METRICS_ENABLED": "0",
    }, clear=False):
        configs = get_all_combinations()

    assert configs[0].dataset_name == "jsonl"
    assert configs[0].dataset_path == "examples/sample_dataset.jsonl"
    assert configs[0].dataset_question_field == "q"
    assert configs[0].dataset_ground_truth_field == "a"
    assert configs[0].dataset_context_field == "ctx"
    assert configs[0].dataset_metadata_field == "meta"
    assert configs[0].ragas_enabled is False
    assert configs[0].custom_metrics_enabled is False


def test_ocr_dataset_license_flags_surface_on_config():
    with patch.dict(os.environ, {
        "DATASET_NAME": "omnidocbench",
        "DATASET_PATH": "fixtures/omnidocbench.json",
    }, clear=False):
        configs = get_all_combinations()

    assert configs[0].dataset_license == "research-only"
    assert configs[0].dataset_research_only is True


def test_non_research_ocr_dataset_license_flag():
    with patch.dict(os.environ, {
        "DATASET_NAME": "dp-bench",
        "DATASET_PATH": "fixtures/dp-bench.json",
    }, clear=False):
        configs = get_all_combinations()

    assert configs[0].dataset_license == "MIT"
    assert configs[0].dataset_research_only is False


def test_config_without_license_fields_defaults_to_none():
    config = _make_config()
    assert config.dataset_license is None
    assert config.dataset_research_only is False


def test_manifest_dataset_override_refreshes_license_flags():
    from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

    spec = ExperimentSpec(
        name="ocr",
        dataset={"name": "omnidocbench", "path": "fixtures/omnidocbench.json"},
        settings={},
        matrix={},
    )

    configs = build_configs_from_spec(spec, base_configs=[_make_config()])

    assert configs[0].dataset_name == "omnidocbench"
    assert configs[0].dataset_license == "research-only"
    assert configs[0].dataset_research_only is True


def test_rag_adapter_module_autoload(tmp_path, monkeypatch):
    plugin = tmp_path / "my_rag_plugin.py"
    plugin.write_text(
        "from benchmark.adapters import register_rag_adapter\n"
        "register_rag_adapter('autoloaded', lambda config: None)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    with patch.dict(os.environ, {
        "RAG_ADAPTER_MODULES": "my_rag_plugin",
        "RAG_SYSTEM_ADAPTER": "autoloaded",
    }, clear=False):
        configs = get_all_combinations()

    assert configs[0].rag_system_adapter == "autoloaded"


def test_parser_adapter_defaults_to_unset():
    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
    }, clear=False):
        configs = get_all_combinations()

    assert configs[0].parser_adapter == ""
    assert configs[0].parser_http_endpoint_url is None
    assert configs[0].parser_plugin_module is None


def test_parser_adapter_http_env_fallback():
    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "PARSER_ADAPTER": "http",
        "PARSER_HTTP_ENDPOINT_URL": "http://parser.local/v1/chat/completions",
        "PARSER_HTTP_MODEL": "olmocr",
        "PARSER_VERSION": "olmocr-1.0",
    }, clear=False):
        configs = get_all_combinations()

    assert configs[0].parser_adapter == "http"
    assert configs[0].parser_http_endpoint_url == "http://parser.local/v1/chat/completions"
    assert configs[0].parser_http_model == "olmocr"
    assert configs[0].parser_version == "olmocr-1.0"


def test_parser_adapter_http_requires_endpoint():
    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "PARSER_ADAPTER": "http",
    }, clear=False):
        with pytest.raises(ValueError, match="PARSER_HTTP_ENDPOINT_URL"):
            get_all_combinations()


def test_parser_adapter_unknown_name_rejected():
    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "PARSER_ADAPTER": "nope",
    }, clear=False):
        with pytest.raises(ValueError, match="PARSER_ADAPTER"):
            get_all_combinations()


def test_corpus_parser_defaults_to_unset():
    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
    }, clear=False):
        configs = get_all_combinations()

    assert configs[0].corpus_parser == ""
    assert configs[0].dataset_license is None


def test_corpus_parser_and_dataset_license_env_fallback():
    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "DATASET_NAME": "jsonl-shared",
        "DATASET_CORPUS_PATH": "datasets/raw_docs",
        "CORPUS_PARSER": "http",
        "PARSER_HTTP_ENDPOINT_URL": "http://parser.local/v1/chat/completions",
        "PARSER_VERSION": "olmocr-1.0",
        "DATASET_LICENSE": "apache-2.0",
    }, clear=False):
        configs = get_all_combinations()

    assert configs[0].corpus_parser == "http"
    assert configs[0].dataset_license == "apache-2.0"


def test_corpus_parser_unknown_name_rejected():
    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "CORPUS_PARSER": "nope",
    }, clear=False):
        with pytest.raises(ValueError, match="CORPUS_PARSER"):
            get_all_combinations()


def test_corpus_parser_requires_shared_corpus_dataset():
    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "DATASET_NAME": "squad",
        "CORPUS_PARSER": "http",
        "PARSER_HTTP_ENDPOINT_URL": "http://parser.local/v1/chat/completions",
    }, clear=False):
        with pytest.raises(ValueError, match="jsonl-shared"):
            get_all_combinations()


def test_corpus_parser_requires_corpus_path():
    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "DATASET_NAME": "jsonl-shared",
        "CORPUS_PARSER": "http",
        "PARSER_HTTP_ENDPOINT_URL": "http://parser.local/v1/chat/completions",
    }, clear=False):
        with pytest.raises(ValueError, match="DATASET_CORPUS_PATH"):
            get_all_combinations()


def test_corpus_parser_module_autoload(tmp_path, monkeypatch):
    plugin = tmp_path / "my_corpus_parser_plugin.py"
    plugin.write_text(
        "from benchmark.parsing import register_parser_adapter\n"
        "register_parser_adapter('autoloaded_corpus_parser', lambda config: None)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "PARSER_ADAPTER_MODULES": "my_corpus_parser_plugin",
        "DATASET_NAME": "jsonl-shared",
        "DATASET_CORPUS_PATH": "datasets/raw_docs",
        "CORPUS_PARSER": "autoloaded_corpus_parser",
    }, clear=False):
        configs = get_all_combinations()

    assert configs[0].corpus_parser == "autoloaded_corpus_parser"


def test_parser_adapter_module_autoload(tmp_path, monkeypatch):
    plugin = tmp_path / "my_parser_module_plugin.py"
    plugin.write_text(
        "from benchmark.parsing import register_parser_adapter\n"
        "register_parser_adapter('autoloaded_parser', lambda config: None)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "PARSER_ADAPTER_MODULES": "my_parser_module_plugin",
        "PARSER_ADAPTER": "autoloaded_parser",
    }, clear=False):
        configs = get_all_combinations()

    assert configs[0].parser_adapter == "autoloaded_parser"


def test_benchmark_stage_parsing_requires_parser():
    cfg = _make_config(benchmark_stage="parsing")
    with pytest.raises(ValueError, match="parser adapter"):
        validate_benchmark_config(cfg)

    cfg = _make_config(
        benchmark_stage="parsing", parser_adapter="http"
    )
    assert validate_benchmark_config(cfg).benchmark_stage == "parsing"


# ---------------------------------------------------------------------------
# Critic runtime knobs (thinking control, RAGAS concurrency/retries)
# ---------------------------------------------------------------------------

class TestCriticRuntimeConfig:
    def test_defaults_keep_previous_behaviour(self):
        cfg = _make_config()
        assert cfg.eval_critic_thinking_control == "chat_template_kwargs"
        assert cfg.eval_critic_max_workers == 1
        assert cfg.eval_critic_max_retries == 2

    def test_invalid_thinking_control_rejected(self):
        cfg = _make_config(eval_critic_thinking_control="bogus")
        with pytest.raises(ValueError, match="eval_critic_thinking_control"):
            validate_benchmark_config(cfg)

    def test_zero_workers_rejected(self):
        cfg = _make_config(eval_critic_max_workers=0)
        with pytest.raises(ValueError, match="eval_critic_max_workers"):
            validate_benchmark_config(cfg)

    def test_negative_retries_rejected(self):
        cfg = _make_config(eval_critic_max_retries=-1)
        with pytest.raises(ValueError, match="eval_critic_max_retries"):
            validate_benchmark_config(cfg)

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "EVAL_CRITIC_THINKING_CONTROL": "reasoning_effort_low",
        "EVAL_CRITIC_MAX_WORKERS": "8",
        "EVAL_CRITIC_MAX_RETRIES": "5",
    }, clear=False)
    def test_env_fallback(self):
        cfg = get_all_combinations()[0]
        assert cfg.eval_critic_thinking_control == "reasoning_effort_low"
        assert cfg.eval_critic_max_workers == 8
        assert cfg.eval_critic_max_retries == 5

    def test_critic_temperature_defaults_to_zero(self):
        assert _make_config().eval_critic_temperature == 0.0

    def test_critic_temperature_out_of_range_rejected(self):
        cfg = _make_config(eval_critic_temperature=3.0)
        with pytest.raises(ValueError, match="eval_critic_temperature"):
            validate_benchmark_config(cfg)

    def test_critic_temperature_none_is_valid(self):
        cfg = _make_config(eval_critic_temperature=None)
        assert validate_benchmark_config(cfg).eval_critic_temperature is None

    @pytest.mark.parametrize("raw, expected", [("none", None), ("", None), ("0.3", 0.3)])
    def test_critic_temperature_env_fallback(self, raw, expected):
        env = {
            "LLM_MODELS": "gemma3:4b",
            "EMBEDDING_MODELS": "nomic-embed-text:latest",
            "CHUNK_SIZES": "1000",
            "CHUNK_OVERLAPS": "200",
            "CHUNKING_STRATEGIES": "recursive",
            "EVAL_CRITIC_TEMPERATURE": raw,
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = get_all_combinations()[0]
        assert cfg.eval_critic_temperature == expected

    @pytest.mark.parametrize("raw, expected", [(None, None), ("none", None), ("0.2", 0.2)])
    def test_critic_temperature_manifest_setting(self, raw, expected):
        from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

        spec = ExperimentSpec(
            name="no-temp-critic",
            dataset={},
            matrix={},
            settings={"eval_critic_temperature": raw},
        )

        cfg = build_configs_from_spec(spec, base_configs=[_make_config()])[0]

        assert cfg.eval_critic_temperature == expected

    def test_manifest_settings_coerce_strings(self):
        from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

        spec = ExperimentSpec(
            name="hosted-critic",
            dataset={},
            matrix={},
            settings={
                "eval_critic_thinking_control": "reasoning_effort_low",
                "eval_critic_max_workers": "8",
                "eval_critic_max_retries": "5",
            },
        )

        cfg = build_configs_from_spec(spec, base_configs=[_make_config()])[0]

        assert cfg.eval_critic_thinking_control == "reasoning_effort_low"
        assert cfg.eval_critic_max_workers == 8
        assert cfg.eval_critic_max_retries == 5


_MINIMAL_MATRIX_ENV = {
    "LLM_MODELS": "gemma3:4b",
    "EMBEDDING_MODELS": "nomic-embed-text:latest",
    "CHUNK_SIZES": "1000",
    "CHUNK_OVERLAPS": "200",
    "CHUNKING_STRATEGIES": "recursive",
}


class TestRagasMetricSelection:

    def test_default_runs_full_set(self):
        assert _make_config().ragas_metrics == (
            "faithfulness",
            "answer_relevancy",
            "answer_correctness",
            "context_precision",
            "context_recall",
            "semantic_similarity",
        )

    def test_unknown_metric_rejected(self):
        cfg = _make_config(ragas_metrics=("faithfulness", "bogus"))
        with pytest.raises(ValueError, match="bogus"):
            validate_benchmark_config(cfg)

    def test_duplicate_metric_rejected(self):
        cfg = _make_config(ragas_metrics=("faithfulness", "faithfulness"))
        with pytest.raises(ValueError, match="duplicate"):
            validate_benchmark_config(cfg)

    def test_empty_selection_rejected_while_ragas_enabled(self):
        cfg = _make_config(ragas_metrics=())
        with pytest.raises(ValueError, match="ragas_metrics"):
            validate_benchmark_config(cfg)

    def test_env_fallback(self):
        env = {**_MINIMAL_MATRIX_ENV, "RAGAS_METRICS": "faithfulness, context_recall"}
        with patch.dict(os.environ, env, clear=False):
            cfg = get_all_combinations()[0]
        assert cfg.ragas_metrics == ("faithfulness", "context_recall")

    def test_blank_env_keeps_full_set(self):
        env = {**_MINIMAL_MATRIX_ENV, "RAGAS_METRICS": ""}
        with patch.dict(os.environ, env, clear=False):
            cfg = get_all_combinations()[0]
        assert len(cfg.ragas_metrics) == 6

    @pytest.mark.parametrize(
        "raw",
        [["faithfulness", "semantic_similarity"], "faithfulness,semantic_similarity"],
    )
    def test_manifest_setting(self, raw):
        from benchmark.orchestration.matrix import (
            ExperimentSpec,
            build_configs_from_spec,
        )

        spec = ExperimentSpec(
            name="cheap-ragas", dataset={}, matrix={}, settings={"ragas_metrics": raw}
        )

        cfg = build_configs_from_spec(spec, base_configs=[_make_config()])[0]

        assert cfg.ragas_metrics == ("faithfulness", "semantic_similarity")


class TestEnterpriseRagMcpConfig:
    def test_defaults(self):
        cfg = _make_config()
        assert cfg.enterprise_rag_blueprint_path is None
        assert cfg.enterprise_rag_mcp_transport == "inprocess"
        assert cfg.enterprise_rag_mcp_enabled is True
        assert cfg.enterprise_rag_mcp_roles == "General"
        assert cfg.enterprise_rag_mcp_subject == "benchmark"
        assert cfg.enterprise_rag_mcp_prompt_key == "rag_source"
        assert cfg.enterprise_rag_mcp_used_model is None
        assert cfg.enterprise_rag_mcp_timeout_seconds == 120.0
        assert cfg.enterprise_rag_mcp_index_corpus is True
        assert cfg.enterprise_rag_mcp_apply_settings is True
        assert cfg.enterprise_rag_mcp_query_refinement is True
        assert cfg.enterprise_rag_mcp_guardrails is True
        assert cfg.enterprise_rag_mcp_llm_api_key_env is None
        assert cfg.enterprise_rag_mcp_llm_reasoning_effort is None

    @pytest.mark.parametrize(
        "overrides, message",
        [
            # The framework can only set the Blueprint's settings in-process.
            ({"enterprise_rag_mcp_transport": "http",
              "enterprise_rag_mcp_endpoint_url": "http://chain:8000/call_llm"},
             "enterprise_rag_mcp_apply_settings"),
            # The Blueprint embeds with Ollama only.
            ({"embedding_model": "huggingface:BAAI/bge-small-en-v1.5"}, "Ollama embedding"),
            # The Blueprint talks to LLMs through an OpenAI-compatible client.
            ({"llm_model": "openai:qwen3", "llm_provider": "openai"}, "OPENAI_COMPAT_BASE_URL"),
        ],
    )
    def test_applied_settings_the_blueprint_cannot_honor_are_rejected(self, overrides, message):
        cfg = _make_config(rag_system_adapter="enterprise_rag_mcp", **overrides)
        with pytest.raises(ValueError, match=message):
            validate_benchmark_config(cfg)

    def test_http_transport_without_applied_settings_is_valid(self):
        cfg = _make_config(
            rag_system_adapter="enterprise_rag_mcp",
            enterprise_rag_mcp_transport="http",
            enterprise_rag_mcp_endpoint_url="http://chain:8000/call_llm",
            enterprise_rag_mcp_apply_settings=False,
            embedding_model="huggingface:BAAI/bge-small-en-v1.5",
        )
        assert validate_benchmark_config(cfg) is cfg

    @pytest.mark.parametrize(
        "field",
        [
            "enterprise_rag_mcp_apply_settings",
            "enterprise_rag_mcp_query_refinement",
            "enterprise_rag_mcp_guardrails",
        ],
    )
    def test_blueprint_toggles_get_distinct_run_names(self, field):
        on = _make_config(rag_system_adapter="enterprise_rag_mcp")
        off = _make_config(rag_system_adapter="enterprise_rag_mcp", **{field: False})
        assert on.name != off.name

    def test_reasoning_effort_gets_a_distinct_run_name(self):
        default = _make_config(rag_system_adapter="enterprise_rag_mcp")
        off = _make_config(
            rag_system_adapter="enterprise_rag_mcp",
            enterprise_rag_mcp_llm_reasoning_effort="none",
        )
        assert default.name != off.name

    def test_http_transport_requires_endpoint(self):
        cfg = _make_config(
            rag_system_adapter="enterprise_rag_mcp",
            enterprise_rag_mcp_transport="http",
        )
        with pytest.raises(ValueError, match="enterprise_rag_mcp_endpoint_url"):
            validate_benchmark_config(cfg)

    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"enterprise_rag_mcp_transport": "grpc"}, "enterprise_rag_mcp_transport"),
            ({"enterprise_rag_mcp_roles": " , "}, "enterprise_rag_mcp_roles"),
            ({"enterprise_rag_mcp_timeout_seconds": 0}, "enterprise_rag_mcp_timeout_seconds"),
            ({"enterprise_rag_mcp_prompt_key": "rag_mail"}, "enterprise_rag_mcp_prompt_key"),
            (
                {"enterprise_rag_mcp_enabled": False, "enterprise_rag_mcp_retrieval": "tool"},
                "enterprise_rag_mcp_retrieval",
            ),
            (
                {"enterprise_rag_mcp_retrieval": "sometimes"},
                "enterprise_rag_mcp_retrieval",
            ),
        ],
    )
    def test_invalid_values_rejected(self, overrides, message):
        cfg = _make_config(rag_system_adapter="enterprise_rag_mcp", **overrides)
        with pytest.raises(ValueError, match=message):
            validate_benchmark_config(cfg)

    def test_mcp_on_and_off_runs_get_distinct_names(self):
        on = _make_config(rag_system_adapter="enterprise_rag_mcp")
        off = _make_config(
            rag_system_adapter="enterprise_rag_mcp", enterprise_rag_mcp_enabled=False
        )
        assert on.name != off.name
        mcp_only = _make_config(
            rag_system_adapter="enterprise_rag_mcp", enterprise_rag_mcp_retrieval="none"
        )
        assert mcp_only.name not in {on.name, off.name}

    @patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "ENTERPRISE_RAG_BLUEPRINT_PATH": "/opt/blueprint",
        "ENTERPRISE_RAG_MCP_TRANSPORT": "http",
        "ENTERPRISE_RAG_MCP_ENDPOINT_URL": "http://localhost:8080/call_llm",
        "ENTERPRISE_RAG_MCP_ENABLED": "false",
        "ENTERPRISE_RAG_MCP_RETRIEVAL": "tool",
        "ENTERPRISE_RAG_MCP_DECLINE_JUDGE": "true",
        "ENTERPRISE_RAG_MCP_ROLES": "General,Legal & Compliance",
        "ENTERPRISE_RAG_MCP_SUBJECT": "bench-user",
        "ENTERPRISE_RAG_MCP_PROMPT_KEY": "rag_summary",
        "ENTERPRISE_RAG_MCP_USED_MODEL": "qwen3",
        "ENTERPRISE_RAG_MCP_TIMEOUT_SECONDS": "30",
        "ENTERPRISE_RAG_MCP_INDEX_CORPUS": "false",
        "ENTERPRISE_RAG_MCP_APPLY_SETTINGS": "false",
        "ENTERPRISE_RAG_MCP_QUERY_REFINEMENT": "false",
        "ENTERPRISE_RAG_MCP_GUARDRAILS": "false",
        "ENTERPRISE_RAG_MCP_LLM_API_KEY_ENV": "ANTHROPIC_API_KEY",
        "ENTERPRISE_RAG_MCP_LLM_REASONING_EFFORT": "none",
    }, clear=False)
    def test_env_fallback(self):
        cfg = get_all_combinations()[0]
        assert cfg.enterprise_rag_blueprint_path == "/opt/blueprint"
        assert cfg.enterprise_rag_mcp_transport == "http"
        assert cfg.enterprise_rag_mcp_endpoint_url == "http://localhost:8080/call_llm"
        assert cfg.enterprise_rag_mcp_enabled is False
        assert cfg.enterprise_rag_mcp_retrieval == "tool"
        assert cfg.enterprise_rag_mcp_decline_judge is True
        assert cfg.enterprise_rag_mcp_roles == "General,Legal & Compliance"
        assert cfg.enterprise_rag_mcp_subject == "bench-user"
        assert cfg.enterprise_rag_mcp_prompt_key == "rag_summary"
        assert cfg.enterprise_rag_mcp_used_model == "qwen3"
        assert cfg.enterprise_rag_mcp_timeout_seconds == 30.0
        assert cfg.enterprise_rag_mcp_index_corpus is False
        assert cfg.enterprise_rag_mcp_apply_settings is False
        assert cfg.enterprise_rag_mcp_query_refinement is False
        assert cfg.enterprise_rag_mcp_guardrails is False
        assert cfg.enterprise_rag_mcp_llm_api_key_env == "ANTHROPIC_API_KEY"
        assert cfg.enterprise_rag_mcp_llm_reasoning_effort == "none"

    def test_manifest_settings_and_matrix(self):
        from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

        spec = ExperimentSpec(
            name="blueprint-mcp",
            dataset={},
            settings={
                "rag_system_adapter": "enterprise_rag_mcp",
                "enterprise_rag_mcp_timeout_seconds": "45",
                "enterprise_rag_mcp_index_corpus": "false",
                "enterprise_rag_mcp_apply_settings": "false",
                "enterprise_rag_mcp_query_refinement": "false",
                "enterprise_rag_mcp_guardrails": "false",
                "enterprise_rag_mcp_decline_judge": "true",
                "enterprise_rag_mcp_llm_reasoning_effort": "none",
            },
            matrix={
                "enterprise_rag_mcp_enabled": [False, True],
                "enterprise_rag_mcp_retrieval": ["context", "tool", "none"],
            },
        )

        configs = build_configs_from_spec(spec, base_configs=[_make_config()])

        # MCP off always retrieves into the context, so the matrix yields four
        # arms: RAG only, RAG + MCP, retrieval as a tool + MCP, and MCP only.
        assert [(c.enterprise_rag_mcp_enabled, c.enterprise_rag_mcp_retrieval) for c in configs] == [
            (False, "context"), (True, "context"), (True, "tool"), (True, "none"),
        ]
        assert configs[0].enterprise_rag_mcp_timeout_seconds == 45.0
        assert configs[0].enterprise_rag_mcp_index_corpus is False
        assert configs[0].enterprise_rag_mcp_apply_settings is False
        assert configs[0].enterprise_rag_mcp_query_refinement is False
        assert configs[0].enterprise_rag_mcp_guardrails is False
        assert configs[0].enterprise_rag_mcp_decline_judge is True
        assert configs[0].enterprise_rag_mcp_llm_reasoning_effort == "none"
        assert len({c.name for c in configs}) == 4


def test_manifest_dataset_split_sets_config_field():
    from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

    spec = ExperimentSpec(
        name="techqa-train",
        dataset={"name": "ragbench", "subset": "techqa", "split": "train"},
        matrix={},
        settings={},
    )

    cfg = build_configs_from_spec(spec, base_configs=[_make_config()])[0]

    assert cfg.dataset_split == "train"


def test_dataset_split_defaults_to_adapter_choice():
    assert _make_config().dataset_split is None


def test_dataset_split_env_fallback():
    with patch.dict(os.environ, {
        "LLM_MODELS": "gemma3:4b",
        "EMBEDDING_MODELS": "nomic-embed-text:latest",
        "CHUNK_SIZES": "1000",
        "CHUNK_OVERLAPS": "200",
        "CHUNKING_STRATEGIES": "recursive",
        "DATASET_SPLIT": "validation",
    }, clear=False):
        configs = get_all_combinations()

    assert configs[0].dataset_split == "validation"


class TestMlflowTracingSetting:
    def test_tracing_is_off_by_default(self):
        assert _make_config().mlflow_tracing_enabled is False

    @pytest.mark.parametrize("raw, expected", [("true", True), (True, True), ("0", False)])
    def test_manifest_setting_coerces(self, raw, expected):
        from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

        spec = ExperimentSpec(
            name="traced", dataset={}, matrix={},
            settings={"mlflow_tracing_enabled": raw},
        )

        cfg = build_configs_from_spec(spec, base_configs=[_make_config()])[0]

        assert cfg.mlflow_tracing_enabled is expected

    def test_env_fallback(self):
        with patch.dict(os.environ, {**_MINIMAL_MATRIX_ENV, "MLFLOW_TRACING_ENABLED": "true"}, clear=False):
            configs = get_all_combinations()

        assert configs[0].mlflow_tracing_enabled is True


class TestMlflowScorersSetting:
    def test_no_scorers_by_default(self):
        assert _make_config().mlflow_scorers == ()

    @pytest.mark.parametrize(
        "raw",
        [["retrieval_groundedness", "ragas_faithfulness"], "retrieval_groundedness, ragas_faithfulness"],
    )
    def test_manifest_setting(self, raw):
        from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

        spec = ExperimentSpec(
            name="judged", dataset={}, matrix={},
            settings={"mlflow_tracing_enabled": True, "mlflow_scorers": raw},
        )

        cfg = build_configs_from_spec(spec, base_configs=[_make_config()])[0]

        assert cfg.mlflow_scorers == ("retrieval_groundedness", "ragas_faithfulness")

    def test_env_fallback(self):
        env = {
            **_MINIMAL_MATRIX_ENV,
            "MLFLOW_TRACING_ENABLED": "true",
            "MLFLOW_SCORERS": "correctness",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = get_all_combinations()[0]

        assert cfg.mlflow_scorers == ("correctness",)

    def test_unknown_scorer_rejected(self):
        cfg = _make_config(mlflow_tracing_enabled=True, mlflow_scorers=("bogus_judge",))
        with pytest.raises(ValueError, match="bogus_judge"):
            validate_benchmark_config(cfg)

    def test_answer_correctness_judge_is_selectable(self):
        # Issue #45: custom RAGAS-style correctness judge next to Correctness.
        cfg = _make_config(
            mlflow_tracing_enabled=True, mlflow_scorers=("correctness", "answer_correctness")
        )

        validate_benchmark_config(cfg)

    def test_duplicate_scorer_rejected(self):
        cfg = _make_config(
            mlflow_tracing_enabled=True, mlflow_scorers=("correctness", "correctness")
        )
        with pytest.raises(ValueError, match="duplicate"):
            validate_benchmark_config(cfg)

    def test_scorers_require_tracing(self):
        cfg = _make_config(mlflow_scorers=("correctness",))
        with pytest.raises(ValueError, match="mlflow_tracing_enabled"):
            validate_benchmark_config(cfg)


class TestRunResultsDirSetting:
    """Issue #66 review: BENCHMARK_RESULTS_DIR is a config knob."""

    def test_defaults_to_none(self):
        assert _make_config().run_results_dir is None

    def test_env_fallback(self):
        with patch.dict(
            os.environ,
            {**_MINIMAL_MATRIX_ENV, "BENCHMARK_RESULTS_DIR": "/tmp/scratch-runs"},
            clear=False,
        ):
            cfg = get_all_combinations()[0]

        assert cfg.run_results_dir == "/tmp/scratch-runs"

    def test_blank_env_falls_back_to_none(self):
        with patch.dict(
            os.environ,
            {**_MINIMAL_MATRIX_ENV, "BENCHMARK_RESULTS_DIR": ""},
            clear=False,
        ):
            cfg = get_all_combinations()[0]

        assert cfg.run_results_dir is None


# ---------------------------------------------------------------------------
# Experiment lineage (#65)
# ---------------------------------------------------------------------------

class TestExperimentLineageConfig:
    def test_lineage_fields_default_to_unset(self):
        cfg = _make_config()
        assert cfg.experiment_metadata_json is None
        assert cfg.system_provenance_json is None

    def test_env_fallback_reads_lineage_json(self, monkeypatch):
        monkeypatch.setenv("EXPERIMENT_METADATA_JSON", '{"study_id": "s1"}')
        monkeypatch.setenv("SYSTEM_PROVENANCE_JSON", '{"system_id": "acme", "version": "1.2"}')

        cfg = get_all_combinations()[0]

        assert cfg.experiment_metadata_json == '{"study_id": "s1"}'
        assert cfg.system_provenance_json == '{"system_id": "acme", "version": "1.2"}'

    def test_unknown_experiment_metadata_key_is_rejected(self):
        cfg = _make_config(experiment_metadata_json='{"study": "typo"}')
        with pytest.raises(ValueError, match="Unknown experiment metadata field"):
            validate_benchmark_config(cfg)

    def test_candidate_without_baseline_is_rejected(self):
        cfg = _make_config(experiment_metadata_json='{"candidate_id": "k8"}')
        with pytest.raises(ValueError, match="baseline_run_id"):
            validate_benchmark_config(cfg)

    @pytest.mark.parametrize("baseline", ["", "   "])
    def test_candidate_with_blank_baseline_is_rejected(self, baseline):
        cfg = _make_config(
            experiment_metadata_json=json.dumps({"candidate_id": "k8", "baseline_run_id": baseline})
        )
        with pytest.raises(ValueError, match="baseline_run_id"):
            validate_benchmark_config(cfg)

    def test_unknown_provenance_key_is_rejected(self):
        cfg = _make_config(system_provenance_json='{"api_key": "secret"}')
        with pytest.raises(ValueError, match="Unknown system_provenance field"):
            validate_benchmark_config(cfg)

    def test_invalid_provenance_version_source_is_rejected(self):
        cfg = _make_config(system_provenance_json='{"version_source": "guess"}')
        with pytest.raises(ValueError, match="version_source"):
            validate_benchmark_config(cfg)

    def test_manifest_blocks_become_lineage_json(self, tmp_path):
        from benchmark.orchestration.matrix import build_configs_from_spec, load_experiment_spec

        manifest = tmp_path / "study.yaml"
        manifest.write_text(
            "experiment:\n"
            "  study_id: retrieval-k\n"
            "  hypothesis: top-k 8 raises recall\n"
            "system_provenance:\n"
            "  system_id: acme-rag\n"
            "  version_source: container\n"
            "  version: sha256:feed\n",
            encoding="utf-8",
        )

        (cfg,) = build_configs_from_spec(
            load_experiment_spec(manifest), base_configs=[_make_config()]
        )

        assert json.loads(cfg.experiment_metadata_json) == {
            "study_id": "retrieval-k",
            "hypothesis": "top-k 8 raises recall",
        }
        assert json.loads(cfg.system_provenance_json)["system_id"] == "acme-rag"

    def test_settings_dict_is_coerced_to_json(self):
        from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

        spec = ExperimentSpec(
            name="s", dataset={}, matrix={},
            settings={"experiment_metadata_json": {"study_id": "k8"}},
        )

        (cfg,) = build_configs_from_spec(spec, base_configs=[_make_config()])

        assert json.loads(cfg.experiment_metadata_json) == {"study_id": "k8"}


class TestMlflowCodeScorersSetting:
    """Issue #50: deterministic code scorers, cheap by default."""

    def test_default_runs_all_code_scorers(self):
        assert _make_config().mlflow_code_scorers == MLFLOW_CODE_SCORER_NAMES

    def test_env_unset_uses_default(self):
        env = {**_MINIMAL_MATRIX_ENV, "MLFLOW_TRACING_ENABLED": "true"}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("MLFLOW_CODE_SCORERS", None)
            cfg = get_all_combinations()[0]

        assert cfg.mlflow_code_scorers == MLFLOW_CODE_SCORER_NAMES

    def test_env_set_but_empty_turns_code_scorers_off(self):
        env = {**_MINIMAL_MATRIX_ENV, "MLFLOW_CODE_SCORERS": ""}
        with patch.dict(os.environ, env, clear=False):
            cfg = get_all_combinations()[0]

        assert cfg.mlflow_code_scorers == ()

    def test_env_selects_a_subset(self):
        env = {**_MINIMAL_MATRIX_ENV, "MLFLOW_CODE_SCORERS": "gold_doc_hit"}
        with patch.dict(os.environ, env, clear=False):
            cfg = get_all_combinations()[0]

        assert cfg.mlflow_code_scorers == ("gold_doc_hit",)

    def test_setting_via_manifest(self):
        from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

        spec = ExperimentSpec(
            name="coded", dataset={}, matrix={},
            settings={"mlflow_tracing_enabled": True, "mlflow_code_scorers": ["gold_doc_hit"]},
        )

        cfg = build_configs_from_spec(spec, base_configs=[_make_config()])[0]

        assert cfg.mlflow_code_scorers == ("gold_doc_hit",)

    def test_unknown_code_scorer_rejected(self):
        cfg = _make_config(mlflow_code_scorers=("bogus_code",))
        with pytest.raises(ValueError, match="bogus_code"):
            validate_benchmark_config(cfg)

    def test_duplicate_code_scorer_rejected(self):
        cfg = _make_config(mlflow_code_scorers=("gold_doc_hit", "gold_doc_hit"))
        with pytest.raises(ValueError, match="duplicate"):
            validate_benchmark_config(cfg)

    def test_code_scorers_allowed_without_tracing(self):
        # Default-on code scorers must not make untraced configs invalid;
        # score_config_run no-ops without traces.
        validate_benchmark_config(_make_config())


class TestMlflowEvalDatasetSetting:
    """Issue #50: register the dataset as a GenAI evaluation dataset."""

    def test_disabled_by_default(self):
        assert _make_config().mlflow_eval_dataset_enabled is False

    def test_env_enables(self):
        env = {**_MINIMAL_MATRIX_ENV, "MLFLOW_EVAL_DATASET_ENABLED": "true"}
        with patch.dict(os.environ, env, clear=False):
            cfg = get_all_combinations()[0]

        assert cfg.mlflow_eval_dataset_enabled is True

    def test_setting_via_manifest(self):
        from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

        spec = ExperimentSpec(
            name="ds", dataset={}, matrix={},
            settings={"mlflow_eval_dataset_enabled": True},
        )

        cfg = build_configs_from_spec(spec, base_configs=[_make_config()])[0]

        assert cfg.mlflow_eval_dataset_enabled is True


# ---------------------------------------------------------------------------
# MCP agent tool result budget (#109)
# ---------------------------------------------------------------------------

class TestMcpAgentToolResultBudget:
    def test_budget_defaults_to_disabled(self):
        assert _make_config().mcp_agent_tool_result_char_budget == 0

    def test_env_fallback_reads_budget(self, monkeypatch):
        monkeypatch.setenv("RAG_SYSTEM_ADAPTER", "mcp")
        monkeypatch.setenv("MCP_COMMAND", "python")
        monkeypatch.setenv("MCP_AGENT_TOOL_RESULT_CHAR_BUDGET", "260000")

        cfg = get_all_combinations()[0]

        assert cfg.mcp_agent_tool_result_char_budget == 260000

    def test_negative_budget_is_rejected(self):
        cfg = _make_config(
            rag_system_adapter="mcp",
            mcp_transport="stdio",
            mcp_command="python",
            mcp_agent_tool_result_char_budget=-1,
        )
        with pytest.raises(ValueError, match="mcp_agent_tool_result_char_budget"):
            validate_benchmark_config(cfg)

    def test_manifest_value_is_parsed_as_int(self):
        from benchmark.orchestration.matrix import _coerce_field_value

        assert _coerce_field_value("mcp_agent_tool_result_char_budget", "260000") == 260000

    def test_budget_changes_the_run_key_only_when_set(self):
        base = dict(
            rag_system_adapter="mcp",
            mcp_transport="stdio",
            mcp_command="python",
            mcp_execution_mode="agentic",
        )
        unset = _make_config(**base)
        disabled = _make_config(**base, mcp_agent_tool_result_char_budget=0)
        budgeted = _make_config(**base, mcp_agent_tool_result_char_budget=260000)

        assert unset.name == disabled.name
        assert budgeted.name != unset.name


# ---------------------------------------------------------------------------
# Agentic MCP behaviour version in the run key (#115)
# ---------------------------------------------------------------------------

_KEY_PREFIX = "recursive_cs1000_co200_nomic-embed-text:latest_gemma3:4b_concise"
_MCP_BASE = dict(rag_system_adapter="mcp", mcp_transport="stdio", mcp_command="python")


class TestAgenticMcpBehaviourVersion:
    # Literal run keys captured from the pre-#115 code. Any deliberate change to
    # the managed dimensions breaks them; recapture only when that change is
    # meant to invalidate existing run directories.
    PRE_109_AGENTIC_KEY = f"{_KEY_PREFIX}_mcp_managed-51ab633e80"

    def test_agentic_key_differs_from_pre_109_key(self):
        cfg = _make_config(**_MCP_BASE, mcp_execution_mode="agentic")

        assert cfg.name.startswith(f"{_KEY_PREFIX}_mcp_managed-")
        assert cfg.name != self.PRE_109_AGENTIC_KEY

    # Behaviour version 2 key; #124 returns tool argument errors to the model.
    PRE_124_AGENTIC_KEY = f"{_KEY_PREFIX}_mcp_managed-cb5940a553"

    def test_agentic_key_differs_from_pre_124_key(self):
        cfg = _make_config(**_MCP_BASE, mcp_execution_mode="agentic")

        assert cfg.name != self.PRE_124_AGENTIC_KEY

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            ({}, _KEY_PREFIX),
            ({"rag_system_adapter": "http"}, f"{_KEY_PREFIX}_http"),
            (
                {**_MCP_BASE, "mcp_execution_mode": "fixed"},
                f"{_KEY_PREFIX}_mcp_managed-393fe9a0af",
            ),
        ],
        ids=["internal", "http", "fixed-mcp"],
    )
    def test_non_agentic_keys_are_unchanged(self, overrides, expected):
        assert _make_config(**overrides).name == expected


# ---------------------------------------------------------------------------
# Judge-free metrics (#137)
# ---------------------------------------------------------------------------

class TestJudgeFreeMetricsSettings:
    def test_families_default_off_with_documented_thresholds(self):
        cfg = _make_config()

        assert cfg.copy_ceiling_enabled is False
        assert cfg.evidence_attribution_enabled is False
        assert cfg.answerability_enabled is False
        assert cfg.copy_ceiling_max_window_sentences == 3
        assert cfg.evidence_attribution_threshold == 0.75
        assert cfg.answerability_sufficiency_threshold == 0.8

    def test_env_fallback(self, monkeypatch):
        env = {
            **_MINIMAL_MATRIX_ENV,
            "COPY_CEILING_ENABLED": "true",
            "COPY_CEILING_MAX_WINDOW_SENTENCES": "5",
            "EVIDENCE_ATTRIBUTION_ENABLED": "true",
            "EVIDENCE_ATTRIBUTION_THRESHOLD": "0.7",
            "ANSWERABILITY_ENABLED": "true",
            "ANSWERABILITY_SUFFICIENCY_THRESHOLD": "0.9",
        }
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        cfg = get_all_combinations()[0]

        assert cfg.copy_ceiling_enabled is True
        assert cfg.copy_ceiling_max_window_sentences == 5
        assert cfg.evidence_attribution_enabled is True
        assert cfg.evidence_attribution_threshold == 0.7
        assert cfg.answerability_enabled is True
        assert cfg.answerability_sufficiency_threshold == 0.9

    def test_settings_via_manifest(self):
        from benchmark.orchestration.matrix import (
            ExperimentSpec,
            build_configs_from_spec,
        )

        spec = ExperimentSpec(
            name="jf", dataset={}, matrix={},
            settings={
                "copy_ceiling_enabled": "true",
                "copy_ceiling_max_window_sentences": "2",
                "evidence_attribution_enabled": True,
                "evidence_attribution_threshold": "0.8",
                "answerability_enabled": True,
                "answerability_sufficiency_threshold": 0.6,
            },
        )

        cfg = build_configs_from_spec(spec, base_configs=[_make_config()])[0]

        assert cfg.copy_ceiling_enabled is True
        assert cfg.copy_ceiling_max_window_sentences == 2
        assert cfg.evidence_attribution_enabled is True
        assert cfg.evidence_attribution_threshold == 0.8
        assert cfg.answerability_enabled is True
        assert cfg.answerability_sufficiency_threshold == 0.6

    @pytest.mark.parametrize("field,value", [
        ("copy_ceiling_max_window_sentences", 0),
        ("evidence_attribution_threshold", 0.0),
        ("evidence_attribution_threshold", 1.5),
        ("answerability_sufficiency_threshold", 0.0),
        ("answerability_sufficiency_threshold", 1.01),
    ])
    def test_out_of_range_values_rejected(self, field, value):
        with pytest.raises(ValueError, match=field):
            validate_benchmark_config(_make_config(**{field: value}))


# ---------------------------------------------------------------------------
# Reranker candidate pool and provider check (#139)
# ---------------------------------------------------------------------------

class TestRerankerPoolValidation:
    def test_reranker_top_k_above_retrieval_top_k_is_rejected(self):
        cfg = _make_config(
            retrieval_top_k=5,
            reranker_model="huggingface:cross-encoder/ms-marco-MiniLM-L-6-v2",
            reranker_top_k=6,
        )
        with pytest.raises(ValueError, match=r"reranker_top_k \(6\).*retrieval_top_k \(5\)"):
            validate_benchmark_config(cfg)

    def test_reranker_top_k_equal_to_the_pool_is_allowed(self):
        cfg = _make_config(
            retrieval_top_k=5,
            reranker_model="huggingface:cross-encoder/ms-marco-MiniLM-L-6-v2",
            reranker_top_k=5,
        )
        assert validate_benchmark_config(cfg) is cfg

    def test_pool_rule_ignored_without_reranker(self):
        cfg = _make_config(retrieval_top_k=2, reranker_model=None, reranker_top_k=3)
        assert validate_benchmark_config(cfg) is cfg

    def test_reranker_top_k_must_be_positive(self):
        cfg = _make_config(
            reranker_model="huggingface:cross-encoder/ms-marco-MiniLM-L-6-v2",
            reranker_top_k=0,
        )
        with pytest.raises(ValueError, match="reranker_top_k"):
            validate_benchmark_config(cfg)

    def test_unknown_reranker_provider_fails_at_config_time(self):
        cfg = _make_config(reranker_model="cohere:rerank-v3", reranker_top_k=3)
        with pytest.raises(ValueError, match=r"Unsupported reranker provider 'cohere'.*'huggingface'"):
            validate_benchmark_config(cfg)

    def test_manifest_with_oversized_reranker_top_k_is_rejected(self):
        from benchmark.orchestration.matrix import ExperimentSpec, build_configs_from_spec

        spec = ExperimentSpec(
            name="pool", dataset={}, settings={},
            matrix={
                "retrieval_top_k": [4],
                "reranker_models": ["huggingface:cross-encoder/ms-marco-MiniLM-L-6-v2"],
                "reranker_top_k": [8],
            },
        )
        with pytest.raises(ValueError, match="reranker_top_k"):
            build_configs_from_spec(spec, base_configs=[_make_config()])

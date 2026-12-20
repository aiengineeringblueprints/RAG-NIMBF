"""Structural identity of internal and external runs through the adapter seam.

Both runs drive ``main.run_single_benchmark`` — the internal pipeline via its
registered adapter and a stubbed external managed adapter — and must produce
structurally identical results: same per-sample answers/contexts/token
counts, the same stage-timing keys, and the same chunk accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import pytest
from conftest import StubEmbedder

import benchmark.adapters.components as components_module
import benchmark.generation
from benchmark.adapters import (
    AdapterGenerationResult,
    PreparedTarget,
    RetrievalResult,
    RetrievedChunk,
    register_rag_adapter,
)
from benchmark.adapters.components import ComponentBundle

main = pytest.importorskip("main")

DOC_A = "The Eiffel Tower is a wrought-iron lattice tower in Paris, France."


def _stub_generate_answer(llm, question, contexts, **kwargs):
    return benchmark.generation.GenerationResult(
        answer=f"stub answer to: {question}",
        ttft_seconds=0.01,
        total_seconds=0.05,
        token_count=5,
        tokens_per_second=100.0,
        gpu_usage=None,
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        raw_content=f"stub answer to: {question}",
    )


class _StubExternalAdapter:
    """Managed adapter mimicking the stubbed internal pipeline outputs."""

    name = "stub-external"

    def __init__(self, config: Any) -> None:
        self.cleaned = False

    def capabilities(self):
        from benchmark.adapters import AdapterCapabilities

        return AdapterCapabilities(
            ingestion=True,
            retrieval=True,
            generation=True,
            token_usage=True,
            cleanup=True,
        )

    def prepare(self, config, data, corpus=None):
        return PreparedTarget(
            target_id="stub-target",
            metadata={"chunk_count": 1},
        )

    def retrieve(self, target, sample, config):
        return RetrievalResult(
            chunks=(RetrievedChunk(text=DOC_A, rank=1),),
            total_seconds=0.02,
        )

    def generate(self, target, sample, config, retrieval=None):
        retrieval = retrieval or self.retrieve(target, sample, config)
        return AdapterGenerationResult(
            answer=f"stub answer to: {sample['question']}",
            retrieval=retrieval,
            ttft_seconds=0.01,
            total_seconds=0.05,
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            diagnostics={
                "stage_timings": {"stub_stage": 0.25},
                "some_internal_key": "orchestrator must never read this",
            },
        )

    def aggregate_metrics(self, diagnostics: list[dict[str, Any]]):
        if not any(diagnostics):
            return None
        return {"stub_stage_seconds": sum(
            float(d.get("stage_timings", {}).get("stub_stage", 0.0))
            for d in diagnostics
        )}

    def cleanup(self, target, config):
        self.cleaned = True


@dataclass
class UniformityConfig:
    name: str = "uniformity"
    rag_system_adapter: str = "internal"
    retrieval_mode: str = "retrieval"
    benchmark_stage: str = "all"
    ragas_enabled: bool = False
    custom_metrics_enabled: bool = False
    custom_retrieval_metrics_mode: str = "off"
    llm_model: str = "stub-llm"
    llm_provider: str = "stub"
    embedding_model: str = "stub-embedder"
    embedding_provider: str = "stub"
    prompt_template: str = "concise"
    chunking_strategy: str = "recursive"
    chunk_size: int = 1000
    chunk_overlap: int = 0
    reranker_model: str | None = None
    retrieval_strategy: str = "similarity"
    retrieval_top_k: int = 1
    retrieval_use_hyde: bool = False
    retrieval_multihop: bool = False
    dataset_name: str = "unit-test"
    dataset_subset: str = ""
    dataset_sample_size: int | None = None
    vector_db_backend: str = "chroma"
    lancedb_path: str = ".lancedb"
    rag_adapter_accepts: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    _DEFAULTS: ClassVar[dict[str, Any]] = {
        "max_new_tokens": 64,
        "llm_answer_strip_mode": "tags_only",
        "llm_answer_value_fallback": True,
        "reranker_top_k": 3,
        "retrieval_fetch_k": None,
        "retrieval_mmr_lambda": 0.5,
        "retrieval_multihop_rounds": 2,
        "semantic_breakpoint_type": "percentile",
        "semantic_breakpoint_amount": 95,
        "corpus_parser": "",
        "parser_version": None,
        "dataset_license": None,
    }

    def embedding_base_url(self) -> str:
        return "http://localhost:11434"

    def embedding_api_key(self) -> str | None:
        return None

    def llm_base_url(self) -> str:
        return "http://localhost:11434"

    def llm_api_key(self) -> str | None:
        return None

    def __getattr__(self, item: str) -> Any:
        try:
            return self.extra[item]
        except KeyError:
            pass
        try:
            return self._DEFAULTS[item]
        except KeyError as exc:
            raise AttributeError(item) from exc


CORPUS = [
    {
        "id": "doc-a",
        "context": DOC_A,
        "question": "where is the tower?",
        "ground_truth": "Paris",
    }
]

SAMPLES = [
    {"question": "Where is the Eiffel Tower?", "ground_truth": "Paris"},
]


@pytest.fixture
def stubbed_seam(monkeypatch):
    # The component-injection seam hands the internal pipeline its stub
    # embedder/LLM; the generator itself is stubbed at the generation seam.
    monkeypatch.setattr(
        components_module,
        "build_components",
        lambda config, accepts=None: ComponentBundle(
            embedder=StubEmbedder(), llm=object()
        ),
    )
    monkeypatch.setattr(
        benchmark.generation, "generate_answer", _stub_generate_answer
    )
    register_rag_adapter("stub-external", _StubExternalAdapter)
    yield
    from benchmark.adapters import RAG_ADAPTER_REGISTRY

    RAG_ADAPTER_REGISTRY.pop("stub-external", None)


def _per_sample_projection(result):
    return [
        (s.question, s.answer, s.contexts, s.input_tokens, s.output_tokens)
        for s in result.per_sample
    ]


def test_internal_and_stubbed_external_runs_are_structurally_identical(
    stubbed_seam,
):
    internal = main.run_single_benchmark(UniformityConfig(), SAMPLES, corpus=CORPUS)
    external = main.run_single_benchmark(
        UniformityConfig(rag_system_adapter="stub-external"),
        SAMPLES,
        corpus=CORPUS,
    )

    assert _per_sample_projection(internal) == _per_sample_projection(external)
    assert internal.num_chunks == external.num_chunks == 1
    assert internal.num_questions == external.num_questions == len(SAMPLES)
    # Orchestrator-owned stage keys are identical; adapter-contributed keys
    # (e.g. "stub_stage") are adapter-specific by design.
    orchestrator_keys = {"adapter_prepare", "external_rag", "total"}
    assert orchestrator_keys <= set(internal.stage_timings)
    assert orchestrator_keys <= set(external.stage_timings)
    assert set(internal.stage_timings) - orchestrator_keys == set()
    assert internal.adapter_metrics is None


def test_adapter_diagnostics_surface_in_run_result(stubbed_seam):
    """Stage-timing contributions and run metrics flow through the seam."""
    result = main.run_single_benchmark(
        UniformityConfig(rag_system_adapter="stub-external"),
        SAMPLES,
        corpus=CORPUS,
    )

    assert result.stage_timings["stub_stage"] == pytest.approx(0.25)
    assert result.adapter_metrics == {"stub_stage_seconds": 0.25}
    # Per-sample diagnostics are preserved as an opaque blob for reports.
    assert result.per_sample[0].adapter_diagnostics["some_internal_key"] == (
        "orchestrator must never read this"
    )


def _context_budget(result):
    return (
        result.avg_contexts_per_question,
        result.max_contexts_per_question,
        result.avg_context_chars_per_question,
    )


def test_context_budget_is_measured_identically_for_every_adapter(stubbed_seam):
    """Systems are only comparable when they receive the same evidence budget."""
    internal = main.run_single_benchmark(UniformityConfig(), SAMPLES, corpus=CORPUS)
    external = main.run_single_benchmark(
        UniformityConfig(rag_system_adapter="stub-external"),
        SAMPLES,
        corpus=CORPUS,
    )

    assert _context_budget(external) == (1.0, 1, float(len(DOC_A)))
    assert _context_budget(internal) == _context_budget(external)


def test_injected_stub_embedder_drives_internal_index(stubbed_seam, monkeypatch):
    built: dict[str, Any] = {}

    def fake_build_components(config, accepts=None):
        built["called"] = True
        return ComponentBundle(embedder=StubEmbedder(), llm=object())

    monkeypatch.setattr(
        components_module, "build_components", fake_build_components
    )

    result = main.run_single_benchmark(
        UniformityConfig(), SAMPLES, corpus=CORPUS
    )

    assert built["called"]
    assert result.per_sample[0].contexts
    assert result.per_sample[0].contexts[0] == DOC_A


def test_skipped_ragas_metrics_stay_absent_not_zero(stubbed_seam, monkeypatch):
    """Only the selected RAGAS metrics run; skipped ones are None, never 0."""
    import benchmark.orchestration.runner as runner_module
    from benchmark.evaluation import EvaluationResult

    seen: dict[str, Any] = {}

    def fake_evaluate_results(*args, metric_names, **kwargs):
        seen["metric_names"] = metric_names
        return EvaluationResult(
            metric_means={"faithfulness": 0.8},
            per_sample_scores=[{"faithfulness": 0.8}],
        )

    monkeypatch.setattr(runner_module, "evaluate_results", fake_evaluate_results)
    critic_settings = {
        key: None
        for key in (
            "eval_critic_llm", "eval_critic_embedding", "ollama_base_url",
            "ollama_api_key", "openai_compat_base_url", "openai_compat_api_key",
            "eval_critic_ollama_base_url", "eval_critic_ollama_api_key",
            "eval_critic_openai_compat_base_url",
            "eval_critic_openai_compat_api_key", "eval_critic_max_tokens",
            "eval_critic_thinking_control", "eval_critic_temperature",
            "eval_critic_max_workers", "eval_critic_max_retries",
        )
    }
    config = UniformityConfig(
        ragas_enabled=True,
        extra={**critic_settings, "ragas_metrics": ("faithfulness",)},
    )

    result = main.run_single_benchmark(config, SAMPLES, corpus=CORPUS)

    assert seen["metric_names"] == ("faithfulness",)
    assert result.ragas_faithfulness == pytest.approx(0.8)
    assert result.ragas_context_precision is None
    assert result.ragas_context_precision_stats is None
    assert "context_precision" not in result.per_sample[0].ragas_scores


def test_judge_free_metrics_run_live_next_to_custom_metrics(stubbed_seam, monkeypatch):
    """Enabled judge-free families score the run, judge-free and offline."""
    import benchmark.embedding

    monkeypatch.setattr(
        benchmark.embedding, "get_embedding_model", lambda *a, **k: StubEmbedder()
    )
    config = UniformityConfig(
        custom_metrics_enabled=True,
        extra={
            "custom_metrics_bert_model": None,
            "copy_ceiling_enabled": True,
            "copy_ceiling_max_window_sentences": 3,
            "evidence_attribution_enabled": True,
            "evidence_attribution_threshold": 0.75,
            "answerability_enabled": True,
            "answerability_sufficiency_threshold": 0.8,
        },
    )

    result = main.run_single_benchmark(config, SAMPLES, corpus=CORPUS)

    scores = result.per_sample[0].custom_scores
    # The best window is the single 11-token DOC_A sentence holding "Paris":
    # ROUGE-L F1 = 2 * (1/11 * 1) / (1/11 + 1) = 2/12.
    assert scores["copy_ceiling"] == pytest.approx(2 / 12)
    assert "answer_copy_gap" in scores
    assert scores["false_miss_rate"] == 0.0
    assert "evidence_recall" in scores
    assert result.custom_metric_means["sufficient_context_share"] == 1.0
    assert "copy_ceiling" in result.custom_stats


def test_judge_free_metrics_stay_absent_by_default(stubbed_seam):
    result = main.run_single_benchmark(UniformityConfig(), SAMPLES, corpus=CORPUS)

    assert "copy_ceiling" not in result.per_sample[0].custom_scores
    assert "evidence_recall" not in (result.custom_metric_means or {})


def test_missing_embedder_skips_only_evidence_attribution(stubbed_seam, monkeypatch):
    import benchmark.embedding
    import benchmark.orchestration.runner as runner_module

    def no_embedder(config):
        raise RuntimeError("embedding server down")

    # Custom metrics get their embedder; only the attribution one fails.
    monkeypatch.setattr(
        benchmark.embedding, "get_embedding_model", lambda *a, **k: StubEmbedder()
    )
    monkeypatch.setattr(runner_module, "_judge_free_embedder", no_embedder)
    config = UniformityConfig(
        custom_metrics_enabled=True,
        extra={
            "custom_metrics_bert_model": None,
            "copy_ceiling_enabled": True,
            "copy_ceiling_max_window_sentences": 3,
            "evidence_attribution_enabled": True,
            "evidence_attribution_threshold": 0.75,
            "answerability_enabled": False,
            "answerability_sufficiency_threshold": 0.8,
        },
    )

    result = main.run_single_benchmark(config, SAMPLES, corpus=CORPUS)

    scores = result.per_sample[0].custom_scores
    assert "copy_ceiling" in scores
    assert "evidence_recall" not in scores
    assert "evidence_recall" not in result.custom_metric_means


def test_custom_metrics_switch_turns_judge_free_metrics_off(stubbed_seam):
    config = UniformityConfig(
        custom_metrics_enabled=False,
        extra={"copy_ceiling_enabled": True, "copy_ceiling_max_window_sentences": 3},
    )

    result = main.run_single_benchmark(config, SAMPLES, corpus=CORPUS)

    assert "copy_ceiling" not in result.per_sample[0].custom_scores

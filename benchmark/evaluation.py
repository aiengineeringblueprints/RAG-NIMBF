from __future__ import annotations

import json
import logging
import math
import mlflow
from dataclasses import dataclass, field

from langchain_core.outputs import LLMResult
from pydantic import model_validator

from ragas import evaluate, EvaluationDataset, SingleTurnSample, RunConfig
from ragas.metrics._answer_relevance import AnswerRelevancy
from ragas.metrics._answer_correctness import AnswerCorrectness
from ragas.metrics._context_precision import ContextPrecision
from ragas.metrics._context_recall import ContextRecall
from ragas.metrics._faithfulness import Faithfulness
from ragas.metrics import SemanticSimilarity
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.prompt import pydantic_prompt
from ragas.prompt.base import StringIO
from ragas.prompt.pydantic_prompt import FixOutputFormat

from benchmark.providers import parse_model_id, get_chat_model, wrap_for_ragas, _TokenCountingChatModel
from benchmark.embedding import get_embedding_model
from config import RAGAS_METRIC_NAMES

logger = logging.getLogger(__name__)

# Fresh instances per call: RAGAS only binds the critic to metrics whose
# llm is None, so module-level singletons would keep the first config's
# critic (and its token counter) for every later config.
# Cost notes for critic-LLM budgeting:
# - answer_relevancy: generates multiple questions per answer (strictness)
# - answer_correctness: combines LLM factuality judging with similarity
# - context_precision: one critic call per retrieved context (largest cost)
_RAGAS_METRIC_FACTORIES = {
    "faithfulness": Faithfulness,
    "answer_relevancy": AnswerRelevancy,
    "answer_correctness": AnswerCorrectness,
    "context_precision": ContextPrecision,
    "context_recall": ContextRecall,
    "semantic_similarity": SemanticSimilarity,
}


def build_ragas_metrics(metric_names=RAGAS_METRIC_NAMES) -> list:
    """Return fresh RAGAS metric instances for ``metric_names`` in order."""
    unknown = [n for n in metric_names if n not in _RAGAS_METRIC_FACTORIES]
    if unknown:
        raise ValueError(
            f"Unknown RAGAS metric(s): {', '.join(unknown)}. "
            f"Available: {', '.join(RAGAS_METRIC_NAMES)}"
        )
    return [_RAGAS_METRIC_FACTORIES[n]() for n in metric_names]


class _LenientStringIO(StringIO):
    """``StringIO`` that also accepts the fixed JSON without the wrapper.

    RAGAS asks the critic to repair unparsable output and expects
    ``{"text": "<json>"}``; deepseek answers with the repaired JSON itself.
    """

    @model_validator(mode="before")
    @classmethod
    def _wrap_bare_json(cls, data):
        if isinstance(data, dict) and "text" in data:
            return data
        return {"text": json.dumps(data)}


class _LenientFixOutputFormat(FixOutputFormat):
    output_model = _LenientStringIO


# RagasOutputParser looks this global up at call time.
pydantic_prompt.fix_output_format_prompt = _LenientFixOutputFormat()

# Same values RAGAS' default check accepts (OpenAI, Vertex AI, WatsonX).
_FINISHED_REASONS = {"stop", "STOP", "MAX_TOKENS", "eos_token", "end_turn"}


def critic_is_finished(response: LLMResult) -> bool:
    """RAGAS finish check that logs why a critic response was rejected.

    RAGAS raises a bare ``LLMDidNotFinishException`` without the finish
    reason, which makes truncation (``length``) indistinguishable from
    proxy quirks (``content_filter``, ``tool_calls``, ...).
    """
    finished = True
    for generation in (g for gens in response.generations for g in gens):
        message = getattr(generation, "message", None)
        metadata = getattr(message, "response_metadata", None) or {}
        reason = (generation.generation_info or {}).get("finish_reason") or (
            metadata.get("finish_reason") or metadata.get("stop_reason")
        )
        if reason is None or reason in _FINISHED_REASONS:
            continue
        finished = False
        usage = getattr(message, "usage_metadata", None) or {}
        logger.warning(
            "Critic response not finished: finish_reason=%s output_tokens=%s "
            "content_start=%r",
            reason,
            usage.get("output_tokens"),
            str(generation.text)[:300],
        )
    return finished


@dataclass(frozen=True)
class EvaluationResult:
    metric_means: dict[str, float]
    per_sample_scores: list[dict[str, float | None]]
    error: str | None = None
    samples_with_valid_scores: dict[str, int] = field(default_factory=dict)
    critic_input_tokens: int = 0
    critic_output_tokens: int = 0
    critic_total_tokens: int = 0


def critic_kwargs_from_config(config) -> dict:
    """Map a ``BenchmarkConfig`` onto the model/critic/metric kwargs of
    :func:`evaluate_results`.

    Shared by the live runner and post-hoc rescoring so both judge with the
    same critic setup.
    """
    return {
        "llm_model": config.llm_model,
        "embedding_model": config.embedding_model,
        "critic_llm_model": config.eval_critic_llm,
        "critic_embedding_model": config.eval_critic_embedding,
        "ollama_base_url": config.ollama_base_url,
        "ollama_api_key": config.ollama_api_key,
        "openai_compat_base_url": config.openai_compat_base_url,
        "openai_compat_api_key": config.openai_compat_api_key,
        "critic_ollama_base_url": config.eval_critic_ollama_base_url,
        "critic_ollama_api_key": config.eval_critic_ollama_api_key,
        "critic_openai_compat_base_url": config.eval_critic_openai_compat_base_url,
        "critic_openai_compat_api_key": config.eval_critic_openai_compat_api_key,
        "critic_max_tokens": config.eval_critic_max_tokens,
        "critic_thinking_control": config.eval_critic_thinking_control,
        "critic_temperature": config.eval_critic_temperature,
        "critic_max_workers": config.eval_critic_max_workers,
        "critic_max_retries": config.eval_critic_max_retries,
        "metric_names": config.ragas_metrics,
    }


@mlflow.trace(name="ragas_evaluation", span_type="func")
def evaluate_results(
    questions: list[str],
    ground_truths: list[str],
    answers: list[str],
    contexts: list[list[str]],
    llm_model: str = "gemma3:4b",
    embedding_model: str = "nomic-embed-text:latest",
    critic_llm_model: str | None = None,
    critic_embedding_model: str | None = None,
    ollama_base_url: str = "http://localhost:11434",
    ollama_api_key: str | None = None,
    openai_compat_base_url: str | None = None,
    openai_compat_api_key: str | None = None,
    critic_ollama_base_url: str | None = None,
    critic_ollama_api_key: str | None = None,
    critic_openai_compat_base_url: str | None = None,
    critic_openai_compat_api_key: str | None = None,
    critic_max_tokens: int = 10000,
    critic_thinking_control: str = "chat_template_kwargs",
    critic_temperature: float | None = 0.0,
    critic_max_workers: int = 1,
    critic_max_retries: int = 2,
    metric_names: tuple[str, ...] = RAGAS_METRIC_NAMES,
) -> EvaluationResult:
    metrics = build_ragas_metrics(metric_names)
    if not questions:
        return EvaluationResult(
            metric_means={},
            per_sample_scores=[],
            error="No questions provided for evaluation.",
            samples_with_valid_scores={},
        )

    span = mlflow.get_current_active_span()
    if span:
        span.set_attributes({
            "evaluation.critic_model": critic_llm_model or llm_model,
        })

    # Fall back to the generator model when critic models are not specified.
    effective_critic_llm = critic_llm_model or llm_model
    effective_critic_embedding = critic_embedding_model or embedding_model

    samples = []
    for q, gt, a, ctx in zip(questions, ground_truths, answers, contexts):
        samples.append(
            SingleTurnSample(
                user_input=q,
                response=a,
                reference=gt,
                retrieved_contexts=ctx,
            )
        )

    eval_dataset = EvaluationDataset(samples=samples)

    try:
        # Resolve critic LLM via provider factory (use critic-specific URLs)
        critic_provider, critic_model_name = parse_model_id(effective_critic_llm)
        if critic_provider == "openai":
            critic_base = critic_openai_compat_base_url or openai_compat_base_url or ""
            critic_key = critic_openai_compat_api_key or openai_compat_api_key
        else:
            critic_base = critic_ollama_base_url or ollama_base_url
            critic_key = critic_ollama_api_key or ollama_api_key

        critic_chat = get_chat_model(
            provider=critic_provider,
            model_name=critic_model_name,
            base_url=critic_base,
            api_key=critic_key,
            max_tokens=critic_max_tokens,
            temperature=critic_temperature,
            thinking_control=critic_thinking_control,
        )
        critic_counter = _TokenCountingChatModel(critic_chat)
        critic_llm = LangchainLLMWrapper(
            wrap_for_ragas(critic_counter),
            is_finished_parser=critic_is_finished,
        )

        # Resolve critic embeddings via factory
        emb_provider, emb_model_name = parse_model_id(effective_critic_embedding)
        if emb_provider == "openai":
            emb_base = critic_openai_compat_base_url or openai_compat_base_url or ""
            emb_key = critic_openai_compat_api_key or openai_compat_api_key
        else:
            emb_base = critic_ollama_base_url or ollama_base_url
            emb_key = critic_ollama_api_key or ollama_api_key
        critic_emb = get_embedding_model(
            emb_model_name,
            emb_base,
            emb_key,
            provider=emb_provider,
        )
        critic_embeddings = LangchainEmbeddingsWrapper(critic_emb)
    except (ConnectionError, TimeoutError) as exc:
        error_msg = f"Failed to connect to provider: {exc}"
        logger.error(error_msg)
        return EvaluationResult(
            metric_means={},
            per_sample_scores=[],
            error=error_msg,
            samples_with_valid_scores={},
        )
    except (RuntimeError, ValueError) as exc:
        error_msg = f"Failed to initialise critic models: {exc}"
        logger.error(error_msg)
        return EvaluationResult(
            metric_means={},
            per_sample_scores=[],
            error=error_msg,
            samples_with_valid_scores={},
        )

    # Default max_workers=1: local models process requests serially anyway and
    # more workers just cause queuing and timeouts. Hosted critics can go wider.
    run_config = RunConfig(
        timeout=600,
        max_retries=critic_max_retries,
        max_wait=60,
        max_workers=critic_max_workers,
    )

    try:
        result = evaluate(
            dataset=eval_dataset,
            metrics=metrics,
            llm=critic_llm,
            embeddings=critic_embeddings,
            run_config=run_config,
        )
    except (ConnectionError, TimeoutError) as exc:
        error_msg = f"Network error during RAGAS evaluation: {exc}"
        logger.error(error_msg)
        return EvaluationResult(
            metric_means={},
            per_sample_scores=[],
            error=error_msg,
            samples_with_valid_scores={},
        )
    except (RuntimeError, ValueError) as exc:
        error_msg = f"Evaluation failed: {exc}"
        logger.error(error_msg)
        return EvaluationResult(
            metric_means={},
            per_sample_scores=[],
            error=error_msg,
            samples_with_valid_scores={},
        )

    per_sample_scores: list[dict[str, float | None]] = []
    scores_accum: dict[str, list[float]] = {}

    for score_dict in result.scores:
        sample_scores: dict[str, float | None] = {}
        for k, v in score_dict.items():
            if isinstance(v, (int, float)) and not math.isnan(v):
                clean_v = float(v)
                sample_scores[k] = clean_v
                if k not in scores_accum:
                    scores_accum[k] = []
                scores_accum[k].append(clean_v)
            else:
                sample_scores[k] = None
        per_sample_scores.append(sample_scores)

    means = {k: sum(v) / len(v) for k, v in scores_accum.items() if v}
    valid_counts = {k: len(v) for k, v in scores_accum.items() if v}

    return EvaluationResult(
        metric_means=means,
        per_sample_scores=per_sample_scores,
        error=None,
        samples_with_valid_scores=valid_counts,
        critic_input_tokens=critic_counter.input_tokens,
        critic_output_tokens=critic_counter.output_tokens,
        critic_total_tokens=critic_counter.total_tokens,
    )

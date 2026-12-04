"""Post-run MLflow scorers judged by the critic LLM (issue #44).

Scores a finished config run's per-sample traces (issue #42, with ground
truth attached as expectations by #43) with MLflow built-in judges,
RAGAS-via-MLflow scorers and the custom RAGAS-style ``answer_correctness``
judge (#45), without re-running the RAG pipeline. The judge is
the configured critic LLM, reached through its OpenAI-compatible route so
local Ollama/vLLM/NIM models work.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import mlflow

from benchmark.providers import parse_model_id

if TYPE_CHECKING:
    from config import BenchmarkConfig

logger = logging.getLogger(__name__)

# Metric prefix that keeps judge scores apart from the direct RAGAS
# (``ragas_*``) and custom (``custom_*``) metrics on the same run.
METRIC_PREFIX = "mlflow_judge_"

# Wall time of the judge step on the config run; compared with the direct
# RAGAS stage (``stage_ragas_eval_seconds``) by the calibration report (#46).
RUNTIME_METRIC = f"{METRIC_PREFIX}seconds"
# Run tag listing the scorer config names that were run on the config run.
SCORER_NAMES_TAG = "mlflow_scorer_names"

# Custom RAGAS-style correctness judge (issue #45).
ANSWER_CORRECTNESS_NAME = "answer_correctness"

# Ollama serves its OpenAI-compatible API under this path.
_OLLAMA_OPENAI_PATH = "/v1"
# MLflow's OpenAI provider refuses to start without a key; custom
# (local) endpoints ignore it.
_PLACEHOLDER_API_KEY = "not-needed"


@dataclass(frozen=True)
class JudgeEndpoint:
    """Where and how MLflow's judges reach the critic LLM.

    ``None`` base URL / key leave the process environment as it is: an
    ``openai:`` critic without a compat URL is the hosted OpenAI API and uses
    the user's own ``OPENAI_API_KEY``.
    """

    model_uri: str
    base_url: str | None
    api_key: str | None = field(repr=False)
    inference_params: dict[str, Any] = field(default_factory=dict)


def resolve_judge_endpoint(config: BenchmarkConfig) -> JudgeEndpoint:
    """Map the critic LLM settings onto an MLflow ``openai:/`` judge."""
    provider, model_name = parse_model_id(config.eval_critic_llm)
    url = (config.eval_critic_base_url(provider) or "").rstrip("/")
    if provider != "openai" and not url.endswith(_OLLAMA_OPENAI_PATH):
        url += _OLLAMA_OPENAI_PATH
    # Custom endpoint: always route there, with a placeholder key if keyless.
    # No URL (hosted OpenAI): keep the environment's base URL and key.
    base_url = url or None
    api_key = config.eval_critic_api_key(provider)
    if base_url and not api_key:
        api_key = _PLACEHOLDER_API_KEY

    inference_params: dict[str, Any] = {"max_tokens": config.eval_critic_max_tokens}
    if config.eval_critic_temperature is not None:
        inference_params = {"temperature": config.eval_critic_temperature, **inference_params}

    return JudgeEndpoint(
        model_uri=f"openai:/{model_name}",
        base_url=base_url,
        api_key=api_key,
        inference_params=inference_params,
    )


ScorerFactory = Callable[[JudgeEndpoint], Any]


def _builtin(class_name: str) -> ScorerFactory:
    def build(endpoint: JudgeEndpoint) -> Any:
        from mlflow.genai import scorers

        return getattr(scorers, class_name)(
            model=endpoint.model_uri, inference_params=dict(endpoint.inference_params)
        )

    return build


def _ragas(class_name: str) -> ScorerFactory:
    def build(endpoint: JudgeEndpoint) -> Any:
        from mlflow.genai.scorers import ragas

        return getattr(ragas, class_name)(model=endpoint.model_uri)

    return build


class ClaimCounts(NamedTuple):
    """Claims of an answer classified against the reference answer."""

    true_positives: int  # answer claims supported by the reference
    false_positives: int  # answer claims unsupported by / contradicting it
    false_negatives: int  # reference facts the answer does not state


def claim_f1(counts: ClaimCounts) -> float:
    """RAGAS ``answer_correctness`` factuality F1 over classified claims.

    ``TP / (TP + 0.5 * (FP + FN))``: missing reference facts (FN) and wrong
    or unsupported answer claims (FP) both lower the score.
    """
    tp, fp, fn = counts
    return tp / (tp + 0.5 * (fp + fn))


def answer_correctness_scorer(claims_judge: Callable[..., Any]) -> Any:
    """Wrap a claim-classifying judge into the ``answer_correctness`` scorer.

    ``claims_judge`` is called with ``inputs``/``outputs``/``expectations``
    and returns a ``Feedback`` whose value holds the TP/FP/FN claim counts;
    the score itself is computed here, not by the LLM. Anything that cannot
    be scored honestly (no reference, judge error, unusable or all-zero
    counts) becomes an assessment error, excluded from the mean.
    """
    from mlflow.entities import Feedback
    from mlflow.genai.scorers import scorer

    def error(message: object, source: Any = None) -> Feedback:
        exc = message if isinstance(message, Exception) else ValueError(message)
        return Feedback(name=ANSWER_CORRECTNESS_NAME, error=exc, source=source)

    @scorer(name=ANSWER_CORRECTNESS_NAME)
    def answer_correctness(inputs, outputs, expectations) -> Feedback:
        if not (expectations or {}).get("expected_response"):
            return error("answer_correctness needs an expected_response expectation")
        verdict = claims_judge(inputs=inputs, outputs=outputs, expectations=expectations)
        if verdict.error is not None:
            return Feedback(
                name=ANSWER_CORRECTNESS_NAME, error=verdict.error, source=verdict.source
            )
        try:
            counts = _claim_counts(verdict.value)
        except ValueError as exc:
            return error(exc, verdict.source)
        rationale = (
            f"TP={counts.true_positives}, FP={counts.false_positives}, "
            f"FN={counts.false_negatives}"
        )
        if verdict.rationale:
            rationale = f"{rationale}\n{verdict.rationale}"
        return Feedback(
            name=ANSWER_CORRECTNESS_NAME,
            value=claim_f1(counts),
            rationale=rationale,
            source=verdict.source,
        )

    return answer_correctness


def _claim_counts(value: object) -> ClaimCounts:
    """Validate the judge's TP/FP/FN counts; ``ValueError`` when unusable."""
    if not isinstance(value, Mapping):
        raise ValueError(f"answer_correctness judge returned no claim counts: {value!r}")
    try:
        counts = ClaimCounts(*(_count(value[key]) for key in ClaimCounts._fields))
    except (KeyError, ValueError) as exc:
        raise ValueError(f"answer_correctness judge returned bad claim counts: {value!r}") from exc
    if any(count < 0 for count in counts):
        raise ValueError(f"answer_correctness judge returned negative claim counts: {value!r}")
    if not any(counts):
        raise ValueError("answer_correctness judge found no claims in answer or reference")
    return counts


def _count(raw: object) -> int:
    """A whole-number claim count; no truncation, no bools or strings."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not float(raw).is_integer():
        raise ValueError(f"not a whole-number count: {raw!r}")
    return int(raw)


# Claim classification follows RAGAS answer_correctness: statements are
# compared against the reference answer, never against retrieved context.
ANSWER_CORRECTNESS_INSTRUCTIONS = """\
You grade how correct an answer is compared with a reference answer.

Question: {{ inputs }}
Answer to grade: {{ outputs }}
Reference (use its expected_response field as ground truth): {{ expectations }}

Step 1. Break the reference's expected_response into atomic facts: one fact
per independent piece of information (for example, a place and a date are two
facts). Break the answer into atomic claims at the same granularity. Ignore
filler, hedging, and restatements of the question.
Step 2. Classify every item into exactly one group:
- true_positives: answer claims that state a reference fact. Each reference
  fact counts at most once.
- false_positives: answer claims that the reference does not support, or that
  contradict it (wrong or unsupported added content). Count each such claim
  separately.
- false_negatives: reference facts that the answer does not state.
Paraphrases and equivalent units, numbers, or names count as supported.
Judge only against the reference, not against your own world knowledge.

Return value: a JSON object with exactly the integer keys
"true_positives", "false_positives", "false_negatives".
Rationale: first list the reference facts and the answer claims, then name the
group of each.
"""


def _build_answer_correctness(endpoint: JudgeEndpoint) -> Any:
    from mlflow.genai.judges import make_judge

    claims_judge = make_judge(
        name=f"{ANSWER_CORRECTNESS_NAME}_claims",
        instructions=ANSWER_CORRECTNESS_INSTRUCTIONS,
        model=endpoint.model_uri,
        description="Classifies answer/reference claims as TP, FP, FN.",
        feedback_value_type=dict[str, int],
        inference_params=dict(endpoint.inference_params),
    )
    return answer_correctness_scorer(claims_judge)


# ── Deterministic code scorers (issue #50) ────────────────────────────


def retrieved_doc_ids(trace: Any) -> list[str]:
    """Document ids the RETRIEVER span handed to the generator, in order."""
    ids: list[str] = []
    for span in getattr(trace.data, "spans", []) or []:
        if span.span_type != "RETRIEVER":
            continue
        for document in span.outputs or []:
            doc_id = document.get("id") if isinstance(document, Mapping) else getattr(document, "id", None)
            if doc_id:
                ids.append(str(doc_id))
    return ids


def _gold_doc_uris(expectations: Mapping[str, Any]) -> set[str]:
    contexts = (expectations or {}).get("expected_retrieved_context") or []
    return {
        str(ctx["doc_uri"])
        for ctx in contexts
        if isinstance(ctx, Mapping) and ctx.get("doc_uri")
    }


def _error_feedback(name: str, message: str) -> Any:
    from mlflow.entities import Feedback

    return Feedback(name=name, error=ValueError(message))


def _gold_and_retrieved(trace: Any, expectations: Mapping[str, Any], name: str):
    """Shared prep for the gold-document scorers: (gold, retrieved) or an error Feedback."""
    gold = _gold_doc_uris(expectations)
    if not gold:
        return None, None, _error_feedback(name, "no expected_retrieved_context expectation")
    return gold, set(retrieved_doc_ids(trace)), None


def _build_gold_doc_hit() -> Any:
    """1.0 when at least one gold document was retrieved (hit@all)."""
    from mlflow.genai.scorers import scorer

    @scorer(name="gold_doc_hit")
    def gold_doc_hit_scorer(trace, expectations):
        gold, retrieved, error = _gold_and_retrieved(trace, expectations, "gold_doc_hit")
        if error is not None:
            return error
        return 1.0 if gold & retrieved else 0.0

    return gold_doc_hit_scorer


gold_doc_hit = _build_gold_doc_hit()


def _build_gold_doc_recall() -> Any:
    """Fraction of gold documents retrieved (recall@all)."""
    from mlflow.genai.scorers import scorer

    @scorer(name="gold_doc_recall")
    def gold_doc_recall_scorer(trace, expectations):
        gold, retrieved, error = _gold_and_retrieved(trace, expectations, "gold_doc_recall")
        if error is not None:
            return error
        return len(gold & retrieved) / len(gold)

    return gold_doc_recall_scorer


gold_doc_recall = _build_gold_doc_recall()


def _build_answer_match() -> Any:
    """1.0 when the normalized reference appears as a whole word/number in the answer."""
    from mlflow.genai.scorers import scorer

    from benchmark.answer_match import answer_matches_normalized, normalize_answer

    @scorer(name="answer_match")
    def answer_match_scorer(outputs, expectations):
        reference = str((expectations or {}).get("expected_response") or "").strip()
        if not reference:
            return _error_feedback("answer_match", "no expected_response expectation")
        response = (outputs or {}).get("response") if isinstance(outputs, Mapping) else outputs
        answer = normalize_answer(str(response or ""))
        # Whole-word matching so "5" does not match "50" or "Paris" match "Parisian".
        return 1.0 if answer_matches_normalized(answer, [[reference]]) else 0.0

    return answer_match_scorer


answer_match = _build_answer_match()


# Name → zero-argument builder; SCORER_FACTORIES wraps these so the shared
# build_scorers path works unchanged.
_CODE_SCORER_BUILDERS: dict[str, Callable[[], Any]] = {
    "gold_doc_hit": _build_gold_doc_hit,
    "gold_doc_recall": _build_gold_doc_recall,
    "answer_match": _build_answer_match,
}


# Keys mirror config.MLFLOW_SCORER_NAMES.
SCORER_FACTORIES: dict[str, ScorerFactory] = {
    "retrieval_groundedness": _builtin("RetrievalGroundedness"),
    "retrieval_relevance": _builtin("RetrievalRelevance"),
    "retrieval_sufficiency": _builtin("RetrievalSufficiency"),
    "correctness": _builtin("Correctness"),
    ANSWER_CORRECTNESS_NAME: _build_answer_correctness,
    "relevance_to_query": _builtin("RelevanceToQuery"),
    "ragas_faithfulness": _ragas("Faithfulness"),
    "ragas_context_precision": _ragas("ContextPrecision"),
    "ragas_context_recall": _ragas("ContextRecall"),
    "ragas_factual_correctness": _ragas("FactualCorrectness"),
    # Deterministic code scorers (issue #50): no LLM, they judge the trace
    # against the #43 expectations directly. The factory signature keeps the
    # shared build path; the endpoint is simply unused.
    **{
        name: (lambda builder: lambda _endpoint: builder())(builder)
        for name, builder in _CODE_SCORER_BUILDERS.items()
    },
}


@contextmanager
def judge_environment(endpoint: JudgeEndpoint) -> Iterator[None]:
    """Point MLflow's ``openai`` provider at the critic, then restore env.

    MLflow resolves the provider's base URL and key from the environment on
    every judge call, so the override must span construction and scoring.
    """
    overrides = {
        name: value
        for name, value in (
            ("OPENAI_API_BASE", endpoint.base_url),
            ("OPENAI_API_KEY", endpoint.api_key),
        )
        if value is not None
    }
    previous = {name: os.environ.get(name) for name in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def build_scorers(
    names: Sequence[str],
    endpoint: JudgeEndpoint,
    *,
    factories: Mapping[str, ScorerFactory] | None = None,
) -> dict[str, Any]:
    """Instantiate the selected scorers, keyed by their config name."""
    factories = SCORER_FACTORIES if factories is None else factories
    with judge_environment(endpoint):
        return {name: factories[name](endpoint) for name in names}


def score_run_traces(
    run_id: str,
    names: Sequence[str],
    endpoint: JudgeEndpoint,
    *,
    factories: Mapping[str, ScorerFactory] | None = None,
) -> dict[str, float]:
    """Judge a finished config run's traces and log the scores on that run.

    Reads the traces linked to ``run_id`` (no pipeline re-run), lets MLflow
    attach per-trace assessments, and logs one ``mlflow_judge_<name>_mean``
    metric per scorer plus the step's wall time (``mlflow_judge_seconds``,
    not part of the returned means). Failures are logged and tagged, never raised.
    """
    if not names:
        return {}
    nested = mlflow.active_run() is not None
    with mlflow.start_run(run_id=run_id, nested=nested):
        mlflow.set_tag("mlflow_scorer_model", endpoint.model_uri)
        # Selected names, so reports can tell "not configured" from "always failed".
        mlflow.set_tag(SCORER_NAMES_TAG, ",".join(names))
        started = time.perf_counter()
        try:
            status, metrics = _evaluate(run_id, names, endpoint, factories)
        except Exception as exc:
            mlflow.set_tag("mlflow_scorers", "failed")
            logger.warning("MLflow scorers failed for run %s (non-fatal): %s", run_id, exc)
            return {}
        mlflow.log_metric(RUNTIME_METRIC, time.perf_counter() - started)
        if metrics:
            mlflow.log_metrics(metrics)
        mlflow.set_tag("mlflow_scorers", status)
        return metrics


def _evaluate(
    run_id: str,
    names: Sequence[str],
    endpoint: JudgeEndpoint,
    factories: Mapping[str, ScorerFactory] | None,
) -> tuple[str, dict[str, float]]:
    experiment_id = mlflow.get_run(run_id).info.experiment_id
    traces = mlflow.search_traces(locations=[experiment_id], run_id=run_id)
    if len(traces) == 0:
        return "skipped_no_traces", {}

    scorers = build_scorers(names, endpoint, factories=factories)
    with judge_environment(endpoint):
        result = mlflow.genai.evaluate(data=traces, scorers=list(scorers.values()))

    metrics: dict[str, float] = {}
    for name, scorer in scorers.items():
        value = result.metrics.get(f"{scorer.name}/mean")
        if value is None:
            logger.warning(
                "MLflow scorer %r (%s) produced no '%s/mean' metric; skipped",
                name, scorer.name, scorer.name,
            )
            continue
        metrics[f"{METRIC_PREFIX}{name}_mean"] = float(value)
    return ("logged" if metrics else "no_scores"), metrics


def score_config_run(run_id: str, config: BenchmarkConfig) -> dict[str, float]:
    """Run the config's selected scorers on its logged run (no-op when none).

    Code scorers (#50) run whenever tracing produced traces; LLM judges only
    when configured. Never raises: the config already completed, so a
    judge-side problem must not mark it failed.
    """
    if not config.mlflow_tracing_enabled:
        return {}
    names = tuple(dict.fromkeys(config.mlflow_code_scorers + config.mlflow_scorers))
    if not names:
        return {}
    try:
        endpoint = resolve_judge_endpoint(config)
    except Exception as exc:
        logger.warning("MLflow scorers skipped for run %s (non-fatal): %s", run_id, exc)
        return {}
    return score_run_traces(run_id, names, endpoint)


def main(argv: list[str] | None = None) -> int:
    """Re-score stored traces of finished runs (issue #50, CLI).

    Usage:
        python -m benchmark.mlflow_scorers RUN_ID [RUN_ID ...] \
            --scorers gold_doc_hit,correctness \
            [--manifest experiments/<name>.yaml]

    The manifest (default: ``BENCHMARK_CONFIG_FILE``) supplies the critic LLM
    settings for LLM-judge scorers; code scorers need none. Reads the runs'
    logged traces — the RAG pipeline is not re-run.
    """
    import argparse

    from config import MLFLOW_CODE_SCORER_NAMES, MLFLOW_SCORER_NAMES, parse_mlflow_scorers

    parser = argparse.ArgumentParser(
        prog="python -m benchmark.mlflow_scorers",
        description=(
            "Score the stored traces of finished benchmark runs without "
            "re-running the pipeline."
        ),
    )
    parser.add_argument("run_ids", nargs="+", help="MLflow run ids of config runs")
    parser.add_argument(
        "--scorers",
        required=True,
        help=(
            "Comma-separated scorer names; code scorers "
            f"({', '.join(MLFLOW_CODE_SCORER_NAMES)}) need no LLM, judge "
            "names use the critic LLM from the manifest"
        ),
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Experiment manifest for the critic LLM settings (default: BENCHMARK_CONFIG_FILE)",
    )
    args = parser.parse_args(argv)

    from benchmark.orchestration.matrix import (
        build_configs_from_spec,
        load_experiment_spec,
    )
    from benchmark.tracking import setup_mlflow
    from benchmark.tracing import setup_tracing
    from main import resolve_manifest_path

    manifest_path = resolve_manifest_path(args.manifest)
    if manifest_path is None:
        parser.error("no manifest: pass --manifest or set BENCHMARK_CONFIG_FILE")

    names = tuple(parse_mlflow_scorers(args.scorers))
    known = set(MLFLOW_CODE_SCORER_NAMES) | set(MLFLOW_SCORER_NAMES)
    unknown = [name for name in names if name not in known]
    if unknown:
        parser.error(f"unknown scorers: {', '.join(unknown)}")

    config = build_configs_from_spec(load_experiment_spec(manifest_path))[0]
    tracking_uri = setup_tracing()
    print(f"MLflow tracking: {tracking_uri}")
    setup_mlflow()

    endpoint = resolve_judge_endpoint(config)
    for run_id in args.run_ids:
        print(f"Scoring run {run_id}: {', '.join(names)}")
        metrics = score_run_traces(run_id, names, endpoint)
        for metric, value in sorted(metrics.items()):
            print(f"  {metric} = {value:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

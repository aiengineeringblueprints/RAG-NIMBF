"""Judge-free answer metrics computed from the per-sample record (#133, #137).

Three metric families, each switched on separately and none of them calling
an LLM:

- **Copy ceiling** – how much of the reference a verbatim copy of a short
  window of retrieved context could score (ROUGE-L), and the gap between the
  answer's ROUGE-L and that ceiling.
- **Evidence attribution** – whether the answer's statements are supported by
  a retrieved context sentence (embedding cosine against a threshold).
- **Answerability** – whether the retrieved context holds the reference
  answer (answer-in-context overlap of the reference) and how refusals line
  up with that.

Every family returns :class:`JudgeFreeMetricsResult`, the same shape as the
gold-retrieval metrics: run means, per-sample scores (``None`` = not scored),
valid-sample counts and the number of skipped samples. Formulas and limits:
``doc/judge-free-metrics.md``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from benchmark.answer_match import declines
from benchmark.custom_metrics import (
    answer_in_context_support,
    is_refusal_answer,
    rouge_l,
)

DEFAULT_COPY_CEILING_MAX_WINDOW = 3
# A ceiling above this means copying the context almost reproduces the reference.
COPY_CEILING_SATURATION = 0.9

DEFAULT_EVIDENCE_THRESHOLD = 0.75
# Answer sentences shorter than this ("Yes.", "See above.") are not checkable.
MIN_SPAN_TOKENS = 3
EMBED_BATCH_SIZE = 64
# Share of reference tokens the context must contain to count as sufficient.
DEFAULT_SUFFICIENCY_THRESHOLD = 0.8
# Float noise must not flip a cosine that equals the threshold.
_COSINE_TOLERANCE = 1e-9
_MAX_EMBED_CHARS = 8000

# Sentence end: terminal punctuation, optionally followed by a closing quote
# or bracket, then whitespace; or a line break.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"”’')\]])\s+|\n+")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_QUOTED = re.compile(r'"([^"]+)"|“([^”]+)”')


@dataclass(frozen=True)
class JudgeFreeMetricsResult:
    metric_means: dict[str, float]
    per_sample: list[dict[str, float | None]]
    samples_with_valid_scores: dict[str, int]
    skipped_samples: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


def split_sentences(text: str) -> list[str]:
    """Split *text* at sentence ends and line breaks; drop blank pieces."""
    return [s.strip() for s in _SENTENCE_END.split(text or "") if s.strip()]


def _unique(texts: Sequence[str]) -> list[str]:
    """Drop exact duplicates (retrievers may return the same chunk twice)."""
    return list(dict.fromkeys(t for t in texts if t and t.strip()))


def copy_ceiling(
    reference: str,
    contexts: Sequence[str],
    *,
    max_window: int = DEFAULT_COPY_CEILING_MAX_WINDOW,
) -> float | None:
    """Best ROUGE-L of the reference against any window of up to
    *max_window* consecutive sentences of one retrieved context.

    ``None`` when there is no reference; ``0.0`` when there is no context to
    copy from.
    """
    if not (reference or "").strip():
        return None
    best = 0.0
    for context in _unique(contexts):
        sentences = split_sentences(context)
        for start in range(len(sentences)):
            for size in range(1, max_window + 1):
                if start + size > len(sentences):
                    break
                best = max(best, rouge_l(" ".join(sentences[start:start + size]), reference))
    return best


def compute_copy_ceiling_metrics(
    ground_truths: Sequence[str],
    answers: Sequence[str],
    contexts: Sequence[Sequence[str]],
    *,
    max_window: int = DEFAULT_COPY_CEILING_MAX_WINDOW,
    categories: Sequence[str | None] | None = None,
) -> JudgeFreeMetricsResult:
    """Per-sample ``copy_ceiling`` and ``answer_copy_gap``.

    Run means add ``copy_ceiling_answerable`` (samples labelled answerable)
    and ``copy_ceiling_saturated_share`` (share of scored samples with a
    ceiling above 0.9, where copying alone almost reproduces the reference).
    """
    per_sample: list[dict[str, float | None]] = []
    for reference, answer, ctx in zip(ground_truths, answers, contexts):
        ceiling = copy_ceiling(reference, ctx, max_window=max_window)
        # The ceiling does not depend on the answer, so refusals keep it; the
        # gap would score a refusal as "worse than copying" and stays empty.
        gap = (
            None
            if ceiling is None or is_refusal_answer(answer)
            else rouge_l(answer or "", reference) - ceiling
        )
        per_sample.append({"copy_ceiling": ceiling, "answer_copy_gap": gap})

    ceilings = [s["copy_ceiling"] for s in per_sample if s["copy_ceiling"] is not None]
    extra: dict[str, float] = {}
    if ceilings:
        extra["copy_ceiling_saturated_share"] = sum(
            1 for c in ceilings if c > COPY_CEILING_SATURATION
        ) / len(ceilings)
    answerable = [
        s["copy_ceiling"]
        for s, category in zip(per_sample, categories or [])
        if category == "answerable" and s["copy_ceiling"] is not None
    ]
    if answerable:
        extra["copy_ceiling_answerable"] = sum(answerable) / len(answerable)
    return _result(per_sample, extra)


EmbedDocuments = Callable[[list[str]], Sequence[Sequence[float]]]

EVIDENCE_METRICS = ("evidence_recall", "evidence_precision", "evidence_f1", "unattributed_ratio")


def _token_count(text: str) -> int:
    return len(_WORD.findall(text))


def answer_spans(answer: str) -> list[str]:
    """Checkable spans of an answer: quoted spans when the answer quotes,
    otherwise its sentences of at least ``MIN_SPAN_TOKENS`` words."""
    quoted = [next(g for g in m.groups() if g) for m in _QUOTED.finditer(answer or "")]
    quoted = [q.strip() for q in quoted if _token_count(q) >= MIN_SPAN_TOKENS]
    return quoted or _checkable_sentences(answer)


def _checkable_sentences(text: str) -> list[str]:
    return [s for s in split_sentences(text) if _token_count(s) >= MIN_SPAN_TOKENS]


def _unit_vectors(
    texts: list[str], embed_documents: EmbedDocuments, batch_size: int
) -> dict[str, np.ndarray]:
    """Embed each distinct text once, ``batch_size`` texts per call."""
    vectors: dict[str, np.ndarray] = {}
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        embedded = embed_documents([t[:_MAX_EMBED_CHARS] for t in batch])
        for text, vector in zip(batch, embedded, strict=True):
            array = np.asarray(vector, dtype=float)
            norm = float(np.linalg.norm(array))
            vectors[text] = array / norm if norm else array
    return vectors


def compute_evidence_attribution_metrics(
    answers: Sequence[str],
    contexts: Sequence[Sequence[str]],
    *,
    embed_documents: EmbedDocuments | None,
    threshold: float = DEFAULT_EVIDENCE_THRESHOLD,
    embedder_name: str | None = None,
    batch_size: int = EMBED_BATCH_SIZE,
) -> JudgeFreeMetricsResult:
    """Per-sample evidence recall, precision, F1 and unattributed ratio.

    A text is *supported* when its best cosine similarity to any sentence of
    the retrieved contexts is at least *threshold* (equal counts).

    - ``evidence_recall`` = supported spans / spans (:func:`answer_spans`)
    - ``evidence_precision`` = supported sentences / checkable answer sentences
    - ``evidence_f1`` = harmonic mean of the two
    - ``unattributed_ratio`` = 1 - ``evidence_recall``

    Refusals, empty answers, answers without checkable spans and samples
    without context get ``None``; without an embedder every sample does.
    All texts of the run are embedded together in batches.
    """
    metadata = {
        "evidence_attribution_threshold": threshold,
        "evidence_attribution_embedder": embedder_name,
    }
    empty = {name: None for name in EVIDENCE_METRICS}
    plans: list[tuple[list[str], list[str], list[str]] | None] = []
    for answer, ctx in zip(answers, contexts):
        context_sentences = _unique(
            [s for c in _unique(ctx) for s in split_sentences(c)]
        )
        spans = answer_spans(answer)
        if (
            embed_documents is None
            or is_refusal_answer(answer)
            or not spans
            or not context_sentences
        ):
            plans.append(None)
            continue
        plans.append((spans, _checkable_sentences(answer), context_sentences))

    texts = _unique([t for plan in plans if plan for part in plan for t in part])
    vectors = _unit_vectors(texts, embed_documents, batch_size) if texts else {}

    per_sample: list[dict[str, float | None]] = []
    for plan in plans:
        if plan is None:
            per_sample.append(dict(empty))
            continue
        spans, sentences, context_sentences = plan
        matrix = np.stack([vectors[s] for s in context_sentences])

        def supported(text: str, matrix: np.ndarray = matrix) -> bool:
            return float(np.max(matrix @ vectors[text])) >= threshold - _COSINE_TOLERANCE

        recall = sum(map(supported, spans)) / len(spans)
        precision = sum(map(supported, sentences)) / len(sentences) if sentences else None
        f1 = (
            None
            if precision is None
            else 0.0
            if precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )
        per_sample.append({
            "evidence_recall": recall,
            "evidence_precision": precision,
            "evidence_f1": f1,
            "unattributed_ratio": 1.0 - recall,
        })
    return _result(per_sample, metadata=metadata)


ANSWERABILITY_METRICS = ("sufficient_context_share", "false_miss_rate", "abstention_precision")
ANSWER_CATEGORIES = ("answerable", "unanswerable", "ambiguous")


def compute_answerability_metrics(
    ground_truths: Sequence[str],
    answers: Sequence[str],
    contexts: Sequence[Sequence[str]],
    *,
    categories: Sequence[str | None] | None = None,
    threshold: float = DEFAULT_SUFFICIENCY_THRESHOLD,
) -> JudgeFreeMetricsResult:
    """Refusal behaviour judged against what the retrieved context holds.

    The context is *sufficient* when at least *threshold* of the reference's
    word tokens occur in it (the ``answer_in_context`` overlap applied to the
    reference). Per sample, as 0/1 indicators whose run means are the rates:

    - ``sufficient_context_share``: context sufficient
    - ``false_miss_rate``: refused although sufficient (sufficient samples only)
    - ``abstention_precision``: context insufficient (refused samples only)

    Refusals are detected with :func:`benchmark.answer_match.declines`, like
    ``abstained`` / ``false_refusal`` in the regression compare. Run means are
    also broken down by answer category (``<metric>_<category>``).
    """
    per_sample: list[dict[str, float | None]] = []
    for reference, answer, ctx in zip(ground_truths, answers, contexts):
        if not _WORD.search(reference or ""):
            per_sample.append({name: None for name in ANSWERABILITY_METRICS})
            continue
        sufficient = float(answer_in_context_support(reference, _unique(ctx)) >= threshold)
        refused = declines(answer or "")
        per_sample.append({
            "sufficient_context_share": sufficient,
            "false_miss_rate": float(refused) if sufficient else None,
            "abstention_precision": 1.0 - sufficient if refused else None,
        })

    extra: dict[str, float] = {}
    for category in ANSWER_CATEGORIES:
        subset = [s for s, c in zip(per_sample, categories or []) if c == category]
        for name, mean in _result(subset).metric_means.items():
            extra[f"{name}_{category}"] = mean
    return _result(per_sample, extra, metadata={"answerability_sufficiency_threshold": threshold})


def _result(
    per_sample: list[dict[str, float | None]],
    extra_means: dict[str, float] | None = None,
    metadata: dict[str, Any] | None = None,
) -> JudgeFreeMetricsResult:
    values: dict[str, list[float]] = {}
    for scores in per_sample:
        for name, value in scores.items():
            if value is not None:
                values.setdefault(name, []).append(value)
    means = {name: sum(v) / len(v) for name, v in values.items()}
    means.update(extra_means or {})
    return JudgeFreeMetricsResult(
        metric_means=means,
        per_sample=per_sample,
        samples_with_valid_scores={name: len(v) for name, v in values.items()},
        skipped_samples=sum(1 for scores in per_sample if all(v is None for v in scores.values())),
        metadata=dict(metadata or {}),
    )

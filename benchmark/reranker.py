"""Reranker package: a provider-prefixed registry of rerankers.

A reranker model is selected with ``<provider>:<model>`` (manifest field
``reranker_model`` / matrix axis ``reranker_models``). Each provider is a
factory ``(model_name) -> Reranker`` registered under its prefix; the
built-in ``huggingface`` provider wraps a sentence-transformers
``CrossEncoder``. New kinds (MaxSim, listwise LLM, ...) register another
prefix without touching the internal adapter (spec #131, issue #139).

Candidate pool: the reranker re-sorts the ``retrieval_top_k`` retrieved
chunks (the pool) and keeps ``reranker_top_k`` of them (the final size);
there is no separate candidate knob. ``config.validate_benchmark_config``
rejects ``reranker_top_k > retrieval_top_k`` and unknown providers.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from langchain_core.documents import Document

from benchmark.tracing import observe


class Reranker(Protocol):
    """Protocol for reranker implementations."""

    def rerank(
        self, query: str, documents: list[Document], top_k: int
    ) -> list[Document]: ...


RerankerFactory = Callable[[str], Reranker]

_PROVIDERS: dict[str, RerankerFactory] = {}


def register_reranker_provider(prefix: str, factory: RerankerFactory) -> None:
    """Register ``factory`` for model strings ``<prefix>:<model>``.

    ``factory`` receives the model part (everything after the first colon)
    and returns an object implementing :class:`Reranker`.
    """
    prefix = prefix.strip()
    if not prefix or ":" in prefix:
        raise ValueError(f"Invalid reranker provider prefix {prefix!r}")
    if prefix in _PROVIDERS:
        raise ValueError(f"Reranker provider '{prefix}' is already registered")
    _PROVIDERS[prefix] = factory


def unregister_reranker_provider(prefix: str) -> None:
    """Remove a registered provider (tests and plugin teardown)."""
    _PROVIDERS.pop(prefix, None)


def reranker_providers() -> tuple[str, ...]:
    """Registered provider prefixes, sorted."""
    return tuple(sorted(_PROVIDERS))


def _supported() -> str:
    return ", ".join(repr(p) for p in reranker_providers())


def parse_reranker_model(model_string: str) -> tuple[str, str]:
    """Split ``<provider>:<model>`` and check the provider is registered.

    Unlike :func:`benchmark.providers.parse_model_id` there is no
    unprefixed default: a reranker string must name its provider.
    """
    provider, sep, model_name = model_string.partition(":")
    if not sep or not provider or not model_name:
        raise ValueError(
            f"Reranker model {model_string!r} needs a provider prefix "
            f"'<provider>:<model>'. Supported providers: {_supported()}."
        )
    if provider not in _PROVIDERS:
        raise ValueError(
            f"Unsupported reranker provider '{provider}'. "
            f"Supported: {_supported()}."
        )
    return provider, model_name


def validate_reranker_model(model_string: str | None) -> None:
    """Config-time check of a reranker string; loads no weights."""
    if model_string:
        parse_reranker_model(model_string)


def get_reranker(model_string: str | None) -> Reranker | None:
    """Create a reranker from a provider-prefixed model string.

    Returns ``None`` when *model_string* is empty / ``None`` (reranking
    disabled).

    Parameters
    ----------
    model_string:
        Prefixed model identifier, e.g.
        ``"huggingface:cross-encoder/ms-marco-MiniLM-L-6-v2"``; the
        ``huggingface`` provider accepts an optional ``@<revision>`` suffix
        that pins the weights (``"huggingface:BAAI/bge-reranker-v2-m3@953dc6f"``).
    """
    if not model_string:
        return None
    provider, model_name = parse_reranker_model(model_string)
    return _PROVIDERS[provider](model_name)


# ---------------------------------------------------------------------------
# Built-in provider: huggingface (sentence-transformers CrossEncoder)
# ---------------------------------------------------------------------------


def split_revision(model_name: str) -> tuple[str, str | None]:
    """``"org/model@rev"`` -> ``("org/model", "rev")``; no ``@`` -> ``None``."""
    name, sep, revision = model_name.partition("@")
    if sep and not revision:
        raise ValueError(f"Empty revision in reranker model {model_name!r}")
    return name, (revision or None)


class CrossEncoderReranker:
    """Reranker using a sentence-transformers CrossEncoder model.

    Parameters
    ----------
    model_name:
        HuggingFace model identifier, e.g.
        ``"cross-encoder/ms-marco-MiniLM-L-6-v2"``.
    revision:
        Optional Hub revision (commit SHA, tag or branch) that pins the weights.
    """

    def __init__(self, model_name: str, revision: str | None = None) -> None:
        from sentence_transformers import CrossEncoder

        if revision:
            self.model = CrossEncoder(model_name, revision=revision)
        else:
            self.model = CrossEncoder(model_name)

    @observe(name="rerank")
    def rerank(
        self, query: str, documents: list[Document], top_k: int
    ) -> list[Document]:
        """Score and sort documents by relevance to the query.

        Returns at most ``top_k`` documents, ordered by descending score.
        Ties keep the retrieval order (stable sort), so the output is
        deterministic.
        """
        if not documents:
            return []

        pairs = [(query, doc.page_content) for doc in documents]
        scores = self.model.predict(pairs)

        order = sorted(
            range(len(documents)), key=lambda i: float(scores[i]), reverse=True
        )
        return [documents[i] for i in order[:top_k]]


def _huggingface_cross_encoder(model_name: str) -> Reranker:
    name, revision = split_revision(model_name)
    return CrossEncoderReranker(name, revision=revision)


register_reranker_provider("huggingface", _huggingface_cross_encoder)

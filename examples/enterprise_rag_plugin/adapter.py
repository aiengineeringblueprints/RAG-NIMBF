"""Reference adapter for Enterprise_RAG_Blueprint.

Demonstrates component-injection contract with the real Blueprint API:
- The benchmark dataset corpus is indexed into the Blueprint Chroma collection
  during prepare(), so the YAML-selected dataset is the only retrieval base.
- Framework-built chunker is used to split the dataset corpus.
- Framework-built embedder is passed as existing_embeddings to
  create_retriever.
- Framework-built llm is passed as model to load_chain.
- Blueprint's own prompt / reranker are kept (Blueprint has opinionated
  PromptKey + Chroma-only stack), so those slots are False.
- Retrieval top_k is read from config.retrieval_top_k.

Activation (bash):

    ENTERPRISE_RAG_BLUEPRINT_PATH=../Enterprise_RAG_Blueprint \
    RAG_ADAPTER_MODULES=examples.enterprise_rag_plugin.adapter \
    BENCHMARK_CONFIG_FILE=experiments/enterprise_rag_demo.yaml \
    python main.py

Requires the Blueprint env (``EMBEDDING_MODEL``, ``INDEX_NAME``,
``VECTORDB_DIR``, ``RETRIEVER_DISABLE_FILTER`` etc.) so the Blueprint's own
``os.environ.get`` calls inside ``chain.retriever`` resolve.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from benchmark.adapters import register_rag_adapter
from benchmark.adapters.base import RagSystemOutput
from benchmark.adapters.components import ComponentBundle
from benchmark.lineage.provenance import SystemProvenance, capture_git_provenance
from benchmark.doc_ids import (
    canonical_doc_id,
    resolve_dataset_doc_id,
    resolve_raw_doc_id,
)
from benchmark.costing import estimate_cost_usd

log = logging.getLogger(__name__)


BLUEPRINT_SYSTEM_ID = "enterprise_rag_blueprint"
BLUEPRINT_SYSTEM_NAME = "Enterprise RAG Blueprint"


def ensure_blueprint_importable(config: Any) -> None:
    """Put the Blueprint root and its ``chain/`` directory on ``sys.path``.

    Blueprint modules import their siblings absolutely (``from prompts...``),
    so ``chain/`` itself must be importable next to the ``chain`` package.
    Without a configured path the Blueprint must already be on PYTHONPATH.
    """
    raw = getattr(config, "enterprise_rag_blueprint_path", None) or os.environ.get(
        "ENTERPRISE_RAG_BLUEPRINT_PATH"
    )
    if not raw or not isinstance(raw, str):
        return
    root = Path(raw).expanduser().resolve()
    if not (root / "chain").is_dir():
        raise ValueError(
            f"ENTERPRISE_RAG_BLUEPRINT_PATH={raw!r} has no chain/ directory"
        )
    for entry in (root / "chain", root):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))


def _retrieved_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    """Normalise a retrieved chunk's metadata for gold-retrieval scoring.

    Assigns the canonical ``doc_id`` (resolved from ``source`` /
    ``doc_id``) unconditionally, so a stale, non-canonical or contradictory
    ``doc_id`` returned by the Blueprint cannot shadow the canonical one.
    """
    doc_id = canonical_doc_id(entry.get("source") or entry.get("doc_id"))
    if doc_id:
        entry["doc_id"] = doc_id
    return entry


def blueprint_provenance(config: Any) -> SystemProvenance:
    """Version of the configured Blueprint checkout (issue #65).

    Without a configured path the Blueprint runs from PYTHONPATH and its
    version is unknown here; a manifest can then declare it.
    """
    raw = getattr(config, "enterprise_rag_blueprint_path", None) or os.environ.get(
        "ENTERPRISE_RAG_BLUEPRINT_PATH"
    )
    if not raw or not isinstance(raw, str):
        return SystemProvenance(
            system_id=BLUEPRINT_SYSTEM_ID, system_name=BLUEPRINT_SYSTEM_NAME
        )
    return capture_git_provenance(
        Path(raw).expanduser().resolve(),
        system_id=BLUEPRINT_SYSTEM_ID,
        system_name=BLUEPRINT_SYSTEM_NAME,
    )


class EnterpriseRagAdapter:
    name = "enterprise_rag"

    def __init__(self, config: Any):
        self.config = config
        self.bundle: ComponentBundle = ComponentBundle()
        self.chain = None
        self.retriever = None
        self.prompt_key = None

    def system_provenance(self, config: Any) -> SystemProvenance:
        return blueprint_provenance(config)

    def supports_components(self) -> dict[str, bool]:
        return {
            "chunker": True,    # YAML-selected dataset corpus is chunked here
            "embedder": True,   # bundle.embedder -> existing_embeddings
            "retriever": False, # Blueprint baut eigenen Chroma-Retriever
            "reranker": False,  # Blueprint hat keinen separaten Reranker-Slot
            "llm": True,        # bundle.llm -> model
            "prompt": False,    # Blueprint nutzt PromptKey-System
        }

    def set_components(self, bundle: ComponentBundle) -> None:
        self.bundle = bundle

    def prepare(
        self,
        config: Any,
        data: list[dict],
        corpus: list[dict] | None = None,
    ) -> None:
        ensure_blueprint_importable(config)
        from chain.load_chain import load_chain
        from chain.prompts.promt_manager import PromptKey
        from chain.retriever import create_retriever

        self._replace_blueprint_index(config, data=data, corpus=corpus)

        top_k = int(getattr(config, "retrieval_top_k", 3) or 3)

        self.retriever = create_retriever(
            returned_docs=top_k,
            similarity_threshold=float(
                getattr(config, "retriever_similarity_threshold", 0.5) or 0.5
            ),
            existing_embeddings=self.bundle.embedder,
        )

        self.prompt_key = PromptKey.SOURCE
        model = _wrap_llm_token_counter(self.bundle.llm)
        self._token_counter = model if model is not self.bundle.llm else None
        self.chain = load_chain(
            context=self.retriever,
            prompt_key=self.prompt_key,
            model=model,
            include_doc_names=True,
        )

    def _replace_blueprint_index(
        self,
        config: Any,
        data: list[dict],
        corpus: list[dict] | None = None,
    ) -> None:
        replace_blueprint_index(self.bundle, config, data=data, corpus=corpus)

    @staticmethod
    def _documents_from_dataset(
        items: list[dict], *, per_sample_context: bool = True
    ) -> list[Document]:
        documents: list[Document] = []
        for index, item in enumerate(items):
            context = item.get("context", "")
            if isinstance(context, list):
                context = "\n".join(str(part) for part in context)
            text = str(context).strip()
            if not text:
                continue

            raw_metadata = item.get("metadata") or {}
            if per_sample_context:
                # Canonical ID shared with gold stamping
                # (assign_gold_doc_ids): source wins over doc_id, raw file
                # sources are canonicalised, missing/empty values fall back
                # to dataset-doc-{index}.
                doc_id = resolve_dataset_doc_id(raw_metadata, index)
            else:
                # Shared-corpus IDs come from the dataset loaders or the
                # user's own manifests — pass them through unchanged
                # (acceptance criterion: shared-corpus datasets keep their
                # current IDs).
                doc_id = resolve_raw_doc_id(raw_metadata, index)
            metadata = {
                **raw_metadata,
                "doc_id": doc_id,
                "source": doc_id,
            }
            documents.append(
                Document(
                    page_content=text,
                    metadata=EnterpriseRagAdapter._sanitize_metadata(metadata),
                )
            )

        if not documents:
            raise ValueError("Dataset did not provide any non-empty context to index")
        return documents

    @staticmethod
    def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        sanitized: dict[str, Any] = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                sanitized[str(key)] = value
            else:
                sanitized[str(key)] = str(value)
        return sanitized

    def answer(self, sample: dict, config: Any) -> RagSystemOutput:
        from chain.load_chain import rag_chain

        if self.chain is None or self.retriever is None:
            raise RuntimeError("EnterpriseRagAdapter.prepare() was not called")

        question = sample.get("question") or sample.get("query") or ""
        if self._token_counter is not None:
            # Per-sample usage: reset so query refinement calls of earlier
            # samples cannot leak into this one (issue #71).
            self._token_counter.reset()
        t0 = time.perf_counter()
        try:
            answer_str, sources = rag_chain(
                question=question,
                chain=self.chain,
                retriever=self.retriever,
                show_sources=True,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            log.warning("Enterprise RAG answer failed: %s", exc)
            # Keep the usage already accrued (e.g. query refinement) so a
            # failed sample still shows what it cost (issue #71).
            return replace(
                _output_with_token_usage(
                    self,
                    answer="",
                    contexts=[],
                    metadata=[{"error": str(exc), "error_type": type(exc).__name__}],
                    total_seconds=elapsed,
                    config=config,
                ),
                answer_valid=False,
            )
        elapsed = time.perf_counter() - t0

        # sources is list[str] formatted as "src->content" (or None)
        contexts: list[str] = []
        metadata: list[dict] = []
        if sources:
            for entry in sources:
                if isinstance(entry, str) and "->" in entry:
                    src, _, content = entry.partition("->")
                    contexts.append(content)
                    metadata.append(_retrieved_metadata({"source": src}))
                elif isinstance(entry, str):
                    contexts.append(entry)
                    metadata.append(_retrieved_metadata({"source": "unknown"}))
                else:
                    doc = entry
                    contexts.append(getattr(doc, "page_content", str(doc)))
                    metadata.append(
                        _retrieved_metadata(getattr(doc, "metadata", {}) or {})
                    )

        return _output_with_token_usage(
            self,
            answer=str(answer_str or ""),
            contexts=contexts,
            metadata=metadata,
            total_seconds=elapsed,
            config=config,
        )


def _wrap_llm_token_counter(llm: Any) -> Any:
    """Wrap a chat LLM in a transparent token counter (issue #71).

    The Blueprint reports usage neither on its return value nor on any
    trace on this (non-MCP) path; wrapping the model object counts every
    call the chain makes, including query refinement. Non-chat LLMs
    (test placeholders, embeddings-style objects) pass through unchanged.
    """
    if llm is None:
        return None
    try:
        from benchmark.providers import _TokenCountingChatModel
        from langchain_core.language_models.chat_models import BaseChatModel
    except ImportError:
        return llm
    if isinstance(llm, BaseChatModel):
        return _TokenCountingChatModel(llm)
    return llm


def _output_with_token_usage(
    adapter: "EnterpriseRagAdapter",
    *,
    answer: str,
    contexts: list[str],
    metadata: list[dict],
    total_seconds: float,
    config: Any,
) -> RagSystemOutput:
    """Build the RagSystemOutput, attaching token usage if available."""
    counter = getattr(adapter, "_token_counter", None)
    input_tokens = output_tokens = total_tokens = 0
    if counter is not None:
        input_tokens = int(counter.input_tokens)
        output_tokens = int(counter.output_tokens)
        total_tokens = int(counter.total_tokens)
    estimated_cost_usd = estimate_cost_usd(
        model_name=getattr(config, "llm_model", None),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    return RagSystemOutput(
        answer=answer,
        contexts=contexts,
        metadata=metadata,
        total_seconds=total_seconds,
        token_count=output_tokens,
        tokens_per_second=(
            output_tokens / total_seconds if output_tokens and total_seconds > 0 else 0.0
        ),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost_usd if total_tokens else None,
    )


def replace_blueprint_index(
    bundle: ComponentBundle,
    config: Any,
    data: list[dict],
    corpus: list[dict] | None = None,
) -> None:
    """Replace the Blueprint Chroma collection with the benchmark corpus.

    Chunks are tagged ``General`` (bitmask 1), the role every benchmark
    identity needs so role filters and the MCP document policy admit them.
    """
    if bundle.embedder is None:
        raise ValueError(
            "Indexing into the Blueprint requires an injected embedder. "
            "Include 'embedder' in rag_adapter_accepts and configure an "
            "embedding model."
        )

    chunker = bundle.chunker
    if chunker is None:
        from benchmark.chunking import get_chunker

        chunker = get_chunker(
            getattr(config, "chunking_strategy", "recursive") or "recursive",
            int(getattr(config, "chunk_size", 512) or 512),
            int(getattr(config, "chunk_overlap", 64) or 64),
        )

    source_docs = corpus if corpus else data
    # corpus entries carry shared-corpus IDs (loaders/manifest) that must be
    # preserved verbatim; per-sample data goes through canonicalisation.
    documents = EnterpriseRagAdapter._documents_from_dataset(
        source_docs, per_sample_context=not corpus
    )
    chunks = chunker.split_documents(documents)
    chunks = [chunk for chunk in chunks if chunk.page_content.strip()] or documents
    for index, chunk in enumerate(chunks):
        chunk.metadata = EnterpriseRagAdapter._sanitize_metadata(
            {
                **(chunk.metadata or {}),
                "chunk_index": index,
                "category": "General",
                "category_bitmask": 1,
            }
        )

    from langchain_chroma import Chroma

    index_name = os.environ.get("INDEX_NAME", "langchain-test-index")
    vector_db_dir = os.environ.get("VECTORDB_DIR", "/data/vectordb")
    os.makedirs(vector_db_dir, exist_ok=True)

    vectorstore = Chroma(
        collection_name=index_name,
        embedding_function=bundle.embedder,
        persist_directory=vector_db_dir,
    )
    try:
        vectorstore.delete_collection()
    except Exception:
        log.debug("Blueprint collection %s did not need deletion", index_name)

    vectorstore = Chroma(
        collection_name=index_name,
        embedding_function=bundle.embedder,
        persist_directory=vector_db_dir,
    )
    # Chroma rejects a single add larger than its max batch size.
    batch_size = 5000
    client = getattr(vectorstore, "_client", None)
    max_batch = getattr(client, "get_max_batch_size", lambda: None)()
    if isinstance(max_batch, int) and max_batch > 0:
        batch_size = min(batch_size, max_batch)
    for start in range(0, len(chunks), batch_size):
        vectorstore.add_documents(chunks[start : start + batch_size])

    persist_fn = getattr(vectorstore, "persist", None)
    client = getattr(vectorstore, "_client", None)
    if callable(persist_fn):
        persist_fn()
    elif client is not None and callable(getattr(client, "persist", None)):
        client.persist()

    log.info(
        "Indexed %s dataset chunks into Blueprint Chroma collection %s at %s",
        len(chunks),
        index_name,
        vector_db_dir,
    )


register_rag_adapter("enterprise_rag", lambda c: EnterpriseRagAdapter(c))

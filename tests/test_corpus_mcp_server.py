"""The example corpus MCP server, driven over stdio like a real benchmark run."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from benchmark.adapters.mcp import PersistentMcpSession

SERVER = Path(__file__).resolve().parent.parent / "examples" / "corpus_mcp_server.py"

FILLER = "Routine maintenance notes describe inspections and handover records. " * 12
LONG_DOC = (
    "# Station Alpha\n\n"
    f"{FILLER}\n\n"
    f"{FILLER}\n\n"
    "The backup generator at Station Alpha is a hydrogen fuel cell.\n"
)


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "alpha.md").write_text(LONG_DOC, encoding="utf-8")
    (tmp_path / "beta.md").write_text(
        "# Station Beta\n\nStation Beta has no backup generator.\n", encoding="utf-8"
    )
    return tmp_path


def _search(corpus: Path, *server_args: str, **arguments):
    session = PersistentMcpSession(
        transport="stdio",
        timeout_seconds=30,
        server_url=None,
        http_headers=None,
        command=sys.executable,
        command_args=[str(SERVER), "--corpus", str(corpus), *server_args],
        env=None,
    )
    session.start()
    try:
        result = session.call_tool("search", arguments)
    finally:
        session.close()
    assert not result.isError, result
    return result.structuredContent["contexts"]


def test_search_returns_whole_documents_by_default(corpus):
    contexts = _search(corpus, query="hydrogen fuel cell generator", top_k=1)

    assert contexts[0]["source"] == "alpha.md"
    assert contexts[0]["text"] == LONG_DOC


def test_search_returns_chunks_matching_the_internal_chunk_budget(corpus):
    contexts = _search(
        corpus,
        "--chunk-size",
        "300",
        "--chunk-overlap",
        "50",
        query="hydrogen fuel cell generator",
        top_k=3,
    )

    assert all(len(item["text"]) <= 300 for item in contexts)
    best = contexts[0]
    assert best["source"] == "alpha.md"
    assert "hydrogen fuel cell" in best["text"]
    assert best["text"] != LONG_DOC


def test_normalize_scores_keeps_short_relevant_docs_competitive(corpus):
    # Without normalization the long doc accumulates more term hits and wins
    # every rank, so top_k fills with oversized documents that overflow the
    # generation context (MultiHop block e run 2 postmortem: 503k chars for
    # 10 whole docs). With --normalize-scores the query-term density decides:
    # the short doc mentioning every query term outranks the long doc that
    # mentions them once inside filler.
    contexts = _search(
        corpus,
        "--normalize-scores",
        query="station beta backup generator",
        top_k=2,
    )

    assert [item["source"] for item in contexts][0] == "beta.md"


def test_normalize_scores_off_by_default_prefers_long_docs(corpus):
    # Default behavior is unchanged: raw TF-IDF term-count scoring keeps
    # block-b-style runs reproducible.
    contexts = _search(corpus, query="hydrogen fuel cell generator", top_k=2)

    assert contexts[0]["source"] == "alpha.md"


def test_preselect_docs_returns_title_tagged_chunks(corpus):
    # Hybrid retrieval: score whole documents, then return the best chunks of
    # only the top-N documents, each chunk tagged with the article title so
    # the title survives chunking (block b's title-loss failure) while the
    # retrieval unit stays small enough for the agentic context window
    # (block e's whole-document collapse).
    contexts = _search(
        corpus,
        "--chunk-size",
        "300",
        "--preselect-docs",
        "1",
        query="hydrogen fuel cell generator",
        top_k=3,
    )

    assert contexts, "preselect mode must still return results"
    assert {item["source"] for item in contexts} == {"alpha.md"}
    for item in contexts:
        assert len(item["text"]) <= 400  # chunk 300 + title tag headroom
        assert "Station Alpha" in item["text"]
    assert "hydrogen fuel cell" in contexts[0]["text"]


def test_preselect_docs_zero_disables_hybrid(corpus):
    # 0 (or omitted) keeps the plain chunked/whole-doc behavior.
    contexts = _search(
        corpus,
        "--chunk-size",
        "0",
        "--preselect-docs",
        "0",
        query="hydrogen fuel cell generator",
        top_k=1,
    )

    assert contexts[0]["source"] == "alpha.md"
    assert contexts[0]["text"] == LONG_DOC

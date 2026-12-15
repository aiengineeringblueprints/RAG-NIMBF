"""Small stdio MCP server exposing lexical search over a local text corpus."""

import argparse
import math
import re
from collections import Counter
from pathlib import Path

from mcp.server.fastmcp import FastMCP

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
SOURCE_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]+")


def _tokens(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _load_corpus(root: Path) -> list[dict[str, str]]:
    resolved = root.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"Corpus path is not a directory: {resolved}")
    documents = []
    for path in sorted(resolved.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            documents.append(
                {
                    "source": str(path.relative_to(resolved)),
                    "text": path.read_text(encoding="utf-8"),
                }
            )
    if not documents:
        raise ValueError(f"No .md or .txt documents found below {resolved}")
    return documents


def _doc_title(text: str) -> str:
    """Return the first markdown heading's text, or '' when untitled."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
    return ""


def _chunk_documents(
    documents: list[dict[str, str]], chunk_size: int, chunk_overlap: int
) -> list[dict[str, object]]:
    """Split documents like the internal pipeline's ``recursive`` strategy.

    Mirrors benchmark.chunking (RecursiveCharacterTextSplitter, fragments
    under 50 characters dropped) so both systems retrieve units of the same
    size. A chunk size of 0 keeps whole documents.
    """
    if chunk_size <= 0:
        return list(documents)
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks: list[dict[str, object]] = []
    for document in documents:
        pieces = splitter.split_text(document["text"])
        kept = [piece for piece in pieces if len(piece.strip()) >= 50] or pieces
        chunks.extend(
            {"source": document["source"], "text": piece, "chunk_index": index}
            for index, piece in enumerate(kept)
        )
    return chunks


def _search(
    documents: list[dict[str, object]],
    query: str,
    top_k: int,
    normalize: bool = False,
) -> list[dict[str, object]]:
    query_terms = Counter(_tokens(query))
    if not query_terms:
        return []

    document_terms = [Counter(_tokens(str(item["text"]))) for item in documents]
    document_frequency = {
        term: sum(term in terms for terms in document_terms) for term in query_terms
    }
    scored: list[tuple[float, dict[str, object]]] = []
    for document, terms in zip(documents, document_terms):
        score = 0.0
        for term, query_frequency in query_terms.items():
            if terms[term]:
                inverse_document_frequency = (
                    math.log((len(documents) + 1) / (document_frequency[term] + 1))
                    + 1.0
                )
                score += (
                    query_frequency
                    * (1.0 + math.log(terms[term]))
                    * inverse_document_frequency
                )
        if score > 0:
            if normalize:
                # Length damping: without it, long documents accumulate more
                # raw term hits and dominate every rank, so top_k fills with
                # oversized retrieval units that overflow the generation
                # context when chunking is disabled (whole-document mode).
                score /= math.sqrt(max(1, len(terms)))
            scored.append((score, document))

    scored.sort(
        key=lambda item: (-item[0], str(item[1]["source"]), item[1].get("chunk_index", 0))
    )
    return [{**document, "score": score} for score, document in scored[: max(1, top_k)]]


def _best_sentence(text: str, query: str) -> str:
    query_terms = set(_tokens(query))
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
        if sentence.strip() and not sentence.lstrip().startswith("#")
    ]
    if not sentences:
        return ""
    return max(
        sentences,
        key=lambda sentence: (
            len(query_terms.intersection(_tokens(sentence))),
            -len(sentence),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=0,
        help="Search chunks of this many characters; 0 searches whole documents.",
    )
    parser.add_argument("--chunk-overlap", type=int, default=0)
    parser.add_argument(
        "--normalize-scores",
        action="store_true",
        help=(
            "Damp search scores by document length (score / sqrt(doc tokens)) "
            "so long documents do not dominate every rank; recommended with "
            "--chunk-size 0 whole-document retrieval."
        ),
    )
    parser.add_argument(
        "--preselect-docs",
        type=int,
        default=0,
        help=(
            "Hybrid retrieval: score whole documents, then return the best "
            "--chunk-size chunks of only the top-N documents, each chunk "
            "tagged with its article title. Keeps article titles that plain "
            "chunking loses while keeping retrieval units small. Scores are "
            "always length-normalized in this mode. 0 disables the hybrid."
        ),
    )
    args = parser.parse_args()
    if args.chunk_size > 0 and not 0 <= args.chunk_overlap < args.chunk_size:
        parser.error("--chunk-overlap must be >= 0 and smaller than --chunk-size")
    documents = _load_corpus(args.corpus)
    documents_by_source = {item["source"]: item for item in documents}
    search_units = _chunk_documents(documents, args.chunk_size, args.chunk_overlap)

    # Hybrid mode (--preselect-docs N): score whole documents per query, then
    # return the best title-tagged chunks of only the top-N documents. Chunks
    # of the selected documents are cached per source.
    preselect_units_cache: dict[str, list[dict[str, object]]] = {}

    def _preselect_search(query: str, top_k: int) -> list[dict[str, object]]:
        doc_hits = _search(documents, query, args.preselect_docs, normalize=True)
        units: list[dict[str, object]] = []
        for hit in doc_hits:
            source = str(hit["source"])
            if source not in preselect_units_cache:
                document = documents_by_source[source]
                title = _doc_title(str(document["text"]))
                preselect_units_cache[source] = [
                    {
                        **chunk,
                        "text": (f"[{title}] {chunk['text']}" if title else chunk["text"]),
                    }
                    for chunk in _chunk_documents(
                        [document], args.chunk_size, args.chunk_overlap
                    )
                ]
            units.extend(preselect_units_cache[source])
        return _search(units, query, top_k, normalize=True)

    server = FastMCP("benchmark-corpus-search")

    @server.tool()
    def search(query: str, top_k: int = 5) -> dict[str, object]:
        """Return the most relevant corpus passages for a question."""
        if args.preselect_docs > 0:
            return {"contexts": _preselect_search(query, top_k)}
        return {
            "contexts": _search(search_units, query, top_k, args.normalize_scores)
        }

    @server.tool()
    def lookup(source_id: str) -> dict[str, object]:
        """Read one corpus document by its source ID or filename."""
        if not SOURCE_ID_PATTERN.fullmatch(source_id):
            raise ValueError("source_id contains unsupported characters")
        candidates = (source_id, f"{source_id}.md", f"{source_id}.txt")
        document = next(
            (
                documents_by_source[name]
                for name in candidates
                if name in documents_by_source
            ),
            None,
        )
        if document is None:
            raise ValueError(f"Unknown source_id: {source_id}")
        return {"contexts": [document]}

    @server.tool()
    def answer(query: str) -> dict[str, object]:
        """Return a lexical extractive answer for an MCP-only QA baseline."""
        matches = _search(documents, query, 1)
        if not matches:
            return {"answer": "", "source": None}
        match = matches[0]
        return {
            "answer": _best_sentence(str(match["text"]), query),
            "source": match["source"],
        }

    server.run(transport="stdio")


if __name__ == "__main__":
    main()

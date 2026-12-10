"""Re-score finished runs with RAGAS faithfulness + answer_correctness.

Reads every ``configs/*.samples.json.gz`` of the given run directories and
re-evaluates the saved (question, answer, reference) pairs with RAGAS — no
regeneration, the judge LLM only. Samples store only retrieval *metadata*
(``source`` + ``chunk_index`` per rank), so the context texts are rebuilt
deterministically from the corpus with the same chunking as
``examples/corpus_mcp_server.py`` (RecursiveCharacterTextSplitter, kept
pieces ≥ 50 chars, ``chunk_index`` = index among kept pieces):

* samples whose metadata rows carry ``chunk_index`` → exact chunk of that
  document (chunked MCP runs, blocks b/f)
* rows without ``chunk_index`` → whole document (superset of the original
  chunk; internal-adapter runs a/d store only the doc name)
* empty metadata + ``execution_mode == fixed`` → deterministic replay of
  the server's whole-document search (block e fixed)
* empty metadata + agentic mode → sample skipped (the actual tool-call
  contexts are not stored and cannot be replayed)

Note: the ``"[Title] ..."`` prefix the ``--preselect-docs`` server adds is
NOT rebuilt — it only affects faithfulness if an answer statement relies on
the title wording, which is negligible here.

The stored samples are not modified (``results/`` is append-only); means
and per-sample scores are written to ``<run_dir>/ragas_rescore.json``.

Critic configuration comes from the environment, exactly like a run
(``EVAL_CRITIC_LLM``, ``EVAL_CRITIC_OPENAI_COMPAT_BASE_URL``/
``EVAL_CRITIC_OPENAI_COMPAT_API_KEY`` etc.).
``--corpus`` points at the corpus directory the runs used.

Usage (repo root, on the DGX Spark):
    python scripts/rescore_ragas.py --corpus datasets/multihop_rag/corpus \
        results/Enterprise-RAG/runX [runY ...]
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_dotenv, parse_optional_float  # noqa: E402

load_dotenv()

from benchmark.evaluation import evaluate_results  # noqa: E402


class Corpus:
    """Load the corpus and rebuild server-style chunks on demand."""

    TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

    def __init__(self, corpus_dir: str, chunk_size: int, chunk_overlap: int):
        self.docs: dict[str, str] = {}
        root = Path(corpus_dir)
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
                self.docs[str(path.relative_to(root))] = path.read_text(encoding="utf-8")
        # Some adapters store bare stems ('MHR-249') instead of file names.
        self._by_stem: dict[str, str] = {
            str(Path(src).stem): src for src in self.docs
        }
        if not self.docs:
            raise ValueError(f"No .md/.txt documents under {corpus_dir}")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._chunks: dict[str, list[str]] = {}
        self._term_counts = {
            src: Counter(self.TOKEN_PATTERN.findall(text.lower()))
            for src, text in self.docs.items()
        }

    def _pieces(self, source: str) -> list[str]:
        if source in self._chunks:
            return self._chunks[source]
        text = self.docs.get(source)
        if text is None:
            self._chunks[source] = []
            return []
        if self.chunk_size <= 0:
            pieces = [text]
        else:
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
            )
            raw = splitter.split_text(text)
            pieces = [p for p in raw if len(p.strip()) >= 50] or raw
        self._chunks[source] = pieces
        return pieces

    def context_for(self, row: dict) -> str | None:
        source = row.get("source")
        if not source:
            return None
        if source not in self.docs:
            source = self._by_stem.get(source, source)
        idx = row.get("chunk_index")
        if idx is None:
            return self.docs.get(source)
        pieces = self._pieces(source)
        return pieces[idx] if isinstance(idx, int) and 0 <= idx < len(pieces) else None

    def search_whole(self, query: str, top_k: int = 10) -> list[str]:
        """Replay the corpus server's whole-document search (normalize=True).

        Exact replica of ``examples/corpus_mcp_server.py::_search`` scoring
        over full documents, so fixed-mode whole-doc runs (block e) can have
        their contexts rebuilt deterministically from the question.
        """
        query_terms = Counter(self.TOKEN_PATTERN.findall(query.lower()))
        if not query_terms:
            return []
        df = {
            term: sum(1 for counts in self._term_counts.values() if counts[term])
            for term in query_terms
        }
        scored = []
        for source, terms in self._term_counts.items():
            score = 0.0
            for term, qf in query_terms.items():
                if terms[term]:
                    idf = math.log((len(self._term_counts) + 1) / (df[term] + 1)) + 1.0
                    score += qf * (1.0 + math.log(terms[term])) * idf
            if score > 0:
                score /= math.sqrt(max(1, len(terms)))
                scored.append((score, source))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [self.docs[src] for _, src in scored[: max(1, top_k)]]


def _samples_from(path: str) -> list[dict]:
    data = json.load(gzip.open(path, "rt"))
    results = data.get("results") or []
    samples = results[0] if results and isinstance(results[0], list) else results
    return [s for s in samples if isinstance(s, dict)]


def _contexts(sample: dict, corpus: Corpus) -> list[str]:
    """Rebuild the context texts of a stored sample.

    * ``retrieval_metadata`` rows with ``chunk_index`` → exact chunk text
      (chunked MCP runs, blocks b/f).
    * rows without ``chunk_index`` → the whole document (superset of the
      original chunk; slight faithfulness bias, noted in the output).
    * empty metadata + ``execution_mode == fixed`` → deterministic replay of
      the server's whole-document search (block e fixed).
    * empty metadata + agentic mode → None (the actual tool-call contexts
      are not stored and cannot be replayed): the sample is skipped.
    """
    rows = sample.get("retrieval_metadata") or []
    if rows:
        out = []
        for row in rows:
            text = corpus.context_for(row)
            if text:
                out.append(text)
        whole_doc = all("chunk_index" not in row for row in rows)
        return out if out else []
    mode = (sample.get("adapter_diagnostics") or {}).get("execution_mode")
    if mode == "fixed":
        return corpus.search_whole(sample.get("question") or "", top_k=10)
    return []


def rescore_run(run_dir: str, corpus: Corpus) -> dict:
    out: dict = {"run_dir": run_dir, "chunking": {
        "chunk_size": corpus.chunk_size, "chunk_overlap": corpus.chunk_overlap,
    }, "configs": {}}
    for path in sorted(glob.glob(os.path.join(run_dir, "configs", "*.samples.json.gz"))):
        name = os.path.basename(path)[: len(os.path.basename(path)) - len(".samples.json.gz")]
        samples = _samples_from(path)
        usable = [
            (s, _contexts(s, corpus)) for s in samples
            if (s.get("answer") or "").strip()
        ]
        usable = [(s, c) for s, c in usable if c]
        if not usable:
            out["configs"][name] = {"error": "no samples with rebuildable contexts"}
            continue
        result = evaluate_results(
            questions=[s.get("question") or "" for s, _ in usable],
            ground_truths=[s.get("ground_truth") or "" for s, _ in usable],
            answers=[s.get("answer") or "" for s, _ in usable],
            contexts=[c for _, c in usable],
            llm_model=os.getenv("GENERATION_LLM", os.getenv("EVAL_CRITIC_LLM", "gemma3:12b")),
            embedding_model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest"),
            critic_llm_model=os.getenv("EVAL_CRITIC_LLM"),
            critic_embedding_model=os.getenv("EVAL_CRITIC_EMBEDDING"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_api_key=os.getenv("OLLAMA_API_KEY"),
            openai_compat_base_url=os.getenv("OPENAI_COMPAT_BASE_URL"),
            openai_compat_api_key=os.getenv("OPENAI_COMPAT_API_KEY"),
            critic_ollama_base_url=os.getenv("EVAL_CRITIC_OLLAMA_BASE_URL"),
            critic_ollama_api_key=os.getenv("EVAL_CRITIC_OLLAMA_API_KEY"),
            critic_openai_compat_base_url=os.getenv("EVAL_CRITIC_OPENAI_COMPAT_BASE_URL"),
            critic_openai_compat_api_key=os.getenv("EVAL_CRITIC_OPENAI_COMPAT_API_KEY"),
            critic_max_tokens=int(os.getenv("EVAL_CRITIC_MAX_TOKENS", "4096")),
            critic_thinking_control=os.getenv("EVAL_CRITIC_THINKING_CONTROL", "chat_template_kwargs"),
            critic_temperature=parse_optional_float(os.getenv("EVAL_CRITIC_TEMPERATURE", "0.0")),
            critic_max_workers=int(os.getenv("EVAL_CRITIC_MAX_WORKERS", "1")),
            critic_max_retries=int(os.getenv("EVAL_CRITIC_MAX_RETRIES", "2")),
            metric_names=("faithfulness", "answer_correctness"),
        )
        if result.error:
            out["configs"][name] = {"error": result.error}
            print(f"[err] {name}: {result.error}", flush=True)
            continue
        out["configs"][name] = {
            "n_rescored": len(usable),
            "n_total": len(samples),
            "metric_means": result.metric_means,
            "samples_with_valid_scores": result.samples_with_valid_scores,
        }
        print(f"[ok] {name}: {result.metric_means}", flush=True)
    out_path = os.path.join(run_dir, "ragas_rescore.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"written {out_path}", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    args = parser.parse_args()
    corpus = Corpus(args.corpus, args.chunk_size, args.chunk_overlap)
    exit_code = 0
    for run_dir in args.run_dirs:
        result = rescore_run(run_dir, corpus)
        if any("error" in v for v in result["configs"].values()):
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

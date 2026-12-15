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
and per-sample scores are written to ``<run_dir>/ragas_rescore.json``
(``--out-name`` to change it). Each sample is classified as ``answered``,
``refusal`` (short "insufficient information"-style answer), ``empty``
(not judged) or ``no_context`` (not judged). Besides the raw means over all
judged samples, ``metric_means_answered`` gives the means over answered
samples only, ``refusals`` splits refusals into correct ones (ground truth is
"Insufficient information") and unnecessary ones, and ``judge_errors``
counts judged samples without a score: real critic failures and refusals the
critic extracts no checkable claim from (split per answer category in
``judge_errors_by_category``). Report answered-only faithfulness together with
the refusal rate: the answered subset alone is a biased
(easier) selection of questions.

``--configs a,b`` restricts the rescore to configs whose name contains one of
the substrings. The output is written after every config and configs already
in it are skipped, so an interrupted rescore resumes where it stopped.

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

from benchmark.answer_match import states_refusal  # noqa: E402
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
    * empty metadata + agentic mode → [] (the actual tool-call contexts
      are not stored and cannot be replayed): the sample is skipped.
    """
    rows = sample.get("retrieval_metadata") or []
    if rows:
        out = []
        for row in rows:
            text = corpus.context_for(row)
            if text:
                out.append(text)
        return out
    mode = (sample.get("adapter_diagnostics") or {}).get("execution_mode")
    if mode == "fixed":
        return corpus.search_whole(sample.get("question") or "", top_k=10)
    return []


METRICS = ("faithfulness", "answer_correctness")
# A pure refusal is short; a long answer that only carries a "the context does
# not mention X" caveat still makes checkable claims and counts as answered.
REFUSAL_MAX_WORDS = 30


def classify_answer(answer: str | None) -> str:
    """Return ``empty``, ``refusal`` or ``answered`` for a stored answer."""
    text = (answer or "").strip()
    if not text:
        return "empty"
    if states_refusal(text) and len(text.split()) <= REFUSAL_MAX_WORDS:
        return "refusal"
    return "answered"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _summarise(per_sample: list[dict]) -> dict:
    """Answered-only means, judge errors and refusal split from per-sample rows."""
    categories = {"answered": 0, "refusal": 0, "empty": 0, "no_context": 0}
    for row in per_sample:
        categories[row["category"]] += 1
    scored = [row for row in per_sample if row["scores"] is not None]
    answered = [row for row in scored if row["category"] == "answered"]
    means_answered, valid_answered, judge_errors, errors_by_cat = {}, {}, {}, {}
    for metric in METRICS:
        values = [row["scores"][metric] for row in answered
                  if row["scores"].get(metric) is not None]
        mean = _mean(values)
        if mean is not None:
            means_answered[metric] = mean
        valid_answered[metric] = len(values)
        missing = [row for row in scored if row["scores"].get(metric) is None]
        judge_errors[metric] = len(missing)
        errors_by_cat[metric] = {
            cat: sum(1 for row in missing if row["category"] == cat)
            for cat in ("answered", "refusal")
        }
    refusal_rows = [row for row in per_sample if row["category"] == "refusal"]
    on_insufficient = sum(1 for row in refusal_rows if row["ground_truth_insufficient"])
    return {
        "answer_categories": categories,
        "refusals": {
            "total": len(refusal_rows),
            "on_insufficient_ground_truth": on_insufficient,
            "unnecessary": len(refusal_rows) - on_insufficient,
        },
        "metric_means_answered": means_answered,
        "samples_with_valid_scores_answered": valid_answered,
        "judge_errors": judge_errors,
        "judge_errors_by_category": errors_by_cat,
    }


def _load_existing(out_path: str) -> dict | None:
    if not os.path.exists(out_path):
        return None
    with open(out_path, encoding="utf-8") as fh:
        return json.load(fh)


def _write(out: dict, out_path: str) -> None:
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    os.replace(tmp_path, out_path)


def rescore_run(
    run_dir: str,
    corpus: Corpus,
    *,
    evaluate=None,
    config_filter: tuple[str, ...] | None = None,
    out_name: str = "ragas_rescore.json",
) -> dict:
    """Rescore every config of ``run_dir`` and write ``<run_dir>/<out_name>``.

    ``config_filter``: only configs whose name contains one of the substrings.
    The output is rewritten after each config, and configs already present in
    an existing output file are skipped, so an interrupted run resumes.
    """
    evaluate = evaluate or evaluate_results
    out_path = os.path.join(run_dir, out_name)
    out: dict = _load_existing(out_path) or {"run_dir": run_dir, "chunking": {
        "chunk_size": corpus.chunk_size, "chunk_overlap": corpus.chunk_overlap,
    }, "configs": {}}
    for path in sorted(glob.glob(os.path.join(run_dir, "configs", "*.samples.json.gz"))):
        name = os.path.basename(path)[: len(os.path.basename(path)) - len(".samples.json.gz")]
        if config_filter and not any(part in name for part in config_filter):
            continue
        if name in out["configs"] and "error" not in out["configs"][name]:
            print(f"[skip] {name}: already in {out_path}", flush=True)
            continue
        samples = _samples_from(path)
        per_sample: list[dict] = []
        usable: list[tuple[dict, list[str], dict]] = []
        for index, sample in enumerate(samples):
            category = classify_answer(sample.get("answer"))
            row = {
                "index": index,
                "question": sample.get("question"),
                "category": category,
                "ground_truth_insufficient": "insufficient information"
                in (sample.get("ground_truth") or "").lower(),
                "scores": None,
            }
            per_sample.append(row)
            if category == "empty":
                continue
            contexts = _contexts(sample, corpus)
            if not contexts:
                row["category"] = "no_context"
                continue
            usable.append((sample, contexts, row))
        if not usable:
            out["configs"][name] = {"error": "no samples with rebuildable contexts"}
            _write(out, out_path)
            continue
        result = evaluate(
            questions=[s.get("question") or "" for s, _, _ in usable],
            ground_truths=[s.get("ground_truth") or "" for s, _, _ in usable],
            answers=[s.get("answer") or "" for s, _, _ in usable],
            contexts=[c for _, c, _ in usable],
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
            metric_names=METRICS,
        )
        if result.error:
            out["configs"][name] = {"error": result.error}
            print(f"[err] {name}: {result.error}", flush=True)
            _write(out, out_path)
            continue
        if len(result.per_sample_scores) != len(usable):
            out["configs"][name] = {"error": (
                f"critic returned {len(result.per_sample_scores)} scores "
                f"for {len(usable)} samples"
            )}
            _write(out, out_path)
            continue
        for (_, _, row), scores in zip(usable, result.per_sample_scores):
            row["scores"] = {metric: scores.get(metric) for metric in METRICS}
        out["configs"][name] = {
            "n_rescored": len(usable),
            "n_total": len(samples),
            "metric_means": result.metric_means,
            "samples_with_valid_scores": result.samples_with_valid_scores,
            **_summarise(per_sample),
            "per_sample": per_sample,
        }
        print(f"[ok] {name}: raw {result.metric_means} answered "
              f"{out['configs'][name]['metric_means_answered']}", flush=True)
        _write(out, out_path)
    _write(out, out_path)
    print(f"written {out_path}", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument(
        "--configs", default="",
        help="comma-separated substrings; only matching config names are rescored",
    )
    parser.add_argument(
        "--out-name", default="ragas_rescore.json",
        help="output file name inside each run dir (existing configs are skipped)",
    )
    args = parser.parse_args()
    corpus = Corpus(args.corpus, args.chunk_size, args.chunk_overlap)
    config_filter = tuple(p.strip() for p in args.configs.split(",") if p.strip()) or None
    exit_code = 0
    for run_dir in args.run_dirs:
        result = rescore_run(
            run_dir, corpus, config_filter=config_filter, out_name=args.out_name,
        )
        if any("error" in v for v in result["configs"].values()):
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

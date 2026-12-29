"""Re-score finished runs with RAGAS faithfulness + answer_correctness.

Reads every ``configs/*.samples.json.gz`` of the given run directories and
re-evaluates the saved (question, answer, reference) pairs with RAGAS — no
regeneration, the judge LLM only.

Runs that stored their context texts (the ``contexts`` table of the samples
file, e.g. every internal-pipeline run) are judged on exactly those; they need
no ``--corpus``, and the chunk settings have no effect on them. A sample
without contexts in such a run retrieved nothing and is not judged.

Other runs store only retrieval *metadata* (``source`` + ``chunk_index`` per
rank), so the context texts are rebuilt deterministically from ``--corpus``
with the same chunking as ``examples/corpus_mcp_server.py``
(RecursiveCharacterTextSplitter, kept pieces ≥ 50 chars, ``chunk_index`` =
index among kept pieces):

* samples whose metadata rows carry ``chunk_index`` → exact chunk of that
  document (chunked MCP runs, blocks b/f)
* rows without ``chunk_index`` → whole document (superset of the original
  chunk; for runs that store only the doc name)
* empty metadata + ``execution_mode == fixed`` → deterministic replay of
  the server's whole-document search (block e fixed)
* empty metadata + agentic mode → sample skipped (the actual tool-call
  contexts are not stored and cannot be replayed)

Note: the ``"[Title] ..."`` prefix the ``--preselect-docs`` server adds is
NOT rebuilt — it only affects faithfulness if an answer statement relies on
the title wording, which is negligible here.

``contexts`` in each output entry records which of the two was used
(``source``: ``stored`` or ``rebuilt``, the latter with its chunking).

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
the substrings. The output is written after every config, so an interrupted
rescore resumes where it stopped.

Rerunning on a config that is already in the output judges only the scores that
are still missing (critic failures, rows whose context can be rebuilt now);
recorded scores are never judged again or replaced. The retry is refused, and
the entry left as it is, when the recorded judge or the chunking of rebuilt
contexts differs from the current one or the rows belong to other samples (exit
code 1). A retry uses the context source of the recorded scores. Entries written
before per-sample rows existed cannot be completed and are left alone; use
``--out-name`` to rescore such a run into a new file.

``--interleave`` judges all given run dirs in one mixed queue (by sample
index, runs in random order within an index, ``--batch-size`` samples at a
time). Use it for runs that will be compared: a judge level that moves over
hours then hits all of them alike. Put copies of the runs' ``configs/`` into a
new directory when they already have a rescore. A rerun judges only the missing
scores.

Critic configuration comes from the environment, exactly like a run
(``EVAL_CRITIC_LLM``, ``EVAL_CRITIC_OPENAI_COMPAT_BASE_URL``/
``EVAL_CRITIC_OPENAI_COMPAT_API_KEY`` etc.).
``--corpus`` points at the corpus directory the runs used (only for runs
without stored contexts).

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
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_dotenv, parse_optional_float  # noqa: E402

load_dotenv()

from benchmark.answer_match import classify_answer, ground_truth_insufficient  # noqa: E402
from benchmark.evaluation import evaluate_results  # noqa: E402
from benchmark.regression.rescore import row_matches_sample  # noqa: E402
from benchmark.reporting.exports import inline_sample_contexts  # noqa: E402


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


def _sample_files(run_dir: str, config_filter: tuple[str, ...] | None):
    """(config name, samples file) of every config of ``run_dir`` the filter keeps."""
    suffix = ".samples.json.gz"
    for path in sorted(glob.glob(os.path.join(run_dir, "configs", f"*{suffix}"))):
        name = os.path.basename(path)[: -len(suffix)]
        if not config_filter or any(part in name for part in config_filter):
            yield name, path


def _samples_from(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    results = data.get("results") or []
    samples = results[0] if results and isinstance(results[0], list) else results
    samples = [s for s in samples if isinstance(s, dict)]
    inline_sample_contexts(samples, data.get("contexts") or [])
    return samples


def _stored_contexts(samples: list[dict]) -> bool:
    """Whether the run stored its context texts (decided per run, not per sample)."""
    return any(s.get("contexts") for s in samples)


def _context_record(stored: bool, corpus: Corpus | None) -> dict:
    """What the output records about the contexts the judge saw."""
    if stored:
        return {"source": "stored"}
    chunking = {"chunk_size": corpus.chunk_size, "chunk_overlap": corpus.chunk_overlap} if corpus else {}
    return {"source": "rebuilt", **chunking}


def _contexts(sample: dict, corpus: Corpus | None, stored: bool) -> list[str]:
    """Context texts the answer of ``sample`` was generated from.

    With ``stored`` these are the texts the run saved, unchanged. Otherwise
    they are rebuilt from the corpus:

    * ``retrieval_metadata`` rows with ``chunk_index`` → exact chunk text
      (chunked MCP runs, blocks b/f).
    * rows without ``chunk_index`` → the whole document (superset of the
      original chunk; slight faithfulness bias, noted in the output).
    * empty metadata + ``execution_mode == fixed`` → deterministic replay of
      the server's whole-document search (block e fixed).
    * empty metadata + agentic mode → [] (the actual tool-call contexts
      are not stored and cannot be replayed): the sample is skipped.
    """
    if stored:
        return list(sample.get("contexts") or [])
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


class RetryError(RuntimeError):
    """Some configs already in the output could not be completed."""


def _current_evaluator() -> dict[str, str]:
    return {
        "eval_critic_llm": os.getenv("EVAL_CRITIC_LLM")
        or os.getenv("GENERATION_LLM", "gemma3:12b"),
        "eval_critic_embedding": os.getenv("EVAL_CRITIC_EMBEDDING")
        or os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest"),
    }


def _judge(evaluate, usable: list[tuple[dict, list[str], dict]], metrics: tuple[str, ...]):
    """Score ``usable`` (sample, contexts, row) with the critic from the environment."""
    return evaluate(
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
        metric_names=metrics,
    )


def _judge_error(result, expected: int) -> str | None:
    if result.error:
        return result.error
    if len(result.per_sample_scores) != expected:
        return f"critic returned {len(result.per_sample_scores)} scores for {expected} samples"
    return None


def _new_row(index: int, sample: dict) -> dict:
    return {
        "index": index,
        "question": sample.get("question"),
        "reference": sample.get("ground_truth"),
        "category": classify_answer(sample.get("answer")),
        "ground_truth_insufficient": ground_truth_insufficient(sample),
        "scores": None,
    }


def _take_scores(usable: list[tuple[dict, list[str], dict]], metrics: tuple[str, ...], result) -> None:
    """Add the valid scores of one judge call to the rows; recorded ones stay."""
    for (sample, _, row), scores in zip(usable, result.per_sample_scores):
        if row["category"] == "no_context":  # its context could be rebuilt this time
            row["category"] = classify_answer(sample.get("answer"))
        new = {m: scores[m] for m in metrics if scores.get(m) is not None}
        row["scores"] = {**dict.fromkeys(METRICS), **(row["scores"] or {}), **new}


def _entry(per_sample: list[dict], evaluator: dict[str, str]) -> dict:
    """Output entry of one config, with all aggregates derived from its rows."""
    scored = [row["scores"] for row in per_sample if row["scores"] is not None]
    values = {m: [s[m] for s in scored if s.get(m) is not None] for m in METRICS}
    return {
        "n_rescored": len(scored),
        "n_total": len(per_sample),
        "metric_means": {m: _mean(v) for m, v in values.items() if v},
        "samples_with_valid_scores": {m: len(v) for m, v in values.items() if v},
        # benchmark.regression compare refuses runs rescored by different judges.
        "evaluator": evaluator,
        **_summarise(per_sample),
        "per_sample": per_sample,
    }


def _missing_metrics(row: dict) -> tuple[str, ...]:
    if row["category"] == "empty":
        return ()
    return tuple(m for m in METRICS if (row["scores"] or {}).get(m) is None)


def _retry_missing(
    entry: dict, samples: list[dict], corpus: Corpus | None, evaluate
) -> tuple[dict, list[str]]:
    """Judge the scores ``entry`` still misses; return the new entry and problems.

    Each row is judged only for the metrics it misses, and only valid scores
    are taken over, so a recorded score never changes. The contexts come from
    the source the recorded scores were judged on (``entry["contexts"]``), also
    when the run stored its own, so one entry never mixes both. ``entry``
    itself is not modified.
    """
    rows = {row["index"]: {**row} for row in entry["per_sample"]}
    for index, row in rows.items():
        if not 0 <= index < len(samples) or not row_matches_sample(row, samples[index]):
            return entry, [f"row {index} does not match the samples of the run"]
    per_sample = [rows.get(i) or _new_row(i, sample) for i, sample in enumerate(samples)]
    stored = entry["contexts"]["source"] == "stored"
    if not stored and corpus is None:
        if any(_missing_metrics(row) for row in per_sample):
            return entry, ["scored on rebuilt contexts; pass --corpus to retry the missing scores"]
        return entry, []
    groups: dict[tuple[str, ...], list[tuple[dict, list[str], dict]]] = {}
    for sample, row in zip(samples, per_sample):
        if metrics := _missing_metrics(row):
            if contexts := _contexts(sample, corpus, stored):
                groups.setdefault(metrics, []).append((sample, contexts, row))
            else:
                row["category"] = "no_context"
    if not groups:
        return entry, []

    evaluator = _current_evaluator()
    if entry.get("evaluator") != evaluator:
        recorded = entry.get("evaluator")
        return entry, [f"scored by judge {recorded}, current judge is {evaluator}; not mixing judges"]
    current = _context_record(stored, corpus)
    if entry["contexts"] != current:
        return entry, [f"scored with chunking {entry['contexts']}, current chunking is {current}"]

    problems = []
    for metrics, usable in groups.items():
        result = _judge(evaluate, usable, metrics)
        if error := _judge_error(result, len(usable)):
            problems.append(error)
            continue
        _take_scores(usable, metrics, result)
    return {**entry, **_entry(per_sample, evaluator)}, problems


def rescore_interleaved(
    run_dirs: list[str],
    corpus: Corpus | None,
    *,
    evaluate=None,
    config_filter: tuple[str, ...] | None = None,
    out_name: str = "ragas_rescore.json",
    batch_size: int = 100,
    seed: int = 0,
) -> None:
    """Rescore several runs in one mixed queue and write each ``<run_dir>/<out_name>``.

    A judge whose level moves over hours would otherwise shift one run against
    the next. Here the samples are queued by sample index, runs in random order
    within each index, and judged in batches of ``batch_size``, so every run
    meets the same judge level. The outputs are rewritten after each batch and a
    rerun judges only the scores still missing. Raises :class:`RetryError`
    after all batches when some scores could not be judged or merged.
    """
    evaluate = evaluate or evaluate_results
    evaluator = _current_evaluator()
    rng = random.Random(seed)
    outputs: dict[str, dict] = {}
    units: list[tuple[str, str, list[dict], dict]] = []  # out_path, config, rows, context record
    queue: list[tuple[int, float, int, dict, list[str], dict]] = []
    problems: list[str] = []
    for run_dir in run_dirs:
        out_path = os.path.join(run_dir, out_name)
        out = outputs[out_path] = _load_existing(out_path) or {"run_dir": run_dir, "configs": {}}
        for name, path in _sample_files(run_dir, config_filter):
            samples = _samples_from(path)
            existing = out["configs"].get(name)
            if existing is not None and "error" not in existing:
                if not existing.get("per_sample"):
                    problems.append(f"{out_path} {name}: no per-sample rows, cannot be completed")
                    continue
                if existing.get("evaluator") != evaluator:
                    problems.append(f"{out_path} {name}: scored by judge {existing.get('evaluator')}, "
                                    f"current judge is {evaluator}; not mixing judges")
                    continue
            stored = _stored_contexts(samples)
            if not stored and corpus is None:
                problems.append(f"{out_path} {name}: run stored no contexts; pass --corpus to rebuild them")
                continue
            record = _context_record(stored, corpus)
            rows = {}
            if existing is not None and "error" not in existing:
                if existing.get("contexts") != record:
                    problems.append(f"{out_path} {name}: scored with contexts {existing.get('contexts')}, "
                                    f"current is {record}")
                    continue
                rows = {row["index"]: {**row} for row in existing["per_sample"]}
                if any(not 0 <= i < len(samples) or not row_matches_sample(row, samples[i])
                       for i, row in rows.items()):
                    problems.append(f"{out_path} {name}: rows do not match the samples of the run")
                    continue
            per_sample = [rows.get(i) or _new_row(i, sample) for i, sample in enumerate(samples)]
            unit = len(units)
            units.append((out_path, name, per_sample, record))
            for sample, row in zip(samples, per_sample):
                if not _missing_metrics(row):
                    continue
                if contexts := _contexts(sample, corpus, stored):
                    queue.append((row["index"], rng.random(), unit, sample, contexts, row))
                else:
                    row["category"] = "no_context"
    queue.sort(key=lambda item: item[:3])

    def persist() -> None:
        for out_path, name, per_sample, record in units:
            outputs[out_path]["configs"][name] = {**_entry(per_sample, evaluator), "contexts": record}
        for out_path, out in outputs.items():
            _write(out, out_path)

    persist()  # also records runs that have nothing to judge
    for start in range(0, len(queue), batch_size):
        groups: dict[tuple[str, ...], list[tuple[dict, list[str], dict]]] = {}
        for _, _, _, sample, contexts, row in queue[start:start + batch_size]:
            groups.setdefault(_missing_metrics(row), []).append((sample, contexts, row))
        for metrics, usable in groups.items():
            result = _judge(evaluate, usable, metrics)
            if error := _judge_error(result, len(usable)):
                problems.append(f"batch at {start}: {error}")
                continue
            _take_scores(usable, metrics, result)
        persist()
        print(f"[batch] {min(start + batch_size, len(queue))}/{len(queue)} samples judged", flush=True)

    if problems:
        raise RetryError("not completed: " + "; ".join(problems))


def rescore_run(
    run_dir: str,
    corpus: Corpus | None,
    *,
    evaluate=None,
    config_filter: tuple[str, ...] | None = None,
    out_name: str = "ragas_rescore.json",
) -> dict:
    """Rescore every config of ``run_dir`` and write ``<run_dir>/<out_name>``.

    ``corpus`` is only needed for configs without stored contexts.
    ``config_filter``: only configs whose name contains one of the substrings.
    The output is rewritten after each config. Configs already in it are only
    completed (see :func:`_retry_missing`), so an interrupted run resumes.
    Raises :class:`RetryError` after all configs are processed when an existing
    entry could not be completed; its recorded scores are kept.
    """
    evaluate = evaluate or evaluate_results
    out_path = os.path.join(run_dir, out_name)
    out: dict = _load_existing(out_path) or {"run_dir": run_dir, "configs": {}}
    problems: list[str] = []
    for name, path in _sample_files(run_dir, config_filter):
        existing = out["configs"].get(name)
        if existing is not None and "error" not in existing:
            if not existing.get("per_sample"):
                print(f"[skip] {name}: {out_path} has no per-sample rows for it, missing scores "
                      "cannot be retried; use --out-name to rescore into a new file", flush=True)
                continue
            samples = _samples_from(path)
            if "contexts" not in existing:
                # Written before the source was recorded: always rebuilt, with
                # the chunking noted once for the whole file.
                existing = {**existing, "contexts": {"source": "rebuilt", **(out.get("chunking") or {})}}
            if existing["contexts"]["source"] == "rebuilt" and _stored_contexts(samples):
                print(f"[note] {name}: recorded scores rest on rebuilt contexts although the run stored "
                      "its own; use --out-name to rescore on the stored ones", flush=True)
            entry, failed = _retry_missing(existing, samples, corpus, evaluate)
            problems += [f"{name}: {reason}" for reason in failed]
            if entry is existing:
                print(f"[skip] {name}: already in {out_path}", flush=True)
                continue
            out["configs"][name] = entry
            print(f"[retry] {name}: valid scores {existing.get('samples_with_valid_scores')} -> "
                  f"{entry['samples_with_valid_scores']}", flush=True)
            _write(out, out_path)
            continue
        samples = _samples_from(path)
        stored = _stored_contexts(samples)
        if not stored and corpus is None:
            error = "run stored no contexts; pass --corpus to rebuild them"
            out["configs"][name] = {"error": error}
            print(f"[err] {name}: {error}", flush=True)
            _write(out, out_path)
            continue
        per_sample: list[dict] = []
        usable: list[tuple[dict, list[str], dict]] = []
        for index, sample in enumerate(samples):
            row = _new_row(index, sample)
            per_sample.append(row)
            if row["category"] == "empty":
                continue
            contexts = _contexts(sample, corpus, stored)
            if not contexts:
                row["category"] = "no_context"
                continue
            usable.append((sample, contexts, row))
        if not usable:
            kind = "stored" if stored else "rebuildable"
            out["configs"][name] = {"error": f"no samples with {kind} contexts"}
            _write(out, out_path)
            continue
        result = _judge(evaluate, usable, METRICS)
        if error := _judge_error(result, len(usable)):
            out["configs"][name] = {"error": error}
            print(f"[err] {name}: {error}", flush=True)
            _write(out, out_path)
            continue
        for (_, _, row), scores in zip(usable, result.per_sample_scores):
            row["scores"] = {metric: scores.get(metric) for metric in METRICS}
        out["configs"][name] = {
            **_entry(per_sample, _current_evaluator()),
            "contexts": _context_record(stored, corpus),
        }
        print(f"[ok] {name} ({'stored' if stored else 'rebuilt'} contexts): raw {out['configs'][name]['metric_means']} answered "
              f"{out['configs'][name]['metric_means_answered']}", flush=True)
        _write(out, out_path)
    _write(out, out_path)
    print(f"written {out_path}", flush=True)
    if problems:
        raise RetryError(f"{out_path}: recorded scores kept, not completed: " + "; ".join(problems))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument(
        "--corpus", help="corpus directory; only needed for runs that did not store their contexts",
    )
    parser.add_argument("--chunk-size", type=int, default=512, help="chunking of rebuilt contexts")
    parser.add_argument("--chunk-overlap", type=int, default=64, help="chunking of rebuilt contexts")
    parser.add_argument(
        "--configs", default="",
        help="comma-separated substrings; only matching config names are rescored",
    )
    parser.add_argument(
        "--out-name", default="ragas_rescore.json",
        help="output file name inside each run dir (configs already in it are only completed)",
    )
    parser.add_argument(
        "--interleave", action="store_true",
        help="judge all run dirs in one mixed queue; use it for runs that will be compared",
    )
    parser.add_argument("--batch-size", type=int, default=100, help="samples per batch with --interleave")
    args = parser.parse_args()
    corpus = Corpus(args.corpus, args.chunk_size, args.chunk_overlap) if args.corpus else None
    config_filter = tuple(p.strip() for p in args.configs.split(",") if p.strip()) or None
    if args.interleave:
        try:
            rescore_interleaved(
                args.run_dirs, corpus, config_filter=config_filter,
                out_name=args.out_name, batch_size=args.batch_size,
            )
        except RetryError as exc:
            print(f"[err] {exc}", file=sys.stderr, flush=True)
            return 1
        return 0
    exit_code = 0
    for run_dir in args.run_dirs:
        try:
            result = rescore_run(
                run_dir, corpus, config_filter=config_filter, out_name=args.out_name,
            )
        except RetryError as exc:
            print(f"[err] {exc}", file=sys.stderr, flush=True)
            exit_code = 1
            continue
        if any("error" in v for v in result["configs"].values()):
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

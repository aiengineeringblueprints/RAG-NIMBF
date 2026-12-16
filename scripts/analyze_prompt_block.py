"""Per-template result table for a prompt-comparison run (MultiHop blocks g/h).

Reads every ``configs/*.samples.json.gz`` of a run directory with in-run RAGAS
scores and reports one row per prompt template:

* answer categories (``answered`` / ``refusal`` / ``empty``, classified with
  :func:`benchmark.answer_match.classify_answer`), refusals split into correct
  ones (ground truth "Insufficient information") and unnecessary ones,
* faithfulness and answer_correctness means over all valid scores and over
  answered samples only, with the valid-score counts,
* answer_correctness on answerable questions and on the "Insufficient
  information" subset, so a gain from answering unanswerable questions (or
  from the refusal phrase matching that ground truth) stays visible,
* median answer length in words (non-empty answers).

``deltas`` adds, for every pair of templates, the paired difference
(candidate - baseline) of each metric in ``DELTA_METRICS`` with a 95% paired
bootstrap confidence interval (resampling questions, matched by
``sample_id``; only questions both cells have a value for are paired).
``refusal_rate`` is a 0/1 refusal indicator over all questions,
``unnecessary_refusal_rate`` the same over answerable questions, and
``ac_answerable`` answer_correctness over answerable questions.

Answered-only means must be reported together with the refusal rate: the
answered subset alone is an easier selection of questions.

Usage (repo root, on the DGX Spark):
    python scripts/analyze_prompt_block.py results/Enterprise-RAG/<run_dir> \
        [--out <run_dir>/prompt_block_analysis.json]
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.answer_match import classify_answer, ground_truth_insufficient  # noqa: E402
from benchmark.regression.compare import Paired  # noqa: E402

METRICS = ("faithfulness", "answer_correctness")
DELTA_METRICS = ("faithfulness", "answer_correctness", "ac_answerable",
                 "refusal_rate", "unnecessary_refusal_rate")
SAMPLES_SUFFIX = ".samples.json.gz"
N_BOOT = 10_000
SEED = 0


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _score(sample: dict, metric: str) -> float | None:
    value = (sample.get("ragas_scores") or {}).get(metric)
    return None if value is None else float(value)


def load_cells(run_dir: Path) -> dict[str, list[dict]]:
    """Return the stored samples of each config, keyed by prompt template."""
    cells: dict[str, list[dict]] = {}
    for path in sorted((Path(run_dir) / "configs").glob(f"*{SAMPLES_SUFFIX}")):
        stem = path.name.removesuffix(SAMPLES_SUFFIX)
        summary_path = path.with_name(f"{stem}.json")
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        template = next((r.get("prompt_template") for r in summary.get("results") or []
                         if isinstance(r, dict) and r.get("prompt_template")), stem)
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            results = json.load(fh).get("results") or []
        samples = results[0] if results and isinstance(results[0], list) else results
        cells[template] = [s for s in samples if isinstance(s, dict)]
    return cells


def summarise_cell(samples: list[dict]) -> dict:
    """Table row for one template (see module docstring)."""
    categories = [classify_answer(s.get("answer")) for s in samples]
    insufficient = [ground_truth_insufficient(s) for s in samples]
    refusals = [i for i, cat in enumerate(categories) if cat == "refusal"]
    correct = sum(1 for i in refusals if insufficient[i])
    row: dict = {
        "n": len(samples),
        "answered": categories.count("answered"),
        "empty": categories.count("empty"),
        "refusals": {"total": len(refusals), "correct": correct,
                     "unnecessary": len(refusals) - correct},
        "n_insufficient": sum(insufficient),
    }
    for metric in METRICS:
        scored = [(cat, _score(s, metric)) for s, cat in zip(samples, categories)]
        valid = [v for _, v in scored if v is not None]
        answered = [v for cat, v in scored if v is not None and cat == "answered"]
        row[metric] = {"all": _mean(valid), "answered": _mean(answered),
                       "valid_all": len(valid), "valid_answered": len(answered)}
    # split by ground truth: a gain from answering unanswerable questions shows here
    for prefix, metric in (("ac", "answer_correctness"), ("faith", "faithfulness")):
        scores = [_score(s, metric) for s in samples]
        row[f"{prefix}_answerable"] = _mean([v for v, ins in zip(scores, insufficient)
                                             if v is not None and not ins])
        row[f"{prefix}_insufficient"] = _mean([v for v, ins in zip(scores, insufficient)
                                               if v is not None and ins])
    words = [len(s["answer"].split()) for s, cat in zip(samples, categories) if cat != "empty"]
    row["median_answer_words"] = statistics.median(words) if words else None
    return row


def summarise_cells(cells: dict[str, list[dict]]) -> dict[str, dict]:
    """One table row per prompt template."""
    return {template: summarise_cell(samples) for template, samples in cells.items()}


def summarise_run(run_dir: Path) -> dict[str, dict]:
    """One table row per prompt template of ``run_dir``."""
    return summarise_cells(load_cells(run_dir))


def _sample_key(sample: dict) -> str:
    return str(sample.get("sample_id") or sample.get("question"))


def _delta_value(sample: dict, metric: str) -> float | None:
    """Per-question value of a ``DELTA_METRICS`` entry (None = not defined)."""
    insufficient = ground_truth_insufficient(sample)
    refused = classify_answer(sample.get("answer")) == "refusal"
    if metric == "refusal_rate":
        return float(refused)
    if metric == "unnecessary_refusal_rate":
        return None if insufficient else float(refused)
    if metric == "ac_answerable":
        return None if insufficient else _score(sample, "answer_correctness")
    return _score(sample, metric)


def pairwise_deltas(cells: dict[str, list[dict]], n_boot: int = N_BOOT,
                    seed: int = SEED) -> list[dict]:
    """Paired candidate - baseline deltas with bootstrap CIs for every template pair."""
    deltas = []
    for baseline, candidate in combinations(cells, 2):
        by_key = {_sample_key(s): s for s in cells[candidate]}
        for metric in DELTA_METRICS:
            triples = []
            for sample in cells[baseline]:
                key = _sample_key(sample)
                other = by_key.get(key)
                if other is None:
                    continue
                base, cand = _delta_value(sample, metric), _delta_value(other, metric)
                if base is not None and cand is not None:
                    triples.append((base, cand, key))
            entry = {"baseline": baseline, "candidate": candidate, "metric": metric,
                     "n": len(triples), "mean_delta": None, "ci95": None}
            if triples:
                paired = Paired.from_triples(triples)
                entry["mean_delta"] = float(paired.diffs.mean())
                entry["ci95"] = list(paired.bootstrap_ci(n_boot, seed))
            deltas.append(entry)
    return deltas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, help="write the JSON result here")
    args = parser.parse_args()

    cells = load_cells(args.run_dir)
    result = {
        "run_dir": str(args.run_dir),
        "cells": summarise_cells(cells),
        "deltas": pairwise_deltas(cells),
    }
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

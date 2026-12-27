"""Merge a RAGAS rescore sidecar into a run's per-sample results.

``scripts/rescore_ragas.py`` judges a finished run afterwards and writes
``<run_dir>/ragas_rescore.json`` (``results/`` stays append-only). Its
``configs[<config>].per_sample`` rows carry the sample ``index`` in the
config's ``*.samples.json.gz``, the question, the reference answer and the
RAGAS ``scores``; ``configs[<config>].evaluator`` records the judge.

Rows are joined by index (the sidecar was computed from that very samples
file) and checked against the sample key, question + reference answer; a
mismatch means the sidecar belongs to another run and raises.

Each metric is merged into ``ragas_scores`` on its own, and only when the
sidecar scores at least 95 % of the run's judgeable samples
(``metrics.MIN_RAGAS_COVERAGE``). Judgeable is every non-empty answer, so a
missing row, a ``no_context`` row and a judge failure all count as missing. A
merged metric replaces the in-run scores on every sample, so one metric never
mixes two judges. A metric below the threshold would let the verdict rest on a
biased subset of questions: it is reported and not used, and ``compare``
behaves as without a sidecar for it. Its scores are kept in
``ragas_scores_unused`` so ``compare`` can still report the paired gap. A
rescore without a single score (critic down, no contexts) counts as zero
scores for both RAGAS metrics, so it does not look like one never attempted.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmark.regression.metrics import RAGAS_METRICS, coverage_threshold, covers, is_judgeable

SIDECAR_NAME = "ragas_rescore.json"

_REPORT_SUFFIXES = (".samples.json.gz", ".json")


def _config_name(report_path: Path) -> str:
    for suffix in _REPORT_SUFFIXES:
        if report_path.name.endswith(suffix):
            return report_path.name[: -len(suffix)]
    return report_path.stem


def sidecar_path(report_path: str | Path) -> Path:
    """Where the rescore sidecar of the run that wrote ``report_path`` lives.

    Reports sit in ``<run>/configs/``; the sidecar sits in ``<run>/``.
    """
    report_path = Path(report_path)
    run_dir = report_path.parent.parent if report_path.parent.name == "configs" else report_path.parent
    return run_dir / SIDECAR_NAME


def _status(
    status: str,
    path: Path | None,
    reason: str,
    n_merged: int = 0,
    evaluator: dict | None = None,
    metrics: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "path": str(path) if path else None,
        "reason": reason,
        "n_merged": n_merged,
        "evaluator": evaluator,
        "metrics": metrics or {},
    }


def row_matches_sample(row: Mapping[str, Any], sample: Mapping[str, Any]) -> bool:
    """Whether a sidecar row was computed from ``sample`` (question + reference)."""
    if row.get("question") != sample.get("question"):
        return False
    # Sidecars written before the reference was recorded are checked by question only.
    return "reference" not in row or (row["reference"] or "") == (sample.get("ground_truth") or "")


def merge_rescore(
    report_path: str | Path, results: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return ``results`` with the sidecar's RAGAS scores merged, plus a status.

    Status ``absent`` (no sidecar or no entry for this config), ``partial``
    (no metric reaches the coverage threshold; nothing merged) or ``merged``
    (at least one does). ``metrics`` in the status holds per metric the
    ``judgeable`` and ``scored`` samples and whether it was ``merged``;
    ``evaluator`` in the status is the judge the sidecar recorded
    (``None`` for sidecars that predate the record). Raises when the sidecar
    rows name other samples than the run, since then it belongs to another run.
    """
    path = sidecar_path(report_path)
    results = [dict(r) for r in results]
    if not path.exists():
        return results, _status("absent", None, "no rescore sidecar")
    config = _config_name(Path(report_path))
    entry = (json.loads(path.read_text(encoding="utf-8")).get("configs") or {}).get(config)
    if entry is None:
        return results, _status("absent", path, f"sidecar has no entry for config {config!r}")
    failed = "error" in entry
    if not failed and not entry.get("per_sample"):
        return results, _status("partial", path, "sidecar has no per-sample rows for this config")

    rows = {row["index"]: row for row in entry.get("per_sample") or []}
    for index, row in rows.items():
        if not 0 <= index < len(results) or not row_matches_sample(row, results[index]):
            raise ValueError(f"{path}: row {index} does not match the samples of {report_path}")

    judgeable = [i for i, result in enumerate(results) if is_judgeable(result)]
    no_row = sum(1 for i in judgeable if i not in rows)
    no_context = sum(1 for i in judgeable if rows.get(i, {}).get("category") == "no_context")
    metrics: dict[str, dict[str, Any]] = {}
    merged_samples: set[int] = set()
    names = {m for row in rows.values() for m in (row.get("scores") or {})} or RAGAS_METRICS
    for metric in sorted(names):
        scores = {i: (row.get("scores") or {}).get(metric) for i, row in rows.items()}
        scored = sum(1 for i in judgeable if scores.get(i) is not None)
        merged = covers(scored, len(judgeable))
        metrics[metric] = {"judgeable": len(judgeable), "scored": scored, "merged": merged}
        in_run = any((r.get("ragas_scores") or {}).get(metric) is not None for r in results)
        if merged:
            merged_samples.update(i for i, value in scores.items() if value is not None)
        elif in_run:
            continue
        target = "ragas_scores" if merged else "ragas_scores_unused"
        for index, record in enumerate(results):
            record[target] = {**(record.get(target) or {}), metric: scores.get(index)}

    ignored = [
        f"{metric} ignored: {info['scored']} of {info['judgeable']} judgeable samples scored, "
        f"below {coverage_threshold()}"
        for metric, info in metrics.items()
        if not info["merged"]
    ]
    gaps = f"{no_row} samples without a row, {no_context} without rebuildable context"
    if not merged_samples:
        reason = f"rescore failed: {entry['error']}" if failed else "; ".join([*ignored, gaps])
        return results, _status("partial", path, reason, metrics=metrics)
    reason = f"{len(merged_samples)} of {len(results)} samples scored"
    return results, _status(
        "merged",
        path,
        "; ".join([reason, *ignored, *([gaps] if ignored else [])]),
        len(merged_samples),
        entry.get("evaluator"),
        metrics,
    )

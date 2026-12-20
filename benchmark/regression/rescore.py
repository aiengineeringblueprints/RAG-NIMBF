"""Merge a RAGAS rescore sidecar into a run's per-sample results.

``scripts/rescore_ragas.py`` judges a finished run afterwards and writes
``<run_dir>/ragas_rescore.json`` (``results/`` stays append-only). Its
``configs[<config>].per_sample`` rows carry the sample ``index`` in the
config's ``*.samples.json.gz``, the question and the RAGAS ``scores``.

The scores are merged into ``ragas_scores`` only when the sidecar covers the
whole run: every sample has a row and every non-empty answer was judged
(``no_context`` rows were not). A partial sidecar would let the primary
metric be decided on a biased subset of questions, so it is reported and
ignored instead; ``compare`` then behaves as without a sidecar (primary
fallback to the RAGAS-free metric).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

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


def _status(status: str, path: Path | None, reason: str, n_merged: int = 0) -> dict[str, Any]:
    return {"status": status, "path": str(path) if path else None, "reason": reason, "n_merged": n_merged}


def merge_rescore(
    report_path: str | Path, results: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return ``results`` with the sidecar's RAGAS scores merged, plus a status.

    Status ``absent`` (no sidecar or no entry for this config), ``partial``
    (sidecar does not cover every judgeable sample; nothing merged) or
    ``merged``. Raises when the sidecar rows name other questions than the
    run, since then it belongs to another run.
    """
    path = sidecar_path(report_path)
    results = [dict(r) for r in results]
    if not path.exists():
        return results, _status("absent", None, "no rescore sidecar")
    config = _config_name(Path(report_path))
    entry = (json.loads(path.read_text(encoding="utf-8")).get("configs") or {}).get(config)
    if entry is None:
        return results, _status("absent", path, f"sidecar has no entry for config {config!r}")
    if "error" in entry:
        return results, _status("partial", path, f"rescore failed: {entry['error']}")

    rows = {row["index"]: row for row in entry.get("per_sample") or []}
    for index, row in rows.items():
        if not 0 <= index < len(results) or row.get("question") != results[index].get("question"):
            raise ValueError(f"{path}: row {index} does not match the samples of {report_path}")
    missing = [i for i in range(len(results)) if i not in rows]
    unjudged = [i for i, row in rows.items() if row.get("category") == "no_context"]
    if missing or unjudged:
        return results, _status(
            "partial", path,
            f"{len(missing)} samples without a row, {len(unjudged)} without rebuildable context",
        )

    merged = 0
    for index, row in rows.items():
        scores = {k: v for k, v in (row.get("scores") or {}).items() if v is not None}
        if scores:
            record = results[index]
            record["ragas_scores"] = {**(record.get("ragas_scores") or {}), **scores}
            merged += 1
    return results, _status("merged", path, f"{merged} of {len(results)} samples scored", merged)


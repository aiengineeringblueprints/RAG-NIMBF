"""Merge a RAGAS rescore sidecar into a run's per-sample results.

``scripts/rescore_ragas.py`` judges a finished run afterwards and writes
``<run_dir>/ragas_rescore.json`` (``results/`` stays append-only). Its
``configs[<config>].per_sample`` rows carry the sample ``index`` in the
config's ``*.samples.json.gz``, the question, the reference answer and the
RAGAS ``scores``; ``configs[<config>].evaluator`` records the judge.

Rows are joined by index (the sidecar was computed from that very samples
file) and checked against the sample key, question + reference answer; a
mismatch means the sidecar belongs to another run and raises.

The scores are merged into ``ragas_scores`` only when the sidecar covers the
whole run: every sample has a row and every non-empty answer has a score for
every rescored metric (``no_context`` rows and judge failures do not). A partial sidecar would let the primary
metric be decided on a biased subset of questions, so it is reported and
ignored instead; ``compare`` then behaves as without a sidecar (primary
fallback to the RAGAS-free metric).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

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
    status: str, path: Path | None, reason: str, n_merged: int = 0, evaluator: dict | None = None
) -> dict[str, Any]:
    return {
        "status": status,
        "path": str(path) if path else None,
        "reason": reason,
        "n_merged": n_merged,
        "evaluator": evaluator,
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
    (sidecar does not cover every judgeable sample; nothing merged) or
    ``merged``. ``evaluator`` in the status is the judge the sidecar recorded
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
    if "error" in entry:
        return results, _status("partial", path, f"rescore failed: {entry['error']}")

    rows = {row["index"]: row for row in entry.get("per_sample") or []}
    for index, row in rows.items():
        if not 0 <= index < len(results) or not row_matches_sample(row, results[index]):
            raise ValueError(f"{path}: row {index} does not match the samples of {report_path}")
    missing = [i for i in range(len(results)) if i not in rows]
    unjudged = [i for i, row in rows.items() if row.get("category") == "no_context"]
    metrics = sorted({m for row in rows.values() for m in (row.get("scores") or {})})
    unscored = [
        i for i, row in rows.items()
        if row.get("category") not in ("empty", "no_context")
        and any((row.get("scores") or {}).get(m) is None for m in metrics)
    ]
    if missing or unjudged or unscored:
        return results, _status(
            "partial", path,
            f"{len(missing)} samples without a row, {len(unjudged)} without rebuildable context, "
            f"{len(unscored)} without a score for every metric",
        )

    merged = 0
    for index, row in rows.items():
        scores = {k: v for k, v in (row.get("scores") or {}).items() if v is not None}
        if scores:
            record = results[index]
            record["ragas_scores"] = {**(record.get("ragas_scores") or {}), **scores}
            merged += 1
    return results, _status(
        "merged", path, f"{merged} of {len(results)} samples scored", merged, entry.get("evaluator")
    )


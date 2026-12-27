"""Verdict records of Radar proposals (spec #130, issue #136).

A verdict record wraps one regression ``compare`` result (``comparison.json``)
into the machine-readable outcome the Radar reads back: one record per
proposal and protocol stage (``screen`` on the internal pipeline, ``confirm``
on the Blueprint holdout). The decision itself stays with ``compare``
(doc/adr/006-regression-criteria-are-an-analysis-policy.md); this module only
maps and stores it.

RAGAS is an optional closing criterion:

- ``pending``: no RAGAS metric could be compared, or the preferred primary
  metric is a RAGAS metric that was left out because too few samples are
  scored in both runs (``ragas_coverage``); the verdict closed on the math
  metrics.
- ``confirmed``: RAGAS scores are present (in-run or merged from the rescore
  sidecar) and did not overturn an acceptance.
- ``vetoed``: the math metrics alone would accept, but with RAGAS the
  verdict is no longer ``accepted`` (e.g. a faithfulness guardrail breach).
  Takes precedence over ``pending``.

Records are only built from comparisons whose ``config_check`` is ``ok``:
runs scored differently or without a recorded config are never recorded.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchmark.regression.compare import decide
from benchmark.regression.criteria import RegressionCriteria
from benchmark.regression.metrics import RAGAS_METRICS

SCHEMA_PATH = Path(__file__).with_name("verdict.schema.json")
SCHEMA_VERSION = 1
STAGES = ("screen", "confirm")
_DECISIONS = {"accept": "accepted", "reject": "rejected", "inconclusive": "inconclusive"}


def _ragas_status(comparison: Mapping[str, Any], criteria: RegressionCriteria) -> str:
    metrics, verdict = comparison["metrics"], comparison["verdict"]
    if not RAGAS_METRICS & set(metrics):
        return "pending"
    math_only = decide({k: v for k, v in metrics.items() if k not in RAGAS_METRICS}, criteria)
    if math_only["decision"] == "accept" and verdict["decision"] != "accept":
        return "vetoed"
    preferred = comparison.get("ragas_coverage", {}).get(criteria.primary[0])
    if preferred is not None and not preferred["used"]:
        return "pending"
    return "confirmed"


def build_verdict_record(
    report: Mapping[str, Any],
    *,
    proposal_id: str,
    stage: str,
    against: str = "baseline",
    radar_gap: str | None = None,
    manifests: Mapping[str, str] | None = None,
    gpu_hours: float | None = None,
    wall_hours: float | None = None,
    date: str | None = None,
) -> dict[str, Any]:
    """One verdict record from a ``compare`` report (``comparison.json``).

    ``against`` picks the reference run the candidate is judged against
    (``baseline`` or ``best``). Raises when ``config_check`` is not ``ok``.
    """
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    if not proposal_id:
        raise ValueError("proposal_id must not be empty")
    check = (report.get("config_check") or {}).get("status")
    if check != "ok":
        raise ValueError(
            f"config_check is {check!r}, not 'ok': the runs' evaluation setup is not verified "
            "to match, so no verdict is recorded"
        )
    if against not in report["comparisons"]:
        raise ValueError(f"no comparison against {against!r}; have {sorted(report['comparisons'])}")

    comparison = report["comparisons"][against]
    verdict = comparison["verdict"]
    metrics = comparison["metrics"]
    primary = verdict["primary"]
    entry = metrics.get(primary) if primary else None
    criteria = RegressionCriteria.from_mapping(report["criteria"])
    candidate = (report.get("summaries") or {}).get("candidate", {}).get("dimensions", {})

    return {
        "proposal_id": proposal_id,
        "radar_gap": radar_gap,
        "stage": stage,
        "split": report["split"],
        "date": date or dt.date.today().isoformat(),
        "against": against,
        "baseline_run": report["runs"][against],
        "candidate_run": report["runs"]["candidate"],
        "manifests": dict(manifests or {}),
        "question_set_sha256": report.get("question_set_sha256"),
        "verdict": _DECISIONS[verdict["decision"]],
        # Screening on the RAGAS-free fallback metric never promotes on its
        # own (spec #130, user story 9).
        "provisional": stage == "screen" and bool(verdict.get("primary_fallback")),
        "primary_metric": primary,
        "primary_fallback": bool(verdict.get("primary_fallback")),
        "n": entry["n"] if entry else None,
        "delta": entry["delta"] if entry else None,
        "ci95": list(entry["ci95"]) if entry else None,
        "breached_guardrails": list(verdict.get("breached_guardrails", [])),
        "skipped_guardrails": list(verdict.get("skipped_guardrails", [])),
        "ragas": _ragas_status(comparison, criteria),
        "ragas_coverage": {k: dict(v) for k, v in comparison.get("ragas_coverage", {}).items()},
        "reasons": list(verdict.get("reasons", [])),
        "compute_cost": {
            "sample_seconds_total": candidate.get("latency", {}).get("metrics", {}).get("total_seconds_sum"),
            "estimated_cost_usd": candidate.get("cost", {}).get("metrics", {}).get("estimated_cost_usd_total"),
            "gpu_hours": gpu_hours,
            # Elapsed run time incl. indexing; sample seconds overlap under concurrency.
            "wall_hours": wall_hours,
        },
        "config_check": check,
    }


def _validate(document: Mapping[str, Any]) -> None:
    import jsonschema

    jsonschema.validate(document, json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))


def record_verdict(record: Mapping[str, Any], path: str | Path) -> dict[str, Any]:
    """Insert or replace ``record`` in the verdict file at ``path``.

    One record per (proposal_id, stage): recording a stage again (e.g. after
    a RAGAS rescore) replaces the earlier record. The file is validated
    against ``verdict.schema.json`` before it is written.
    """
    path = Path(path)
    document = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {"schema_version": SCHEMA_VERSION, "verdicts": []}
    )
    key = (record["proposal_id"], record["stage"])
    verdicts = [v for v in document["verdicts"] if (v["proposal_id"], v["stage"]) != key]
    verdicts.append(dict(record))
    verdicts.sort(key=lambda v: (v["proposal_id"], STAGES.index(v["stage"])))
    document = {**document, "verdicts": verdicts}
    _validate(document)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return document

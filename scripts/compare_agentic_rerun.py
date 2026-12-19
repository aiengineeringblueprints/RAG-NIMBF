"""Compare an agentic MCP rerun with a fixed-retrieval baseline cell (#116, #117).

The agentic rerun is scored in-run (RAGAS faithfulness + answer_correctness).
The baseline is one config of an older run whose RAGAS scores come from the
post-hoc rescore (``ragas_rescore_v2.json``), matched to the stored samples by
question. The baseline is restricted to the questions of the rerun, so a
100-question sample pairs with the same 100 questions of a 1000-question cell.

Output (JSON):

* ``cells``: one ``scripts/analyze_prompt_block.py`` table row per cell
  (answer categories, refusals, faithfulness / answer_correctness over all
  valid scores and answered only, split by ground truth),
* ``deltas``: paired rerun - baseline differences with 95% bootstrap CIs
  (10,000 resamples, seed 0),
* ``agentic``: adapter diagnostics of the rerun (failure kinds, forced final
  answers, tool result budget truncation, tool calls, long prose declines)
  and RAGAS means for forced vs not forced answers.

Usage (repo root, on the DGX Spark):
    python scripts/compare_agentic_rerun.py results/Enterprise-RAG/<rerun_dir> \
        --baseline-run results/Enterprise-RAG/<old_run_dir> \
        --baseline-config <config key suffix, e.g. e599636913> \
        [--out <rerun_dir>/agentic_rerun_comparison.json]
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analyze_prompt_block import (  # noqa: E402
    SAMPLES_SUFFIX,
    _mean,
    _score,
    pairwise_deltas,
    summarise_cell,
)

from benchmark.answer_match import ground_truth_insufficient  # noqa: E402

RESCORE_FILE = "ragas_rescore_v2.json"
# Long declines the refusal classifier misses (it only counts declines of 30
# words or less). A rough count until #125 settles the refusal definition.
PROSE_DECLINE = re.compile(
    r"does not (contain|provide|mention|specify|include)|insufficient information"
    r"|cannot (be )?(determine|answer)|no (information|evidence)"
    r"|not (enough|sufficient) information|unable to",
    re.IGNORECASE,
)


def _load_samples(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        results = json.load(fh).get("results") or []
    while results and isinstance(results[0], list):
        results = results[0]
    return [s for s in results if isinstance(s, dict)]


def _single(paths: list[Path], what: str) -> Path:
    if len(paths) != 1:
        raise ValueError(f"expected exactly one {what}, found {len(paths)}: {paths}")
    return paths[0]


def load_cell(run_dir: Path, config_suffix: str = "") -> list[dict]:
    """Stored samples of the one config of ``run_dir`` ending in ``config_suffix``."""
    paths = sorted((Path(run_dir) / "configs").glob(f"*{config_suffix}{SAMPLES_SUFFIX}"))
    return _load_samples(_single(paths, f"config *{config_suffix} in {run_dir}"))


def load_rescored_cell(run_dir: Path, config_suffix: str) -> list[dict]:
    """Samples of one config with ``ragas_scores`` taken from the post-hoc rescore."""
    rescore = json.loads((Path(run_dir) / RESCORE_FILE).read_text())["configs"]
    name = _single([k for k in rescore if k.endswith(config_suffix)],
                   f"rescore config *{config_suffix}")
    scores = {p["question"]: p.get("scores") or {} for p in rescore[name]["per_sample"]}
    samples = load_cell(run_dir, config_suffix)
    missing = [s["question"] for s in samples if s["question"] not in scores]
    if missing:
        raise ValueError(f"{len(missing)} samples have no rescore entry, e.g. {missing[:3]}")
    return [dict(s, ragas_scores=scores[s["question"]]) for s in samples]


def _ragas_means(samples: list[dict]) -> dict:
    row: dict = {"n": len(samples)}
    for metric in ("faithfulness", "answer_correctness"):
        row[metric] = _mean([v for v in (_score(s, metric) for s in samples) if v is not None])
    return row


def summarise_agentic(samples: list[dict]) -> dict:
    """Adapter diagnostics of an agentic cell and RAGAS means for forced vs other answers."""
    diagnostics = [s.get("adapter_diagnostics") or {} for s in samples]
    answers = [(s.get("answer") or "").strip() for s in samples]
    forced = [bool(d.get("forced_final_answer")) for d in diagnostics]
    declines = [bool(PROSE_DECLINE.search(a)) for a in answers]
    insufficient = [ground_truth_insufficient(s) for s in samples]
    return {
        "n": len(samples),
        "empty": sum(not a for a in answers),
        "failure_kinds": dict(Counter(d["failure_kind"] for d in diagnostics
                                      if d.get("failure_kind"))),
        "forced_final_answers": sum(forced),
        "budget_truncated": sum((d.get("tool_result_truncated_count") or 0) > 0
                                for d in diagnostics),
        "mean_tool_calls": _mean([float(len(d.get("tool_calls") or [])) for d in diagnostics]),
        "prose_declines": {
            "all": sum(declines),
            "on_insufficient": sum(d and i for d, i in zip(declines, insufficient)),
            "n_insufficient": sum(insufficient),
        },
        "forced": _ragas_means([s for s, f, a in zip(samples, forced, answers) if f and a]),
        "not_forced": _ragas_means([s for s, f, a in zip(samples, forced, answers)
                                    if not f and a]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rerun_dir", type=Path, help="run dir of the agentic rerun (one config)")
    parser.add_argument("--baseline-run", type=Path, required=True,
                        help="older run dir with ragas_rescore_v2.json")
    parser.add_argument("--baseline-config", required=True,
                        help="config key suffix of the baseline cell in --baseline-run")
    parser.add_argument("--out", type=Path, help="write the JSON result here")
    args = parser.parse_args()

    rerun = load_cell(args.rerun_dir)
    ids = {s["sample_id"] for s in rerun}
    baseline = [s for s in load_rescored_cell(args.baseline_run, args.baseline_config)
                if s["sample_id"] in ids]
    if len(baseline) != len(rerun):
        print(f"warning: {len(rerun) - len(baseline)} rerun questions are not in the baseline",
              file=sys.stderr)
    cells = {"baseline": baseline, "agentic rerun": rerun}
    result = {
        "rerun_dir": str(args.rerun_dir),
        "baseline": f"{args.baseline_run} *{args.baseline_config}",
        "cells": {name: summarise_cell(samples) for name, samples in cells.items()},
        "deltas": pairwise_deltas(cells),
        "agentic": summarise_agentic(rerun),
    }
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

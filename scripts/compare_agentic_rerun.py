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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analyze_prompt_block import SAMPLES_SUFFIX  # noqa: E402

RESCORE_FILE = "ragas_rescore_v2.json"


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

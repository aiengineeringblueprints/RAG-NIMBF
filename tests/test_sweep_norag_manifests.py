"""The no-RAGAS sweep manifests vary one factor of the current best each."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from benchmark.orchestration.matrix import build_configs_from_spec, load_experiment_spec

ROOT = Path(__file__).resolve().parents[1]
SWEEP_DIR = ROOT / "experiments" / "sweep-norag"
CURRENT_BEST = ROOT / "experiments" / "blueprint-regression" / "current-best.yaml"

# manifest -> (varied keys, expected config count)
SWEEPS = {
    "a-chunking.yaml": ({"chunk_sizes", "chunk_overlaps"}, 4),
    "b-topk.yaml": ({"retrieval_top_k"}, 3),
    "c-hybrid-alpha.yaml": ({"retrieval_hybrid_alpha"}, 3),
    "d-embedding.yaml": ({"embedding_models"}, 2),
    "e-refinement.yaml": ({"enterprise_rag_mcp_query_refinement"}, 2),
}


# Scalar settings that a sweep may move into the matrix as a list.
_AXIS_SETTINGS = ("retrieval_hybrid_alpha", "enterprise_rag_mcp_query_refinement")


def _flat(path: Path) -> dict:
    manifest = yaml.safe_load(path.read_text())
    flat = {**manifest["dataset"], **manifest["settings"], **manifest["matrix"]}
    for key in _AXIS_SETTINGS:
        if key in flat and not isinstance(flat[key], list):
            flat[key] = [flat[key]]
    return flat


def test_sweep_dir_holds_exactly_the_planned_manifests():
    assert sorted(p.name for p in SWEEP_DIR.glob("*.yaml")) == sorted(SWEEPS)


@pytest.mark.parametrize("name", sorted(SWEEPS))
def test_sweep_changes_only_its_factor_and_disables_ragas(name):
    varied, _ = SWEEPS[name]
    best, sweep = _flat(CURRENT_BEST), _flat(SWEEP_DIR / name)

    ignored = {"ragas_enabled", "ragas_metrics"}
    changed = {
        key for key in (best.keys() | sweep.keys()) - ignored
        if best.get(key) != sweep.get(key)
    }

    assert changed == varied
    assert sweep["ragas_enabled"] is False
    for key in varied:
        assert all(value in sweep[key] for value in best[key]), "baseline cell missing"


@pytest.mark.parametrize("name", sorted(SWEEPS))
def test_sweep_expands_to_distinct_configs(name, monkeypatch):
    # Machine-local endpoints live in .env, which tests never see.
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://llm.test/v1")
    _, count = SWEEPS[name]

    configs = build_configs_from_spec(load_experiment_spec(SWEEP_DIR / name))

    assert len(configs) == count
    assert len({c.name for c in configs}) == count
    assert all(not c.ragas_enabled for c in configs)
    assert all(c.dataset_path == "datasets/blueprint_regression/v1/dev.jsonl" for c in configs)
    assert all(c.dataset_sample_size == 500 for c in configs)
    assert all(c.ragas_metrics == ("faithfulness", "answer_correctness", "context_recall") for c in configs)

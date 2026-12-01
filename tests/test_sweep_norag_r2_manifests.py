"""Round-2 no-RAGAS sweep: one factor each around current best with refinement off."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from benchmark.orchestration.matrix import build_configs_from_spec, load_experiment_spec

ROOT = Path(__file__).resolve().parents[1]
SWEEP_DIR = ROOT / "experiments" / "sweep-norag-r2"
CURRENT_BEST = ROOT / "experiments" / "blueprint-regression" / "current-best.yaml"

QWEN_EMBED = "ryanshillington/Qwen3-Embedding-4B:latest"

# manifest -> (expected values of the keys that differ from the round-2 base, config count)
SWEEPS = {
    "f-alpha-embedding.yaml": (
        {"retrieval_hybrid_alpha": [0.3, 0.5],
         "embedding_models": ["nomic-embed-text:latest", QWEN_EMBED]},
        4,
    ),
    "g-chunk-size.yaml": ({"chunk_sizes": [3072, 4096]}, 2),
    "h-topk.yaml": ({"retrieval_top_k": [15, 20]}, 2),
    "i-bm25-alpha.yaml": ({"retrieval_hybrid_alpha": [0.0, 0.1, 0.2]}, 3),
    "j-similarity.yaml": ({"retrieval_strategy": "similarity"}, 1),
    "k-no-guardrails.yaml": ({"enterprise_rag_mcp_guardrails": False}, 1),
}

_AXIS_SETTINGS = ("retrieval_hybrid_alpha", "enterprise_rag_mcp_query_refinement")


def _flat(path: Path, *, axes_as_lists: bool = True) -> dict:
    manifest = yaml.safe_load(path.read_text())
    flat = {**manifest["dataset"], **manifest["settings"], **manifest["matrix"]}
    for key in _AXIS_SETTINGS:
        if key in flat and not isinstance(flat[key], list):
            flat[key] = [flat[key]]
    return flat


def _round2_base() -> dict:
    """Current best with LLM query refinement off (round-1 block E winner)."""
    base = _flat(CURRENT_BEST)
    base["enterprise_rag_mcp_query_refinement"] = [False]
    return base


def test_sweep_dir_holds_exactly_the_planned_manifests():
    assert sorted(p.name for p in SWEEP_DIR.glob("*.yaml")) == sorted(SWEEPS)


@pytest.mark.parametrize("name", sorted(SWEEPS))
def test_sweep_changes_only_its_factor_of_the_round2_base(name):
    expected, _ = SWEEPS[name]
    base, sweep = _round2_base(), _flat(SWEEP_DIR / name)

    ignored = {"ragas_enabled", "ragas_metrics"}
    changed = {
        key for key in (base.keys() | sweep.keys()) - ignored
        if base.get(key) != sweep.get(key)
    }

    assert changed == set(expected)
    assert {key: sweep[key] for key in expected} == expected
    assert sweep["ragas_enabled"] is False


@pytest.mark.parametrize("name", sorted(SWEEPS))
def test_sweep_expands_to_distinct_configs(name, monkeypatch):
    # Machine-local endpoints live in .env, which tests never see.
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://llm.test/v1")
    _, count = SWEEPS[name]

    configs = build_configs_from_spec(load_experiment_spec(SWEEP_DIR / name))

    assert len(configs) == count
    assert len({c.name for c in configs}) == count
    assert all(not c.ragas_enabled for c in configs)
    assert all(not c.enterprise_rag_mcp_query_refinement for c in configs)
    assert all(c.dataset_path == "datasets/blueprint_regression/v1/dev.jsonl" for c in configs)
    assert all(c.dataset_sample_size == 500 for c in configs)
    assert all(c.ragas_metrics == ("faithfulness", "answer_correctness", "context_recall") for c in configs)


def test_round2_names_do_not_collide_with_round1(monkeypatch):
    """Fresh run dirs are used anyway; still, no round-2 cell repeats a round-1 name."""
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://llm.test/v1")
    round1 = {
        c.name
        for path in (ROOT / "experiments" / "sweep-norag").glob("*.yaml")
        for c in build_configs_from_spec(load_experiment_spec(path))
    }
    refinement_off_base = {
        c.name for c in build_configs_from_spec(
            load_experiment_spec(ROOT / "experiments" / "sweep-norag" / "e-refinement.yaml")
        ) if not c.enterprise_rag_mcp_query_refinement
    }
    round2 = [
        c.name
        for path in SWEEP_DIR.glob("*.yaml")
        for c in build_configs_from_spec(load_experiment_spec(path))
    ]
    # Only the round-2 base cell (block F noise check) may repeat round 1.
    assert (set(round2) & round1) <= refinement_off_base

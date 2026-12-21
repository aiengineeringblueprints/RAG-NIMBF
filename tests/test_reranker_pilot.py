"""Reranker pilot manifests (spec #131, issue #139).

Each pilot arm is the screening baseline with ONE component changed: the
reranker (model + candidate pool + final size). The generator must see the
same number of chunks as the baseline, so only the choice of chunks differs.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest

from benchmark.orchestration.matrix import build_configs_from_spec, load_experiment_spec
from benchmark.reranker import parse_reranker_model, split_revision
from config import get_env_combinations

REGRESSION_DIR = Path(__file__).resolve().parents[1] / "experiments" / "blueprint-regression"
PILOT_ARMS = sorted(REGRESSION_DIR.glob("screening-reranker-*.yaml"))
RERANKER_FIELDS = {"reranker_model", "reranker_top_k", "retrieval_top_k"}


def _effective_config(path: Path) -> dict:
    spec = load_experiment_spec(path)
    (config,) = build_configs_from_spec(spec, base_configs=get_env_combinations())
    return asdict(config)


@pytest.fixture
def endpoints(monkeypatch):
    # Machine-local endpoints come from .env; any value passes validation.
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://openai-compat.invalid/v1")


def test_pilot_compares_several_cross_encoders():
    models = {_model(path) for path in PILOT_ARMS}

    assert len(PILOT_ARMS) >= 3
    assert len(models) == len(PILOT_ARMS)
    assert "cross-encoder/ms-marco-MiniLM-L6-v2" in models
    assert "BAAI/bge-reranker-v2-m3" in models


def _model(path: Path) -> str:
    import yaml

    (model,) = yaml.safe_load(path.read_text())["matrix"]["reranker_models"]
    name, _ = split_revision(parse_reranker_model(model)[1])
    return name


@pytest.mark.parametrize("arm", PILOT_ARMS, ids=lambda p: p.stem)
def test_pilot_arm_differs_from_the_screening_baseline_only_in_the_reranker(arm, endpoints):
    baseline = _effective_config(REGRESSION_DIR / "screening-baseline.yaml")
    candidate = _effective_config(arm)

    changed = {field for field in baseline if baseline[field] != candidate[field]}

    assert changed == RERANKER_FIELDS
    assert baseline["reranker_model"] is None
    # Equal context budget: the reranker keeps as many chunks as the
    # baseline retrieves, out of a larger candidate pool.
    assert candidate["reranker_top_k"] == baseline["retrieval_top_k"]
    assert candidate["retrieval_top_k"] > candidate["reranker_top_k"]
    assert candidate["retrieval_top_k"] <= candidate["retrieval_fetch_k"]


@pytest.mark.parametrize("arm", PILOT_ARMS, ids=lambda p: p.stem)
def test_pilot_arm_pins_the_reranker_revision(arm):
    import yaml

    (model,) = yaml.safe_load(arm.read_text())["matrix"]["reranker_models"]
    _, revision = split_revision(parse_reranker_model(model)[1])

    assert revision is not None and len(revision) == 40, "pin a full commit SHA"

"""scripts/compare_agentic_rerun.py: agentic rerun vs a rescored baseline cell."""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "compare_agentic_rerun.py"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("compare_agentic_rerun_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_config(run_dir: Path, suffix: str, samples: list[dict]) -> None:
    """Write one config's samples sidecar the way the runner does (nested list)."""
    configs = run_dir / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    path = configs / f"recursive_cs512_co64_qwen_concise_k30_mcp_managed-{suffix}.samples.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump({"results": [samples]}, fh)


def _write_rescore(run_dir: Path, suffix: str, per_sample: list[dict]) -> None:
    configs = {
        f"recursive_cs512_co64_qwen_concise_k30_mcp_managed-{suffix}": {"per_sample": per_sample},
        "recursive_cs512_co64_qwen_concise_k30_mcp_managed-other": {"per_sample": []},
    }
    (run_dir / "ragas_rescore_v2.json").write_text(json.dumps({"configs": configs}))


def test_load_rescored_cell_attaches_rescore_scores_by_question(script, tmp_path):
    samples = [
        {"sample_id": "a", "question": "Who won?", "answer": "Bob"},
        {"sample_id": "b", "question": "When?", "answer": "Insufficient information."},
    ]
    _write_config(tmp_path, "fixed1", samples)
    _write_rescore(tmp_path, "fixed1", [
        {"index": 1, "question": "When?", "scores": {"faithfulness": None, "answer_correctness": 0.2}},
        {"index": 0, "question": "Who won?", "scores": {"faithfulness": 0.9, "answer_correctness": 0.7}},
    ])

    cell = script.load_rescored_cell(tmp_path, "fixed1")

    assert [s["sample_id"] for s in cell] == ["a", "b"]
    assert cell[0]["ragas_scores"] == {"faithfulness": 0.9, "answer_correctness": 0.7}
    assert cell[1]["ragas_scores"] == {"faithfulness": None, "answer_correctness": 0.2}
    assert cell[0]["answer"] == "Bob"


def test_load_rescored_cell_rejects_samples_missing_from_the_rescore(script, tmp_path):
    _write_config(tmp_path, "fixed1", [
        {"sample_id": "a", "question": "Who won?", "answer": "Bob"},
        {"sample_id": "b", "question": "When?", "answer": "2020"},
    ])
    _write_rescore(tmp_path, "fixed1", [
        {"index": 0, "question": "Who won?", "scores": {"faithfulness": 0.9, "answer_correctness": 0.7}},
    ])

    with pytest.raises(ValueError, match="When\\?"):
        script.load_rescored_cell(tmp_path, "fixed1")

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


def _agentic(sid, answer, *, failure_kind=None, forced=False, truncated=0, calls=2,
             faith=None, ac=None, ground_truth="Bob"):
    diagnostics = {"execution_mode": "agentic", "tool_calls": [{"tool": "search"}] * calls,
                   "forced_final_answer": forced, "tool_result_truncated_count": truncated}
    if failure_kind:
        diagnostics["failure_kind"] = failure_kind
    return {"sample_id": sid, "question": f"q {sid}", "answer": answer,
            "ground_truth": ground_truth, "adapter_diagnostics": diagnostics,
            "ragas_scores": {"faithfulness": faith, "answer_correctness": ac}}


def test_summarise_agentic_counts_failures_forced_answers_and_budget_hits(script):
    samples = [
        _agentic("a", "Bob won the race.", faith=1.0, ac=0.8, calls=1),
        _agentic("b", "Alice, after a long search.", forced=True, truncated=2, calls=4,
                 faith=0.5, ac=0.2),
        _agentic("c", "", failure_kind="tool_error", calls=3),
        _agentic("d", "Probably Carol.", forced=True, calls=4, faith=0.7, ac=None),
    ]

    summary = script.summarise_agentic(samples)

    assert summary["n"] == 4
    assert summary["empty"] == 1
    assert summary["failure_kinds"] == {"tool_error": 1}
    assert summary["forced_final_answers"] == 2
    assert summary["budget_truncated"] == 1
    assert summary["mean_tool_calls"] == 3.0
    assert summary["forced"] == {"n": 2, "faithfulness": 0.6, "answer_correctness": 0.2}
    assert summary["not_forced"] == {"n": 1, "faithfulness": 1.0, "answer_correctness": 0.8}


def test_summarise_agentic_counts_long_prose_declines(script):
    decline = ("The provided documents do not contain any information about who won the "
               "race, so the question cannot be answered from the search results.")
    samples = [
        _agentic("a", decline, ground_truth="Insufficient information."),
        _agentic("b", decline),
        _agentic("c", "Bob won the race according to the article."),
        _agentic("d", "The documents do not name the winner directly, but Bob won the race."),
    ]

    summary = script.summarise_agentic(samples)

    # Same definition as the refusal classifier (#125): an answer after a
    # contrast in the first sentence is not a decline.
    assert summary["prose_declines"] == {"all": 2, "on_insufficient": 1, "n_insufficient": 1}

"""scripts/analyze_prompt_block.py: per-template table and paired deltas."""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "analyze_prompt_block.py"
INSUFFICIENT = "Insufficient information."


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("analyze_prompt_block_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample(sid, answer, faith, ac, ground_truth="Paris"):
    return {
        "sample_id": sid,
        "question": f"question {sid}",
        "ground_truth": ground_truth,
        "answer": answer,
        "ragas_scores": {"faithfulness": faith, "answer_correctness": ac},
    }


def _write_cell(run_dir: Path, template: str, samples: list[dict]) -> None:
    """Write one config the way the runner does: summary JSON + samples sidecar."""
    configs = run_dir / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    stem = f"recursive_cs0_co0_qwen_{template}_k10_mcp-abc123"
    summary = {"num_configs": 1, "samples_file": f"{stem}.samples.json.gz",
               "results": [{"config_name": stem, "prompt_template": template}]}
    (configs / f"{stem}.json").write_text(json.dumps(summary))
    (configs / f"{stem}_checkpoint.json").write_text("{}")
    with gzip.open(configs / f"{stem}.samples.json.gz", "wt") as fh:
        json.dump({"format": 1, "contexts": [], "results": [samples]}, fh)


def test_summarise_run_reports_refusal_split_and_answered_only_means(script, tmp_path):
    _write_cell(tmp_path, "concise", [
        _sample("a", "Paris is the capital of France.", 1.0, 0.8),
        _sample("b", "The capital is Lyon according to the report.", 0.5, 0.2),
        # correct refusal: ground truth is "Insufficient information."
        _sample("c", "Insufficient information.", None, 0.9, ground_truth=INSUFFICIENT),
        # unnecessary refusal, judge scored faithfulness 0
        _sample("d", "I cannot answer from the provided context.", 0.0, 0.1),
        _sample("e", "", None, None),
    ])

    rows = script.summarise_run(tmp_path)

    assert list(rows) == ["concise"]
    row = rows["concise"]
    assert row["n"] == 5
    assert row["answered"] == 2
    assert row["empty"] == 1
    assert row["refusals"] == {"total": 2, "correct": 1, "unnecessary": 1}
    # means over valid scores; answered-only excludes refusals and empties
    assert row["faithfulness"] == {"all": pytest.approx(0.5), "answered": pytest.approx(0.75),
                                   "valid_all": 3, "valid_answered": 2}
    assert row["answer_correctness"] == {"all": pytest.approx(0.5), "answered": pytest.approx(0.5),
                                         "valid_all": 4, "valid_answered": 2}
    # AC split by ground truth: answerable questions vs "Insufficient information"
    assert row["ac_answerable"] == pytest.approx((0.8 + 0.2 + 0.1) / 3)
    assert row["ac_insufficient"] == pytest.approx(0.9)
    assert row["n_insufficient"] == 1
    # faithfulness on the same split: the refusal on c has no score
    assert row["faith_answerable"] == pytest.approx(0.5)
    assert row["faith_insufficient"] is None
    # median answer length in words over non-empty answers: 6, 8, 2, 7 -> 6.5
    assert row["median_answer_words"] == pytest.approx(6.5)


def test_summarise_run_has_one_row_per_template_and_skips_checkpoints(script, tmp_path):
    for template in ("detailed", "concise", "answer_partial"):
        _write_cell(tmp_path, template, [_sample("a", "Paris.", 1.0, 1.0)])

    rows = script.summarise_run(tmp_path)

    assert sorted(rows) == ["answer_partial", "concise", "detailed"]
    assert all(row["n"] == 1 for row in rows.values())


def _delta(deltas, baseline, candidate, metric):
    (match,) = [d for d in deltas if (d["baseline"], d["candidate"], d["metric"])
                == (baseline, candidate, metric)]
    return match


def test_pairwise_deltas_pair_samples_by_id_on_scores_both_cells_have(script):
    cells = {
        "concise": [
            _sample("a", "Paris.", 0.5, 0.4),
            _sample("b", "Lyon.", 0.5, 0.6),
            _sample("c", "Insufficient information.", None, 0.2),
        ],
        # same questions in another order; c is now answered
        "detailed": [
            _sample("c", "Marseille is the answer.", 0.3, 0.5),
            _sample("b", "Lyon is the city.", 1.0, 0.9),
            _sample("a", "Paris is the city.", 1.0, 0.4),
        ],
    }

    deltas = script.pairwise_deltas(cells, n_boot=500, seed=1)

    faith = _delta(deltas, "concise", "detailed", "faithfulness")
    # c has no faithfulness score in concise -> only a and b are paired
    assert faith["n"] == 2
    assert faith["mean_delta"] == pytest.approx(0.5)
    assert faith["ci95"] == pytest.approx([0.5, 0.5])

    ac = _delta(deltas, "concise", "detailed", "answer_correctness")
    assert ac["n"] == 3
    assert ac["mean_delta"] == pytest.approx((0.0 + 0.3 + 0.3) / 3)
    low, high = ac["ci95"]
    assert low <= ac["mean_delta"] <= high

    refusal = _delta(deltas, "concise", "detailed", "refusal_rate")
    assert refusal["n"] == 3
    assert refusal["mean_delta"] == pytest.approx(-1 / 3)


def test_pairwise_deltas_cover_every_template_pair_once(script):
    cells = {t: [_sample("a", "Paris.", 1.0, 1.0)]
             for t in ("concise", "detailed", "answer_partial")}

    deltas = script.pairwise_deltas(cells, n_boot=100, seed=0)

    pairs = {(d["baseline"], d["candidate"]) for d in deltas}
    assert pairs == {("concise", "detailed"), ("concise", "answer_partial"),
                     ("detailed", "answer_partial")}
    assert {d["metric"] for d in deltas} == set(script.DELTA_METRICS)

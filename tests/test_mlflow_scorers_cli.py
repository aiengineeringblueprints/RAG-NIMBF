"""Tests for the re-score CLI (issue #50): python -m benchmark.mlflow_scorers."""

from __future__ import annotations

import pytest

from benchmark import mlflow_scorers


MANIFEST = """
experiment_name: rescore-cli
dataset:
  sample_size: 2
matrix:
  retrieval_top_k: [3]
"""


@pytest.fixture
def manifest_path(tmp_path, monkeypatch):
    monkeypatch.delenv("BENCHMARK_CONFIG_FILE", raising=False)
    path = tmp_path / "rescore.yaml"
    path.write_text(MANIFEST.strip(), encoding="utf-8")
    return path


@pytest.fixture
def recorded_scoring(monkeypatch):
    calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_score(run_id, names, endpoint, **kwargs):
        calls.append((run_id, tuple(names)))
        return {"mlflow_judge_gold_doc_hit_mean": 1.0}

    monkeypatch.setattr(mlflow_scorers, "score_run_traces", fake_score)
    import benchmark.tracking
    import benchmark.tracing

    monkeypatch.setattr(benchmark.tracing, "setup_tracing", lambda: "file:/tmp/fake")
    monkeypatch.setattr(benchmark.tracking, "setup_mlflow", lambda: None)
    from benchmark.mlflow_scorers import JudgeEndpoint

    monkeypatch.setattr(
        mlflow_scorers,
        "resolve_judge_endpoint",
        lambda config: JudgeEndpoint(
            base_url="http://localhost", api_key="k", model_uri="ollama::critic"
        ),
    )
    return calls


def test_cli_scores_each_run_with_given_scorers(manifest_path, recorded_scoring, capsys):
    exit_code = mlflow_scorers.main(
        ["run-a", "run-b", "--scorers", "gold_doc_hit,answer_match", "--manifest", str(manifest_path)]
    )

    assert exit_code == 0
    assert recorded_scoring == [
        ("run-a", ("gold_doc_hit", "answer_match")),
        ("run-b", ("gold_doc_hit", "answer_match")),
    ]
    out = capsys.readouterr().out
    assert "mlflow_judge_gold_doc_hit_mean = 1.0000" in out


def test_cli_accepts_llm_judge_names(manifest_path, recorded_scoring):
    assert mlflow_scorers.main(
        ["run-a", "--scorers", "correctness", "--manifest", str(manifest_path)]
    ) == 0
    assert recorded_scoring == [("run-a", ("correctness",))]


def test_cli_rejects_unknown_scorer(manifest_path, recorded_scoring, capsys):
    with pytest.raises(SystemExit) as excinfo:
        mlflow_scorers.main(
            ["run-a", "--scorers", "made_up", "--manifest", str(manifest_path)]
        )

    assert excinfo.value.code != 0
    assert recorded_scoring == []
    assert "unknown scorers: made_up" in capsys.readouterr().err


def test_cli_requires_a_manifest(monkeypatch, recorded_scoring, capsys):
    monkeypatch.delenv("BENCHMARK_CONFIG_FILE", raising=False)

    with pytest.raises(SystemExit) as excinfo:
        mlflow_scorers.main(["run-a", "--scorers", "gold_doc_hit"])

    assert excinfo.value.code != 0
    assert recorded_scoring == []
    assert "no manifest" in capsys.readouterr().err


def test_cli_uses_benchmark_config_file_env(monkeypatch, tmp_path, recorded_scoring):
    manifest = tmp_path / "env.yaml"
    manifest.write_text(MANIFEST.strip(), encoding="utf-8")
    monkeypatch.setenv("BENCHMARK_CONFIG_FILE", str(manifest))

    assert mlflow_scorers.main(["run-a", "--scorers", "gold_doc_hit"]) == 0
    assert recorded_scoring == [("run-a", ("gold_doc_hit",))]

"""Post-hoc RAGAS evaluation of a finished run directory."""

import json

import pytest
from test_config import _make_config

from benchmark.evaluation import EvaluationResult
from benchmark.reporting.exports import write_json_report
from benchmark.reporting.models import (
    BenchmarkResultExtended,
    BenchmarkRun,
    PerSampleResult,
)
from benchmark.reporting.ragas_rescore import main, rescore_run


def _sample(i: int, contexts: tuple[str, ...]) -> PerSampleResult:
    return PerSampleResult(
        question=f"q{i}",
        ground_truth=f"gt{i}",
        answer=f"answer {i}",
        contexts=contexts,
        ttft_seconds=0.1,
        total_seconds=1.0,
        token_count=5,
        tokens_per_second=5.0,
        gpu_usage=None,
        ragas_scores=None,
        sample_id=f"id{i}",
    )


def _result(name: str, samples: tuple[PerSampleResult, ...], faithfulness=None) -> BenchmarkResultExtended:
    return BenchmarkResultExtended(
        config_name=name,
        llm_model="model",
        embedding_model="emb",
        prompt_template="concise",
        chunking_strategy="recursive",
        chunk_size=512,
        chunk_overlap=64,
        num_chunks=10,
        num_questions=len(samples),
        avg_ttft_seconds=0.1,
        avg_tokens_per_second=5.0,
        avg_gpu_utilization_pct=None,
        avg_gpu_memory_used_mb=None,
        ragas_faithfulness=faithfulness,
        ragas_answer_relevancy=None,
        ragas_answer_correctness=None,
        ragas_context_precision=None,
        ragas_context_recall=None,
        ragas_semantic_similarity=None,
        total_time_seconds=1.0,
        per_sample=samples,
        ttft_stats=None,
        tps_stats=None,
        gpu_util_stats=None,
        gpu_mem_stats=None,
        ragas_faithfulness_stats=None,
        ragas_answer_relevancy_stats=None,
        ragas_answer_correctness_stats=None,
        ragas_context_precision_stats=None,
        ragas_context_recall_stats=None,
        ragas_semantic_similarity_stats=None,
    )


def _write_config(run_dir, result: BenchmarkResultExtended):
    run = BenchmarkRun(
        timestamp="20261201_120000",
        dataset_name="squad",
        dataset_subset=None,
        dataset_sample_size=2,
        system_info={},
        results=(result,),
    )
    return write_json_report(run, run_dir / "configs" / f"{result.config_name}.json")


class FakeEvaluate:
    """Stands in for the critic-LLM boundary (evaluate_results)."""

    def __init__(self):
        self.calls = []

    def __call__(self, questions, ground_truths, answers, contexts, **kwargs):
        self.calls.append({
            "questions": questions, "ground_truths": ground_truths,
            "answers": answers, "contexts": contexts, **kwargs,
        })
        return EvaluationResult(
            metric_means={"faithfulness": 0.75},
            per_sample_scores=[{"faithfulness": 0.5}, {"faithfulness": 1.0}],
            samples_with_valid_scores={"faithfulness": 2},
            critic_input_tokens=100,
            critic_output_tokens=20,
            critic_total_tokens=120,
        )


def test_rescore_run_evaluates_stored_answers_and_writes_scores(tmp_path):
    _write_config(tmp_path, _result(
        "cfg_a", (_sample(0, ("ctx a", "ctx b")), _sample(1, ("ctx b",))),
    ))
    fake = FakeEvaluate()

    rescore_run(
        tmp_path, _make_config(), label="gemma",
        metric_names=("faithfulness",), evaluate=fake,
    )

    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["questions"] == ["q0", "q1"]
    assert call["ground_truths"] == ["gt0", "gt1"]
    assert call["answers"] == ["answer 0", "answer 1"]
    assert call["contexts"] == [["ctx a", "ctx b"], ["ctx b"]]
    assert call["metric_names"] == ("faithfulness",)

    out = json.loads((tmp_path / "ragas_rescore" / "gemma" / "cfg_a.json").read_text())
    assert out["config_name"] == "cfg_a"
    assert out["metric_means"] == {"faithfulness": 0.75}
    assert out["samples_with_valid_scores"] == {"faithfulness": 2}
    assert out["critic_total_tokens"] == 120
    assert out["per_sample"] == [
        {"sample_id": "id0", "question": "q0", "ragas_scores": {"faithfulness": 0.5}},
        {"sample_id": "id1", "question": "q1", "ragas_scores": {"faithfulness": 1.0}},
    ]


def test_rescore_run_keeps_previous_ragas_means_for_comparison(tmp_path):
    _write_config(tmp_path, _result(
        "cfg_a", (_sample(0, ("c",)), _sample(1, ("c",))), faithfulness=0.4,
    ))

    rescore_run(
        tmp_path, _make_config(), label="gemma",
        metric_names=("faithfulness",), evaluate=FakeEvaluate(),
    )

    out = json.loads((tmp_path / "ragas_rescore" / "gemma" / "cfg_a.json").read_text())
    assert out["previous_metric_means"] == {"faithfulness": 0.4}


def test_rescore_run_skips_configs_already_scored_under_label(tmp_path):
    _write_config(tmp_path, _result("cfg_a", (_sample(0, ("c",)), _sample(1, ("c",)))))
    _write_config(tmp_path, _result("cfg_b", (_sample(0, ("c",)), _sample(1, ("c",)))))
    existing = tmp_path / "ragas_rescore" / "gemma" / "cfg_a.json"
    existing.parent.mkdir(parents=True)
    existing.write_text('{"config_name": "cfg_a"}')
    fake = FakeEvaluate()

    summary = rescore_run(
        tmp_path, _make_config(), label="gemma",
        metric_names=("faithfulness",), evaluate=fake,
    )

    assert len(fake.calls) == 1
    assert summary["configs"] == {"cfg_a": "already_scored", "cfg_b": "scored"}
    assert existing.read_text() == '{"config_name": "cfg_a"}'


def test_rescore_run_ignores_sidecar_json_and_skips_configs_without_answers(tmp_path):
    _write_config(tmp_path, _result("cfg_a", (_sample(0, ("c",)), _sample(1, ("c",)))))
    _write_config(tmp_path, _result("cfg_retrieve", ()))
    configs = tmp_path / "configs"
    (configs / "cfg_a_checkpoint.json").write_text('{"0": {"answer": "x"}}')
    (configs / "cfg_a_qa.json").write_text('[{"question": "q0"}]')
    fake = FakeEvaluate()

    summary = rescore_run(
        tmp_path, _make_config(), label="gemma",
        metric_names=("faithfulness",), evaluate=fake,
    )

    assert len(fake.calls) == 1
    assert summary["configs"] == {"cfg_a": "scored", "cfg_retrieve": "no_answers"}
    assert not (tmp_path / "ragas_rescore" / "gemma" / "cfg_retrieve.json").exists()


def test_rescore_run_records_evaluation_errors_without_writing_output(tmp_path):
    _write_config(tmp_path, _result("cfg_a", (_sample(0, ("c",)), _sample(1, ("c",)))))

    def failing(*args, **kwargs):
        return EvaluationResult(metric_means={}, per_sample_scores=[], error="critic down")

    summary = rescore_run(
        tmp_path, _make_config(), label="gemma",
        metric_names=("faithfulness",), evaluate=failing,
    )

    assert summary["configs"] == {"cfg_a": "error: critic down"}
    assert not (tmp_path / "ragas_rescore" / "gemma" / "cfg_a.json").exists()


class FakeRescore:
    """Stands in for rescore_run so CLI tests only check the wiring."""

    def __init__(self, configs=None):
        self.calls = []
        self.configs = configs or {"cfg_a": "scored"}

    def __call__(self, run_dir, config, *, label, metric_names):
        self.calls.append({
            "run_dir": run_dir, "config": config,
            "label": label, "metric_names": metric_names,
        })
        return {"label": label, "metrics": list(metric_names), "configs": self.configs}


def test_cli_takes_critic_and_metrics_from_manifest(tmp_path):
    (tmp_path / "configs").mkdir()
    manifest = tmp_path / "exp.yaml"
    manifest.write_text(
        "settings:\n"
        "  eval_critic_llm: qwen3:32b\n"
        "  ragas_metrics: [faithfulness, answer_relevancy]\n"
    )
    fake = FakeRescore()

    code = main([str(tmp_path), "--manifest", str(manifest)], rescore=fake)

    assert code == 0
    call = fake.calls[0]
    assert call["config"].eval_critic_llm == "qwen3:32b"
    assert call["metric_names"] == ("faithfulness", "answer_relevancy")
    assert call["label"] == "qwen3_32b"


def test_cli_flags_override_env_defaults(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    monkeypatch.setenv("EVAL_CRITIC_LLM", "gemma3:12b")
    fake = FakeRescore()

    code = main(
        [str(tmp_path), "--critic", "llama3:70b", "--metrics", "faithfulness",
         "--label", "rerun1"],
        rescore=fake,
    )

    assert code == 0
    call = fake.calls[0]
    assert call["config"].eval_critic_llm == "llama3:70b"
    assert call["metric_names"] == ("faithfulness",)
    assert call["label"] == "rerun1"


def test_cli_rejects_unknown_metric(tmp_path, capsys):
    (tmp_path / "configs").mkdir()
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "--metrics", "faithfulness,bogus"], rescore=FakeRescore())

    assert exc.value.code == 2
    assert "unknown metric(s): bogus" in capsys.readouterr().err


def test_cli_exits_nonzero_when_a_config_failed(tmp_path):
    (tmp_path / "configs").mkdir()
    fake = FakeRescore({"cfg_a": "scored", "cfg_b": "error: critic down"})

    assert main([str(tmp_path)], rescore=fake) == 1


def test_cli_rejects_run_dir_without_configs(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path / "missing")], rescore=FakeRescore())

    assert exc.value.code == 2


def test_rescore_run_flags_score_count_mismatch_as_error(tmp_path):
    _write_config(tmp_path, _result(
        "cfg_a", (_sample(0, ("c",)), _sample(1, ("c",)), _sample(2, ("c",))),
    ))

    summary = rescore_run(
        tmp_path, _make_config(), label="gemma",
        metric_names=("faithfulness",), evaluate=FakeEvaluate(),
    )

    assert summary["configs"]["cfg_a"].startswith("error: critic returned 2 scores for 3 samples")
    assert not (tmp_path / "ragas_rescore" / "gemma" / "cfg_a.json").exists()

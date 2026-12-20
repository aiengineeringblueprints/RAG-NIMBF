"""Radar proposal evaluation protocol (issue #136, spec #130)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from benchmark.orchestration.matrix import build_configs_from_spec, load_experiment_spec
from config import get_env_combinations

REGRESSION_DIR = Path(__file__).resolve().parents[1] / "experiments" / "blueprint-regression"


def _effective_config(name: str) -> dict:
    spec = load_experiment_spec(REGRESSION_DIR / name)
    (config,) = build_configs_from_spec(spec, base_configs=get_env_combinations())
    return asdict(config)


def _is_adapter_field(field: str) -> bool:
    return field in {"rag_system_adapter", "rag_adapter_accepts"} or field.startswith("enterprise_rag")


def test_screening_baseline_runs_the_blueprint_baseline_settings_on_the_internal_pipeline(monkeypatch):
    # Machine-local endpoints come from .env; any value passes validation.
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://openai-compat.invalid/v1")
    blueprint = _effective_config("baseline.yaml")
    screening = _effective_config("screening-baseline.yaml")

    changed = {field for field in blueprint if blueprint[field] != screening[field]}

    # Only the adapter differs, plus the screening rule "no RAGAS, no critic
    # calls" (spec #130, user story 7).
    assert {f for f in changed if not _is_adapter_field(f)} == {"ragas_enabled"}
    assert screening["rag_system_adapter"] == "internal"
    assert screening["ragas_enabled"] is False
    assert screening["custom_metrics_enabled"] is True
    assert screening["custom_retrieval_metrics_mode"] == "gold_doc"


# --------------------------------------------------------------------------
# compare reads the RAGAS rescore sidecar (scripts/rescore_ragas.py)
# --------------------------------------------------------------------------

import json  # noqa: E402

import pytest  # noqa: E402
import yaml  # noqa: E402
from test_regression_benchmark import (  # noqa: E402
    BASE_CONFIG,
    CRITERIA,
    _result,
    _rows,
    _write_question_set,
    _write_samples,
)

from benchmark.regression import main  # noqa: E402

N = 12


def _bert_run(bert: float) -> list[dict]:
    return [_result(f"q{i}", ground_truth=f"gt{i}", custom_scores={"bert_score_f1": bert})
            for i in range(N)]


JUDGE = {"eval_critic_llm": "openai:judge", "eval_critic_embedding": "nomic-embed-text:latest"}


def _sidecar_rows(results, scores):
    """Per-sample rows as scripts/rescore_ragas.py writes them."""
    return [
        {"index": i, "question": r["question"], "reference": r.get("ground_truth"),
         "category": "answered", "ground_truth_insufficient": False, "scores": scores}
        for i, r in enumerate(results)
    ]


def _write_rescored_run(root, results, scores=None, rows=None, config="cfg", run_config=BASE_CONFIG,
                        evaluator=JUDGE):
    """<run>/configs/<config>.samples.json.gz, the recorded run config and an
    optional <run>/ragas_rescore.json."""
    (root / "configs").mkdir(parents=True)
    if run_config is not None:
        (root / "reproducibility").mkdir()
        (root / "reproducibility" / "manifest.json").write_text(json.dumps({"configs": [run_config]}))
    report = _write_samples(root / "configs" / f"{config}.samples.json.gz", results)
    if scores is not None or rows is not None:
        per_sample = rows if rows is not None else _sidecar_rows(results, scores)
        sidecar = {"run_dir": str(root), "configs": {config: {
            "n_rescored": sum(1 for r in per_sample if r["scores"] is not None),
            "n_total": len(results), "per_sample": per_sample}}}
        if evaluator is not None:
            sidecar["configs"][config]["evaluator"] = evaluator
        (root / "ragas_rescore.json").write_text(json.dumps(sidecar))
    return report


def _compare(tmp_path, baseline, candidate, best=None):
    rows = _rows({f"q{i}": "answerable" for i in range(N)})
    for i, row in enumerate(rows):
        row["ground_truth"] = f"gt{i}"
    question_set = _write_question_set(tmp_path / "v1", rows)
    criteria = tmp_path / "criteria.yaml"
    criteria.write_text(yaml.safe_dump(CRITERIA))
    out = tmp_path / "report"
    assert main(["compare", "--question-set", str(question_set), "--criteria", str(criteria),
                 "--baseline", baseline, "--best", best or baseline, "--candidate", candidate,
                 "--out", str(out)]) == 0
    return json.loads((out / "comparison.json").read_text())


def test_compare_judges_on_answer_correctness_from_rescore_sidecars(tmp_path):
    base_results, cand_results = _bert_run(0.8), _bert_run(0.8)
    baseline = _write_rescored_run(tmp_path / "base", base_results,
                                   {"answer_correctness": 0.5, "faithfulness": 0.9})
    candidate = _write_rescored_run(tmp_path / "cand", cand_results,
                                    {"answer_correctness": 0.7, "faithfulness": 0.9})

    report = _compare(tmp_path, baseline, candidate)

    verdict = report["comparisons"]["baseline"]["verdict"]
    assert verdict["primary"] == "answer_correctness"
    assert verdict["primary_fallback"] is False
    assert verdict["decision"] == "accept"
    assert report["ragas_rescore"]["candidate"]["status"] == "merged"


def test_compare_without_rescore_sidecars_falls_back_as_before(tmp_path):
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.5))
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.7))

    report = _compare(tmp_path, baseline, candidate)

    verdict = report["comparisons"]["baseline"]["verdict"]
    assert verdict["primary"] == "bert_score_f1"
    assert verdict["primary_fallback"] is True
    assert verdict["decision"] == "accept"
    assert report["ragas_rescore"]["candidate"]["status"] == "absent"


def _compare_exit(tmp_path, baseline, candidate):
    rows = _rows({f"q{i}": "answerable" for i in range(N)})
    for i, row in enumerate(rows):
        row["ground_truth"] = f"gt{i}"
    question_set = _write_question_set(tmp_path / "v1", rows)
    criteria = tmp_path / "criteria.yaml"
    criteria.write_text(yaml.safe_dump(CRITERIA))
    return main(["compare", "--question-set", str(question_set), "--criteria", str(criteria),
                 "--baseline", baseline, "--best", baseline, "--candidate", candidate,
                 "--out", str(tmp_path / "report")])


def test_compare_ignores_a_sidecar_whose_judge_failed_on_some_samples(tmp_path, capsys):
    base_results, cand_results = _bert_run(0.5), _bert_run(0.7)
    baseline = _write_rescored_run(tmp_path / "base", base_results,
                                   {"answer_correctness": 0.9, "faithfulness": 0.9})
    # Every row is present, but the judge returned no answer_correctness for most.
    rows = _sidecar_rows(cand_results, {"answer_correctness": None, "faithfulness": 0.9})
    rows[0]["scores"] = {"answer_correctness": 0.1, "faithfulness": 0.9}
    candidate = _write_rescored_run(tmp_path / "cand", cand_results, rows=rows)

    report = _compare(tmp_path, baseline, candidate)

    assert report["comparisons"]["baseline"]["verdict"]["primary"] == "bert_score_f1"
    assert report["ragas_rescore"]["candidate"]["status"] == "partial"
    assert "rescore sidecar ignored" in capsys.readouterr().err


def test_compare_refuses_runs_rescored_by_different_judges(tmp_path, capsys):
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.5),
                                   {"answer_correctness": 0.5, "faithfulness": 0.9})
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.7),
                                    {"answer_correctness": 0.7, "faithfulness": 0.9},
                                    evaluator={**JUDGE, "eval_critic_llm": "openai:other-judge"})

    assert _compare_exit(tmp_path, baseline, candidate) == 1
    assert "rescored differently" in capsys.readouterr().err


def test_rescore_without_recorded_judge_leaves_the_comparison_unverified(tmp_path):
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.5),
                                   {"answer_correctness": 0.5, "faithfulness": 0.9}, evaluator=None)
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.7),
                                    {"answer_correctness": 0.7, "faithfulness": 0.9})

    report = _compare(tmp_path, baseline, candidate)

    assert report["config_check"]["status"] == "unverified"
    assert "baseline: rescore judge" in report["config_check"]["missing"]
    with pytest.raises(ValueError, match="config_check"):
        build_verdict_record(report, proposal_id="p", stage="confirm")


def test_compare_ignores_a_partial_rescore_sidecar(tmp_path, capsys):
    base_results, cand_results = _bert_run(0.5), _bert_run(0.7)
    baseline = _write_rescored_run(tmp_path / "base", base_results,
                                   {"answer_correctness": 0.9, "faithfulness": 0.9})
    # The rescore stopped after half of the candidate's samples.
    rows = _sidecar_rows(cand_results, {"answer_correctness": 0.1, "faithfulness": 0.1})[: N // 2]
    candidate = _write_rescored_run(tmp_path / "cand", cand_results, rows=rows)

    report = _compare(tmp_path, baseline, candidate)

    verdict = report["comparisons"]["baseline"]["verdict"]
    assert verdict["primary"] == "bert_score_f1"
    assert verdict["decision"] == "accept"
    assert report["ragas_rescore"]["candidate"]["status"] == "partial"
    assert "rescore sidecar ignored" in capsys.readouterr().err


def test_rescored_faithfulness_breach_rejects_an_otherwise_accepted_candidate(tmp_path):
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.5),
                                   {"answer_correctness": 0.5, "faithfulness": 0.9})
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.7),
                                    {"answer_correctness": 0.7, "faithfulness": 0.6})

    verdict = _compare(tmp_path, baseline, candidate)["comparisons"]["baseline"]["verdict"]

    assert verdict["decision"] == "reject"
    assert verdict["breached_guardrails"] == ["faithfulness"]


def test_compare_refuses_a_rescore_sidecar_of_another_run(tmp_path):
    cand_results = _bert_run(0.7)
    rows = _sidecar_rows([{**r, "question": "other"} for r in cand_results], {"faithfulness": 1.0})
    candidate = _write_rescored_run(tmp_path / "cand", cand_results, rows=rows)
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.5))

    with pytest.raises(ValueError, match="does not match"):
        _compare(tmp_path, baseline, candidate)


def test_compare_refuses_a_rescore_sidecar_with_other_reference_answers(tmp_path):
    cand_results = _bert_run(0.7)
    rows = _sidecar_rows([{**r, "ground_truth": "other"} for r in cand_results], {"faithfulness": 1.0})
    candidate = _write_rescored_run(tmp_path / "cand", cand_results, rows=rows)
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.5))

    with pytest.raises(ValueError, match="does not match"):
        _compare(tmp_path, baseline, candidate)


# --------------------------------------------------------------------------
# Verdict records handed back to the Radar
# --------------------------------------------------------------------------

from benchmark.regression.verdict import build_verdict_record, record_verdict  # noqa: E402


def _record(tmp_path, baseline_bert, candidate_bert, *, base_scores=None, cand_scores=None,
            stage="screen", **kwargs):
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(baseline_bert), base_scores)
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(candidate_bert), cand_scores)
    report = _compare(tmp_path, baseline, candidate)
    return build_verdict_record(report, proposal_id="arxiv-2611.02258", stage=stage,
                                date="2026-12-20", **kwargs)


def test_screening_verdict_on_the_fallback_metric_is_provisional_and_awaits_ragas(tmp_path):
    record = _record(tmp_path, 0.5, 0.7, radar_gap="hybrid-fusion")

    assert record["verdict"] == "accepted"
    assert record["proposal_id"] == "arxiv-2611.02258"
    assert record["radar_gap"] == "hybrid-fusion"
    assert record["stage"] == "screen"
    assert record["split"] == "dev"
    assert record["primary_metric"] == "bert_score_f1"
    assert record["primary_fallback"] is True
    assert record["provisional"] is True
    assert record["delta"] == pytest.approx(0.2)
    low, high = record["ci95"]
    assert low == pytest.approx(0.2) and high == pytest.approx(0.2)
    assert record["breached_guardrails"] == []
    assert record["ragas"] == "pending"
    assert record["baseline_run"].endswith("base/configs/cfg.samples.json.gz")
    assert record["candidate_run"].endswith("cand/configs/cfg.samples.json.gz")
    assert record["date"] == "2026-12-20"
    assert record["compute_cost"]["sample_seconds_total"] == pytest.approx(2.0 * N)


def test_significantly_worse_candidate_is_rejected(tmp_path):
    record = _record(tmp_path, 0.7, 0.5)

    assert record["verdict"] == "rejected"
    assert record["delta"] == pytest.approx(-0.2)


def test_unchanged_candidate_is_inconclusive_not_rejected(tmp_path):
    record = _record(tmp_path, 0.6, 0.6)

    assert record["verdict"] == "inconclusive"


def test_agreeing_rescore_confirms_the_verdict(tmp_path):
    record = _record(tmp_path, 0.5, 0.7, stage="confirm",
                     base_scores={"answer_correctness": 0.5, "faithfulness": 0.9},
                     cand_scores={"answer_correctness": 0.7, "faithfulness": 0.9})

    assert record["verdict"] == "accepted"
    assert record["primary_metric"] == "answer_correctness"
    assert record["primary_fallback"] is False
    assert record["provisional"] is False
    assert record["ragas"] == "confirmed"


def test_rescored_faithfulness_breach_vetoes_a_math_acceptance(tmp_path):
    record = _record(tmp_path, 0.5, 0.7,
                     base_scores={"answer_correctness": 0.5, "faithfulness": 0.9},
                     cand_scores={"answer_correctness": 0.7, "faithfulness": 0.6})

    assert record["verdict"] == "rejected"
    assert record["ragas"] == "vetoed"
    assert record["breached_guardrails"] == ["faithfulness"]


def test_no_verdict_is_recorded_for_unverified_run_configs(tmp_path):
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.5), run_config=None)
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.7))
    report = _compare(tmp_path, baseline, candidate)

    with pytest.raises(ValueError, match="config_check"):
        build_verdict_record(report, proposal_id="p1", stage="screen")


def test_verdict_file_keeps_one_record_per_proposal_and_stage(tmp_path):
    record = _record(tmp_path, 0.5, 0.7)
    path = tmp_path / "verdicts.json"

    record_verdict(record, path)
    record_verdict({**record, "stage": "confirm", "split": "holdout"}, path)
    record_verdict({**record, "ragas": "confirmed"}, path)

    document = json.loads(path.read_text())
    assert document["schema_version"] == 1
    assert [(v["stage"], v["ragas"]) for v in document["verdicts"]] == [
        ("screen", "confirmed"), ("confirm", "pending")]


def test_verdict_file_rejects_records_that_break_the_schema(tmp_path):
    import jsonschema

    record = _record(tmp_path, 0.5, 0.7)

    with pytest.raises(jsonschema.ValidationError):
        record_verdict({**record, "verdict": "accept"}, tmp_path / "verdicts.json")
    assert not (tmp_path / "verdicts.json").exists()


def test_cli_verdict_records_a_comparison(tmp_path):
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.5))
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.7))
    _compare(tmp_path, baseline, candidate)
    out = tmp_path / "verdicts.json"

    assert main(["verdict", "--comparison", str(tmp_path / "report" / "comparison.json"),
                 "--proposal-id", "p1", "--stage", "screen", "--radar-gap", "hybrid-fusion",
                 "--manifest", "candidate=experiments/x.yaml", "--gpu-hours", "0.5",
                 "--wall-hours", "1.25", "--out", str(out)]) == 0

    (record,) = json.loads(out.read_text())["verdicts"]
    assert record["verdict"] == "accepted"
    assert record["manifests"] == {"candidate": "experiments/x.yaml"}
    assert record["compute_cost"]["gpu_hours"] == 0.5
    assert record["compute_cost"]["wall_hours"] == 1.25

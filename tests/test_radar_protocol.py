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

import json

import pytest
import yaml
from test_regression_benchmark import (
    BASE_CONFIG,
    CRITERIA,
    _result,
    _rows,
    _write_question_set,
    _write_samples,
)

from benchmark.regression import compare_runs, main, merge_rescore
from benchmark.regression.metrics import RAGAS_METRICS

N = 40  # 38 of 40 is exactly the 95 % coverage threshold


# A candidate that answers like the reference cannot score differently: RAGAS
# gives identical judge inputs one judgment.
CHANGED = "Reboot the node."


def _bert_run(bert: float, answer: str = "Restart the service.") -> list[dict]:
    return [_result(f"q{i}", answer=answer, ground_truth=f"gt{i}", custom_scores={"bert_score_f1": bert})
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
    base_results, cand_results = _bert_run(0.8), _bert_run(0.8, CHANGED)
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


def test_compare_ignores_only_the_metric_the_judge_failed_on(tmp_path, capsys):
    base_results, cand_results = _bert_run(0.5), _bert_run(0.7)
    baseline = _write_rescored_run(tmp_path / "base", base_results,
                                   {"answer_correctness": 0.9, "faithfulness": 0.9})
    # Every row is present, but the judge returned no answer_correctness for most.
    rows = _sidecar_rows(cand_results, {"answer_correctness": None, "faithfulness": 0.9})
    rows[0]["scores"] = {"answer_correctness": 0.1, "faithfulness": 0.9}
    candidate = _write_rescored_run(tmp_path / "cand", cand_results, rows=rows)

    report = _compare(tmp_path, baseline, candidate)

    comparison = report["comparisons"]["baseline"]
    assert comparison["verdict"]["primary"] == "bert_score_f1"
    assert "answer_correctness" not in comparison["metrics"]
    assert comparison["metrics"]["faithfulness"]["n"] == N
    assert report["ragas_rescore"]["candidate"]["status"] == "merged"
    assert report["ragas_rescore"]["candidate"]["metrics"] == {
        "answer_correctness": {"judgeable": N, "scored": 1, "merged": False},
        "faithfulness": {"judgeable": N, "scored": N, "merged": True},
    }
    # The one stray score must not show up as the run's mean either.
    assert "answer_correctness" not in report["summaries"]["candidate"]["dimensions"]["correctness"]["metrics"]
    assert "answer_correctness ignored" in capsys.readouterr().err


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
# Coverage threshold: 95 % of the judgeable samples scored in both runs (#158)
# --------------------------------------------------------------------------

GOOD = {"answer_correctness": 0.7, "faithfulness": 0.9}
BASE = {"answer_correctness": 0.5, "faithfulness": 0.9}


def _rows_missing(results, scores, metric, indexes):
    rows = _sidecar_rows(results, scores)
    for i in indexes:
        rows[i]["scores"] = {**scores, metric: None}
    return rows


def _compare_with_gaps(tmp_path, metric, base_missing, cand_missing, *, base=BASE, cand=GOOD):
    base_results, cand_results = _bert_run(0.8), _bert_run(0.8, CHANGED)
    baseline = _write_rescored_run(
        tmp_path / "base", base_results, rows=_rows_missing(base_results, base, metric, base_missing))
    candidate = _write_rescored_run(
        tmp_path / "cand", cand_results, rows=_rows_missing(cand_results, cand, metric, cand_missing))
    return _compare(tmp_path, baseline, candidate)


def test_metric_at_the_coverage_threshold_is_compared_on_the_shared_samples(tmp_path):
    report = _compare_with_gaps(tmp_path, "answer_correctness", [3], [7])

    comparison = report["comparisons"]["baseline"]
    assert comparison["verdict"]["primary"] == "answer_correctness"
    assert comparison["verdict"]["decision"] == "accept"
    assert comparison["metrics"]["answer_correctness"]["n"] == N - 2
    assert comparison["ragas_coverage"]["answer_correctness"] == {
        "judgeable": N, "scored": N - 2, "left_out": 2, "empty": 0,
        "scored_baseline": N - 1, "scored_candidate": N - 1, "used": True,
    }
    markdown = (tmp_path / "report" / "report.md").read_text()
    assert "`answer_correctness`: 38 of 40 judgeable samples scored in both runs, 2 left out" in markdown


def test_coverage_is_paired_not_per_run(tmp_path):
    """Each run alone reaches 95 %, the shared samples do not."""
    report = _compare_with_gaps(tmp_path, "answer_correctness", [3, 4], [7])

    assert {r["status"] for r in report["ragas_rescore"].values()} == {"merged"}
    comparison = report["comparisons"]["baseline"]
    assert "answer_correctness" not in comparison["metrics"]
    assert comparison["ragas_coverage"]["answer_correctness"]["scored"] == N - 3
    assert comparison["ragas_coverage"]["answer_correctness"]["used"] is False
    verdict = comparison["verdict"]
    assert verdict["primary"] == "bert_score_f1"
    assert verdict["primary_fallback"] is True
    assert any("37 of 40" in r and "95 %" in r for r in verdict["reasons"])


def test_faithfulness_gap_does_not_discard_answer_correctness(tmp_path):
    report = _compare_with_gaps(tmp_path, "faithfulness", [], range(5))

    comparison = report["comparisons"]["baseline"]
    assert comparison["verdict"]["primary"] == "answer_correctness"
    assert comparison["verdict"]["primary_fallback"] is False
    assert comparison["verdict"]["skipped_guardrails"] == ["faithfulness"]
    # Below the threshold in one run: the report still states the true gap.
    assert comparison["ragas_coverage"]["faithfulness"]["left_out"] == 5
    markdown = (tmp_path / "report" / "report.md").read_text()
    guardrail = next(line for line in markdown.splitlines() if "guardrail `faithfulness` skipped" in line)
    assert "35 of 40" in guardrail


def test_metric_a_sidecar_was_not_merged_for_is_not_used_even_if_the_pairs_are_covered(tmp_path):
    """The baseline's empty answers hide candidate gaps from the paired count."""
    base_results, cand_results = _bert_run(0.8), _bert_run(0.8)
    base_rows = _sidecar_rows(base_results, BASE)
    for i in range(3):
        base_results[i]["answer"] = ""
        base_rows[i].update(category="empty", scores=None)
    baseline = _write_rescored_run(tmp_path / "base", base_results, rows=base_rows)
    candidate = _write_rescored_run(tmp_path / "cand", cand_results, rows=_rows_missing(
        cand_results, GOOD, "answer_correctness", range(3)))

    comparison = _compare(tmp_path, baseline, candidate)["comparisons"]["baseline"]

    coverage = comparison["ragas_coverage"]["answer_correctness"]
    assert (coverage["scored"], coverage["judgeable"], coverage["used"]) == (N - 3, N - 3, False)
    assert any("rescore of one run covers less than 95 %" in r for r in comparison["verdict"]["reasons"])


def test_rows_without_rebuildable_context_count_as_missing(tmp_path):
    base_results, cand_results = _bert_run(0.5), _bert_run(0.7)
    rows = _sidecar_rows(cand_results, GOOD)
    for row in rows[:3]:
        row.update(category="no_context", scores=None)
    baseline = _write_rescored_run(tmp_path / "base", base_results, BASE)
    candidate = _write_rescored_run(tmp_path / "cand", cand_results, rows=rows)

    report = _compare(tmp_path, baseline, candidate)

    assert report["ragas_rescore"]["candidate"]["status"] == "partial"
    assert "3 without rebuildable context" in report["ragas_rescore"]["candidate"]["reason"]
    coverage = report["comparisons"]["baseline"]["ragas_coverage"]["answer_correctness"]
    assert (coverage["judgeable"], coverage["left_out"], coverage["used"]) == (N, 3, False)


def test_empty_answers_are_not_judgeable(tmp_path):
    cand_results = _bert_run(0.8)
    rows = _sidecar_rows(cand_results, GOOD)
    for i in range(10):
        cand_results[i]["answer"] = " "
        rows[i].update(category="empty", scores=None)
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.8), BASE)
    candidate = _write_rescored_run(tmp_path / "cand", cand_results, rows=rows)

    comparison = _compare(tmp_path, baseline, candidate)["comparisons"]["baseline"]

    assert comparison["verdict"]["primary"] == "answer_correctness"
    coverage = comparison["ragas_coverage"]["answer_correctness"]
    assert (coverage["judgeable"], coverage["scored"], coverage["left_out"], coverage["empty"]) == (
        N - 10, N - 10, 0, 10)


def test_sidecar_in_one_run_only_names_the_run_without_scores(tmp_path):
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.5))
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.7), GOOD)

    report = _compare(tmp_path, baseline, candidate)

    verdict = report["comparisons"]["baseline"]["verdict"]
    assert verdict["primary"] == "bert_score_f1"
    assert any("not scored in both runs" in r and "baseline 0, candidate 40" in r for r in verdict["reasons"])
    record = build_verdict_record(report, proposal_id="p", stage="screen")
    assert record["ragas"] == "pending"


def test_no_coverage_is_reported_when_neither_run_has_ragas_scores(tmp_path):
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.5))
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.7))

    assert _compare(tmp_path, baseline, candidate)["comparisons"]["baseline"]["ragas_coverage"] == {}


def test_merged_metric_replaces_in_run_scores_on_every_row(tmp_path):
    """In-run and rescore judge may differ, so one metric never holds both."""
    results = [{**r, "ragas_scores": {"answer_correctness": 0.1, "faithfulness": 0.2}} for r in _bert_run(0.8)]
    rows = _rows_missing(results, GOOD, "answer_correctness", [0])
    for i in range(5):
        rows[i]["scores"] = {**rows[i]["scores"], "faithfulness": None}
    report_path = _write_rescored_run(tmp_path / "run", results, rows=rows)

    merged, status = merge_rescore(report_path, results)

    assert [r["ragas_scores"]["answer_correctness"] for r in merged] == [None] + [0.7] * (N - 1)
    # Below the threshold the in-run scores stay, untouched by the sidecar.
    assert {r["ragas_scores"]["faithfulness"] for r in merged} == {0.2}
    assert status["metrics"]["faithfulness"]["merged"] is False
    assert results[0]["ragas_scores"] == {"answer_correctness": 0.1, "faithfulness": 0.2}


def test_sidecar_without_per_sample_rows_is_reported_as_such(tmp_path, capsys):
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(0.5), BASE)
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.7), GOOD)
    path = tmp_path / "cand" / "ragas_rescore.json"
    path.write_text(json.dumps({"configs": {"cfg": {"n_rescored": N, "n_total": N}}}))

    report = _compare(tmp_path, baseline, candidate)

    assert report["ragas_rescore"]["candidate"]["status"] == "partial"
    assert "no per-sample rows" in capsys.readouterr().err


def test_judges_are_only_compared_on_metrics_both_runs_merged(tmp_path):
    """A sidecar metric that is ignored cannot make the runs incomparable."""
    base_results, cand_results = _bert_run(0.5), _bert_run(0.7)
    baseline = _write_rescored_run(
        tmp_path / "base", base_results, rows=_rows_missing(base_results, BASE, "faithfulness", range(5)))
    candidate = _write_rescored_run(
        tmp_path / "cand", cand_results, rows=_rows_missing(cand_results, GOOD, "answer_correctness", range(5)),
        evaluator={**JUDGE, "eval_critic_llm": "openai:other-judge"})

    report = _compare(tmp_path, baseline, candidate)

    assert report["config_check"]["status"] == "ok"
    assert not {"answer_correctness", "faithfulness"} & set(report["comparisons"]["baseline"]["metrics"])


def test_in_run_scores_are_held_to_the_same_threshold():
    def run(value, missing):
        return [{**r, "ragas_scores": {"answer_correctness": None if i in missing else value}}
                for i, r in enumerate(_bert_run(0.8))]

    accepted = compare_runs(run(0.5, {0}), run(0.7, {1}), criteria=CRITERIA)
    dropped = compare_runs(run(0.5, {0}), run(0.7, {1, 2}), criteria=CRITERIA)

    assert accepted["verdict"]["primary"] == "answer_correctness"
    assert dropped["verdict"]["primary"] == "bert_score_f1"


def _with_in_run(results, scores):
    return [{**r, "ragas_scores": dict(scores)} for r in results]


IN_RUN_JUDGE = {k: BASE_CONFIG[k] for k in ("eval_critic_llm", "eval_critic_embedding")}


def test_rescored_metric_is_not_compared_with_in_run_scores_of_another_judge(tmp_path, capsys):
    """The candidate's sidecar missed the threshold, so its in-run scores stayed."""
    base_results = _with_in_run(_bert_run(0.8), BASE)
    cand_results = _with_in_run(_bert_run(0.8), GOOD)
    baseline = _write_rescored_run(tmp_path / "base", base_results, BASE)
    candidate = _write_rescored_run(tmp_path / "cand", cand_results, rows=_rows_missing(
        cand_results, GOOD, "answer_correctness", range(5)))

    assert _compare_exit(tmp_path, baseline, candidate) == 1
    err = capsys.readouterr().err
    assert "answer_correctness" in err and "in-run" in err


def test_rescored_metric_is_compared_with_in_run_scores_of_the_same_judge(tmp_path):
    # Same model, written without the default provider prefix.
    judge = {**IN_RUN_JUDGE, "eval_critic_embedding": "nomic-embed-text:latest"}
    baseline = _write_rescored_run(tmp_path / "base", _with_in_run(_bert_run(0.8), BASE))
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.8), GOOD, evaluator=judge)

    report = _compare(tmp_path, baseline, candidate)

    assert report["config_check"]["status"] == "ok"
    assert report["comparisons"]["baseline"]["verdict"]["primary"] == "answer_correctness"


def test_in_run_scores_without_a_recorded_judge_leave_a_rescore_unverified(tmp_path):
    config = {k: v for k, v in BASE_CONFIG.items() if k not in IN_RUN_JUDGE}
    baseline = _write_rescored_run(
        tmp_path / "base", _with_in_run(_bert_run(0.8), BASE), run_config=config)
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.8), GOOD, run_config=config)

    check = _compare(tmp_path, baseline, candidate)["config_check"]

    assert check["status"] == "unverified"
    assert "baseline: in-run judge" in check["missing"]


def test_in_run_comparison_is_not_affected_by_the_rescore_judge_check(tmp_path):
    config = {k: v for k, v in BASE_CONFIG.items() if k not in IN_RUN_JUDGE}
    baseline = _write_rescored_run(
        tmp_path / "base", _with_in_run(_bert_run(0.8), BASE), run_config=config)
    candidate = _write_rescored_run(
        tmp_path / "cand", _with_in_run(_bert_run(0.8), GOOD), run_config=config)

    report = _compare(tmp_path, baseline, candidate)

    assert report["config_check"]["status"] == "ok"
    assert report["comparisons"]["baseline"]["verdict"]["primary"] == "answer_correctness"


def test_reference_judges_do_not_matter_when_the_candidate_has_no_score(tmp_path):
    baseline = _write_rescored_run(tmp_path / "base", _with_in_run(_bert_run(0.5), BASE))
    best = _write_rescored_run(tmp_path / "best", _bert_run(0.5), BASE)
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(0.7))

    report = _compare(tmp_path, baseline, candidate, best=best)

    assert report["comparisons"]["baseline"]["verdict"]["primary"] == "bert_score_f1"


@pytest.mark.parametrize("failure", ["judge", "error entry", "no context"])
def test_metric_without_any_successful_score_is_reported_with_its_gap(tmp_path, failure):
    none = {"answer_correctness": None, "faithfulness": None}
    paths = []
    for name, bert in (("base", 0.5), ("cand", 0.7)):
        results = _bert_run(bert)
        rows = _sidecar_rows(results, none if failure == "judge" else None)
        if failure == "no context":
            for row in rows:
                row["category"] = "no_context"
        paths.append(_write_rescored_run(tmp_path / name, results, rows=rows))
        if failure == "error entry":
            (tmp_path / name / "ragas_rescore.json").write_text(
                json.dumps({"configs": {"cfg": {"error": "critic down"}}}))

    report = _compare(tmp_path, *paths)

    comparison = report["comparisons"]["baseline"]
    for metric in RAGAS_METRICS:
        assert comparison["ragas_coverage"][metric] == {
            "judgeable": N, "scored": 0, "left_out": N, "empty": 0,
            "scored_baseline": 0, "scored_candidate": 0, "used": False,
        }
    assert any("answer_correctness not scored in both runs: baseline 0, candidate 0 of 40" in r
               for r in comparison["verdict"]["reasons"])
    if failure == "error entry":
        assert "critic down" in report["ragas_rescore"]["candidate"]["reason"]
    record = build_verdict_record(report, proposal_id="p", stage="screen")
    record_verdict(record, tmp_path / "verdicts.json")
    assert record["ragas"] == "pending"


def test_messages_state_the_threshold_constant(tmp_path, monkeypatch):
    monkeypatch.setattr("benchmark.regression.metrics.MIN_RAGAS_COVERAGE", 0.975)

    report = _compare_with_gaps(tmp_path, "answer_correctness", [], [3, 4])

    assert "below 97.5 %" in report["ragas_rescore"]["candidate"]["reason"]
    assert any("below 97.5 %" in r for r in report["comparisons"]["baseline"]["verdict"]["reasons"])


def test_empty_answers_stay_out_even_when_they_carry_a_score():
    """In-run RAGAS judges empty answers too."""
    def run(value, answer):
        return _with_in_run(_bert_run(0.8, answer), {"answer_correctness": value})

    baseline, candidate = run(0.5, "Restart the service."), run(0.7, CHANGED)
    for i in range(10):
        candidate[i].update(answer="", ragas_scores={"answer_correctness": 0.0})

    comparison = compare_runs(baseline, candidate, criteria=CRITERIA)

    coverage = comparison["ragas_coverage"]["answer_correctness"]
    assert (coverage["judgeable"], coverage["scored"], coverage["empty"]) == (N - 10, N - 10, 10)
    assert comparison["metrics"]["answer_correctness"]["n"] == N - 10
    assert comparison["metrics"]["answer_correctness"]["delta"] == pytest.approx(0.2)
    # Other metrics keep comparing all pairs.
    assert comparison["metrics"]["bert_score_f1"]["n"] == N


# --------------------------------------------------------------------------
# Verdict records handed back to the Radar
# --------------------------------------------------------------------------

from benchmark.regression.verdict import build_verdict_record, record_verdict


def _record(tmp_path, baseline_bert, candidate_bert, *, base_scores=None, cand_scores=None,
            stage="screen", **kwargs):
    baseline = _write_rescored_run(tmp_path / "base", _bert_run(baseline_bert), base_scores)
    candidate = _write_rescored_run(tmp_path / "cand", _bert_run(candidate_bert, CHANGED), cand_scores)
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


def test_verdict_record_carries_the_number_of_left_out_samples(tmp_path):
    report = _compare_with_gaps(tmp_path, "answer_correctness", [3], [7])

    record = build_verdict_record(report, proposal_id="p", stage="confirm")
    record_verdict(record, tmp_path / "verdicts.json")

    assert record["ragas"] == "confirmed"
    assert record["ragas_coverage"]["answer_correctness"]["left_out"] == 2
    assert record["ragas_coverage"]["faithfulness"]["left_out"] == 0


def test_verdict_awaits_ragas_while_the_primary_metric_is_below_the_threshold(tmp_path):
    report = _compare_with_gaps(tmp_path, "answer_correctness", [], range(5))

    record = build_verdict_record(report, proposal_id="p", stage="screen")

    assert "faithfulness" in report["comparisons"]["baseline"]["metrics"]
    assert record["ragas"] == "pending"
    assert record["provisional"] is True


def test_covered_guardrail_vetoes_even_when_the_primary_is_below_the_threshold(tmp_path):
    base_results, cand_results = _bert_run(0.5), _bert_run(0.7)
    baseline = _write_rescored_run(tmp_path / "base", base_results, BASE)
    candidate = _write_rescored_run(tmp_path / "cand", cand_results, rows=_rows_missing(
        cand_results, {**GOOD, "faithfulness": 0.6}, "answer_correctness", range(5)))
    report = _compare(tmp_path, baseline, candidate)

    record = build_verdict_record(report, proposal_id="p", stage="screen")

    assert record["verdict"] == "rejected"
    assert record["ragas"] == "vetoed"


def test_records_written_before_the_coverage_field_stay_valid(tmp_path):
    old = _record(tmp_path, 0.5, 0.7)
    del old["ragas_coverage"]

    record_verdict(old, tmp_path / "verdicts.json")
    document = record_verdict({**old, "stage": "confirm", "ragas_coverage": {}}, tmp_path / "verdicts.json")

    assert len(document["verdicts"]) == 2

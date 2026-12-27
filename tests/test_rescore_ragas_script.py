"""scripts/rescore_ragas.py: per-sample scores and answered-only means."""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

from benchmark.evaluation import EvaluationResult

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "rescore_ragas.py"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("rescore_ragas_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def corpus(tmp_path, script):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "doc-a.md").write_text("Alpha document. " * 10)
    (root / "doc-b.md").write_text("Beta document. " * 10)
    return script.Corpus(str(root), chunk_size=0, chunk_overlap=0)


def _sample(question, answer, ground_truth="gt", source="doc-a.md"):
    return {
        "question": question,
        "answer": answer,
        "ground_truth": ground_truth,
        "retrieval_metadata": [{"source": source}],
    }


def _write_run(run_dir: Path, name: str, samples: list[dict]) -> None:
    configs = run_dir / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    with gzip.open(configs / f"{name}.samples.json.gz", "wt") as fh:
        json.dump({"results": [samples]}, fh)


class FakeEvaluate:
    """Critic boundary: returns the queued per-sample scores in input order.

    Like the real ``evaluate_results``, a judge failure on one sample is a
    ``None`` score and the mean is taken over the valid scores only.
    """

    def __init__(self, scores_by_answer: dict[str, dict]):
        self.scores_by_answer = scores_by_answer
        self.calls = []
        self.metric_calls = []

    def __call__(self, questions, ground_truths, answers, contexts, *, metric_names, **kwargs):
        self.calls.append(list(answers))
        self.metric_calls.append(tuple(metric_names))
        per_sample = [{m: self.scores_by_answer[a][m] for m in metric_names} for a in answers]
        means, valid = {}, {}
        for metric in metric_names:
            values = [s[metric] for s in per_sample if s.get(metric) is not None]
            valid[metric] = len(values)
            if values:
                means[metric] = sum(values) / len(values)
        return EvaluationResult(
            metric_means=means,
            per_sample_scores=per_sample,
            samples_with_valid_scores=valid,
        )


SCORES = {
    "Alpha is first.": {"faithfulness": 0.9, "answer_correctness": 0.8},
    "Insufficient information.": {"faithfulness": 0.0, "answer_correctness": 0.1},
    "Beta is second.": {"faithfulness": None, "answer_correctness": 0.6},
    "Yes.": {"faithfulness": 0.5, "answer_correctness": 0.4},
}


def test_answered_means_exclude_refusals_and_raw_means_keep_them(tmp_path, script, corpus):
    _write_run(tmp_path, "cfg", [
        _sample("q1", "Alpha is first."),
        _sample("q2", "Insufficient information."),
        _sample("q3", "Yes."),
    ])

    out = script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))

    cfg = out["configs"]["cfg"]
    assert cfg["metric_means"]["faithfulness"] == pytest.approx((0.9 + 0.0 + 0.5) / 3)
    assert cfg["metric_means_answered"]["faithfulness"] == pytest.approx(0.7)
    assert cfg["metric_means_answered"]["answer_correctness"] == pytest.approx(0.6)
    assert cfg["answer_categories"] == {"answered": 2, "refusal": 1, "empty": 0, "no_context": 0}


def test_empty_answers_and_judge_errors_are_counted_per_sample(tmp_path, script, corpus):
    _write_run(tmp_path, "cfg", [
        _sample("q1", "Alpha is first."),
        _sample("q2", "   "),
        _sample("q3", "Beta is second."),
    ])

    fake = FakeEvaluate(SCORES)
    out = script.rescore_run(str(tmp_path), corpus, evaluate=fake)

    cfg = out["configs"]["cfg"]
    assert fake.calls == [["Alpha is first.", "Beta is second."]]
    assert cfg["answer_categories"]["empty"] == 1
    assert cfg["judge_errors"] == {"faithfulness": 1, "answer_correctness": 0}
    assert cfg["judge_errors_by_category"]["faithfulness"] == {"answered": 1, "refusal": 0}
    assert [s["category"] for s in cfg["per_sample"]] == ["answered", "empty", "answered"]
    assert cfg["per_sample"][1]["scores"] is None
    assert cfg["per_sample"][2]["scores"] == {"faithfulness": None, "answer_correctness": 0.6}


def test_refusals_on_insufficient_ground_truth_are_counted_as_correct(tmp_path, script, corpus):
    _write_run(tmp_path, "cfg", [
        _sample("q1", "Insufficient information.", ground_truth="Insufficient information."),
        _sample("q2", "Insufficient information.", ground_truth="Paris"),
        _sample("q3", "Alpha is first."),
    ])

    out = script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))

    cfg = out["configs"]["cfg"]
    assert cfg["refusals"] == {"total": 2, "on_insufficient_ground_truth": 1, "unnecessary": 1}


def test_config_filter_and_resume_skip_configs(tmp_path, script, corpus):
    _write_run(tmp_path, "cfg-aaa", [_sample("q1", "Alpha is first.")])
    _write_run(tmp_path, "cfg-bbb", [_sample("q1", "Yes.")])
    _write_run(tmp_path, "cfg-ccc", [_sample("q1", "Yes.")])
    fake = FakeEvaluate(SCORES)

    script.rescore_run(str(tmp_path), corpus, evaluate=fake,
                       config_filter=("aaa", "bbb"), out_name="v2.json")
    script.rescore_run(str(tmp_path), corpus, evaluate=fake,
                       config_filter=("aaa", "bbb"), out_name="v2.json")

    assert len(fake.calls) == 2
    out = json.loads((tmp_path / "v2.json").read_text())
    assert sorted(out["configs"]) == ["cfg-aaa", "cfg-bbb"]


# --------------------------------------------------------------------------
# Rerun on a run that already has a sidecar: retry missing scores only
# --------------------------------------------------------------------------


@pytest.fixture
def judge(monkeypatch):
    def use(llm="openai:judge", embedding="nomic-embed-text:latest"):
        monkeypatch.setenv("EVAL_CRITIC_LLM", llm)
        monkeypatch.setenv("EVAL_CRITIC_EMBEDDING", embedding)
    use()
    return use


def _sidecar(run_dir, name="cfg"):
    return json.loads((run_dir / "ragas_rescore.json").read_text())["configs"][name]


def _edit_sidecar(run_dir, edit):
    path = run_dir / "ragas_rescore.json"
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


def test_rerun_judges_only_the_missing_metric_of_the_rows_missing_it(tmp_path, script, corpus, judge):
    _write_run(tmp_path, "cfg", [
        _sample("q1", "Alpha is first."), _sample("q2", "Beta is second."), _sample("q3", " "),
    ])
    script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))
    # A second judgement would score everything differently.
    retry = FakeEvaluate({
        "Alpha is first.": {"faithfulness": 0.1, "answer_correctness": 0.1},
        "Beta is second.": {"faithfulness": 0.7, "answer_correctness": 0.1},
    })

    script.rescore_run(str(tmp_path), corpus, evaluate=retry)

    assert retry.calls == [["Beta is second."]]
    assert retry.metric_calls == [("faithfulness",)]
    cfg = _sidecar(tmp_path)
    assert [row["scores"] for row in cfg["per_sample"]] == [
        {"faithfulness": 0.9, "answer_correctness": 0.8},
        {"faithfulness": 0.7, "answer_correctness": 0.6},
        None,
    ]
    assert cfg["metric_means"]["faithfulness"] == pytest.approx(0.8)
    assert cfg["samples_with_valid_scores"] == {"faithfulness": 2, "answer_correctness": 2}
    assert cfg["judge_errors"] == {"faithfulness": 0, "answer_correctness": 0}
    assert cfg["n_rescored"] == 2


def test_rerun_of_a_complete_sidecar_calls_no_judge(tmp_path, script, corpus, judge):
    _write_run(tmp_path, "cfg", [_sample("q1", "Alpha is first."), _sample("q2", "")])
    script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))
    before = _sidecar(tmp_path)
    judge(llm="openai:other-judge")  # nothing to merge, so nothing to refuse
    retry = FakeEvaluate(SCORES)

    script.rescore_run(str(tmp_path), corpus, evaluate=retry)

    assert retry.calls == []
    assert _sidecar(tmp_path) == before


def test_retry_that_fails_again_keeps_the_recorded_scores(tmp_path, script, corpus, judge):
    _write_run(tmp_path, "cfg", [_sample("q1", "Alpha is first."), _sample("q2", "Beta is second.")])
    script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))
    before = _sidecar(tmp_path)

    script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))
    assert _sidecar(tmp_path) == before

    def broken(**kwargs):
        return EvaluationResult(metric_means={}, per_sample_scores=[], error="critic down")

    with pytest.raises(script.RetryError, match="critic down"):
        script.rescore_run(str(tmp_path), corpus, evaluate=broken)
    assert _sidecar(tmp_path) == before


@pytest.mark.parametrize("recorded", [
    {"eval_critic_llm": "openai:other", "eval_critic_embedding": "nomic-embed-text:latest"}, None,
])
def test_retry_refuses_to_mix_judges(tmp_path, script, corpus, judge, recorded):
    _write_run(tmp_path, "cfg", [_sample("q1", "Alpha is first."), _sample("q2", "Beta is second.")])
    script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))
    _edit_sidecar(tmp_path, lambda d: d["configs"]["cfg"].update(evaluator=recorded))
    # A config that is not in the sidecar yet is still scored.
    _write_run(tmp_path, "new", [_sample("q1", "Yes.")])
    before = _sidecar(tmp_path)
    retry = FakeEvaluate(SCORES)

    with pytest.raises(script.RetryError, match="judge"):
        script.rescore_run(str(tmp_path), corpus, evaluate=retry)

    assert retry.calls == [["Yes."]]
    assert _sidecar(tmp_path) == before
    assert _sidecar(tmp_path, "new")["n_rescored"] == 1


def test_retry_refuses_contexts_rebuilt_with_another_chunking(tmp_path, script, corpus, judge):
    _write_run(tmp_path, "cfg", [_sample("q1", "Beta is second.")])
    script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))
    corpus.chunk_size = 256

    with pytest.raises(script.RetryError, match="chunk"):
        script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))


def test_retry_refuses_a_sidecar_of_other_samples(tmp_path, script, corpus, judge):
    _write_run(tmp_path, "cfg", [_sample("q1", "Beta is second.")])
    script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))
    _write_run(tmp_path, "cfg", [_sample("other", "Beta is second.")])

    with pytest.raises(script.RetryError, match="does not match"):
        script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))


def test_retry_judges_rows_whose_context_can_be_rebuilt_now(tmp_path, script, corpus, judge):
    _write_run(tmp_path, "cfg", [
        _sample("q1", "Alpha is first."),
        _sample("q2", "Yes.", source="doc-c.md"),
        _sample("q3", "Yes.", source="never.md"),
    ])
    script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))
    assert _sidecar(tmp_path)["answer_categories"]["no_context"] == 2
    corpus.docs["doc-c.md"] = "Gamma document."
    retry = FakeEvaluate(SCORES)

    script.rescore_run(str(tmp_path), corpus, evaluate=retry)

    cfg = _sidecar(tmp_path)
    assert retry.calls == [["Yes."]]
    assert [row["category"] for row in cfg["per_sample"]] == ["answered", "answered", "no_context"]
    assert cfg["n_rescored"] == 2


def test_rerun_with_only_unrebuildable_rows_left_has_nothing_to_retry(tmp_path, script, corpus, judge):
    _write_run(tmp_path, "cfg", [
        _sample("q1", "Alpha is first."), _sample("q2", "Yes.", source="never.md"),
    ])
    script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))
    before = _sidecar(tmp_path)
    judge(llm="openai:other-judge")
    retry = FakeEvaluate(SCORES)

    script.rescore_run(str(tmp_path), corpus, evaluate=retry)

    assert retry.calls == []
    assert _sidecar(tmp_path) == before


def test_older_sidecar_without_per_sample_rows_is_left_alone(tmp_path, script, corpus, judge, capsys):
    _write_run(tmp_path, "cfg", [_sample("q1", "Alpha is first.")])
    old = {"n_rescored": 1, "n_total": 1, "samples_with_valid_scores": {"faithfulness": 1}}
    (tmp_path / "ragas_rescore.json").write_text(json.dumps({"configs": {"cfg": old}}))
    fake = FakeEvaluate(SCORES)

    script.rescore_run(str(tmp_path), corpus, evaluate=fake)

    assert fake.calls == []
    assert _sidecar(tmp_path) == old
    assert "--out-name" in capsys.readouterr().out


def test_cli_reports_a_refused_retry_and_continues_with_the_next_run(
    tmp_path, script, corpus, judge, monkeypatch, capsys
):
    runs = [tmp_path / "run1", tmp_path / "run2"]
    fake = FakeEvaluate(SCORES)
    monkeypatch.setattr(script, "evaluate_results", fake)
    for run in runs:
        _write_run(run, "cfg", [_sample("q1", "Beta is second.")])
    script.rescore_run(str(runs[0]), corpus)
    judge(llm="openai:other-judge")
    monkeypatch.setattr("sys.argv", ["rescore_ragas.py", "--corpus", str(tmp_path / "corpus"),
                                     "--chunk-size", "0", "--chunk-overlap", "0", *map(str, runs)])

    assert script.main() == 1

    assert "judge" in capsys.readouterr().err
    assert _sidecar(runs[1])["evaluator"]["eval_critic_llm"] == "openai:other-judge"

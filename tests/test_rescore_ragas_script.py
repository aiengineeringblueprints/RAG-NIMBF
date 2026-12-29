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
        self.contexts = []

    def __call__(self, questions, ground_truths, answers, contexts, *, metric_names, **kwargs):
        self.calls.append(list(answers))
        self.metric_calls.append(tuple(metric_names))
        self.contexts.append([list(c) for c in contexts])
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


# --------------------------------------------------------------------------
# Runs that stored their contexts (internal adapter): judged on exactly those
# --------------------------------------------------------------------------


def _write_run_with_contexts(run_dir, name, samples, contexts):
    """Split report layout: one context table, referenced by ``context_ids``."""
    configs = run_dir / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    with gzip.open(configs / f"{name}.samples.json.gz", "wt") as fh:
        json.dump({"format": 1, "contexts": contexts, "results": [samples]}, fh)


def _internal_sample(question, answer, context_ids):
    # The internal adapter's metadata names no corpus document.
    return {"question": question, "answer": answer, "ground_truth": "gt",
            "retrieval_metadata": [{"gold_doc_id": "dataset-doc-0"} for _ in context_ids],
            "context_ids": context_ids}


def test_stored_contexts_are_judged_without_a_corpus(tmp_path, script, judge):
    _write_run_with_contexts(tmp_path, "cfg", [
        _internal_sample("q1", "Alpha is first.", [0, 1]), _internal_sample("q2", "Yes.", [2, 0]),
    ], ["c0", "c1", "c2"])
    fake = FakeEvaluate(SCORES)

    script.rescore_run(str(tmp_path), None, evaluate=fake)

    assert fake.contexts == [[["c0", "c1"], ["c2", "c0"]]]
    cfg = _sidecar(tmp_path)
    assert cfg["n_rescored"] == 2
    assert cfg["contexts"] == {"source": "stored"}
    assert "chunking" not in json.loads((tmp_path / "ragas_rescore.json").read_text())


def test_stored_contexts_win_over_rebuildable_ones(tmp_path, script, corpus, judge):
    sample = {**_sample("q1", "Yes."), "context_ids": [0]}
    # Retrieved nothing: an exact fact, not a reason to replay the search.
    nothing = {**_sample("q2", "Yes."), "context_ids": []}
    _write_run_with_contexts(tmp_path, "cfg", [sample, nothing], ["the exact chunk"])
    fake = FakeEvaluate(SCORES)

    script.rescore_run(str(tmp_path), corpus, evaluate=fake)

    assert fake.contexts == [[["the exact chunk"]]]
    assert [r["category"] for r in _sidecar(tmp_path)["per_sample"]] == ["answered", "no_context"]


def test_rebuilt_contexts_record_their_chunking(tmp_path, script, corpus, judge):
    # Reports that kept an empty context table are rebuilt as before.
    _write_run_with_contexts(tmp_path, "cfg", [{**_sample("q1", "Yes."), "context_ids": []}], [])
    fake = FakeEvaluate(SCORES)

    script.rescore_run(str(tmp_path), corpus, evaluate=fake)

    assert fake.contexts == [[["Alpha document. " * 10]]]
    assert _sidecar(tmp_path)["contexts"] == {"source": "rebuilt", "chunk_size": 0, "chunk_overlap": 0}


def test_retry_on_stored_contexts_ignores_the_chunk_settings(tmp_path, script, corpus, judge):
    _write_run_with_contexts(tmp_path, "cfg", [_internal_sample("q1", "Beta is second.", [0])], ["c0"])
    script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))
    corpus.chunk_size = 256
    retry = FakeEvaluate({"Beta is second.": {"faithfulness": 0.7, "answer_correctness": 0.1}})

    script.rescore_run(str(tmp_path), corpus, evaluate=retry)

    assert retry.contexts == [[["c0"]]]
    assert _sidecar(tmp_path)["per_sample"][0]["scores"] == {"faithfulness": 0.7, "answer_correctness": 0.6}
    assert _sidecar(tmp_path)["contexts"] == {"source": "stored"}


def test_retry_keeps_the_context_source_of_the_recorded_scores(tmp_path, script, corpus, judge, capsys):
    """An older sidecar was scored on rebuilt contexts although the run stored its own."""
    _write_run(tmp_path, "cfg", [_sample("q1", "Alpha is first."), _sample("q2", "Beta is second.")])
    script.rescore_run(str(tmp_path), corpus, evaluate=FakeEvaluate(SCORES))

    def as_before(data):
        del data["configs"]["cfg"]["contexts"]
        data["chunking"] = {"chunk_size": 0, "chunk_overlap": 0}

    _edit_sidecar(tmp_path, as_before)
    _write_run_with_contexts(tmp_path, "cfg", [
        {**_sample("q1", "Alpha is first."), "context_ids": [0]},
        {**_sample("q2", "Beta is second."), "context_ids": [0]},
    ], ["stored"])
    retry = FakeEvaluate(SCORES)

    with pytest.raises(script.RetryError, match="--corpus"):
        script.rescore_run(str(tmp_path), None, evaluate=retry)
    assert retry.calls == []
    script.rescore_run(str(tmp_path), corpus, evaluate=retry)

    assert retry.contexts == [[["Alpha document. " * 10]]]
    assert "rebuilt contexts" in capsys.readouterr().out


def test_cli_needs_a_corpus_only_for_runs_without_stored_contexts(
    tmp_path, script, judge, monkeypatch, capsys
):
    stored, bare = tmp_path / "stored", tmp_path / "bare"
    _write_run_with_contexts(stored, "cfg", [_internal_sample("q1", "Yes.", [0])], ["c0"])
    _write_run(bare, "cfg", [_sample("q1", "Yes.")])
    fake = FakeEvaluate(SCORES)
    monkeypatch.setattr(script, "evaluate_results", fake)

    monkeypatch.setattr("sys.argv", ["rescore_ragas.py", str(stored)])
    assert script.main() == 0
    monkeypatch.setattr("sys.argv", ["rescore_ragas.py", str(bare)])
    assert script.main() == 1

    assert len(fake.calls) == 1
    assert "--corpus" in _sidecar(bare)["error"]


# --------------------------------------------------------------------------
# --interleave: several runs judged in one mixed queue
# --------------------------------------------------------------------------


def _two_runs(tmp_path):
    runs = [tmp_path / "base", tmp_path / "cand"]
    _write_run(runs[0], "cfg", [_sample("q1", "Alpha is first."), _sample("q2", "Beta is second.")])
    _write_run(runs[1], "cfg", [_sample("q1", "Yes."), _sample("q2", "Insufficient information.")])
    return runs


def test_interleaved_rescore_judges_every_run_within_each_batch(tmp_path, script, corpus, judge):
    base, cand = _two_runs(tmp_path)
    fake = FakeEvaluate(SCORES)

    script.rescore_interleaved([str(base), str(cand)], corpus, evaluate=fake, batch_size=2)

    assert [sorted(call) for call in fake.calls] == [
        ["Alpha is first.", "Yes."], ["Beta is second.", "Insufficient information."],
    ]
    assert [row["scores"] for row in _sidecar(base)["per_sample"]] == [SCORES["Alpha is first."], SCORES["Beta is second."]]
    assert [row["scores"] for row in _sidecar(cand)["per_sample"]] == [SCORES["Yes."], SCORES["Insufficient information."]]
    assert _sidecar(cand)["evaluator"]["eval_critic_llm"] == "openai:judge"


def test_interleaved_rerun_keeps_finished_batches_and_judges_the_rest(tmp_path, script, corpus, judge):
    base, cand = _two_runs(tmp_path)
    runs = [str(base), str(cand)]
    first = FakeEvaluate(SCORES)

    def critic_dies_after_one_batch(**kwargs):
        if first.calls:
            return EvaluationResult(metric_means={}, per_sample_scores=[], error="critic down")
        return first(**kwargs)

    with pytest.raises(script.RetryError, match="critic down"):
        script.rescore_interleaved(runs, corpus, evaluate=critic_dies_after_one_batch, batch_size=2)
    assert _sidecar(base)["n_rescored"] == 1
    retry = FakeEvaluate(SCORES)

    script.rescore_interleaved(runs, corpus, evaluate=retry, batch_size=2)

    # The q1 batch is done; only the q2 batch is left.
    assert sorted(a for call in retry.calls for a in call) == ["Beta is second.", "Insufficient information."]
    assert _sidecar(base)["n_rescored"] == 2
    assert _sidecar(cand)["n_rescored"] == 2


def test_interleaved_rescore_refuses_to_mix_judges(tmp_path, script, corpus, judge):
    base, cand = _two_runs(tmp_path)
    script.rescore_run(str(base), corpus, evaluate=FakeEvaluate(SCORES))
    before = _sidecar(base)
    judge(llm="openai:other-judge")
    fake = FakeEvaluate(SCORES)

    with pytest.raises(script.RetryError, match="judge"):
        script.rescore_interleaved([str(base), str(cand)], corpus, evaluate=fake)

    assert _sidecar(base) == before
    assert _sidecar(cand)["n_rescored"] == 2


def test_cli_interleave_judges_all_runs_together(tmp_path, script, corpus, judge, monkeypatch):
    base, cand = _two_runs(tmp_path)
    fake = FakeEvaluate(SCORES)
    monkeypatch.setattr(script, "evaluate_results", fake)
    monkeypatch.setattr("sys.argv", [
        "rescore_ragas.py", "--interleave", "--batch-size", "4", "--corpus", str(tmp_path / "corpus"),
        "--chunk-size", "0", "--chunk-overlap", "0", str(base), str(cand),
    ])

    assert script.main() == 0

    assert [len(call) for call in fake.calls] == [4]


def test_interleaved_rerun_restores_the_category_of_a_row_that_got_its_context(tmp_path, script, corpus, judge):
    # The second sample gives the first pass something to judge, so it leaves a sidecar.
    _write_run(tmp_path, "cfg", [_sample("q1", "Yes.", source="doc-c.md"), _sample("q2", "Alpha is first.")])
    script.rescore_interleaved([str(tmp_path)], corpus, evaluate=FakeEvaluate(SCORES))
    assert _sidecar(tmp_path)["answer_categories"]["no_context"] == 1
    corpus.docs["doc-c.md"] = "Gamma document."

    script.rescore_interleaved([str(tmp_path)], corpus, evaluate=FakeEvaluate(SCORES))

    cfg = _sidecar(tmp_path)
    assert cfg["answer_categories"] == {"answered": 2, "refusal": 0, "empty": 0, "no_context": 0}
    assert cfg["metric_means_answered"]["faithfulness"] == pytest.approx(0.7)


def test_interleaved_rescore_records_runs_with_nothing_to_judge(tmp_path, script, corpus, judge):
    _write_run(tmp_path, "cfg", [_sample("q1", " "), _sample("q2", "Yes.", source="never.md")])
    fake = FakeEvaluate(SCORES)

    script.rescore_interleaved([str(tmp_path)], corpus, evaluate=fake)

    assert fake.calls == []
    assert _sidecar(tmp_path)["n_rescored"] == 0
    assert _sidecar(tmp_path)["answer_categories"] == {"answered": 0, "refusal": 0, "empty": 1, "no_context": 1}

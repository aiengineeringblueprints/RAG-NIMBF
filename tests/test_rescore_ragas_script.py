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

    def __call__(self, questions, ground_truths, answers, contexts, **kwargs):
        self.calls.append(list(answers))
        per_sample = [dict(self.scores_by_answer[a]) for a in answers]
        means, valid = {}, {}
        for metric in ("faithfulness", "answer_correctness"):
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


def test_long_answer_with_a_caveat_counts_as_answered(script):
    answer = (
        "The TechCrunch article reports that Binance withdrew its offer to acquire "
        "FTX after due diligence, and the CNBC article reports that the CEO stepped "
        "down; the context does not mention the exact date of the withdrawal, but "
        "both events concern the same exchange collapse in November."
    )

    assert script.classify_answer(answer) == "answered"
    assert script.classify_answer("The context does not contain this.") == "refusal"
    assert script.classify_answer("") == "empty"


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

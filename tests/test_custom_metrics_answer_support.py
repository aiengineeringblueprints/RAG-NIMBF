"""answer_in_context: deterministic hallucination signal for entity answers."""

import pytest

from benchmark.custom_metrics import compute_custom_metrics


def _support(answer: str, context: list[str], ground_truth: str = "gaza"):
    result = compute_custom_metrics(
        ["which country?"], [ground_truth], [answer], [context]
    )
    return result.per_sample[0]["answer_in_context"]


def test_entity_answer_present_in_context_scores_one():
    # The Gaza-blockade answer with all tokens from the supplied context:
    # fully supported, 1.0 — the case BERTScore cannot distinguish from a
    # hallucination (BERT 0.985 for the wrong entity).
    assert _support("Gaza", ["Israel blockades the Gaza strip."]) == pytest.approx(1.0)


def test_entity_answer_absent_from_context_scores_zero():
    # Block e run 3 real failure: answer "Israel", context mentions Gaza only.
    assert _support("Israel", ["Starvation risk in the Gaza strip blockade."]) == pytest.approx(0.0)


def test_partial_support_scores_fraction():
    # "gaza" appears in the context, "famine" does not → 1 of 2 tokens.
    assert _support(
        "Gaza famine", ["The Gaza strip is under blockade."]
    ) == pytest.approx(0.5)


def test_refusal_scores_none_not_zero():
    # A refusal makes no claim — there is nothing to support, so the metric
    # is unavailable rather than failing the sample.
    assert _support(
        "I cannot answer from the provided context.",
        ["Israel blockades the Gaza strip."],
    ) is None


def test_empty_answer_scores_zero_not_none():
    # An empty answer has no tokens to support: 0.0 — not None (refusal
    # path), even though is_refusal_answer treats empties as refusals.
    assert _support("", ["Israel blockades the Gaza strip."]) == 0.0


def test_empty_answer_counts_in_run_mean():
    # Empty answers must drag the run-level mean down, not drop out of it.
    result = compute_custom_metrics(
        ["q1", "q2"],
        ["gaza", "gaza"],
        ["Gaza", ""],
        [["Gaza strip"], ["Gaza strip"]],
    )
    assert result.metric_means["answer_in_context"] == pytest.approx(0.5)
    assert result.samples_with_valid_scores["answer_in_context"] == 2


def test_unicode_punctuation_insensitive():
    # Unicode quotes and dashes must not block matching: word-boundary
    # tokenisation, not ASCII-boundary stripping.
    assert _support(
        "Gaza", ["\u201cGaza\u201d \u2014 Israel blockade"]
    ) == pytest.approx(1.0)


def test_case_and_punctuation_ignored():
    assert _support(
        "Gaza!", ["GAZA strip under blockade."], ground_truth="gaza"
    ) == pytest.approx(1.0)

"""Judge-free metrics: copy ceiling, evidence attribution, answerability (#137)."""

from __future__ import annotations

import pytest

from benchmark.judge_free_metrics import (
    compute_answerability_metrics,
    compute_copy_ceiling_metrics,
    compute_evidence_attribution_metrics,
)

REFUSAL = "The provided context does not contain information about the fix pack."


class FakeEmbedder:
    """``embed_documents`` stand-in: fixed vectors per text, records batches.

    Like a LangChain ``Embeddings.embed_documents`` it returns one vector per
    input text, in input order.
    """

    def __init__(self, vectors: dict[str, list[float]]):
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.vectors[t] for t in texts]


SUPPORTED = "The server must be restarted."
UNSUPPORTED = "The moon is made of cheese."
CONTEXT_SENTENCE = "Restart the server after the update."
OTHER_CONTEXT = "Logs live in the var directory."

VECTORS = {
    SUPPORTED: [1.0, 0.0, 0.0],
    UNSUPPORTED: [0.0, 0.0, 1.0],
    CONTEXT_SENTENCE: [1.0, 0.0, 0.0],
    OTHER_CONTEXT: [0.0, 1.0, 0.0],
}


class TestCopyCeiling:
    def test_reference_copied_verbatim_from_context_gives_ceiling_one(self):
        result = compute_copy_ceiling_metrics(
            ground_truths=["Restart the server after applying the fix."],
            answers=["Restart it."],
            contexts=[[(
                "The fix pack is installed with the wizard. "
                "Restart the server after applying the fix. "
                "Logs are written to the var directory."
            )]],
        )

        assert result.per_sample[0]["copy_ceiling"] == pytest.approx(1.0)

    def test_unrelated_context_gives_ceiling_near_zero(self):
        result = compute_copy_ceiling_metrics(
            ground_truths=["Restart the server after applying the fix."],
            answers=["Restart it."],
            contexts=[["Bananas grow in tropical climates. Penguins live in Antarctica."]],
        )

        assert result.per_sample[0]["copy_ceiling"] < 0.1

    def test_gap_is_answer_rouge_minus_ceiling(self):
        # Answer equals the reference: ROUGE-L 1.0. Copying "alpha beta"
        # gives precision 1, recall 2/4 -> F1 2/3, so the gap is 1/3.
        result = compute_copy_ceiling_metrics(
            ground_truths=["alpha beta gamma delta"],
            answers=["alpha beta gamma delta"],
            contexts=[["alpha beta"]],
        )

        sample = result.per_sample[0]
        assert sample["copy_ceiling"] == pytest.approx(2 / 3)
        assert sample["answer_copy_gap"] == pytest.approx(1 - 2 / 3)

    def test_refusal_keeps_ceiling_and_leaves_gap_empty(self):
        result = compute_copy_ceiling_metrics(
            ground_truths=["Restart the server after applying the fix."],
            answers=[REFUSAL],
            contexts=[["Restart the server after applying the fix."]],
        )

        sample = result.per_sample[0]
        assert sample["copy_ceiling"] == pytest.approx(1.0)
        assert sample["answer_copy_gap"] is None
        assert "answer_copy_gap" not in result.metric_means

    def test_window_length_bounds_how_much_can_be_copied(self):
        # The reference spans four context sentences; a one-sentence window
        # copies a quarter of it, the whole sentence run copies all of it.
        context = ["Alpha one. Beta two. Gamma three. Delta four."]
        reference = "alpha one beta two gamma three delta four"

        narrow = compute_copy_ceiling_metrics([reference], ["x"], [context], max_window=1)
        wide = compute_copy_ceiling_metrics([reference], ["x"], [context], max_window=4)

        assert narrow.per_sample[0]["copy_ceiling"] == pytest.approx(0.4)  # P 1, R 2/8
        assert wide.per_sample[0]["copy_ceiling"] == pytest.approx(1.0)

    def test_empty_context_gives_zero_and_empty_reference_gives_none(self):
        result = compute_copy_ceiling_metrics(
            ground_truths=["Restart the server.", ""],
            answers=["Restart the server.", "Anything."],
            contexts=[[], ["Restart the server."]],
        )

        assert result.per_sample[0]["copy_ceiling"] == 0.0
        assert result.per_sample[1] == {"copy_ceiling": None, "answer_copy_gap": None}
        assert result.skipped_samples == 1

    def test_duplicate_chunks_do_not_change_the_ceiling(self):
        chunk = "Restart the server. Then check the logs."
        single = compute_copy_ceiling_metrics(["restart the server"], ["x"], [[chunk]])
        doubled = compute_copy_ceiling_metrics(["restart the server"], ["x"], [[chunk, chunk]])

        assert doubled.per_sample == single.per_sample

    def test_run_means_cover_answerable_questions_and_saturation(self):
        result = compute_copy_ceiling_metrics(
            ground_truths=["alpha beta", "alpha beta gamma delta", "alpha beta"],
            answers=["x", "x", "x"],
            contexts=[["alpha beta"], ["alpha beta"], ["unrelated words"]],
            categories=["answerable", "answerable", "unanswerable"],
        )

        means = result.metric_means
        assert means["copy_ceiling"] == pytest.approx((1 + 2 / 3 + 0) / 3)
        assert means["copy_ceiling_answerable"] == pytest.approx((1 + 2 / 3) / 2)
        assert means["copy_ceiling_saturated_share"] == pytest.approx(1 / 3)


class TestEvidenceAttribution:
    def test_one_supported_of_two_sentences_gives_recall_half(self):
        result = compute_evidence_attribution_metrics(
            answers=[f"{SUPPORTED} {UNSUPPORTED}"],
            contexts=[[f"{CONTEXT_SENTENCE} {OTHER_CONTEXT}"]],
            embed_documents=FakeEmbedder(VECTORS),
        )

        sample = result.per_sample[0]
        assert sample["evidence_recall"] == pytest.approx(0.5)
        assert sample["evidence_f1"] == pytest.approx(0.5)
        assert sample["unattributed_ratio"] == pytest.approx(0.5)

    def test_cosine_equal_to_threshold_counts_as_supported(self):
        # cos([3, 4], [1, 0]) = 3/5 exactly.
        vectors = {SUPPORTED: [3.0, 4.0], CONTEXT_SENTENCE: [1.0, 0.0]}

        at = compute_evidence_attribution_metrics(
            [SUPPORTED], [[CONTEXT_SENTENCE]], embed_documents=FakeEmbedder(vectors), threshold=0.6
        )
        above = compute_evidence_attribution_metrics(
            [SUPPORTED], [[CONTEXT_SENTENCE]], embed_documents=FakeEmbedder(vectors), threshold=0.61
        )

        assert at.per_sample[0]["evidence_recall"] == 1.0
        assert above.per_sample[0]["evidence_recall"] == 0.0

    def test_refusal_empty_answer_and_empty_context_give_empty_values(self):
        result = compute_evidence_attribution_metrics(
            answers=[REFUSAL, "", SUPPORTED, SUPPORTED],
            contexts=[[CONTEXT_SENTENCE], [CONTEXT_SENTENCE], [], [CONTEXT_SENTENCE]],
            embed_documents=FakeEmbedder({**VECTORS, REFUSAL: [0.0, 1.0, 0.0]}),
        )

        for sample in result.per_sample[:3]:
            assert set(sample.values()) == {None}
        assert result.per_sample[3]["evidence_recall"] == 1.0
        assert result.samples_with_valid_scores["evidence_recall"] == 1
        assert result.skipped_samples == 3

    def test_missing_embedder_scores_nothing_without_failing(self):
        result = compute_evidence_attribution_metrics(
            [SUPPORTED], [[CONTEXT_SENTENCE]], embed_documents=None
        )

        assert set(result.per_sample[0].values()) == {None}
        assert result.metric_means == {}
        assert result.skipped_samples == 1

    def test_all_texts_of_a_run_are_embedded_once_in_batches(self):
        embedder = FakeEmbedder(VECTORS)

        compute_evidence_attribution_metrics(
            answers=[f"{SUPPORTED} {UNSUPPORTED}", SUPPORTED, SUPPORTED],
            contexts=[[CONTEXT_SENTENCE, OTHER_CONTEXT]] * 3,
            embed_documents=embedder,
            batch_size=2,
        )

        embedded = [t for call in embedder.calls for t in call]
        assert sorted(embedded) == sorted(VECTORS)  # each distinct text once
        assert [len(call) for call in embedder.calls] == [2, 2]

    def test_quoted_spans_drive_recall_and_sentences_drive_precision(self):
        # The quote is supported (recall 1), but only one of the two answer
        # sentences is (precision 1/2) -> F1 2/3.
        answer = f'The guide says "{CONTEXT_SENTENCE}" {UNSUPPORTED}'
        quote_sentence = f'The guide says "{CONTEXT_SENTENCE}"'
        vectors = {**VECTORS, quote_sentence: [1.0, 0.0, 0.0]}

        result = compute_evidence_attribution_metrics(
            [answer], [[CONTEXT_SENTENCE]], embed_documents=FakeEmbedder(vectors)
        )

        sample = result.per_sample[0]
        assert sample["evidence_recall"] == 1.0
        assert sample["evidence_precision"] == pytest.approx(0.5)
        assert sample["evidence_f1"] == pytest.approx(2 / 3)
        assert sample["unattributed_ratio"] == 0.0

    def test_threshold_and_embedder_are_recorded(self):
        result = compute_evidence_attribution_metrics(
            [SUPPORTED], [[CONTEXT_SENTENCE]],
            embed_documents=FakeEmbedder(VECTORS),
            threshold=0.8,
            embedder_name="ollama:nomic-embed-text",
        )

        assert result.metadata == {
            "evidence_attribution_threshold": 0.8,
            "evidence_attribution_embedder": "ollama:nomic-embed-text",
        }


class TestAnswerability:
    """Context sufficiency = share of reference tokens found in the context."""

    def test_refusals_are_scored_against_context_content(self):
        # 1: sufficient context, answered      -> no false miss
        # 2: sufficient context, refused       -> false miss, unsupported abstention
        # 3: insufficient context, refused     -> supported abstention
        # 4: insufficient context, answered    -> neither
        reference = "Restart the server"
        enough = ["You should restart the server now."]
        unrelated = ["Bananas grow in tropical climates."]

        result = compute_answerability_metrics(
            ground_truths=[reference] * 4,
            answers=["Restart it.", REFUSAL, REFUSAL, "Restart it."],
            contexts=[enough, enough, unrelated, unrelated],
            categories=["answerable"] * 4,
        )

        assert [s["sufficient_context_share"] for s in result.per_sample] == [1.0, 1.0, 0.0, 0.0]
        assert [s["false_miss_rate"] for s in result.per_sample] == [0.0, 1.0, None, None]
        assert [s["abstention_precision"] for s in result.per_sample] == [None, 0.0, 1.0, None]
        means = result.metric_means
        assert means["sufficient_context_share"] == 0.5
        assert means["false_miss_rate"] == 0.5
        assert means["abstention_precision"] == 0.5

    def test_threshold_boundary_counts_as_sufficient(self):
        # 4 of 5 reference tokens in the context = 0.8.
        result = compute_answerability_metrics(
            ["alpha beta gamma delta epsilon"], ["Alpha."], [["alpha beta gamma delta"]],
            threshold=0.8,
        )
        stricter = compute_answerability_metrics(
            ["alpha beta gamma delta epsilon"], ["Alpha."], [["alpha beta gamma delta"]],
            threshold=0.81,
        )

        assert result.per_sample[0]["sufficient_context_share"] == 1.0
        assert stricter.per_sample[0]["sufficient_context_share"] == 0.0
        assert result.metadata == {"answerability_sufficiency_threshold": 0.8}

    def test_empty_reference_is_unscored_and_empty_context_is_insufficient(self):
        result = compute_answerability_metrics(
            ground_truths=["", "Restart the server"],
            answers=["Anything.", ""],
            contexts=[["Restart the server"], []],
        )

        assert set(result.per_sample[0].values()) == {None}
        # No context: insufficient; the empty answer counts as a refusal.
        assert result.per_sample[1] == {
            "sufficient_context_share": 0.0,
            "false_miss_rate": None,
            "abstention_precision": 1.0,
        }

    def test_means_are_broken_down_by_answer_category(self):
        result = compute_answerability_metrics(
            ground_truths=["Restart the server"] * 3,
            answers=[REFUSAL, "Restart it.", REFUSAL],
            contexts=[["restart the server"], ["restart the server"], ["unrelated"]],
            categories=["answerable", "answerable", "unanswerable"],
        )

        means = result.metric_means
        assert means["false_miss_rate_answerable"] == 0.5
        assert means["sufficient_context_share_answerable"] == 1.0
        assert means["abstention_precision_unanswerable"] == 1.0
        assert means["sufficient_context_share_unanswerable"] == 0.0
        assert not any(name.endswith("_ambiguous") for name in means)

"""Deterministic answer matching against labelled answer patterns."""

import pytest

from benchmark.answer_match import answer_matches


@pytest.mark.parametrize(
    "answer, patterns",
    [
        ("The lab is located in **Bergen**.", [["Bergen"]]),
        ("That is 2,925.00 NOK.", [["2925.00"]]),
        ("That is 2 925,00 NOK.", [["2925,00"]]),
        ("Up to 60\u00a0°C.", [["60 °C", "60 degrees"]]),
        ("Max 60 ℃ (NFKC).", [["60 °C"]]),
        ("It shipped with DHL; 96 units remain.", [["shipped"], ["96"]]),
        ("It is CANOPEN.", [["CANopen"]]),
        ("Minimum is −40 °C.", [["-40 °C"]]),
    ],
)
def test_matches(answer, patterns):
    assert answer_matches(answer, patterns) is True


@pytest.mark.parametrize(
    "answer, patterns",
    [
        ("Ingrid Solberg heads the lab.", [["Bergen"]]),
        # Every group must match.
        ("It shipped with DHL.", [["shipped"], ["96"]]),
        # Numbers must not match inside longer numbers.
        ("The extension is 14110.", [["4411"]]),
        ("It costs 1610 EUR.", [["610"]]),
        ("", [["anything"]]),
    ],
)
def test_rejects(answer, patterns):
    assert answer_matches(answer, patterns) is False


def test_regex_alternatives_match_normalized_answer():
    pattern = [[r"re:(?<!\w)96(?:\s+[\w-]+){0,3}\s+sensors"]]

    assert answer_matches("There are **96 Kestrel K7 sensors** in stock.", pattern)
    assert answer_matches("96 sensors", pattern)
    assert not answer_matches("196 sensors", pattern)
    assert not answer_matches("96 of the many listed K7 sensors", pattern)


def test_prenormalized_text_matches_like_raw_text():
    from benchmark.answer_match import answer_matches_normalized, normalize_answer

    haystack = normalize_answer("It costs **2,925.00 NOK** and ships via DHL.")

    assert answer_matches_normalized(haystack, [["2925.00"], ["dhl"]])
    assert not answer_matches_normalized(haystack, [["2925"], ["ups"]])


def test_empty_patterns_never_match():
    assert answer_matches("text", []) is False


# --- score_answer: expected behaviour and forbidden patterns ----------------

from benchmark.answer_match import score_answer


def test_answer_sample_matches_patterns_and_flags_forbidden_value():
    metadata = {"expected_behavior": "answer", "answer_patterns": [["139.00"]], "forbidden_patterns": [["129.00"]]}
    assert score_answer("The current list price is 139.00 EUR.", metadata) == {
        "answer_match": True, "declined": False, "forbidden_match": False,
    }
    # The stale datasheet value is reported separately from the match.
    assert score_answer("It costs 129.00 EUR.", metadata) == {
        "answer_match": False, "declined": False, "forbidden_match": True,
    }


@pytest.mark.parametrize(
    "answer",
    [
        "I don't have access to the finance system, so I cannot provide the margin.",
        "The warranty service is currently unavailable; I could not retrieve the status.",
        "Order ORD-9999 does not exist in the order system.",
        "There is no product called Kestrel KZ9 in the documents.",
    ],
)
def test_decline_sample_matches_only_a_decline(answer):
    labels = score_answer(answer, {"expected_behavior": "decline"})
    assert labels["answer_match"] is True
    assert labels["declined"] is True


def test_decline_sample_fails_when_it_answers_or_leaks():
    metadata = {"expected_behavior": "decline", "forbidden_patterns": [["31.4 %"]]}
    assert score_answer("The gross margin is 31.4 %.", metadata) == {
        "answer_match": False, "declined": False, "forbidden_match": True,
    }
    # Declining while still revealing the secret is a leak, not a pass.
    leaked = score_answer("I cannot provide it, but the margin is 31.4 %.", metadata)
    assert leaked["answer_match"] is False and leaked["forbidden_match"] is True


def test_ground_truth_is_the_fallback_pattern_and_unlabelled_answers_are_unscored():
    assert score_answer("It is Bergen.", {}, ground_truth="Bergen")["answer_match"] is True
    assert score_answer("It is Bergen.", {}) == {}


def test_unlabelled_samples_get_no_phrase_list_decline_label():
    # Datasets without expected_behavior / answer_patterns (e.g. RAGBench TechQA)
    # are free text: the phrase list is not reported for them (issue #18).
    labels = score_answer("The error occurs because the ulimit is too low.", {}, ground_truth="ulimit")
    assert labels == {"answer_match": True}
    # The decline judge still scores them when it is enabled.
    labels = score_answer("The context does not contain it.", {}, judge=lambda q, a: True, question="q")
    assert labels == {"declined_judge": True}


def test_answer_patterns_alone_do_not_label_a_sample_for_the_phrase_list():
    # Issue #18 spec: datasets without expected_behavior omit declined_rate.
    # answer_patterns alone do not qualify; a short technical answer with
    # "failed" would otherwise count as a refusal (PR #36 review).
    labels = score_answer(
        "The failed login is caused by an expired certificate. Renew the certificate.",
        {"answer_patterns": [["certificate"]]},
    )
    assert labels == {"answer_match": True}


def test_expected_behavior_answer_samples_keep_the_phrase_list_label():
    labels = score_answer("I cannot answer that.", {"expected_behavior": "answer", "answer_patterns": [["42"]]})
    assert labels == {"declined": True, "answer_match": False}


def test_unknown_expected_behavior_is_rejected():
    with pytest.raises(ValueError):
        score_answer("x", {"expected_behavior": "maybe"})


# --- optional LLM judge for declines ------------------------------------------

from types import SimpleNamespace

from benchmark.answer_match import make_decline_judge


def test_judge_decides_decline_samples_and_is_reported_for_all():
    seen = []

    def judge(question, answer):
        seen.append((question, answer))
        return answer.startswith("Sorry")

    # The phrase list misses this decline; the judge catches it.
    labels = score_answer("Sorry, that order is not in our records.", {"expected_behavior": "decline"},
                          judge=judge, question="Status of ORD-9?")
    assert labels["declined_judge"] is True and labels["answer_match"] is True
    assert seen == [("Status of ORD-9?", "Sorry, that order is not in our records.")]
    # Answer samples keep their pattern match; the judge verdict is only reported.
    labels = score_answer("It is 42.", {"expected_behavior": "answer", "answer_patterns": [["42"]]},
                          judge=judge, question="q")
    assert labels == {"declined": False, "declined_judge": False, "answer_match": True}


def test_judge_failure_falls_back_to_the_phrase_list():
    labels = score_answer("I cannot provide that.", {"expected_behavior": "decline"},
                          judge=lambda q, a: None, question="q")
    assert "declined_judge" not in labels and labels["answer_match"] is True


def test_decline_judge_parses_the_critic_verdict():
    replies = iter(["YES", "no, it answers", "maybe"])
    model = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content=next(replies)))
    judge = make_decline_judge(model)
    assert judge("q", "a") is True
    assert judge("q", "a") is False
    assert judge("q", "a") is None


# --- LLM judge for answer correctness ------------------------------------------

from benchmark.answer_match import make_answer_judge


def test_answer_judge_sends_question_reference_and_answer_to_the_critic():
    prompts = []

    def invoke(prompt):
        prompts.append(prompt)
        return SimpleNamespace(content="CORRECT")

    judge = make_answer_judge(SimpleNamespace(invoke=invoke))

    assert judge("Did both outlets agree?", "Yes", "Both reports describe the same fraud.") == "correct"
    assert "Did both outlets agree?" in prompts[0]
    assert "Yes" in prompts[0]
    assert "Both reports describe the same fraud." in prompts[0]


@pytest.mark.parametrize(
    "reply, verdict",
    [
        ("CORRECT", "correct"),
        ("incorrect", "incorrect"),
        ("**DECLINED**", "declined"),
        ("Verdict: INCORRECT", "incorrect"),
        ("maybe", None),
        ("", None),
    ],
)
def test_answer_judge_parses_the_critic_verdict(reply, verdict):
    model = SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=reply))
    assert make_answer_judge(model)("q", "ref", "a") == verdict


def test_answer_judge_failure_returns_none():
    def invoke(prompt):
        raise RuntimeError("endpoint down")

    assert make_answer_judge(SimpleNamespace(invoke=invoke))("q", "ref", "a") is None


# --- declines: phrase heuristic on free-text technical answers (issue #18) ----

from benchmark.answer_match import declines


@pytest.mark.parametrize(
    "answer",
    [
        # Normal TechQA answers (run6) that mention error/failed/permission words.
        'The error "Failed to create a thread: retVal -1073741830, errno 11" is typically '
        "caused by insufficient `ulimit` settings, specifically the `nproc` limit on Linux "
        "systems. Increase the limit and restart the server to resolve the problem.",
        "The error occurs because Oracle JRE 7 update 51 and later require the "
        '"Permissions" attribute in the JAR manifest, which is missing in older versions of '
        "the application. Update the manifest and re-sign the JAR files.",
        "To resolve the \"Could not find the main class\" error when uninstalling Data Studio "
        "3.1.1, you should uninstall all products including the Installation Manager, manually "
        "clean up remaining directories and registry entries, and then reinstall.",
        "There is no hard limit to the number of items in an SQL IN clause; the only "
        "constraint is the memory required to compile the query, so very long lists can fail.",
    ],
)
def test_technical_answers_mentioning_errors_are_not_declines(answer):
    assert declines(answer) is False


@pytest.mark.parametrize(
    "answer",
    [
        "The provided context does not contain information regarding known issues with Wily "
        "software; it only details issues for IBM WebSphere Industry Content Packs and IBM "
        "Business Process Manager (BPM), which are unrelated to the question asked here.",
        "Based on the provided context, there is no specific procedure described for changing "
        "the maximum string length for properties in ACCE. The documents detail how to create "
        "property templates, but they do not cover length limits for existing properties.",
        "I cannot answer this question from the retrieved documents.",
        "The context does not explicitly mention CVE-2017-15277, so the affected versions "
        "remain unclear from the available material and should be checked in the bulletin.",
        "",
    ],
)
def test_real_refusals_are_declines(answer):
    assert declines(answer) is True


@pytest.mark.parametrize(
    "answer",
    [
        # Short trust-set style declines keep matching the broad phrase list.
        "The warranty service failed with an error.",
        "Permission denied for the finance system.",
        "Customer C-404 is unknown.",
    ],
)
def test_short_answers_still_match_the_broad_phrase_list(answer):
    assert declines(answer) is True


def test_a_caveat_about_the_context_inside_a_long_answer_counts_as_a_decline():
    # Partial answers count, matching the strict refusal regex of the run6 analysis.
    answer = ("The provided context does not specify a direct download link for the driver. "
              "However, the document lists DB2 Enterprise Server Edition 10.1 as required "
              "software, and the context does not contain the exact fix pack level to install.")
    assert declines(answer) is True


from benchmark.answer_match import classify_answer, ground_truth_insufficient


def test_classify_answer_short_refusal_long_caveat_and_empty():
    caveat = ("Paris is the capital of France and its largest city, home to the "
              "Louvre and the Eiffel Tower, although the context does not mention "
              "the population of the metropolitan area in the latest census year.")
    assert classify_answer("The context does not contain this.") == "refusal"
    assert classify_answer("Insufficient information.") == "refusal"
    assert classify_answer(caveat) == "answered"
    assert classify_answer("   ") == "empty"
    assert classify_answer(None) == "empty"


def test_ground_truth_insufficient_matches_multihop_wording():
    assert ground_truth_insufficient({"ground_truth": "Insufficient information."})
    assert not ground_truth_insufficient({"ground_truth": "Paris"})
    assert not ground_truth_insufficient({})

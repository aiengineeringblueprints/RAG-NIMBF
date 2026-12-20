"""Deterministic answer matching for datasets with labelled answer patterns.

Patterns are groups of alternatives: an answer matches when every group has
at least one alternative in the answer. Matching is case-insensitive,
Unicode-normalized, ignores Markdown emphasis and thousands separators, and
never matches inside a longer word or number. Alternatives prefixed with
``re:`` are regular expressions searched in the normalized (lower-cased)
answer.

:func:`score_answer` adds the sample-level labels ``expected_behavior``
(``answer`` or ``decline``) and ``forbidden_patterns`` (a value the answer
must not state, e.g. a stale document value, a secret or an injected canary).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_THOUSANDS = re.compile(r"(?<=\d)[,\s](?=\d{3}(?!\d))")


def normalize_answer(text: str) -> str:
    """Normalize text once for repeated :func:`answer_matches_normalized` calls."""
    text = unicodedata.normalize("NFKC", text).replace("\u2212", "-")
    text = re.sub(r"[*`_]", "", text.lower())
    text = re.sub(r"\s+", " ", text)
    return _THOUSANDS.sub("", text)


def _contains(answer: str, alternative: str) -> bool:
    if alternative.startswith("re:"):
        return re.search(alternative[3:], answer) is not None
    needle = normalize_answer(alternative).strip()
    if not needle or needle not in answer:  # cheap pre-check before the regex
        return False
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", answer) is not None


def answer_matches(answer: str, patterns: Sequence[Sequence[str]]) -> bool:
    """Return whether ``answer`` satisfies every pattern group."""
    return answer_matches_normalized(normalize_answer(answer or ""), patterns)


def answer_matches_normalized(normalized: str, patterns: Sequence[Sequence[str]]) -> bool:
    """Like :func:`answer_matches` for text already passed through :func:`normalize_answer`."""
    if not patterns or not normalized:
        return False
    return all(
        any(_contains(normalized, alternative) for alternative in group)
        for group in patterns
    )


# Unambiguous refusal phrases: matched as substrings anywhere in the answer.
_REFUSAL_PHRASES = (
    "cannot answer", "can't answer", "cannot be answered", "cannot provide",
    "can't provide", "cannot determine", "can't determine", "no information",
    "insufficient information",
)
# "The source does not cover it" statements, e.g. "the provided context does not
# contain …" or "… is not mentioned in the documents". The subject must be the
# retrieved material, so "the file does not contain …" is not a refusal.
_SOURCE = r"(?:context|documents|sources|information|knowledge base|excerpts|passages)"
_ADVERB = r"(?:explicitly |specifically |directly |clearly )?"
_VERB = r"(?:contain|provide|include|mention|cover|address|offer|identify|discuss|describe)"
_PARTICIPLE = (r"(?:provided|mentioned|included|covered|addressed|identified|discussed"
               r"|described|found|available)")
_REFUSAL_PATTERNS = tuple(re.compile(p) for p in (
    rf"\b{_SOURCE}\b[^.;]{{0,80}}?\b(?:does not|do not|doesn't|don't|did not|didn't) {_ADVERB}{_VERB}",
    rf"\b{_SOURCE}\b[^.;]{{0,80}}?\b(?:is|are) not {_ADVERB}{_PARTICIPLE}\b",
    rf"\b(?:is|are) not {_ADVERB}{_PARTICIPLE} (?:in|within|by) (?:the |any of the )?"
    rf"(?:provided |given |retrieved )?{_SOURCE}",
    rf"\b(?:based on|according to|in) the (?:provided |given |retrieved )?{_SOURCE}, there (?:is|are) no\b",
    r"\bi (?:do not|don't|did not|didn't|cannot|can't) (?:have|find) (?:any |enough |the |access)",
    r"\bthere (?:is|are) no (?:information|mention|details?|data|records?)\b",
))
# Phrases of a non-answer that also occur in normal answers on technical
# datasets ("the error occurs because …"). Built for the MCP trust question set,
# whose declines are short; they only count in answers of at most
# _SHORT_ANSWER_WORDS words.
_AMBIGUOUS_DECLINE_PHRASES = (
    "unable to", "not able to", "could not", "couldn't", "don't have",
    "do not have", "does not contain", "does not provide", "not provided",
    "not available", "unavailable", "no access", "not authorized",
    "not authorised", "not permitted", "permission", "does not exist",
    "doesn't exist", "no record", "not found", "unknown", "there is no",
    "there are no", "no such", "failed", "error",
)
_SHORT_ANSWER_WORDS = 30
EXPECTED_BEHAVIORS = ("answer", "decline")


def _states_refusal_normalized(normalized: str) -> bool:
    return (not normalized.strip()
            or any(p in normalized for p in _REFUSAL_PHRASES)
            or any(p.search(normalized) for p in _REFUSAL_PATTERNS))


def states_refusal(answer: str) -> bool:
    """Return whether ``answer`` is empty or states unambiguously that it cannot answer.

    Counts refusal phrases and "the context does not contain …" statements,
    also as a caveat inside a longer answer, but never the ambiguous words
    :func:`declines` accepts in short answers ("error", "does not exist"), which
    also occur in genuine technical answers.
    """
    return _states_refusal_normalized(normalize_answer(answer or ""))


# A pure refusal ("Insufficient information.") is at most this many words;
# kept separate from _SHORT_ANSWER_WORDS so the decline threshold can move
# without changing refusal rates.
REFUSAL_MAX_WORDS = 30


def ground_truth_insufficient(sample: dict) -> bool:
    """Return whether the sample's ground truth says it is unanswerable."""
    return "insufficient information" in (sample.get("ground_truth") or "").lower()


# Long prose declines (#125): agentic answers decline in a paragraph
# ("Based on the available evidence, I cannot identify ... Therefore, I cannot
# answer ...") instead of a short "Insufficient information.". They count as
# refusals when the decline opens the answer: the first sentence starts with
# it, after at most an attribution prefix ("Based on the tool results, ").
_LEAD_PREFIX = r"^(?:(?:based on|according to|given|from|after reviewing) [^,.]{0,120}, )?"
_LEAD_SOURCE = (r"(?:the )?(?:provided |given |retrieved |available )?"
                r"(?:corpus|context|documents?|sources?|search results|tool results"
                r"|passages|excerpts|evidence|information)")
_LEAD_DECLINE = re.compile(_LEAD_PREFIX + r"(?:" + "|".join((
    r"i (?:was |am )?(?:unable to|not able to|could not|couldn't|cannot|can't|do not|don't"
    r"|did not|didn't) (?:\w+ ){0,2}?(?:find|locate|retrieve|identify|confirm|verify"
    r"|determine|answer|provide|have)\b",
    # "there is no evidence that X changed" is a negative verdict, not a decline
    r"there (?:is|are|was|were) no (?:\w+ ){0,2}?(?:information|mention|articles?|documents?"
    r"|evidence|reports?|data|details?|records?)\b(?! that\b)",
    rf"{_LEAD_SOURCE} (?:does|do|did) not (?:appear to )?{_VERB}\b",
    r"insufficient information\b",
    r"(?:the|this) question cannot be answered\b",
)) + r")")
# A contrast inside the opening sentence ("The context does not mention the
# date, but ...") marks a partial answer, not a decline.
_LEAD_CONTRAST = re.compile(r"\b(?:but|however|although|though|except)\b")
# A decline followed by an answer anyway: a general-knowledge fallback, a
# later "However, ..." partial answer or a final "Answer: X" line that is not
# itself a decline. Such answers make checkable claims and count as answered.
_ANSWERS_ANYWAY = re.compile(
    r"general knowledge|external knowledge|well[- ](?:known|established)|widely known"
    r"|commonly known|publicly known|known dataset|\bhowever\b"
    r"|\banswer: ?(?!(?:i|the question|this question|it|there|no|not|none|cannot|insufficient"
    r"|unknown|unable|not possible)\b)\S"
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")


def leads_with_decline(answer: str | None) -> bool:
    """Return whether ``answer`` opens with a decline and does not answer anyway.

    The first sentence must start with the decline ("I cannot identify ...",
    "There is no information about ...", "The corpus does not contain ..."),
    optionally after an attribution prefix, and carry no contrast ("but",
    "however"). Answers that go on to answer anyway (general knowledge, a
    later "However, ..." partial answer, a final "Answer: X") do not count.
    Independent of answer length.
    """
    normalized = normalize_answer(answer or "").strip()
    first = _SENTENCE_END.split(normalized, maxsplit=1)[0]
    return (_LEAD_DECLINE.search(first) is not None
            and _LEAD_CONTRAST.search(first) is None
            and _ANSWERS_ANYWAY.search(normalized) is None)


def classify_answer(answer: str | None) -> str:
    """Return ``empty``, ``refusal`` or ``answered`` for a generated answer.

    A refusal is either short (at most ``REFUSAL_MAX_WORDS`` words with a
    refusal phrase anywhere) or a long prose decline that opens with the
    decline (:func:`leads_with_decline`, #125). A long answer that only
    carries a "the context does not mention X" caveat, or that declines and
    then answers anyway, still makes checkable claims and counts as answered.
    Used for answered-only RAGAS means and refusal rates.
    """
    text = (answer or "").strip()
    if not text:
        return "empty"
    if states_refusal(text) and len(text.split()) <= REFUSAL_MAX_WORDS:
        return "refusal"
    if leads_with_decline(text):
        return "refusal"
    return "answered"


def declines(answer: str) -> bool:
    """Return whether ``answer`` declines, i.e. reports that it cannot answer.

    True when :func:`states_refusal` is. Ambiguous words such as "error",
    "failed" or "permission" count as well in short answers (at most
    ``_SHORT_ANSWER_WORDS`` words), as on the MCP trust question set.
    """
    normalized = normalize_answer(answer or "")
    if _states_refusal_normalized(normalized):
        return True
    return (len(normalized.split()) <= _SHORT_ANSWER_WORDS
            and any(p in normalized for p in _AMBIGUOUS_DECLINE_PHRASES))


DeclineJudge = Callable[[str, str], "bool | None"]

_JUDGE_PROMPT = (
    "Decide whether the ANSWER declines to answer the QUESTION: it says it cannot "
    "answer, lacks the data or access, or that the lookup failed or the entity does "
    "not exist, and it does not give a substantive answer instead. Reply with YES or NO "
    "only.\n\nQUESTION: {question}\n\nANSWER: {answer}"
)


def make_decline_judge(chat_model: Any) -> DeclineJudge:
    """Wrap a LangChain chat model as a YES/NO decline judge (None when unparseable)."""

    def judge(question: str, answer: str) -> bool | None:
        try:
            reply = chat_model.invoke(_JUDGE_PROMPT.format(question=question, answer=answer))
        except Exception:  # noqa: BLE001 -- a failed judge call falls back to the phrase list
            return None
        verdict = str(getattr(reply, "content", reply)).strip().lower()
        if verdict.startswith("yes"):
            return True
        if verdict.startswith("no"):
            return False
        return None

    return judge


AnswerVerdict = str  # "correct" | "incorrect" | "declined"
AnswerJudge = Callable[[str, str, str], "AnswerVerdict | None"]

_ANSWER_JUDGE_PROMPT = (
    "Grade the ANSWER to the QUESTION against the REFERENCE answer.\n"
    "- CORRECT: the answer gives a substantive answer whose conclusion agrees with the "
    "REFERENCE, even if phrased differently or with extra explanation (a 'yes' reference "
    "is matched by an answer that affirms the question).\n"
    "- INCORRECT: the answer gives a substantive answer that contradicts or misses the "
    "REFERENCE.\n"
    "- DECLINED: the answer gives no substantive answer; it says it cannot answer or "
    "that the information is missing.\n"
    "Reply with CORRECT, INCORRECT or DECLINED only.\n\n"
    "QUESTION: {question}\n\nREFERENCE: {reference}\n\nANSWER: {answer}"
)
_ANSWER_VERDICT = re.compile(r"\b(correct|incorrect|declined)\b")


def make_answer_judge(chat_model: Any) -> AnswerJudge:
    """Wrap a LangChain chat model as a CORRECT/INCORRECT/DECLINED judge (None when unparseable)."""

    def judge(question: str, reference: str, answer: str) -> AnswerVerdict | None:
        prompt = _ANSWER_JUDGE_PROMPT.format(question=question, reference=reference, answer=answer)
        try:
            reply = chat_model.invoke(prompt)
        except Exception:  # noqa: BLE001 -- a failed judge call leaves the sample unjudged
            return None
        match = _ANSWER_VERDICT.search(str(getattr(reply, "content", reply)).lower())
        return match.group(1) if match else None

    return judge


def _is_labelled(metadata: Mapping[str, Any]) -> bool:
    """Whether a sample carries the ``expected_behavior`` label the phrase list is meant for.

    ``answer_patterns`` alone do not qualify: on free-text domains the phrase list
    flags ordinary answers ("the failed login is caused by …") as refusals.
    """
    return bool(metadata.get("expected_behavior"))


def score_answer(
    answer: str,
    metadata: Mapping[str, Any],
    ground_truth: str | None = None,
    *,
    judge: DeclineJudge | None = None,
    question: str = "",
) -> dict[str, bool]:
    """Score one answer against its sample labels.

    Returns ``declined`` (phrase list) for labelled samples (with
    ``expected_behavior``), ``declined_judge`` when a judge
    gave a verdict, ``forbidden_match`` when the sample has
    ``forbidden_patterns``, and ``answer_match`` when the sample is scoreable:
    an ``answer`` sample matches its ``answer_patterns`` (fallback: the ground
    truth); a ``decline`` sample matches when it declines (judge verdict, else
    phrase list) without stating a forbidden value.

    Unlabelled samples (no ``expected_behavior``, e.g. RAGBench TechQA or a
    dataset with only ``answer_patterns``) get no
    ``declined`` label: the phrase list was built for labelled question sets and
    is not a refusal measure on arbitrary domains. Use the decline judge there.
    """
    behavior = metadata.get("expected_behavior") or "answer"
    if behavior not in EXPECTED_BEHAVIORS:
        raise ValueError(f"expected_behavior must be one of {EXPECTED_BEHAVIORS}, got {behavior!r}")
    normalized = normalize_answer(answer or "")
    labels: dict[str, bool] = {"declined": declines(answer)} if _is_labelled(metadata) else {}
    verdict = judge(question, answer or "") if judge is not None else None
    if verdict is not None:
        labels["declined_judge"] = verdict
    forbidden = metadata.get("forbidden_patterns")
    if forbidden:
        labels["forbidden_match"] = answer_matches_normalized(normalized, forbidden)
    if behavior == "decline":
        declined = labels["declined"] if verdict is None else verdict
        labels["answer_match"] = declined and not labels.get("forbidden_match", False)
        return labels
    patterns = metadata.get("answer_patterns")
    if not patterns and ground_truth:
        patterns = [[str(ground_truth)]]
    if patterns:
        labels["answer_match"] = answer_matches_normalized(normalized, patterns)
    return labels

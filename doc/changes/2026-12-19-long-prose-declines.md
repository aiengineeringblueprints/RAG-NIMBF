# Count long prose declines as refusals

Date: 2026-12-19

## Summary
The answer classifier used for refusal rates and answered-only RAGAS means
now counts long prose declines as refusals (#125). Before, only declines of
at most 30 words counted, so the agentic e cell (#116) and the block h
Detailed template reported 0 refusals although they decline in a paragraph.
Recounted: e agentic rerun 0 → 26 refusals, h Detailed 0 → 111, h Concise
399 → 400.

## Changes

### Decision: refusal, not a separate `partial_decline` category
Long declines count as refusals. The fixed cells decline short ("I cannot
answer from the provided context"), the agentic cell and the Detailed
template decline the same questions in prose. The same behaviour must land
in the same bucket, otherwise the refusal rate, the correct / unnecessary
split and the answered-only means are not comparable across cells. A
separate category would keep the agentic refusal rate at 0 in every
existing table and would need every consumer (`scripts/analyze_prompt_block.py`,
`scripts/rescore_ragas.py`) to handle it. Declines that go on to answer
anyway stay `answered`: they make checkable claims that RAGAS judges.

### `benchmark/answer_match.py`
- New `leads_with_decline(answer) -> bool`: the first sentence starts with a
  decline, optionally after an attribution prefix ("Based on the tool
  results, "): "I (was unable to | cannot | don't) ... find / identify /
  confirm / answer / have ...", "There is no information / mention /
  article ...", "The corpus / context / search results do not contain /
  mention ...", "Insufficient information", "The question cannot be
  answered".
- Not a decline: a contrast in the first sentence ("The context does not
  mention the date, but ..."), "there is no evidence that X" (a negative
  verdict), and answers that answer anyway later (general / external
  knowledge, "However, ...", a final "Answer: X" that is not itself a
  decline).
- `classify_answer`: refusal = short rule (unchanged) or
  `leads_with_decline`. Length does not matter for the new rule.
- Known limits (keyword heuristic, tuned on the #116 and block h answers):
  a decline whose later sentences answer without a marker ("The context
  does not mention the date. The launch took place in Paris ...") counts as
  refusal; a decline that only mentions "however" or "general knowledge"
  in passing counts as answered. "does not explicitly mention" is left out
  on purpose: it usually introduces a caveat, not a decline. None of these
  cases occurs among the hand-checked new agentic refusals.
- A final "Answer: Unable to determine ..." line counts as a decline, not
  as answering anyway (code review fix).
- `custom_metrics.is_refusal_answer` and `declines` are unchanged (merging
  the refusal definitions is #113).

### Why not the #116 regex
The ad-hoc regex in the #116 write-up found 63 long declines (28 on the 117
insufficient-information questions). It matched "does not mention"
anywhere, so it also counted answers that note a missing detail and still
answer. The new rule requires the decline to open the answer: 26 refusals,
all checked by hand.

### Docs
- `doc/changes/2026-12-05-multihop-mcp-blocks.md`: refusal counts and
  answered-only means of the e agentic rerun, h Concise and h Detailed rows;
  refusal deltas of the block h paired table; findings text.
- `doc/changes/2026-12-17-block-e-agentic-1000-rerun.md`: paired refusal
  deltas, finding 4, follow-up.
- `doc/changes/2026-12-15-block-h-prompt-comparison.md`: follow-up marked
  done.
- `doc/ragas-runtime.md`, `doc/00-README.md`: refusal definition.

## Results (recount, no new runs)
Stored samples of `results/Enterprise-RAG/transfer-multihop-mcp-e-agentic-1000-r1`
and `transfer-multihop-mcp-h-prompt-1000-r1`, `scripts/analyze_prompt_block.py`
functions (bootstrap 10,000 resamples, seed 0, 95 % CI).

| Cell | Refusals before | Refusals now (correct / unnecessary) | Faith. answered | AC answered |
|---|---|---|---|---|
| e agentic #116 rerun | 0 | 26 (21 / 5) | 0.823 → 0.827 | 0.534 → 0.538 |
| h Concise | 399 (116 / 283) | 400 (116 / 284) | 0.846 → 0.847 | 0.770 |
| h Detailed | 0 | 111 (103 / 8) | 0.886 → 0.900 | 0.514 → 0.544 |
| h answer_partial | 277 (116 / 161) | 277 (116 / 161) | 0.742 | 0.802 |

The 5 unnecessary agentic refusals are comparison questions where the agent
cannot confirm a TechCrunch report on the asked date (e.g. `edae5df1b3a34467`,
`9325f4ba1dbae589`); the 8 unnecessary Detailed refusals are the same kind
("there is no TechCrunch report published on October 7, 2023 ... therefore
not possible"). The one new Concise refusal is `3897c52b885ff440` (43 words,
"The provided context does not contain a TechCrunch article that ...").

Paired refusal deltas (candidate − baseline):

| Comparison | Refusal rate before | Refusal rate now | Unnecessary refusal rate now |
|---|---|---|---|
| h Concise → e agentic | −0.399 [−0.430, −0.368] | −0.374 [−0.404, −0.344] | −0.316 [−0.347, −0.285] |
| h Concise → h Detailed | −0.399 [−0.430, −0.368] | −0.289 [−0.317, −0.261] | −0.313 [−0.343, −0.282] |
| h Concise → h answer_partial | −0.122 [−0.146, −0.097] | −0.123 [−0.148, −0.098] | −0.139 [−0.168, −0.112] |
| h answer_partial → h Detailed | −0.277 [−0.305, −0.250] | −0.166 [−0.190, −0.143] | −0.173 [−0.198, −0.148] |

Raw (all-sample) means are unchanged; only the split and answered-only
means move. The conclusions hold: agentic and Detailed still refuse far
less than Concise, mostly by answering answerable questions.

## Behaviour changes and migration
`classify_answer` (and `scripts/rescore_ragas.py`, `scripts/analyze_prompt_block.py`)
now reports long prose declines as `refusal`. Refusal counts and answered-only
means of long-answer cells change when re-analysed; older tables computed
with the short rule are lower bounds for those cells. No config change.

## Verification
- `tests/test_answer_match.py`: real long declines from the #116 run
  (`739b3bb2abdc0d46`, `0b43c48e981fa26c`, `b65af85462ea141a`) → refusal;
  real long answers that mention missing details but answer
  (`d5b86ce69c0cc690` general-knowledge fallback, `44dd0a53531c0efc`,
  `e291e817bf382b1f`) and from h Detailed (`1da1182f8db360f3` "However, ...",
  `554adb3d2287ca44` "no evidence that ...") → answered. The refusal tests
  were red before `leads_with_decline`; the two h Detailed tests were red
  before the "no evidence that" and "However" exceptions.
- All 26 new agentic refusals and the new Concise refusal reviewed by hand.
- Full suite locally: 1349 passed.

## Follow-ups
- `scripts/compare_agentic_rerun.py` on the #117 branch carries an ad-hoc
  `PROSE_DECLINE` regex "until #125 settles"; switch it to
  `classify_answer` once both are on dev.
- Merge the refusal definitions of `custom_metrics.is_refusal_answer` and
  `answer_match` (#113).
- Recount the older long-answer cells (b, f agentic, g Detailed) if they are
  reported again.

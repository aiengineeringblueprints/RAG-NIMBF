# Anti-refusal prompt template `answer_partial`

Date: 2026-12-15

## Summary
In the fixed MCP cells on MultiHop-RAG, the generator refuses far too often
with the `concise` template: it refuses 285–563 of 1000 questions unnecessarily, while
answered questions are well grounded and mostly correct (#110). The new
built-in prompt template `answer_partial` answers on partial or indirect
evidence and replies `Insufficient information.` only when the context has no
evidence about the entities or events the question asks about. On the block-e
fixed cell (100 questions) it cuts refusals from 49 to 32 and raises
answer_correctness on answerable questions from 0.584 to 0.673, at the cost
of lower answered-only faithfulness (0.883 → 0.757). Compare templates on
answerable-question AC: the refusal phrase matches the "Insufficient
information" ground truth, which also lifts AC over all questions.

## Changes

### `benchmark/prompt_templates/answer_partial.py`
New `ANSWER_PARTIAL` template (`name="answer_partial"`), registered in
`BUILTIN_TEMPLATES` (`benchmark/prompt_templates/__init__.py`), so manifests
select it with `prompt_templates: [answer_partial]` (or
`PROMPT_TEMPLATES=answer_partial`). It keeps the `concise` answer style (one
sentence, no preamble, no markdown) and the same human template; no
post-processing flags. The rules differ from `concise`:
- combine partial, indirect or spread-out evidence and give the answer it
  best supports,
- answer yes/no questions with "Yes" / "No" when the context points either way,
- refuse with exactly `Insufficient information.` only when the context has
  no evidence about the asked entities or events (`REFUSAL_PHRASE`). The phrase matches the
  MultiHop ground truth wording and is recognised by
  `answer_match.states_refusal`, so refusal reporting
  (`scripts/rescore_ragas.py`) splits it into correct / unnecessary refusals.

Few-shot examples cover a combined two-source yes/no answer, a direct answer
and a refusal on an unrelated context.

### `experiments/transfer/multihop-mcp/g2-answer-partial.yaml`
Smoke block g2: identical to block g (`g-prompt-control.yaml`: block-e fixed
cell, whole documents, top_k 10, same 100 questions, in-run RAGAS with
critic `openai:deepseek-v4-flash`) with `prompt_templates: [answer_partial]`.

### Docs
- `doc/implementation-overview.md`: template list.
- `doc/changes/2026-12-05-multihop-mcp-blocks.md`: g2 row in the final RAGAS
  table and a short finding.

## Behaviour changes and migration
None. Existing templates and the default (`concise`) are unchanged.

## Verification
- `tests/test_prompt_templates.py`: registry contains `answer_partial`;
  rendering fills context and question; the system prompt asks for answers on
  partial evidence; the instructed refusal `Insufficient information.` is
  counted by `states_refusal`; no post-processing flags.
- `tests/test_config.py::test_answer_partial_template_selectable`: the
  template expands in the config matrix next to `concise`.
- Full suite on the DGX Spark: 1333 passed.
- Smoke run on the Spark (`results/Enterprise-RAG/transfer-multihop-mcp-g2-answer-partial-r1`,
  24 min, `qwen3.8-27b`). Answers classified as in
  `scripts/rescore_ragas.classify_answer` (refusal = `states_refusal` and at
  most 30 words); the block g numbers are reproduced exactly with the same
  classifier. AC = answer_correctness.

| Template | Refusals (correct / unnecessary) | Faith. all | Faith. answered | AC all | AC answered | AC answerable q. | AC "Insufficient" q. |
|---|---|---|---|---|---|---|---|
| concise (block g) | 49 (12 / 37) | 0.592 | 0.883 | 0.544 | 0.718 | 0.584 | 0.256 |
| detailed (block g) | 0 (0 / 0) | 0.884 | 0.884 | 0.517 | 0.517 | 0.561 | 0.201 |
| **answer_partial (g2)** | **32 (12 / 20)** | 0.579 | 0.757 | **0.662** | 0.767 | **0.673** | 0.583 |

Findings:
- Refusals fall from 49 to 32; 17 of the 37 unnecessary `concise` refusals
  are now answered, with mean AC 0.74 on those questions.
- All 12 "Insufficient information" questions are still refused, all with
  the exact phrase `Insufficient information.`.
- AC rises on answerable questions too (0.584 → 0.673), so the gain is not
  only the refusal phrase matching the "Insufficient information" ground
  truth (that part lifts AC on the 12 questions from 0.256 to 0.583).
- Answered-only faithfulness drops from 0.883 to 0.757: answers built from
  partial evidence go beyond what the context states more often. Report it
  together with the refusal rate and AC, as the reporting rule in
  `2026-12-13-rescore-answered-only-and-prompt-control.md` requires.

## Follow-ups
- Block h (#111): Concise / Detailed / `answer_partial` on all 1000 questions;
  n = 100 here, so differences of a few points are within noise.
- 20 unnecessary refusals remain; inspect whether the evidence is missing
  from the top-10 whole documents (retrieval) or present but not combined.

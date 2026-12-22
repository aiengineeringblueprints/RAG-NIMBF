# RAGAS rescore: answered-only means, per-sample scores, prompt-control block g

Date: 2026-12-13

## Summary
The wave-4 RAGAS rescore reported raw faithfulness of 0.34–0.75, far below the
0.89 mean in the RAG-NIMBF paper (arXiv 2610.27816, SQuAD). The raw means mix
refusals and near-empty answers into faithfulness, and `scripts/rescore_ragas.py`
did not store per-sample scores (despite its docstring), so the refusal effect
could not be separated afterwards. The script now stores per-sample scores and
answer categories and reports answered-only means. A new control block g
measures the prompt-template effect (Concise vs Detailed) on MultiHop-RAG.

## Changes

### `scripts/rescore_ragas.py`
- `classify_answer()` labels each stored answer `empty`, `refusal` or
  `answered`. A refusal is `answer_match.states_refusal()` **and** at most 30
  words, so a long answer that only carries a "the context does not mention X"
  caveat stays `answered` (it still makes checkable claims). Samples whose
  contexts cannot be rebuilt are `no_context`. Empty and `no_context` samples
  are not sent to the judge (unchanged behaviour).
- Per config the output now has, besides the unchanged raw `metric_means` /
  `samples_with_valid_scores`:
  - `metric_means_answered` / `samples_with_valid_scores_answered`: means over
    answered samples only,
  - `answer_categories`: counts per category,
  - `refusals`: `total`, `on_insufficient_ground_truth` (correct refusals, the
    ground truth is "Insufficient information") and `unnecessary`,
  - `judge_errors`: judged samples without a score. This includes real
    critic failures (`LLMDidNotFinishException`,
    `ContextWindowExceededError`) **and** refusals the critic extracts no
    checkable claim from; `judge_errors_by_category` splits the count into
    `answered` and `refusal` (added 2026-12-15),
  - `per_sample`: index, question, category, insufficient-ground-truth flag and
    scores.
- `--configs a,b` rescoring only configs whose name contains a substring;
  `--out-name` for the output file. The output is written after each config
  and configs already in it are skipped, so an interrupted rescore resumes.
- A critic score-count mismatch is recorded as a config error instead of
  silently misaligning scores.

### `experiments/transfer/multihop-mcp/g-prompt-control.yaml`
Block e fixed cell (whole documents, top_k 10) on 100 questions, Concise vs
Detailed, RAGAS (faithfulness, answer_correctness) in-run with the same critic
(`openai:deepseek-v4-flash`). In-run RAGAS judges the contexts the generator
actually saw, so this block also cross-checks the rebuilt contexts of the
rescore.

## Reporting rule
Answered-only faithfulness must be reported **together with** the refusal rate
(and answer_correctness over all samples): the answered subset alone is an
easier selection of questions, so a cell that refuses often would look
artificially good. Raw means stay in the output for transparency.

## Findings while checking the classifier on wave-4 data
- Pure refusals are concentrated in the fixed MCP cells: b fixed 679/1000,
  f fixed 659/1000, e fixed 401/1000. Internal-adapter cells (a, d) have only
  3–5 refusals per 1000, so their raw faithfulness (0.68–0.70) is **not**
  refusal-driven.
- Agentic cells have many empty answers (e agentic 528/1000, f agentic
  265/1000, b agentic 220/1000) and very short answers ("Yes", "Google").
  *Superseded for e agentic (#116):* the rerun after the #109 fix has 2 empty
  answers; see `doc/changes/2026-12-17-block-e-agentic-1000-rerun.md`.
  *Superseded for b agentic (#117):* the rerun has 0 empty answers; see
  `doc/changes/2026-12-21-block-b-agentic-1000-rerun.md`.
  *Superseded for f agentic (#118):* the rerun has 1 empty answer; see
  `doc/changes/2026-12-22-block-f-agentic-rerun.md`.
- The judge of the overnight rescore was `openai:deepseek-v4-flash`
  (thinking control `none`, 16384 max tokens). It failed on 249 samples:
  48 `LLMDidNotFinishException` (output degenerated into repeating the
  few-shot examples up to the token limit) and 201
  `ContextWindowExceededError` on long whole-document contexts.
- **Correction (2026-12-15):** the per-sample output shows that most
  faithfulness `judge_errors` in the fixed MCP cells are refusals without a
  checkable statement (RAGAS extracts no claims), not judge failures:
  b fixed 286 of 288, e fixed 142 of 147, f fixed 127 of 130. Real judge
  failures on answered samples are 15–39 per cell, except d Blueprint + MCP
  tool with 157. Final numbers: `doc/changes/2026-12-05-multihop-mcp-blocks.md`
  (section "Final RAGAS rescore and prompt control").

## Behaviour changes and migration
None for existing callers: default output name and raw fields are unchanged;
new fields are additive. Overnight results go to `ragas_rescore_v2.json` next
to the old `ragas_rescore.json`, which stays untouched.

## Verification
- `tests/test_rescore_ragas_script.py` (5 tests, critic faked at the
  `evaluate_results` boundary): answered vs raw means, empty answers and judge
  errors, refusal split, long-answer caveat, config filter + resume.
- Classifier run over all wave-4 sample files on the Spark (counts above).
- Overnight queue on the Spark (`tmp/overnight-20261213.sh`,
  `logs/overnight-20261213.log`): (1) rescore of b/e/f fixed, (2) block g,
  (3) rescore of all remaining cells.

## Follow-ups
- ~~Fill answered-only means, refusal rates and block g into the wave-4 table
  (PR #108).~~ Done 2026-12-15.
- Empty agentic answers (#109), anti-refusal prompt template (#110),
  block h on 1000 questions (#111), write-up (#112).
- `benchmark/reporting/ragas_rescore.py` (stored-context rescore) and this
  script overlap; consolidate once MCP runs store their contexts.

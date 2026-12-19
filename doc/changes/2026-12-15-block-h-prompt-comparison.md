# Block h: prompt-template comparison on all 1000 MultiHop questions

Date: 2026-12-15

## Summary
Block g (100 questions) found that the Detailed template raises RAGAS
faithfulness from 0.592 to 0.884 over Concise on the block-e fixed cell,
mostly by removing refusals, and block g2 showed that the new
`answer_partial` template (#110) cuts unnecessary refusals and raises
answer_correctness. At n = 100 differences of a few points are noise, so
block h repeats the comparison with all three templates on the same 1000
questions as the wave-4 cells (#111): the deterministic 1000-question
sample (`shuffle(seed=SAMPLING_SEED)`) of the 2556 in `questions.jsonl`
that `e-whole-doc.yaml` also uses, not the full question file. A new analysis script turns the run
into the per-template table with paired bootstrap confidence intervals.

## Changes

### `experiments/transfer/multihop-mcp/h-prompt-1000.yaml`
Identical to `g-prompt-control.yaml` (block-e fixed cell: whole documents
via `--chunk-size 0 --normalize-scores`, top_k 10, generator
`openai:qwen3.8-27b`, in-run RAGAS faithfulness + answer_correctness with
critic `openai:deepseek-v4-flash`) except `sample_size: 1000` and
`prompt_templates: [concise, detailed, answer_partial]`.

### `scripts/analyze_prompt_block.py`
Reads the per-config `configs/*.samples.json.gz` of a run with in-run RAGAS
(no judge calls) and reports per `prompt_template`:
- answer categories (`answered` / `refusal` / `empty`), refusals split into
  correct (ground truth "Insufficient information") and unnecessary,
- faithfulness and answer_correctness means over all valid scores and over
  answered samples only, with valid-score counts,
- answer_correctness and faithfulness on answerable questions
  (`ac_answerable`, `faith_answerable`) and on the "Insufficient
  information" subset (`ac_insufficient`, `faith_insufficient`), as asked in the
  #111 review comment: a template that answers unanswerable questions, or
  whose refusal phrase matches that ground truth, must not look better
  without it being visible,
- median answer length in words (non-empty answers),
- empty answers only in `empty`; they count as neither correct nor
  unnecessary refusals.

`deltas` gives, for every template pair, the paired difference
(candidate − baseline) of faithfulness, answer_correctness, `ac_answerable`,
`refusal_rate` (0/1 per question) and `unnecessary_refusal_rate` (0/1 on
answerable questions), with a 95% paired bootstrap CI (10 000 resamples,
seed 0, questions matched by `sample_id`; only questions both cells have a
value for are paired). The bootstrap is
`benchmark.regression.compare.Paired.bootstrap_ci`, the same one the
regression benchmark uses.

### `benchmark/answer_match.py`
`classify_answer()` moved here from `scripts/rescore_ragas.py` (unchanged
logic: refusal = `states_refusal` and at most `REFUSAL_MAX_WORDS` = 30
words) so both scripts share one classifier without the new script
importing the RAGAS stack. The "Insufficient information" ground-truth
check is shared the same way as `ground_truth_insufficient()`. Both
scripts import them from there; the classifier tests moved to
`tests/test_answer_match.py`.

### Docs
- `doc/ragas-runtime.md`, `doc/00-README.md`: the analysis script.
- `doc/changes/2026-12-05-multihop-mcp-blocks.md`: block h results.

## Behaviour changes and migration
None. `scripts/rescore_ragas.py` still exposes `classify_answer` with the
same behaviour.

## Verification
- `tests/test_experiment_manifests.py`: the block h manifest expands to the
  three templates, 1000 questions, top_k 10, whole documents, fixed mode,
  in-run RAGAS with the deepseek critic.
- `tests/test_analyze_prompt_block_script.py`: refusal split, all vs
  answered-only means and valid counts, AC by ground-truth subset, median
  length, one row per template from real-shaped config files; paired deltas
  matched by `sample_id` in different order, only on questions both cells
  scored, every template pair once.
- Real data: the script reproduces the published block g and g2 numbers
  exactly (e.g. Concise faithfulness 0.592 / 0.883, AC 0.544 / 0.718,
  49 refusals 12 / 37; answer_partial AC 0.662, 32 refusals 12 / 20).
  Block g Concise → Detailed deltas at n = 100: faithfulness +0.302
  [0.223, 0.382], answer_correctness −0.018 [−0.080, 0.044].
- Full suite on the DGX Spark: 1339 passed.
- Run: `results/Enterprise-RAG/transfer-multihop-mcp-h-prompt-1000-r1`
  (2026-12-15 20:05 → 2026-12-16 09:03, exit 0; launcher
  `tmp/block-h-20261215.sh`, log `logs/block-h-20261215.log`). Results
  table, ground-truth split and pairwise CIs in
  `doc/changes/2026-12-05-multihop-mcp-blocks.md` (section "Final RAGAS
  rescore and prompt control").
  Bootstrap settings (`N_BOOT`, `SEED`) are module constants of the
  ad-hoc analysis script, versioned in git; ADR-006's YAML file applies to
  the regression benchmark only.

## Follow-ups
- The refusal classifier misses long-form declines (Detailed declines most
  "Insufficient information" questions in > 30 words); refusal counts of
  long-answer templates are a lower bound. Done in #125: Detailed now has 111
  refusals (103 correct / 8 unnecessary); tables updated in
  `doc/changes/2026-12-05-multihop-mcp-blocks.md`, details in
  `doc/changes/2026-12-19-long-prose-declines.md`.
- Write-up with the reporting rule (#112).

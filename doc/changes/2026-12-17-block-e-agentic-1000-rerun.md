# Block e agentic MCP cell rerun on 1000 questions (#116)

Date: 2026-12-17

## Summary
The wave-3 block e agentic cell (whole documents, MultiHop-RAG, 1000
questions) was rerun with the #109 fix and a 240,000-character tool result
budget. Empty answers drop from 528 to 2, faithfulness and
answer_correctness are now measured over nearly all questions, and
retrieval is about as good as the fixed cell. The old wave-3 numbers are
marked superseded in the wave docs.

## Changes
- New manifest `experiments/transfer/multihop-mcp/e-agentic-1000.yaml`: the
  100-question verification manifest `e-agentic-109.yaml` with
  `dataset.sample_size: 1000` and experiment name
  `blueprint-multihop-mcp-e-agentic-1000`. Same dataset section as
  `e-whole-doc.yaml`, so the questions are the same 1000 as wave 3 (checked
  by sample id). Settings: agentic, `mcp_agent_max_rounds: 2`,
  `mcp_agent_tool_result_char_budget: 240000`, top_k 10, whole documents
  (`chunk_size: 0`), concise template, RAGAS faithfulness +
  answer_correctness, critic `openai:deepseek-v4-flash`.
- Test `test_multihop_block_e_agentic_rerun_manifest_uses_budget_on_1000_questions`
  in `tests/test_experiment_manifests.py` pins these settings.
- Docs: wave-3 table and finding 2, the wave-4 comparison with block f, the
  rescore table and its findings in `doc/changes/2026-12-05-multihop-mcp-blocks.md`
  now mark the old e agentic numbers as superseded and add the rerun rows.
  Notes added to `doc/changes/2026-12-13-rescore-answered-only-and-prompt-control.md`
  and `doc/changes/2026-12-15-agentic-mcp-empty-answers.md` (follow-up done).

## Run
- Run dir (DGX Spark): `results/Enterprise-RAG/transfer-multihop-mcp-e-agentic-1000-r1`,
  config key suffix `mcp_managed-cd4fdfb7bd`, MLflow run
  `3b7592eddcef4c17a63b487d40346091`.
- Started 2026-12-16 16:38 CET, finished 2026-12-17 00:55 CET (about 8 h 17 min),
  exit code 0.

## Results

Answers and RAGAS (`scripts/analyze_prompt_block.py`):

| Metric | Wave 3 (broken) | #116 rerun |
|---|---|---|
| Empty answers | 528 | **2** |
| RAGAS-judged samples | 463 | 998 |
| Faithfulness, all / answered | 0.599 / 0.599 | **0.822 / 0.827** |
| Answer correctness, all / answered | 0.555 / 0.555 | 0.533 / 0.538 |
| answer_valid | 47.2 % | **99.8 %** |
| Mean input tokens (all) | ~31k | ~63k |

"All" means all 998 judged answers (the 2 empty answers are not judged);
"answered" is the answered-only mean of `scripts/analyze_prompt_block.py`. Valid scores: faithfulness 979 (952 answered), answer correctness 974 (947
answered). Answered-only values recomputed on 2026-12-19 with long prose
declines counted as refusals (#125; before: 0.823 / 0.534 with 978 / 972
answered). Split by ground truth: faithfulness 0.893 on answerable, 0.289 on
insufficient-information questions; answer correctness 0.560 / 0.324.

Retrieval (883 questions with gold docs):

| Cell | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | recall@10 |
|---|---|---|---|---|---|---|
| e fixed (wave 3) | 0.669 | 0.920 | 0.968 | 0.993 | 0.703 | 0.812 |
| e agentic (wave 3, broken) | 0.343 | 0.475 | 0.504 | 0.520 | 0.351 | 0.401 |
| e agentic (#116 rerun) | 0.650 | 0.881 | 0.930 | 0.974 | 0.634 | 0.719 |

answer_in_context 0.914.

Failures: both empty answers have `failure_kind: tool_error`. The agent
called `lookup` without `source_id` and the tool rejected it
(`MCP tool 'lookup' failed: ... 1 validation error for lookupArguments
source_id Field required`; samples `9aff918569a87e6e`, `a51cde95c4a6fbde`).
Other counts: 391 forced final answers (round budget used up), 419 answers
where the tool result budget truncated evidence, 2.44 tool calls per
question on average, 1 number-only answer (wave 3: 414).

### Paired comparison with e fixed
Paired against the block h Concise run on the same 1000 questions
(`transfer-multihop-mcp-h-prompt-1000-r1`, e fixed, concise template).
Bootstrap with 10,000 resamples, seed 0, 95 % CI, agentic minus fixed:

| Metric | Δ | 95 % CI | n |
|---|---|---|---|
| Faithfulness | +0.228 | [+0.201, +0.255] | 820 |
| Answer correctness | −0.077 | [−0.099, −0.056] | 956 |
| Answer correctness, answerable | −0.094 | [−0.117, −0.072] | 847 |
| Refusal rate | −0.374 | [−0.404, −0.344] | 1000 |
| Unnecessary refusal rate | −0.316 | [−0.347, −0.285] | 883 |

Refusal rows recomputed on 2026-12-19 with long prose declines counted as
refusals (#125; before: −0.399 [−0.430, −0.368] and −0.320 [−0.352,
−0.290], with 0 agentic refusals).

### Findings
1. **The fix works at full scale.** 2 empty answers out of 1000 (target
   was about 0), and both carry a `failure_kind`. The wave-3 "agentic
   collapses in whole-document mode" finding was an artifact of the broken
   adapter.
2. **Agentic retrieval is nearly as good as fixed retrieval** with whole
   documents (hit@1 0.650 vs 0.669, hit@10 0.974 vs 0.993). It is clearly
   better than the hybrid block f (hit@1 0.584).
3. **Agentic answers like the Detailed template**, even with the concise
   template: median answer 165 words, no short refusals, 26 long prose
   declines (#125). Like h Detailed
   (faithfulness 0.886, answer correctness 0.514) it trades answer
   correctness for faithfulness, though its faithfulness (0.822) stays
   below h Detailed. Against e fixed Concise, faithfulness is higher
   and answer correctness is lower (both CIs exclude 0).
4. **The refusal counter misses prose declines.** The refusal classifier
   only counts declines of 30 words or less, so it reports 0. A regex finds
   63 long declines ("the documents do not contain ..."), 28 of them on the
   117 insufficient-information questions. *Update 2026-12-19 (#125):* the
   regex overcounts (it also matches answers that only note a missing
   detail). The classifier now counts long answers that open with a decline
   and do not answer anyway: 26 refusals, 21 correct and 5 unnecessary
   (answered-only faithfulness 0.827, AC 0.538). See
   `doc/changes/2026-12-19-long-prose-declines.md`.
5. **Forced final answers are worse.** Faithfulness is 0.713 and answer
   correctness 0.492 for the 391 forced answers, against 0.895 and 0.560 for
   the rest. A third round might help but costs more tokens.
6. **The cost is twice as many tokens** as wave 3 (about 63k vs 31k input
   tokens per question). The budget keeps every call below the context
   limit.

## Behaviour changes and migration
None. New manifest and test only; no code change. Compare e agentic with
the #116 rerun row, not the wave-3 row.

## Verification
- `pytest tests/test_experiment_manifests.py` on the Spark: 5 passed (new
  test red before the manifest, green after).
- Full suite on the Spark: 1345 passed.
- The analysis script reproduces the wave-3 table (hit@1 0.343, answer_valid
  47.2 %, ~31k tokens) from the old run dir, so the old and new numbers are
  computed the same way.

## Follow-ups
- b and f agentic reruns (#117, #118): done. The f agentic numbers quoted
  above are superseded, see
  `doc/changes/2026-12-22-block-f-agentic-rerun.md`.
- ~~Count long prose declines as refusals, or report them separately (#125).~~
  Done: counted as refusals (`doc/changes/2026-12-19-long-prose-declines.md`).
- `lookup` tool errors when the agent leaves out `source_id`: return a
  tool error message to the agent instead of failing the question (#124).
- Try `mcp_agent_max_rounds: 3` to cut forced answers (391) (#126).

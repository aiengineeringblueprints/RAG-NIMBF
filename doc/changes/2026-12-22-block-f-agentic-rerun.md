# Block f agentic MCP cell rerun with a tool result budget (#118)

Date: 2026-12-22

## Summary
The wave-4 block f agentic cell (hybrid preselect, MultiHop-RAG, 1000
questions) ran with the broken pre-#109 adapter: 265 empty answers, all "MCP
agent exceeded 4 tool rounds", and 586 number-only answers. It was rerun
with the #109 fix and a 240,000-character tool result budget, chosen on a
100-question sample. 1 of 1000 questions still fails, with
`failure_kind=agent`. Paired against f fixed, faithfulness rises by 0.486
(n = 853) and answer correctness does not change (−0.002, n = 947). The
wave-4 f agentic numbers are marked superseded in the wave docs.

## Changes
- **Sample manifest** `experiments/transfer/multihop-mcp/f-agentic-118.yaml`:
  the agentic cell of `f-hybrid-preselect.yaml` with
  `mcp_agent_tool_result_char_budget: 240000`, `dataset.sample_size: 100`,
  `mcp_execution_mode: [agentic]`, `ragas_enabled: true` with
  `ragas_metrics: [faithfulness, answer_correctness]` and
  `eval_critic_llm: openai:deepseek-v4-flash`. Otherwise as wave 4:
  `mcp_max_agent_rounds: 4`, `retrieval_top_k: 10`, `--chunk-size 512`,
  `--chunk-overlap 64`, `--preselect-docs 5`, `--normalize-scores`,
  `prompt_template: concise`.
- **Rerun manifest** `experiments/transfer/multihop-mcp/f-agentic-1000.yaml`:
  the sample manifest with `dataset.sample_size: 1000` and experiment name
  `blueprint-multihop-mcp-f-agentic-1000`. Same 1000 questions as wave 4.
- `f-hybrid-preselect.yaml` is unchanged: it records how wave 4 ran.
  `f-agentic-1000.yaml` is the block's agentic manifest from now on, as for
  blocks b (#117) and e (#116).
- Tests `test_multihop_block_f_agentic_budget_sample_manifest_uses_budget_on_100_questions`
  and `test_multihop_block_f_agentic_rerun_manifest_uses_budget_on_1000_questions`
  in `tests/test_experiment_manifests.py` pin these settings.
- Docs: wave-4 block f section, rescore table, findings and literature
  comparison in `doc/changes/2026-12-05-multihop-mcp-blocks.md`; notes in
  `doc/changes/2026-12-13-rescore-answered-only-and-prompt-control.md`,
  `doc/changes/2026-12-15-agentic-mcp-empty-answers.md`,
  `doc/changes/2026-12-17-block-e-agentic-1000-rerun.md` and
  `doc/changes/2026-12-21-block-b-agentic-1000-rerun.md`.
- No adapter or analysis code changed; the comparison uses
  `scripts/compare_agentic_rerun.py` (#117).

## Budget choice (100-question sample)
- Run dir (DGX Spark): `results/Enterprise-RAG/transfer-multihop-mcp-f-agentic-118-r1`,
  config key suffix `mcp_managed-324b81d46d`, MLflow run
  `155d9b9bf6194810a15c6882b4b51e49`. 2026-12-21, 28 min.
- **Budget: 240,000 characters per question.** At about 3 characters per
  token that is about 80,000 tokens of tool results, below the 98,304-token
  context window with room for the prompt and the answer. It is the same
  ceiling as blocks e (#116) and b (#117).
- Result: **0 empty answers, 0 `context_overflow`, no `failure_kind`.** The
  budget never truncated a tool result. One search returns at most 10 chunks
  of 512 characters, and the largest input of a question (summed over all
  model calls) was 49,084 tokens. In block f the budget is a guard only; a
  lower value would not change this sample.

Same 100 questions:

| Metric | f fixed (wave 4) | f agentic (wave 4, broken) | f agentic (#118 sample) |
|---|---|---|---|
| Empty answers | 0 | 29 | **0** |
| Number-only answers | 0 | 58 | 0 |
| answer_valid | 28 % | 71 % | **100 %** |
| hit@1 / hit@10 (88 q) | 0.602 / 0.977 | 0.534 / 0.750 | 0.636 / 0.920 |
| Faithfulness, all | 0.295 | – | 0.865 |
| Answer correctness, all | 0.500 | – | 0.550 |

## 1000-question rerun
- Run dir (DGX Spark): `results/Enterprise-RAG/transfer-multihop-mcp-f-agentic-1000-r1`,
  config key suffix `mcp_managed-324b81d46d`, MLflow run
  `d7975c9ad2d043f280ad878927d46213`, `MCP_AGENTIC_BEHAVIOUR_VERSION = 3`.
- 2026-12-21 20:34 to 2026-12-22 01:32 CET, about 5 h.
- Comparison output: `agentic_rerun_comparison.json` in the run dir
  (`scripts/compare_agentic_rerun.py <run dir> --baseline-run results/Enterprise-RAG/transfer-multihop-mcp-f-hybrid-preselect-r1 --baseline-config 67a117822d`).

Answers and RAGAS (f fixed scores from the wave-4 rescore
`ragas_rescore_v2.json`, same critic `openai:deepseek-v4-flash`; the rerun
is scored in the run itself):

| Metric | f fixed (wave 4) | f agentic (wave 4, broken) | f agentic (#118 rerun) |
|---|---|---|---|
| Empty answers | 0 | 265 (all `agent`) | **1** (`agent`) |
| Judged samples | 1000 | 726 | 1000 |
| Answered / refusals | 341 / 659 (543 unnecessary) | 726 / 0 (726 judged) | 960 / 39 (12 unnecessary) |
| Faithfulness, all / answered | 0.339 / 0.609 | 0.572 / 0.572 | **0.819 / 0.825** |
| Answer correctness, all / answered | **0.547** / 0.829 | 0.513 / 0.513 | 0.544 / 0.554 |
| Answer correctness, answerable / insufficient | 0.581 / 0.288 | – | 0.577 / 0.301 |
| Number-only answers | 0 | 586 | **0** |
| answer_valid | 34 % | 74 % | **99.9 %** |
| Median answer words | 7 | 1 | 134 |
| Mean input tokens per question | ~1.4k | ~20.0k | ~18.1k |
| answer_in_context | 0.952 | 0.518 | 0.837 |
| BERTScore F1 | – | – | 0.940 |

Valid scores of the rerun: faithfulness 981 (941 answered), answer
correctness 971 (931 answered). Faithfulness is 0.888 on answerable and
0.308 on the 117 insufficient-information questions. Refusals use the #125
definition (`leads_with_decline`); 27 of the 39 are correct refusals. The
wave-4 row was counted before #125.

Retrieval (883 questions with gold docs):

| Cell | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | recall@10 |
|---|---|---|---|---|---|---|
| f fixed (wave 4) | 0.652 | 0.848 | 0.907 | 0.950 | 0.578 | 0.625 |
| f agentic (wave 4, broken) | 0.584 | 0.723 | 0.760 | 0.775 | 0.462 | 0.471 |
| f agentic (#118 rerun) | **0.674** | 0.841 | 0.890 | 0.920 | 0.532 | 0.543 |

34.2 contexts per question on average (wave 4: 16.2).

Agent diagnostics (`adapter_metrics`): `agent_failure_count` 1;
`tool_error_count`, `context_overflow_count`, `tool_choice_rejected_count`,
`transport_failure_count` and `tool_choice_fallback_count` 0. 354 forced
final answers, 0 answers where the budget truncated evidence, 4.68 tool
calls per question (3461 `search`, 1217 `lookup`, max 15), 0 tool argument
errors.

**The one remaining failure:** `failure_kind=agent`, "MCP agent exceeded 4
tool rounds and gave no final answer". The forced final answer call returned
empty text; the diagnostics do not record why. It is a long temporal
question (ground truth "Yes") with 8 tool calls. It is scored as
faithfulness 0 and answer correctness 0.11 in the "all" means above.

### Paired comparison with f fixed
Same 1000 questions. Bootstrap with 10,000 resamples, seed 0, 95 % CI,
agentic minus fixed; n counts questions with a valid score in both cells.

| Metric | Δ | 95 % CI | n |
|---|---|---|---|
| Faithfulness | +0.486 | [+0.457, +0.514] | 853 |
| Answer correctness | −0.002 | [−0.024, +0.021] | 947 |
| Answer correctness, answerable | −0.004 | [−0.028, +0.019] | 835 |
| Refusal rate | −0.620 | [−0.649, −0.589] | 1000 |
| Unnecessary refusal rate | −0.601 | [−0.633, −0.569] | 883 |

### Comparison with the other agentic reruns
Paired on the same 1000 questions, f minus the other cell, same bootstrap.
Computed with `pairwise_deltas` and `Paired` from
`scripts/analyze_prompt_block.py` on the in-run scores and `custom_scores`.

| Metric | f − b (chunks, #117) | f − e (whole docs, #116) |
|---|---|---|
| Faithfulness | +0.003 [−0.011, +0.017] | −0.002 [−0.017, +0.012] |
| Answer correctness | **+0.036 [+0.017, +0.055]** | +0.012 [−0.007, +0.032] |
| hit@1 | +0.031 [+0.001, +0.061] | +0.024 [−0.010, +0.058] |
| hit@10 | −0.033 [−0.049, −0.017] | −0.054 [−0.070, −0.039] |
| nDCG@10 | −0.021 [−0.033, −0.009] | −0.102 [−0.114, −0.090] |
| recall@10 | −0.054 [−0.069, −0.039] | −0.175 [−0.191, −0.159] |
| Mean input tokens, f / other | 18k / 33k | 18k / 63k |

f and b differ in the retrieval unit and in `retrieval_top_k` (10 and 30).
f and e also differ in the round limit (4 and 2) and adapter behaviour
version (3 and 2), so that column is not a clean test of the retrieval unit.

### Findings
1. **The fix works.** 1 empty answer out of 1000 (wave 4: 265), and it has a
   `failure_kind`. The wave-4 retrieval drop against f fixed was mostly the
   broken adapter: hit@1 is now 0.674 (wave 4: 0.584; fixed: 0.652).
2. **The budget is only a guard in block f.** It never truncated a result.
3. **No answer correctness cost in block f.** Against fixed mode, agentic
   answer correctness fell in block b (−0.029, #117) and block e (−0.077,
   #116). In block f it is unchanged (−0.002) while faithfulness rises by
   0.486.
4. **The hybrid is the cheapest agentic cell and at least as good.** Against
   plain chunks it gains 0.036 answer correctness at equal faithfulness.
   Against whole documents the answer scores are not distinguishable, at
   less than a third of the input tokens. It retrieves fewer gold documents
   in the top 10 than both.
5. **Forced final answers are worse**, as in b and e: faithfulness 0.677 and
   answer correctness 0.485 for the 354 forced answers, against 0.898 and
   0.576 for the other 645.

## Behaviour changes and migration
None. Compare f agentic with the #118 rerun row, not the wave-4 row.

## Verification
- `pytest tests/test_experiment_manifests.py`: 9 passed. Both new tests
  cover the new manifests.
- Both runs `completed` in `progress.json`.
- `scripts/compare_agentic_rerun.py` gives the f fixed means of the wave-4
  rescore (0.339 / 0.609 / 0.547 / 0.829, 659 refusals).
- RAGAS logged judge parse errors (`OutputParserException`,
  `LLMDidNotFinishException`) during the rerun; they are the missing scores
  in the valid counts above.

## Follow-ups
- Forced final answers (354 of 1000 with 4 rounds): see #126 on the round
  limit.
- The series write-up (#112) can now use post-fix numbers for all three
  agentic cells.

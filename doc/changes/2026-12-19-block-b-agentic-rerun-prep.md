# Block b agentic MCP cell: budget sample and rerun preparation (#117)

Date: 2026-12-19

## Summary
The wave-4 block b agentic cell (512-character chunks, MultiHop-RAG, 1000
questions) ran with the broken pre-#109 adapter: 220 empty answers and 672
number-only answers. This session picks the tool result budget for its
rerun on a 100-question sample, adds the 1000-question rerun manifest, and
adds a reusable script that compares an agentic rerun with a rescored fixed
cell. The 1000-question run itself is postponed; its results, the
wave-doc updates and the closing of #117 follow in a later session.

## Changes
- **Sample manifest** `experiments/transfer/multihop-mcp/b-agentic-117.yaml`:
  the agentic cell of `b-agentic.yaml` with the #109 fix,
  `mcp_agent_tool_result_char_budget: 240000`, `dataset.sample_size: 100`,
  `mcp_execution_mode: [agentic]`, `ragas_enabled: true` with
  `ragas_metrics: [faithfulness, answer_correctness]` (wave 4 ran with
  `ragas_enabled: false` and listed `context_recall` for the later rescore;
  the rerun scores in-run like block e, and the wave-4 b rescore reports
  only these two metrics),
  `eval_critic_llm: openai:deepseek-v4-flash`. Otherwise as wave 4:
  `mcp_max_agent_rounds: 4`, `retrieval_top_k: 30`, `chunk_size: 512`,
  `chunk_overlap: 64`, `prompt_template: concise`.
- **Rerun manifest** `experiments/transfer/multihop-mcp/b-agentic-1000.yaml`:
  the sample manifest with `dataset.sample_size: 1000` and experiment name
  `blueprint-multihop-mcp-b-agentic-1000`. Same dataset section as
  `b-agentic.yaml`, so the same 1000 questions as wave 4 (`worker plan`
  reports 1000 questions).
- `b-agentic.yaml` itself is unchanged: it records how wave 4 ran (fixed +
  broken agentic cell). As for block e (#116), the budget lives in the new
  rerun manifests, which are the block's agentic manifests from now on.
- Tests `test_multihop_block_b_agentic_budget_sample_manifest_uses_budget_on_100_questions`
  and `test_multihop_block_b_agentic_rerun_manifest_uses_budget_on_1000_questions`
  in `tests/test_experiment_manifests.py` pin these settings.
- **New script** `scripts/compare_agentic_rerun.py`: compares an agentic
  rerun (in-run RAGAS) with one fixed cell of an older run whose RAGAS
  scores come from its `ragas_rescore_v2.json`. Scores are matched to the
  stored samples by question; a sample without a rescore entry is an error.
  The baseline is restricted to the rerun's questions. Output: both table
  rows of `scripts/analyze_prompt_block.py`, its paired bootstrap deltas
  (10,000 resamples, seed 0), and the rerun's agent diagnostics
  (`failure_kind` counts, forced final answers, answers where the tool
  result budget truncated evidence, mean tool calls, long prose declines,
  RAGAS means for forced vs other answers). The #116 numbers were computed
  ad hoc; this script makes the b (and later f, #118) comparison
  reproducible. Tests: `tests/test_compare_agentic_rerun_script.py`.
- Guide: `doc/ragas-runtime.md` (post-hoc RAGAS section) and the
  `doc/00-README.md` index entry name the new script.

## Budget choice (100-question sample)
- Run dir (DGX Spark): `results/Enterprise-RAG/transfer-multihop-mcp-b-agentic-117-r1`,
  config key suffix `mcp_managed-f62ea13a37`. 2026-12-17 13:50–14:21 CET
  (31 min), exit code 0. Comparison output:
  `agentic_rerun_comparison.json` in the run dir.
- **Budget: 240,000 characters per question.** At about 3 characters per
  token that is about 80,000 tokens of tool results, below the 98,304-token
  context window with room for the prompt and the answer. It is the same
  ceiling as block e (#116), so both reruns use the same bound.
- Result: **0 empty answers, 0 `context_overflow`, no `failure_kind` at
  all.** The budget never truncated a tool result (`tool_result_truncated_count`
  0 on all 100 questions): 30 chunks of 512 characters per search stay far
  below it. In block b the budget is a guard against overflow, not a
  limit that shapes the answers. A lower budget would not change anything
  in this sample, so the shared 240k value is kept.

Same 100 questions, wave-4 cells from
`results/Enterprise-RAG/transfer-multihop-mcp-b-agentic` (b fixed
`e599636913`, b agentic `fc68d29cbb`):

| Metric | b fixed (wave 4) | b agentic (wave 4, broken) | b agentic (#117 sample) |
|---|---|---|---|
| Empty answers | 0 | 24 (all `agent`, "MCP agent exceeded 4 tool rounds") | **0** |
| Number-only answers | 0 | 67 | 0 |
| answer_valid | 29 % | 76 % | **100 %** |
| Forced final answers | – | – | 28 |
| Mean tool calls | 1 | 4.4 | 4.85 |
| Mean input tokens, answered | ~3.4k | ~39.6k | ~33.2k |

Input tokens are summed over all model calls of a question, so the
largest sample value (108,715) is above the context window without any
single call being.

Retrieval (88 questions with gold docs):

| Cell | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | recall@10 |
|---|---|---|---|---|---|---|
| b fixed (wave 4) | 0.523 | 0.773 | 0.830 | 0.943 | 0.544 | 0.643 |
| b agentic (wave 4, broken) | 0.557 | 0.739 | 0.807 | 0.841 | 0.484 | 0.516 |
| b agentic (#117 sample) | 0.580 | 0.795 | 0.875 | 0.955 | 0.524 | 0.571 |

answer_in_context 0.872.

RAGAS (b fixed scores from the wave-4 rescore, same critic):

| Metric | b fixed (rescore) | b agentic (#117 sample) |
|---|---|---|
| Answered / refusals | 29 / 71 (59 unnecessary) | 98 / 2 (0 unnecessary) |
| Faithfulness, all / answered | 0.356 / 0.654 | 0.817 / 0.823 |
| Answer correctness, all / answered | 0.463 / 0.793 | 0.480 / 0.480 |
| Answer correctness, answerable / insufficient | 0.502 / 0.179 | 0.519 / 0.198 |
| Median answer words | 7 | 144 |

Valid scores: b fixed faithfulness 77 (28 answered), answer correctness
100; rerun faithfulness 96, answer correctness 98. Faithfulness on the 12
insufficient-information questions is 0.330 for the rerun.

Paired, agentic minus fixed (bootstrap 10,000 resamples, seed 0, 95 % CI):

| Metric | Δ | 95 % CI | n |
|---|---|---|---|
| Faithfulness | +0.484 | [+0.380, +0.582] | 73 |
| Answer correctness | +0.010 | [−0.062, +0.084] | 98 |
| Answer correctness, answerable | +0.009 | [−0.070, +0.088] | 86 |
| Refusal rate | −0.690 | [−0.780, −0.600] | 100 |
| Unnecessary refusal rate | −0.670 | [−0.773, −0.568] | 88 |

Forced final answers are worse: faithfulness 0.663 and answer correctness
0.376 for the 28 forced answers, against 0.880 and 0.522 for the other 72.
With the refusal definition of #125 (`leads_with_decline`: a longer
answer whose first sentence declines and that does not answer anyway) the
rerun has 2 refusals, both on insufficient-information questions. Before
#125 the classifier counted 0, so this doc first reported a refusal delta
of −0.710 and 100 answered; the numbers above are recomputed with the
#125 classifier.

These are sample numbers (100 questions, wide CIs); the 1000-question
rerun replaces them.

## Behaviour changes and migration
None. New manifests, a new analysis script and tests; no change to the
adapter or the runner.

The branch merged `dev` with #124 (tool argument errors returned to the
model) and #119 (rejected `tool_choice="none"`), which raise
`MCP_AGENTIC_BEHAVIOUR_VERSION` to 3. The sample ran with version 2. It
had no tool errors and no forced-answer request failed, so neither change
would have altered it and the budget choice stands. The 1000-question run
uses version 3.

## Verification
- `pytest tests/test_experiment_manifests.py` on the Spark: each new
  manifest test red before its manifest, green after (7 passed).
- `pytest tests/test_compare_agentic_rerun_script.py`: each test red before
  its function, green after (4 passed).
- `scripts/compare_agentic_rerun.py` counts declines with
  `benchmark.answer_match.leads_with_decline` (#125) instead of its own
  regex; a test answer that declines and then answers after "but" is not
  counted (red with the regex, green after).
- `scripts/compare_agentic_rerun.py` on the sample reproduces the ad-hoc
  numbers computed before the script existed (deltas, forced split,
  refusal counts with the pre-#125 classifier). On the full wave-4 b fixed cell its rescore means
  match `ragas_rescore_v2.json` (faithfulness 0.380, answer correctness
  0.539, 679 refusals).
- `worker plan` on `b-agentic-1000.yaml`: 1000 questions.

## Follow-ups
- **Done 2026-12-21:** see `doc/changes/2026-12-21-block-b-agentic-1000-rerun.md`.
- ~~Run the 1000-question rerun~~ (#117), about 8 h on the Spark:
  `python -m benchmark.worker run experiments/transfer/multihop-mcp/b-agentic-1000.yaml --keep-going --run-dir results/Enterprise-RAG/transfer-multihop-mcp-b-agentic-1000-r2`.
  A start on 2026-12-19 (run dir `...-b-agentic-1000-r1`) was stopped by
  hand after about 75 seconds; leave that dir as it is and use a fresh
  one, so the run does not depend on which adapter code the stopped start
  used (#119 and #124 change the adapter).
- ~~Then:~~ (done) `scripts/compare_agentic_rerun.py` on the rerun, every empty answer
  with its `failure_kind`, mark the wave-4 b agentic numbers superseded in
  `doc/changes/2026-12-05-multihop-mcp-blocks.md` (wave-4 table, rescore
  table, findings), `doc/changes/2026-12-15-agentic-mcp-empty-answers.md`
  and `doc/changes/2026-12-13-rescore-answered-only-and-prompt-control.md`,
  and record the run in a change doc.
- The same script for block f (#118).

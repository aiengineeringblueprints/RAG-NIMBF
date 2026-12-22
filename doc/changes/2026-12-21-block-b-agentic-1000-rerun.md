# Block b agentic MCP cell rerun on 1000 questions (#117)

Date: 2026-12-21

## Summary
The wave-4 block b agentic cell (512-character chunks, MultiHop-RAG, 1000
questions) was rerun with the #109 fix, the 240,000-character tool result
budget chosen on the 100-question sample
(`doc/changes/2026-12-19-block-b-agentic-rerun-prep.md`), and the adapter
changes #124 and #119 (`MCP_AGENTIC_BEHAVIOUR_VERSION = 3`). Empty answers
drop from 220 to 0 and no question has a `failure_kind`. Paired against b
fixed, faithfulness rises by 0.470 (n = 705) and answer correctness drops by
0.029 (n = 940). The
wave-4 b agentic numbers are marked superseded in the wave docs.

## Changes
- No code or manifest change in this step. The run uses
  `experiments/transfer/multihop-mcp/b-agentic-1000.yaml` and the analysis
  uses `scripts/compare_agentic_rerun.py`, both added in the prep step.
- Docs: wave-4 retrieval table, the b agentic bullet, the wave-4 block f
  finding, the rescore table and its findings in
  `doc/changes/2026-12-05-multihop-mcp-blocks.md` mark the old b agentic
  numbers superseded and add the rerun rows. Notes added to
  `doc/changes/2026-12-13-rescore-answered-only-and-prompt-control.md`,
  `doc/changes/2026-12-15-agentic-mcp-empty-answers.md` and
  `doc/changes/2026-12-19-block-b-agentic-rerun-prep.md` (follow-up done).

## Run
- Run dir (DGX Spark): `results/Enterprise-RAG/transfer-multihop-mcp-b-agentic-1000-r2`,
  config key suffix `mcp_managed-24995d60e1`, MLflow run
  `edcf69f23a8c411e9505b3ec4f9f40d3`.
- Started 2026-12-20 09:37 CET. Generation of all 1000 answers finished at
  11:39 and was checkpointed. The Spark rebooted at 14:32 while the custom
  metrics were computed (cause not visible to the run user; the log stops
  at 13:44 without an error). Resumed at 19:40 with `--run-dir` on the same
  dir: the 1000 answers came from the checkpoint, RAGAS and the custom
  metrics ran again. Finished 23:01 CET, exit code 0.
- `...-b-agentic-1000-r1` holds the checkpoint of a start stopped by hand
  on 2026-12-19 (behaviour version 2); it is not used.
- Comparison output: `agentic_rerun_comparison.json` in the run dir
  (`scripts/compare_agentic_rerun.py ... --baseline-run results/Enterprise-RAG/transfer-multihop-mcp-b-agentic --baseline-config e599636913`).

## Results

Answers and RAGAS (b fixed scores from the wave-4 rescore
`ragas_rescore_v2.json`, same critic `openai:deepseek-v4-flash`; the rerun
is scored in the run itself):

| Metric | b fixed (wave 4) | b agentic (wave 4, broken) | b agentic (#117 rerun) |
|---|---|---|---|
| Empty answers | 0 | 220 (all `agent`) | **0** |
| Judged samples | 1000 | 771 | 1000 |
| Answered / refusals | 321 / 679 (563 unnecessary) | 780 / 0 (771 judged) | 967 / 33 (7 unnecessary) |
| Faithfulness, all / answered | 0.380 / 0.643 | 0.552 / 0.552 | **0.817 / 0.820** |
| Answer correctness, all / answered | **0.539** / 0.850 | 0.509 / 0.509 | 0.510 / 0.519 |
| Answer correctness, answerable / insufficient | 0.575 / 0.253 | – | 0.553 / 0.191 |
| Number-only answers | 0 | 672 | **0** |
| answer_valid | 32 % | 78 % | **100 %** |
| Median answer words | 7 | – | 139 |
| Mean input tokens per question | ~3.4k | ~38.8k | ~33.1k |
| BERTScore F1 | 0.319 | 0.752 | 0.937 |

Valid scores of the rerun: faithfulness 986 (953 answered), answer
correctness 976 (943 answered). Faithfulness is 0.886 on answerable and
0.302 on the 117 insufficient-information questions. Refusals use the #125
definition (`leads_with_decline`); 26 of the 33 are correct refusals of
insufficient-information questions. The wave-4 b agentic row was counted
before #125. Mean input tokens are lower than in the broken wave-4 run
although the agent now collects more contexts: in wave 4 the 220 failed
questions used all 4 rounds and carried every tool result to the end.

Retrieval (883 questions with gold docs):

| Cell | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | recall@10 |
|---|---|---|---|---|---|---|
| b fixed (wave 4) | 0.590 | 0.812 | 0.883 | 0.954 | 0.590 | 0.679 |
| b agentic (wave 4, broken) | 0.581 | 0.744 | 0.790 | 0.831 | 0.495 | 0.530 |
| b agentic (#117 rerun) | **0.643** | **0.837** | **0.895** | 0.952 | 0.553 | 0.597 |

answer_in_context 0.863, context_relevance 0.620, 79.5 contexts per
question on average (wave 4: 45.5).

Agent diagnostics (`adapter_metrics`): no `failure_kind` at all
(`tool_error_count`, `agent_failure_count`, `context_overflow_count`,
`tool_choice_rejected_count` all 0), 302 forced final answers, 0 answers
where the tool result budget truncated evidence, 0 `tool_choice` fallbacks,
4.58 tool calls per question (3237 `search`, 1339 `lookup`, max 14), 1
tool argument error that was returned to the model instead of failing the
question (#124). The largest per-question input (summed over all model
calls) is 143,078 tokens; no single call overflowed.

### Paired comparison with b fixed
Same 1000 questions, b fixed from the wave-4 rescore. Bootstrap with
10,000 resamples, seed 0, 95 % CI, agentic minus fixed. n counts the
questions with a valid score in both cells; faithfulness has only 705
because most b fixed refusals contain no checkable statement, so RAGAS
gives no score. The paired Δ is therefore not the difference of the table
means:

| Metric | Δ | 95 % CI | n |
|---|---|---|---|
| Faithfulness | +0.470 | [+0.436, +0.502] | 705 |
| Answer correctness | −0.029 | [−0.051, −0.006] | 940 |
| Answer correctness, answerable | −0.025 | [−0.049, −0.001] | 835 |
| Refusal rate | −0.646 | [−0.675, −0.616] | 1000 |
| Unnecessary refusal rate | −0.630 | [−0.663, −0.597] | 883 |

### Findings
1. **The fix works at full scale.** 0 empty answers and no `failure_kind`
   out of 1000 (wave 4: 220 empty, all "MCP agent exceeded 4 tool
   rounds"). The wave-4 claims "229/1000 questions end with zero contexts"
   and "median answer length 3 chars" were artifacts of the broken adapter.
2. **The budget is only a guard in block b.** With 30 chunks of 512
   characters per search it never truncated a tool result. #124 saved one
   question that would have been an empty `tool_error` before.
3. **Agentic retrieval beats fixed retrieval at the top** (hit@1 0.643 vs
   0.590, hit@3 0.837 vs 0.812) and matches it at hit@10 (0.952 vs 0.954).
   nDCG@10 and recall@10 are lower (0.553 vs 0.590, 0.597 vs 0.679): the
   agent collects about 80 contexts from several searches, so the
   top-10 list mixes rankings of different queries.
4. **Agentic trades answer correctness for faithfulness**, as in block e
   (#116): faithfulness +0.470 (paired, n = 705), answer correctness −0.029
   (the CI excludes 0 but the effect is small). b fixed refuses 679 questions and is very
   correct on the 321 it answers (0.850); the agent answers almost
   everything, with long answers (median 139 words) that are well grounded
   but less often exactly right.
5. **Forced final answers are worse.** Faithfulness 0.646 and answer
   correctness 0.427 for the 302 forced answers, against 0.891 and 0.547
   for the other 698. Same pattern as block e (391 forced with 2 rounds),
   but block b already has 4 rounds (`mcp_max_agent_rounds: [4]`), so more
   rounds are not the obvious fix here; #126 tests 3 rounds for e.
6. **Chunks and whole documents end up close in agentic mode.** b agentic
   (chunks) and e agentic (whole docs, #116): faithfulness
   0.817 vs 0.822, answer correctness 0.510 vs 0.533, hit@1 0.643 vs 0.650.
   b needs about half the input tokens (~33k vs ~63k per question). The
   numbers come from different adapter versions (b: 3, e: 2) and different
   round limits (b: 4, e: 2) and are not paired, so the AC gap of 0.023 is
   not tested.

## Behaviour changes and migration
None. Compare b agentic with the #117 rerun row, not the wave-4 row.

## Verification
- Docs and run only; no code change. Full test suite on the Spark after the
  dev merge: 1467 passed.
- Run exit code 0; `progress.json` reports the config `completed`.
- `scripts/compare_agentic_rerun.py` on the rerun gives the tables above;
  its b fixed means equal the rescore means in
  `doc/changes/2026-12-05-multihop-mcp-blocks.md` (0.380 / 0.643 / 0.539 /
  0.850, 679 refusals).
- The ad-hoc stats script used for the sample reproduces the wave-4 b
  agentic row (220 empty, 672 number-only, hit@1 0.581) from the old run
  dir, so old and new rows are computed the same way.

## Follow-ups
- Block f agentic rerun (#118), same procedure: done, see
  `doc/changes/2026-12-22-block-f-agentic-rerun.md`.
- Forced final answers (302 of 1000 with 4 rounds): revisit after #126
  shows whether more rounds help block e.

# Agentic MCP cells: no more silent empty answers (#109)

Date: 2026-12-15

## Summary
Wave 4 left many agentic MCP answers empty: block b 220/1000, block e 528/1000,
block f 265/1000. RAGAS then scored only the questions that worked, which
biased the means. The logs of the old block e agentic cell
(`results/Enterprise-RAG/transfer-multihop-mcp-e-whole-doc-r3`, config hash
`455663542e`) show two causes:

1. **Context overflow (390 of 528 in e).** Each tool result was sent to the
   model as `json.dumps` of the whole `CallToolResult`. Dict-returning FastMCP
   tools fill both `content` (the dict as JSON text) and `structuredContent`,
   so every document went into the prompt twice. One 10-document whole-document
   search came to 258,539 characters instead of 128,181 (~65k tokens). After
   2–3 parallel searches in round 1, the round-2 call failed with
   `BadRequestError 400: This model's maximum context length is 98304 tokens.
   However, you requested 512 output tokens and your prompt contains at least
   97793 input tokens`. The adapter filed it as `failure_kind=other` and
   returned `""`.
2. **Round limit (137 in e, all 220 in b, all 265 in f).** If the model still
   called tools in its last allowed round, the loop raised
   `MCP agent exceeded N tool rounds` and threw away all evidence gathered,
   including the last round's results.

The last empty answer in e was a lookup argument validation error (`tool_error`).

## Changes

### `benchmark/adapters/mcp.py`
- `_tool_message_content()` renders a tool result for the agent exactly once:
  `structuredContent` as JSON if present, otherwise the text items joined.
  `_structured_content()` is shared with `_result_payload()`.
- When the tool rounds run out, the agent gets one more model call with
  `bind_tools(..., tool_choice="none")` and a prompt to answer from the
  evidence it already has (`_FORCED_FINAL_ANSWER_PROMPT`). An answer from this
  call sets `forced_final_answer=True`. If this call also returns no text, the
  sample fails with `failure_kind=agent` ("MCP agent exceeded N tool rounds and
  gave no final answer").
- A reply with neither tool calls nor text now fails with `failure_kind=agent`
  ("MCP agent returned an empty final answer") instead of returning `""`.
- Context-length errors from the model endpoint are classified as
  `failure_kind=context_overflow` (`_is_context_overflow()`, matched on the
  OpenAI/vLLM error text).
- New per-question tool result budget (`tool_result_char_budget`): once the
  tool results the model has seen in one question reach the budget, later
  results are cut (`[tool result truncated: …]`) or left out
  (`[tool result omitted: …]`). Retrieved contexts for scoring keep the full
  output; only the agent prompt is cut.
- New aggregate metrics: `context_overflow_count`, `forced_final_answer_count`;
  new diagnostics field `tool_result_truncated_count`.

### `config.py`, `benchmark/orchestration/matrix.py`
- `mcp_agent_tool_result_char_budget` (env `MCP_AGENT_TOOL_RESULT_CHAR_BUDGET`,
  default `0` = off, must be non-negative). It is part of the run key only when
  non-zero, so the keys of existing configs stay the same.

### Experiments
- `experiments/transfer/multihop-mcp/e-agentic-109.yaml`: block e agentic cell
  only, 100 questions, RAGAS faithfulness + answer_correctness, 2 tool rounds,
  `mcp_agent_tool_result_char_budget: [240000]` (~80k tokens at ~3 chars per
  token, leaving headroom in the 98,304-token window).

### Docs
- `doc/mcp-benchmarking.md`: round semantics, failure kinds, new metrics and
  the budget. `doc/env-vars.md`, `.env.example`: new variable.

## Behaviour changes and migration
- `mcp_max_agent_rounds: N` now means N tool rounds plus, if needed, one forced
  answer call without tools: at most N+1 model calls per question. Before, the
  question failed after N rounds.
- Agentic samples that failed silently now carry `failure_kind` `agent` or
  `context_overflow`. Tool messages are half as large as before, so token
  counts of agentic cells are not comparable with wave-4 numbers.
- Resuming a pre-#109 agentic run with `--run-dir` is safe since #115: agentic
  MCP configs carry a behaviour version in their run key, so the resumed run
  starts a fresh key instead of appending to the old samples
  (`doc/changes/2026-12-16-agentic-mcp-run-key-version.md`).
- The budget is off by default. Agentic manifests that return large documents
  (blocks b, e, f) should set it, or context overflows stay possible; they are
  now reported as `context_overflow` instead of empty answers.

## Verification
- Regression tests in `tests/test_mcp_adapter.py` (payload sent once, forced
  final answer, empty forced answer, empty reply without tool calls, context
  overflow classification, failed forced call not counted, context overflow
  in the forced call with a budget set, budget cut and omit, agentic answer
  not cut by the value fallback) and `tests/test_config.py::TestMcpAgentToolResultBudget`.
- Full test suite on the DGX Spark: 1327 passed.
- Reruns of the block e agentic cell on the same 100 questions
  (`results/Enterprise-RAG/transfer-multihop-mcp-e-agentic-109-r1`, without
  budget, `…-r2`, budget 240,000 characters, config hash `1ef9d3ba38`, and
  `…-r3`, same as r2 plus the value-fallback fix below):

| Run | Empty answers | Failure kinds | Forced final answers | Faithfulness (n) | Answer correctness (n) | hit@10 | Mean input tokens (answered) |
|---|---|---|---|---|---|---|---|
| Wave 4 (`e-whole-doc-r3`) | 57 | 43 other (overflow), 14 agent | – | not scored | not scored | 0.489 | 69,493 |
| r1: fix, no budget | 8 | 8 context_overflow | 38 | 0.532 (92) | 0.532 (100) | 0.955 | 68,513 |
| r2: fix + budget | **0** | – | 40 | 0.507 (97) | 0.512 (98) | 0.977 | 65,998 |
| r3: r2 + value-fallback fix | **0** | – | 40 | **0.819** (98) | **0.549** (96) | 0.977 | 65,998 |

  In r2, 49 of 100 questions hit the budget (86 cut or omitted tool results).
  All questions used both tool rounds. No r2 answer is empty; the RAGAS judge
  returned no score for 3 samples (faithfulness) and 2 samples (answer
  correctness), so those means use n=97 and n=98 (r3: n=98 and n=96).
  r1 and r2 answer metrics are scored on answers cut by the value fallback
  (next section); r3 is the reference result. r3 reproduces r2's tool calls
  (temperature 0: same forced count, input tokens and hit@10), so the metric
  change comes from the uncut answers alone. hit@10 in the wave-4 row is lower
  because evidence of failed questions was thrown away.

## Value-fallback bug found during verification (fixed)
Before this change the agentic path ran every final answer through `extract_concise_fallback()`
(a FinQA helper that keeps the last number-like token) whenever
`llm_answer_value_fallback` is on (default `true`). The fixed path only uses it
when the stripped answer is empty. In MultiHop-RAG this cuts answers such as
"Google" or "Taylor Swift" down to fragments like `-034` or `2023`: 85 of 100
r2 answers, 79 of 100 r1 answers and 414 of 1000 wave-4 e agentic answers are
number-only. This bug predates #109 and did not cause empty answers, but the
r1/r2 answer metrics above (RAGAS, answer_in_context, ROUGE, BLEU) are scored
on these cut answers. Retrieval metrics (hit@10) are not affected.

Fix: the agentic path no longer calls the value fallback. An empty agentic
answer already fails as a classified `agent` failure, so the fallback had
nothing to recover there. r3 has 0 number-only answers. Wave-4 agentic answer
metrics (blocks b, e, f) carry the same distortion; the reruns in #116–#118
replace them.

## Follow-ups
- (done, #118: `doc/changes/2026-12-22-block-f-agentic-rerun.md`)
  Set `mcp_agent_tool_result_char_budget` in the f agentic manifest and
  rerun that cell (#118); ~~full 1000-question rerun of e (#116)~~ done, see
  `doc/changes/2026-12-17-block-e-agentic-1000-rerun.md`; ~~b (#117)~~ done,
  see `doc/changes/2026-12-21-block-b-agentic-1000-rerun.md`.
- ~~Run-key guard against resuming pre-#109 agentic runs (#115).~~ Done.
- If an endpoint rejects `tool_choice="none"`, the forced call fails as
  `failure_kind=other`; not seen with vLLM (#119).

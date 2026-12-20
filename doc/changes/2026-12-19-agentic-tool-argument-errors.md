# Return agentic tool argument errors to the model

Date: 2026-12-19

## Summary
In the #116 rerun, 2 of 1000 agentic questions failed with
`failure_kind: tool_error` because the agent called `lookup` without the
required `source_id` (`1 validation error for lookupArguments source_id Field
required`). A real agent host returns such errors to the model so it can fix
the call. The agentic MCP loop now does the same for argument errors. Transport
and server errors still fail the question (#124).

## Changes

### `benchmark/adapters/mcp.py`
- New `_is_argument_error(error_text)`: a tool result with `isError` counts
  as an argument error when the error text matches FastMCP's pydantic wording
  `validation error(s) for <tool>Arguments` (`_ARGUMENT_VALIDATION_ERROR`).
  Local schema violations (`schema_errors`) alone do not count: schema-invalid
  arguments do not prove they caused this particular server failure (e.g.
  "index unavailable"), so such errors still fail the question.
- `_answer_agentic`: an argument error is sent back as the `ToolMessage`
  content (`MCP tool '<name>' failed: <error text>`), and the question goes
  on. The error text bypasses `mcp_agent_tool_result_char_budget` (it is
  neither cut nor counted), so the model sees what to fix even after the
  budget is spent. Error results add
  no contexts, metadata, or `raw_response` entries. Other `isError` results
  still set `failure_kind: tool_error` and fail the question. Retries need no
  separate limit: each retry is a model round, so `mcp_max_agent_rounds`
  (plus the forced final answer) bounds them.
- New per-sample diagnostic `tool_argument_error_count` (agentic only) and run
  aggregate `tool_argument_error_count` (sum over agentic samples; `None` for
  fixed-mode runs).
- Fixed mode is unchanged: any `isError` result fails the question as
  `tool_error`.

### `config.py`
- `MCP_AGENTIC_BEHAVIOUR_VERSION` 2 → 3: questions that used to fail now get
  answered, so agentic samples before and after this change are not comparable.

### Docs
- `doc/mcp-benchmarking.md`: new metric in §4.3, new diagnostics field in
  §4.4, `tool_error` meaning in §6.1, behaviour version in §6.3.

## Behaviour changes and migration
- Agentic MCP configs get a new run key (behaviour version 3). Resuming an
  agentic run directory from before this change with `--run-dir` starts the
  cell again under the new key; finished runs are not affected. Fixed-mode MCP,
  HTTP and internal keys are unchanged.
- Agentic `tool_error_count` drops by the number of questions that only hit
  argument errors; those show up in `tool_argument_error_count`.
- An argument error counts as one call in `tool_call_count`,
  `duplicate_tool_call_count` and the latency percentiles, as before.

## Verification
- `tests/test_mcp_adapter.py`: argument error (schema + FastMCP text) goes back
  to the model and the question succeeds; FastMCP text without a published
  schema is recognised; a server error still fails with `tool_error`, also when
  the arguments violate the schema; argument errors reach the model after the
  tool result budget is spent; repeated
  argument errors end in the forced final answer once the rounds run out; fixed
  mode still fails on an argument error.
- `tests/test_config.py::TestAgenticMcpBehaviourVersion`: agentic key differs
  from the literal version-2 key.
- Transport failures keep `failure_kind: transport` (pre-existing split;
  the issue's "still fail the question" is met, the kind is not merged into
  `tool_error`).
- Full suite: 1357 passed.

## Follow-ups
- Servers that report argument errors in other wording are still treated as
  server errors. Extend
  `_ARGUMENT_VALIDATION_ERROR` if such a server comes up.

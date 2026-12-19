# Classify rejected `tool_choice="none"` in the forced final agent answer

Date: 2026-12-19

## Summary

Since #109 the agentic MCP loop makes one extra model call with tools bound
and `tool_choice="none"` when the tool rounds run out. vLLM accepts this; an
OpenAI-compatible endpoint that rejects the field would have failed the
question as `failure_kind=other`, hidden among unrelated errors. The
rejection is now retried once without bound tools and, if that also fails,
reported as its own failure kind (#119).

## Changes

- `benchmark/adapters/mcp.py`
  - `_is_tool_choice_rejection(exc)`: true when the provider error mentions
    `tool_choice`, is not a context overflow, and is a client-side rejection:
    HTTP status 400/422 (`status_code`) or rejection wording ("error code:
    400", "not supported", "invalid", "unknown parameter", ...). The field name
    alone is not enough because other errors (e.g. a 500) can echo request
    fields; those stay `other` without a fallback.
  - Forced final call: on such a rejection the adapter records
    `tool_choice_error` in the diagnostics and calls the plain model
    (`self.llm`, no bound tools) once with the same messages, including the
    forced-answer prompt. An answer from that retry is a normal forced answer
    (`forced_final_answer`) plus `tool_choice_fallback: true`.
  - If the retry fails with an otherwise unclassified error, the question gets
    `failure_kind: tool_choice_rejected`; a context overflow in the retry stays
    `context_overflow`, and an empty retry answer stays `agent` ("no final
    answer"), as before.
  - New aggregate metrics: `tool_choice_rejected_count` (failure kind) and
    `tool_choice_fallback_count` (answered by the retry; not a failure).
- `tests/test_mcp_adapter.py`: the fake agent model can now be invoked without
  bound tools; five regression tests with a fake endpoint rejecting
  `tool_choice="none"` (fallback answers, fallback fails, fallback empty;
  an overflow message and a 500 server error mentioning `tool_choice` are not
  treated as a rejection).
- `doc/mcp-benchmarking.md`: config row for `mcp_max_agent_rounds`, reliability
  metrics, per-question diagnostics, troubleshooting checklist.

## Behaviour changes and migration

None for current endpoints: vLLM accepts `tool_choice="none"`, so no code path
changes for it. `MCP_AGENTIC_BEHAVIOUR_VERSION` stays at 3 for that reason;
bumping it would re-run cached agentic cells whose results cannot change.
Reports gain two aggregate metrics, both 0 on existing endpoints.

## Verification

- New tests first failed (3 of 4; the overflow guard already held), then
  passed. The 500-echo test was added after code review narrowed detection.
- Full suite: 1362 passed.
- No live run: no available endpoint rejects `tool_choice="none"`.

## Follow-ups

- Detection needs the literal `tool_choice` in the error text. An endpoint
  that rejects the field with a message not naming it would still be `other`.

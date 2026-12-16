# Agentic MCP behaviour version in the run key

Date: 2026-12-16

## Summary
Since #109 (PR #114) the agentic MCP adapter behaves differently (tool payload
sent once, forced final answer call, classified empty answers and context
overflows), but the run key of an agentic config without a tool result budget
did not change. Resuming a pre-#109 agentic run with `--run-dir` therefore
mixed old and new samples under one key. Agentic MCP configs now carry a
behaviour version in their run key (#115).

## Changes

### `config.py`
- New module constant `MCP_AGENTIC_BEHAVIOUR_VERSION = 2`.
- `BenchmarkConfig.name`: for `rag_system_adapter=mcp` with
  `mcp_execution_mode=agentic`, `mcp_agentic_behaviour_version` is added to the
  managed dimensions that feed the `_managed-<hash>` suffix. Other configs do
  not get the field, so their keys are unchanged.

### Docs
- `doc/mcp-benchmarking.md` §6.3: describes the behaviour version and when to
  bump it.
- `doc/changes/2026-12-15-agentic-mcp-empty-answers.md`: the "do not resume
  pre-#109 agentic runs" warning is replaced by a pointer to this change; the
  #115 follow-up is marked done.

## Behaviour changes and migration
- Every agentic MCP config gets a new run key. Resuming a pre-#109 agentic run
  directory starts a new config key with fresh samples; the old entry stays in
  `progress.json` (status `running` or `completed`) and its files stay in
  `configs/`, untouched.
- This also applies to agentic runs started after #109 but before this change
  (with or without `mcp_agent_tool_result_char_budget`): resuming them
  restarts the cell under the new key. Finished runs are not affected.
- Internal, HTTP, fixed-mode MCP and other managed adapters keep their keys
  and stay resumable.
- When a later adapter change makes agentic samples incomparable again, bump
  `MCP_AGENTIC_BEHAVIOUR_VERSION`.

## Verification
- `tests/test_config.py::TestAgenticMcpBehaviourVersion`: agentic key differs
  from the literal pre-#109 key; internal, HTTP and fixed MCP keys equal their
  literal pre-change values.
- `tests/test_worker_loop.py::test_worker_does_not_resume_pre_109_agentic_mcp_samples`:
  a run dir with a checkpointed sample (`-034`) under the pre-#109 key is
  resumed; the sample is regenerated under the new key. Without the change the
  stale `-034` answer is reused (test fails).
- Full suite on the DGX Spark: 1344 passed.

## Follow-ups
None.

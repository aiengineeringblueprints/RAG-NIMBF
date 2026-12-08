# Blueprint adapter: report token usage (issue #71)

Date: 2026-12-08

## Summary

The Enterprise RAG Blueprint reference adapter (`enterprise_rag`) now reports
prompt/completion token usage on every `RagSystemOutput`, so the regression
benchmark's cost dimension (`estimated_cost_usd`, `total_tokens`) is measurable
for Blueprint runs. Previously it reported neither tokens nor cost and the
`estimated_cost_usd` guardrail in `experiments/blueprint-regression/criteria.yaml`
was always skipped.

## Changes

- `examples/enterprise_rag_plugin/adapter.py`
  - `prepare()` wraps the Framework chat LLM in
    `benchmark.providers._TokenCountingChatModel` before handing it to
    `load_chain(model=...)`. Because the wrapper sits on the model object,
    **every** Blueprint LLM call is counted, including query refinement and
    multi-call chains — usage the Blueprint does not report on this
    (non-MCP) path. Non-chat placeholder LLMs pass through unchanged.
  - `answer()` resets the counter per sample (no leakage across samples) and
    fills `input_tokens`, `output_tokens`, `total_tokens`, `token_count`,
    `tokens_per_second` and `estimated_cost_usd` (via
    `benchmark.costing.estimate_cost_usd` with `config.llm_model` pricing).
    Cost is `None` when no tokens were reported or no pricing is configured.
- `tests/test_enterprise_rag_adapter.py` — five new tests: wrap-on-prepare,
  pass-through for non-chat LLMs, usage+cost accumulation across two calls in
  one answer, per-sample reset, and zero/None when the LLM reports no usage.

## Behaviour changes and migration

None for manifests or results schemas. Blueprint runs now carry token fields;
runs comparing old (zero-usage) records against new ones will see the
regression cost dimension switch from `unavailable` to `ok` — expected.

## Verification

- `pytest tests/test_enterprise_rag_adapter.py` — 20 passed.
- Full suite: 1283 passed.
- No live smoke run in this checkout (no `Enterprise_RAG_Blueprint/` sandbox
  checkout present); the counting path is covered by the fake chat model tests.

## Follow-ups

- Real TTFT (issue task 3): the `load_chain.rag_chain` call is non-streaming,
  so real TTFT still cannot be reported on this path; `ttft_seconds` stays 0.
  Streaming support would require a Blueprint-side change and is deferred.
- The MCP-host adapter (`examples/enterprise_rag_plugin/mcp_adapter.py`) keeps
  reading usage from the Blueprint MCP trace and is unchanged.

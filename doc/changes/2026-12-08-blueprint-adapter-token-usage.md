# Blueprint adapter: report token usage (issue #71)

Date: 2026-12-08

## Summary

The Enterprise RAG Blueprint adapters now report prompt/completion token usage
on every `RagSystemOutput`, so the regression benchmark's cost dimension
(`estimated_cost_usd`, `total_tokens`) is measurable for Blueprint runs.
Previously the regression path reported neither tokens nor cost and the
`estimated_cost_usd` guardrail in `experiments/blueprint-regression/criteria.yaml`
was always skipped.

The regression manifests (`experiments/blueprint-regression/*.yaml`) select the
`enterprise_rag_mcp` adapter with MCP disabled (`use_mcp: false`), so both the
reference adapter and the MCP adapter's legacy (non-MCP) path are covered.

## Changes

- `examples/enterprise_rag_plugin/adapter.py` (`enterprise_rag`)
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
  - Failed samples keep the usage already accrued before the failure (e.g.
    a successful query refinement followed by a failing answer generation),
    so a failed sample still shows what it cost.
- `examples/enterprise_rag_plugin/mcp_adapter.py` (`enterprise_rag_mcp`)
  - `_LegacyUsageWindow` + `install_legacy_usage_patch()`: on the in-process
    transport, `handle_llms.load_llm_model` (the Blueprint's single chokepoint
    used by the answer chain, query refinement and guardrails) is patched to
    return token-counting wrappers. The patch is idempotent across
    transports; non-chat models pass through unchanged.
  - `answer()` resets the window before each legacy-path request and fills
    the token fields plus `estimated_cost_usd` from the counted usage after
    a 200 response. The MCP path now also reports `estimated_cost_usd`
    (computed from the trace usage) alongside the existing token fields.
  - On HTTP transports there is no in-process chokepoint, so legacy-path
    tokens stay 0 there (Blueprint-side usage reporting remains a follow-up).
  - The patch is never installed when MCP is enabled
    (`enterprise_rag_mcp_enabled: true`): MCP tool calling needs the model's
    `bind_tools` flow untouched, and usage comes from the MCP trace there.
- `benchmark/providers.py`
  - `_TokenCountingChatModel.reset()` clears the accrued counters
    (per-sample reset).
  - `_TokenCountingChatModel.bind_tools()` delegates tool binding to the
    wrapped model and re-wraps the bound model, so MCP tool calling keeps
    working even if a counting wrapper is in the call path.
- Tests: `tests/test_enterprise_rag_adapter.py` (six new tests) and
  `tests/test_enterprise_rag_mcp_adapter.py` (five new tests): wrap-on-prepare,
  pass-through for non-chat LLMs, usage+cost accumulation, per-sample reset,
  window accumulation across wrapped models, patch idempotency, legacy-path
  usage + cost, MCP-path cost, and usage kept on failed samples.

## Behaviour changes and migration

None for manifests or results schemas. Blueprint runs now carry token fields;
runs comparing old (zero-usage) records against new ones will see the
regression cost dimension switch from `unavailable` to `ok` — expected.

## Verification

- `pytest tests/test_enterprise_rag_adapter.py tests/test_enterprise_rag_mcp_adapter.py` — 70 passed.
- Full suite: 1290 passed.
- No live smoke run in this checkout (Blueprint deps not installed); the
  counting paths are covered by the fake chat model tests. The smoke run
  from issue task 2 (`summarize_run` cost dimension `ok`) should be verified
  on the machine with the Blueprint checkout.

## Follow-ups

- Real TTFT (issue task 3): the Blueprint `rag_chain` call is non-streaming,
  so real TTFT still cannot be reported; `ttft_seconds` equals total time on
  the MCP adapter and stays 0 on the reference adapter. Streaming support
  would require a Blueprint-side change and is deferred.
- HTTP-transport legacy path: usage still requires Blueprint-side reporting
  (e.g. returning token usage from `/call_llm` on the non-MCP branch).

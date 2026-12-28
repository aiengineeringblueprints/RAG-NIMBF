# MCP tools were dropped by the token-counting wrapper

Date: 2026-12-28

## Summary
In a worker process that first ran an `enterprise_rag_mcp` config with MCP off
and then one with MCP on, the MCP arm sent no tools to the model and answered
like plain RAG (0 tool calls). The token-counting wrapper's `bind_tools` now
forwards the tools.

## Changes
- `benchmark/providers.py`: `_TokenCountingChatModel.bind_tools` binds the
  inner model's tool arguments to the wrapper itself. Before, it wrapped the
  inner model's binding, and calling `_generate` on that binding dropped the
  bound tools. The MCP-off config installs the usage patch on the Blueprint's
  `load_llm_model` for the whole process (#71), so every later MCP request used
  the wrapper.
- `tests/test_providers.py`: the `bind_tools` test uses a real LangChain chat
  model and checks that the tools reach `_generate`.

## Behaviour changes and migration
MCP host results produced after 2026-12-09 are invalid if an MCP-off config ran
in the same process before the MCP-on config, which is the order of
`enterprise_rag_mcp_enabled: [false, true]`. Such runs have 0 tool calls; a 0
alone is no proof, since a model may choose no tool, so check the run order.
The host run `transfer-multihop-mcp-d-host2` (2026-12-08) is older and not
affected. Agentic runs through the internal `mcp` adapter do not use the
wrapper.

## Verification
- The new test failed before the fix (`[{}]` instead of the bound tools).
- Full suite: 1542 passed.
- DGX Spark smoke, 5 MCP host questions, MCP off then on in one process: the
  MCP arm went from 0 to 7 tool calls; answer match 0.4 (off) vs. 0.8 (on).

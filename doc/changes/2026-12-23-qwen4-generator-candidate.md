# Qwen 4 generator candidate for the Blueprint regression benchmark

Date: 2026-12-23

## Summary
`qwen4:35b-a3b` is available in the Ollama server on the DGX Spark. This adds
it as a one-change candidate against the immutable baseline and a setting to
turn thinking off, because the baseline generator answers without reasoning
while Qwen 4 defaults to `high`.

## Changes
- `config.py`, `examples/enterprise_rag_plugin/mcp_adapter.py`: new
  `enterprise_rag_mcp_llm_reasoning_effort` (env
  `ENTERPRISE_RAG_MCP_LLM_REASONING_EFFORT`). Sent with every model the
  Blueprint loads through `load_llm_model`; part of the run name only when set.
  Needs the in-process transport, MCP off and applied settings, otherwise
  `prepare` fails.
- `experiments/blueprint-regression/candidate-qwen4.yaml`: the candidate.
- `doc/env-vars.md`, `doc/blueprint-regression-benchmark.md`,
  `doc/00-README.md`.

## Behaviour changes and migration
None. Existing manifests and run names are unchanged while the setting is unset.

## Verification
- Full test suite: 1484 passed.
- Spark, 1 question with `OPENAI_LOG=debug`: 3 of 3 chat requests carried
  `reasoning_effort: none`.
- Spark, 5 questions (`regression-v1-qwen4-smoke-r2`): 1046 output tokens,
  against 3257 with thinking on (`regression-v1-qwen4-smoke-r1`).
- The first version parsed the manifest value as a boolean (`"none"` ->
  `False`), so `smoke-r1` ran with thinking; do not compare it.

## Follow-ups
- Latency (and the `total_seconds` guardrail) is not comparable with the
  baseline: the generators run on different servers, and the Spark is shared.
- `/check_answer` in the Blueprint binds `load_llm_model` at import and would
  not get the setting; the benchmark does not call it.

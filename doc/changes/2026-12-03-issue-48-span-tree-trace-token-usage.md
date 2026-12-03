# MLflow: one span-tree trace per sample with token usage

Date: 2026-12-03

## Summary

Implements issue #48. The per-sample traces (introduced with #42) now carry
token usage and stronger identity: the internal pipeline's `generate_answer`
LLM span sets MLflow's reserved `mlflow.chat.tokenUsage` and
`mlflow.llm.model` attributes (fills the trace table's Tokens column), the
client-side `adapter.generate` span carries `mlflow.chat.tokenUsage` for
external adapters, trace roots are tagged with the dataset name alongside
config/sample index, and the Enterprise RAG MCP adapter maps the Blueprint's
MCP-trace `usage` into `RagSystemOutput` token fields so run metrics and
traces show real token counts for MCP-on runs.

## Changes

- `benchmark/generation.py` — `generate_answer` sets `mlflow.chat.tokenUsage`
  (input/output/total) and `mlflow.llm.model` (config `llm_model`, falling
  back to the chat model's `model_name`/`model`) on its LLM span, only while
  tracing.
- `benchmark/tracing.py` — `SampleTrace.adapter_call` now yields a usage dict;
  whatever the runner puts in is written to the span's
  `mlflow.chat.tokenUsage` attribute on span exit. `trace_sample` accepts and
  records `benchmark.dataset_name` on the root span.
- `benchmark/orchestration/runner.py` — feeds the adapter result's
  `input_tokens`/`output_tokens`/`total_tokens` into the generate-span usage
  dict; passes `config.dataset_name` to `trace_sample`.
- `examples/enterprise_rag_plugin/mcp_adapter.py` — when the Blueprint's MCP
  trace reports `usage`, its `input_tokens`/`output_tokens` are mapped into
  the returned `RagSystemOutput` (total falls back to input+output). The
  non-MCP (context) path reports no usage — tokens stay 0 (Blueprint-side
  limitation, out of scope here).
- `doc/results-and-mlflow.md` — trace-tree diagram and token-usage notes
  updated.
- Tests: `tests/test_enterprise_rag_mcp_adapter.py` (Blueprint usage →
  `RagSystemOutput` tokens, legacy path stays 0) and
  `tests/test_mlflow_tracing.py` (LLM-span tokenUsage + model, external
  adapter tokens on `adapter.generate`, dataset/config/sample tags on the
  root span).

## Behaviour changes and migration

None breaking. Trace shape is unchanged — spans gain attributes only, and
trace volume per sample does not grow. `SampleTrace.adapter_call` previously
yielded `None` and now yields a dict; no in-repo caller relied on `None`.

## Verification

- New tests at the runner/adapter seam (SQLite tracking store): 8 added, all
  red before their respective fix; includes no-double-counting for internal
  runs, LLM span type for external generate spans, trace-tag filtering
  identity, and fail-open tracing (broken trace writes never fail a sample).
- Full suite: `pytest -q` → 1235 passed (local and on the Spark).
- Spark smoke run `python -m benchmark.worker run
  experiments/mlflow-tracing-smoke.yaml --run-dir results/run48-smoke`
  (2 configs × 3 SQuAD samples, RAGAS/custom off): traces inspected via
  `MlflowClient` against `sqlite:///mlflow.db` — one trace per sample, span
  tree as documented (`adapter.generate` LLM, two `vector_search` rounds +
  `rerank` for multi-hop, `generate_answer` LLM with
  `mlflow.chat.tokenUsage` {308/9/317} and `mlflow.llm.model`
  qwen3.8-27b), config runs report non-zero `total_tokens`, and traces
  carry the `benchmark.config_name` / `benchmark.dataset_name` /
  `benchmark.sample_index` tags. Internal runs correctly show **no**
  tokenUsage on `adapter.generate` (no double-counting).

## Follow-ups

- #50 (evaluation datasets + `mlflow.genai.evaluate` on these traces) builds
  directly on this; scorers can now read tokens per sample.
- Blueprint context-mode token reporting would require a Blueprint-side
  change and remains out of scope.
- Review judgement calls accepted as-is: the token-usage dict passed through
  `SampleTrace.adapter_call` is string-keyed (two call sites, typed carrier
  deferred until a third appears); usage normalization appears in both
  `benchmark/tracing.py` and the plugin's MCP adapter (separate codebases,
  ADR 004 defers further unification).

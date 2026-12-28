# Blueprint reranker candidate (#141)

Date: 2026-12-28

## Summary

The `enterprise_rag_mcp` adapter can pass a cross-encoder reranker to the
Blueprint, and a regression candidate manifest tests the best arm of the
reranker pilot (#139): Qwen3-Reranker-0.6B, which raised hit@5 from 0.830 to
0.883 (`answer_correctness` +0.034, +0.026 without judge drift, inconclusive).

## Changes

- `examples/enterprise_rag_plugin/mcp_adapter.py`: maps `reranker_models`,
  `retrieval_top_k` (pool) and `reranker_top_k` (final size) to the Blueprint
  settings; loads the model during `prepare`; records `reranker_active`,
  `reranker_fallback`, `reranker_seconds` and the sizes per sample. Without a
  reranker it sends an empty model, overriding a Blueprint `.env`.
- `experiments/blueprint-regression/candidate-reranker.yaml`: baseline plus the
  reranker component.
- Blueprint repo (merged into `dev`; further work happens in the fork
  `niclashart/Enterprise_RAG_Blueprint`, see `AGENTS.md`): optional cross-encoder
  after similarity or hybrid search, default off.

## Behaviour changes and migration

None for existing manifests (`reranker_models: [null]`). A reranker the
Blueprint would not run now fails before the run: non-`huggingface:` model,
HTTP transport, `enterprise_rag_mcp_apply_settings: false`, MCP retrieval
`none`/`tool`, a checkout without `chain/reranker.py`, or a model that does not
load. The Blueprint needs `chain/requirements-reranker.txt` only when reranking.

## Verification

- Tests: `tests/test_enterprise_rag_mcp_adapter.py`,
  `tests/test_regression_benchmark.py`; Blueprint
  `chain/tests/test_reranker.py`.
- The benchmark runs are recorded separately.

## Follow-ups

- Record the baseline/candidate results and the verdict.
- The Blueprint's legacy `/call_llm` runs the whole pipeline on the event loop
  (already true before); reranking adds about 1.4 s to that blocking time.

# Blueprint reranker candidate (#141)

## What

- `benchmark`: `examples/enterprise_rag_plugin/mcp_adapter.py` passes a
  `huggingface:` reranker to the Blueprint (model, pool = `retrieval_top_k`,
  final size = `reranker_top_k`) and records per sample whether it was active.
  Without a reranker it sends an empty model, overriding a Blueprint `.env`.
- Settings the Blueprint would ignore fail before indexing: another reranker
  provider, HTTP transport, `apply_settings: false`, or a checkout without
  `chain/reranker.py`.
- New manifest `experiments/blueprint-regression/candidate-reranker.yaml`.
- Blueprint repo (branch `feat/reranker`, separate PR): optional cross-encoder
  after similarity or hybrid search, default off.

## Why

The reranker pilot (#139) left Qwen3-Reranker-0.6B as the best arm: hit@5
0.830 to 0.883, `answer_correctness` +0.034 (+0.026 without judge drift,
inconclusive). The user chose to test it in the Blueprint.

## Migration

None. Existing manifests have `reranker_models: [null]` and behave as before.
The Blueprint needs `chain/requirements-reranker.txt` only when reranking.

## Verification

- Tests: `tests/test_enterprise_rag_mcp_adapter.py`,
  `tests/test_regression_benchmark.py`; Blueprint
  `chain/tests/test_reranker.py`.
- The benchmark runs are recorded separately.

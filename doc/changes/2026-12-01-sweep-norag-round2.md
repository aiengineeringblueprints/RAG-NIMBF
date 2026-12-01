# 2026-12-01 — No-RAGAS sweep round 2

## What

- New `experiments/sweep-norag-r2/` with six manifests (13 configs total)
  around a new base: `experiments/blueprint-regression/current-best.yaml` with
  `enterprise_rag_mcp_query_refinement: false`:
  - `f-alpha-embedding.yaml`: alpha [0.3, 0.5] × nomic vs
    `ryanshillington/Qwen3-Embedding-4B` (4, includes the base cell as noise check)
  - `g-chunk-size.yaml`: chunk size [3072, 4096] (2)
  - `h-topk.yaml`: `retrieval_top_k` [15, 20] (2)
  - `i-bm25-alpha.yaml`: alpha [0.0, 0.1, 0.2] (3)
  - `j-similarity.yaml`: `retrieval_strategy: similarity` (1)
  - `k-no-guardrails.yaml`: `enterprise_rag_mcp_guardrails: false` (1)
- Same conventions as round 1: 500 dev questions of question set v1,
  `ragas_enabled: false`, critic + `ragas_metrics` pinned for a later
  `ragas_rescore`.
- `doc/ragas-runtime.md` §4: round-1 results (custom metrics) and round-2
  table; index updated.

## Why

Round 1 (`experiments/sweep-norag/`, 14 configs, run on the DGX Spark
2026-12-01) found query refinement off as the largest gain (hit@1
0.500 → 0.544, hit@10 0.942 → 0.972, BERTScore F1 0.67 → 0.75), with
smaller gains from alpha 0.3, Qwen3-Embedding-4B and top-k 15. Every factor
was tested with refinement on only; round 2 re-tests and extends them with
refinement off, because the gains need not add up. The critic is currently
unavailable, so the runs are generation-only and scored later. Reranker and
prompt template are left out: the Blueprint adapter does not pass them to the
Blueprint (`supports_components`).

## Migration

None. Run each block in a fresh run directory
(`results/Enterprise-RAG/sweep-norag-r2-<block>`).

## Verification

- `tests/test_sweep_norag_r2_manifests.py` (14 tests): the directory holds
  exactly these six manifests; each differs from the round-2 base only in the
  expected keys and values; each expands to the expected number of distinct
  configs with RAGAS off, refinement off, `dev.jsonl`, 500 rows and the pinned
  metric list; no round-2 config name repeats round 1 except the base cell.
- Blueprint check: `chain/retriever.py` accepts `RETRIEVER_HYBRID_ALPHA=0`
  (range 0–1; the string "0" is not treated as unset).
- Full suite on the DGX Spark: 1219 passed, 1 failed (`test_results_dir_is_git_ignored`, needs `.git`, absent in the synced test copy; passes in a real checkout).

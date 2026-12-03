# 2026-12-03 — EManual sweep manifests (TechQA winners on EManual)

## What

New experiment manifests under `experiments/transfer/emanual-sweep/`, each a
small block varying one factor around the EManual base cell (recursive
2048/64, top-k 10, nomic-embed-text, hybrid alpha 0.5, concise,
qwen3.8-27b), with `enterprise_rag_mcp_query_refinement` fixed to `false`
(the winner of the `transfer-emanual` run: hit@1 0.212 vs 0.186, BERTScore
F1 0.939 vs 0.928):

- `a-alpha.yaml` — hybrid alpha `[0.0, 0.3]` (r2-i winner was pure BM25).
- `b-embedding.yaml` — `ryanshillington/Qwen3-Embedding-4B:latest` at alpha 0.3 (r2-f winner).
- `c-chunk-size.yaml` — chunk size 3072 (r2-g winner).
- `d-topk.yaml` — top-k 20 (r2-h winner; transfer run hit@10 = 0.78 leaves headroom).
- `e-no-guardrails.yaml` — guardrails off (r2-k comparison).

Dataset: RAGBench EManual, split train, 500 samples, RAGAS off (custom
gold-doc metrics only), same settings block as `emanual-refinement.yaml`.

## Why

The transfer check confirmed EManual discriminates configurations (hit@10
0.78, not saturated) and that the TechQA refinement finding carries over.
The round-2 sweep winners (alpha, embedding model, chunk size, top-k,
guardrails) had only been tested on TechQA — this sweep tests whether they
transfer to the second technical-manual domain.

## Migration

None. New manifests only; no code changes.

## Verification

Run blocks on the Spark:

```bash
scripts/run_blueprint_rag.sh results/Enterprise-RAG/transfer-emanual-sweep-a-alpha \
  experiments/transfer/emanual-sweep/a-alpha.yaml
# ... b-embedding, c-chunk-size, d-topk, e-no-guardrails
```

Baseline for comparison: `results/Enterprise-RAG/transfer-emanual`
(refinement-off cell).

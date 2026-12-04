# 2026-12-04 — EManual overnight block results + chunk-size confirmation run

## What

Two things:

1. **Results of the overnight blocks f/g/h** (manifests in
   `experiments/transfer/emanual-overnight/`, run on the Spark 2026-12-03
   21:22 → 2026-12-04 00:03, all exit=0, 500 questions/cell). Run dirs:
   `results/Enterprise-RAG/transfer-emanual-ovn-{f-chunk4096,g-fetchk,h-reranker}/`.
2. **New manifest** `experiments/transfer/emanual-chunk-confirm.yaml`: 3 cells
   (cs4096/co64 re-run, cs6144/co64, cs8192/co64) on the best-cell base
   (nomic, hybrid α0.5, k20, refinement off, fetch_k pinned to 50).

## Overnight results (baseline: confirm run cs3072/k20, hit@1 0.214, hit@10 0.836)

| cell | hit@1 | hit@10 | ndcg@10 | BERTScore F1 |
|---|---|---|---|---|
| **f cs4096/co64** | **0.240** | **0.856** | **0.520** | 0.953 |
| f cs4096/co128 | 0.238 | 0.854 | 0.518 | 0.953 |
| g fetch_k 100/150 | 0.212 | 0.838 | 0.494 | 0.945 |
| h reranker ms-marco-MiniLM (top_k 10) | 0.214 | 0.840 | 0.494 | 0.957 |
| h reranker Qwen3-Reranker-0.6B (top_k 10) | 0.212 | 0.832 | 0.490 | 0.957 |

Verdicts: chunk-size trend continues (cs4096 is the new best cell); overlap
128 adds nothing; fetch_k is not a bottleneck; rerankers do not help at this
chunk granularity.

Fix on the way: blocks f/h initially failed config validation because they
inherited `RETRIEVAL_FETCH_K=3` from the machine `.env` (< top-k 20); pinned
`retrieval_fetch_k: 50` in settings (PR #91).

## Why

cs4096 is the largest single jump since the first sweep; before treating it
as the new EManual base cell the gain should be confirmed and the trend curve
mapped to its ceiling (cs6144/cs8192 — at cs8192 × k20 the generator context
approaches ~164k chars/question, so truncation may cap the trend).

## Migration

None. New manifest only; no code changes.

## Verification

```bash
scripts/run_blueprint_rag.sh results/Enterprise-RAG/transfer-emanual-chunk-confirm \
  experiments/transfer/emanual-chunk-confirm.yaml
```

Baseline: `results/Enterprise-RAG/transfer-emanual-ovn-f-chunk4096`
(cs4096/co64: hit@1 0.240, hit@10 0.856).

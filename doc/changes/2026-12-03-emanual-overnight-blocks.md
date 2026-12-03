# 2026-12-03 — EManual overnight blocks f/g/h (chunk 4096, fetch_k, reranker)

## What

Three new manifests under `experiments/transfer/emanual-overnight/`, all on
the confirmed EManual best cell (cs3072/co64, nomic-embed-text, hybrid
alpha 0.5, top-k 20, refinement off, 500 samples, RAGAS off):

- `f-chunk4096.yaml` — chunk size 4096 with overlap 64/128 (2 cells): does
  the chunk-size trend continue beyond cs3072?
- `g-fetchk.yaml` — `retrieval_fetch_k` 100/150 (2 cells): with top-k 20 the
  pinned fetch_k 50 may cap the hybrid candidate pool.
- `h-reranker.yaml` — first-ever reranker cells (`reranker_top_k: 10`),
  `huggingface:cross-encoder/ms-marco-MiniLM-L-6-v2` and
  `sentence-transformers/Qwen3-Reranker-0.6B` (2 cells).

## Why

The sweep + confirmation runs crowned cs3072 × k20 as the EManual best cell
(hit@10 0.836, BERTScore 0.959). These blocks probe the three axes adjacent
to that cell: pushing chunk size further, lifting the retrieval candidate
pool, and testing reranking, which no prior run covered.

## Migration

None. New manifests only; no code changes.

## Verification

```bash
scripts/run_blueprint_rag.sh results/Enterprise-RAG/transfer-emanual-ovn-f-chunk4096 \
  experiments/transfer/emanual-overnight/f-chunk4096.yaml
# ... g-fetchk, h-reranker
```

Baseline: `results/Enterprise-RAG/transfer-emanual-confirm`
(cs3072/k20: hit@1 0.214, hit@10 0.836, BERTScore F1 0.959).

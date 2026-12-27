# 2026-12-03 — EManual confirmation run: sweep winner cs3072 × top-k

## What

New manifest `experiments/transfer/emanual-confirm.yaml`: 2 cells on RAGBench
EManual (500 samples, RAGAS off), both with the EManual sweep winner
chunk size 3072 (overlap 64, nomic-embed-text, hybrid alpha 0.5, refinement
off):

- cs3072 / k10 — re-run of the sweep winner for stability confirmation.
- cs3072 / k20 — the only untested cross (k20 did not help at cs2048).

## Why

The `emanual-sweep` blocks (2026-12-03) showed chunk size 3072 is the only
TechQA round-2 winner that transfers to EManual (hit@10 0.774 → 0.836,
ndcg@10 0.465 → 0.493). Alpha 0/0.3, the Qwen3-Embedding-4B embedder, and
top-k 20 did not transfer; guardrails had no effect. Before crowning cs3072
the new EManual base cell, the gain should be confirmed and the cs3072 × k20
interaction checked.

## Migration

None. New manifest only; no code changes.

## Results (2026-12-03, run completed)

Run dir on the Spark: `results/Enterprise-RAG/transfer-emanual-confirm/benchmark_20261203_211228.json`
(log: `~/emanual-confirm.log`, exit=0, 2 cells × 500 questions).

| cell | hit@1 | hit@10 | ndcg@10 | BERTScore F1 | sent.-recall |
|---|---|---|---|---|---|
| old base cs2048/k10 | 0.212 | 0.774 | 0.465 | 0.939 | 0.878 |
| sweep cs3072/k10 | 0.214 | 0.836 | 0.493 | 0.936 | 0.937 |
| confirm cs3072/k10 | 0.214 | 0.834 | 0.492 | 0.936 | 0.939 |
| confirm cs3072/k20 | 0.214 | 0.836 | 0.493 | 0.959 | 0.964 |

- cs3072 gain is stable: re-run reproduces hit@10 0.834 vs 0.836, hit@1 identical.
- cs3072 × k20 does not change retrieval metrics (hit@10 unchanged) but lifts
  answer quality: BERTScore F1 0.936 → 0.959, sentence-recall 0.939 → 0.964.

New EManual best cell: `recursive cs3072/co64 · nomic-embed-text · hybrid
alpha 0.5 · top-k 20 · query refinement off` (guardrails on).

Update 2026-12-27: the top-k 20 gain did not hold. It comes from fewer refusals,
and `answer_correctness` is lower than at top-k 10 (see
[the drift control record](2026-12-27-emanual-k20-drift-control.md)).

## Verification

```bash
scripts/run_blueprint_rag.sh results/Enterprise-RAG/transfer-emanual-confirm \
  experiments/transfer/emanual-confirm.yaml
```

Comparison baselines: `results/Enterprise-RAG/transfer-emanual` (old base,
hit@1 0.212 / hit@10 0.774) and `results/Enterprise-RAG/transfer-emanual-sweep-c-chunk-size`
(cs3072/k10 sweep cell, hit@1 0.214 / hit@10 0.836).

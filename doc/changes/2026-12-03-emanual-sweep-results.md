# 2026-12-03 — EManual sweep results: TechQA winner transfer check

## What

Five single-factor sweep blocks on RAGBench EManual (manifests in
`experiments/transfer/emanual-sweep/`, run on the Spark on 2026-12-03,
~2 h total, all exit=0, 500 questions/cell). Query refinement was fixed to
`false` (the `transfer-emanual` winner: hit@1 0.212 vs 0.186).

Run dirs: `results/Enterprise-RAG/transfer-emanual-sweep-{a-alpha,b-embedding,c-chunk-size,d-topk,e-no-guardrails}/`

## Results

Baseline: `transfer-emanual` refinement-off cell (α0.5, k10, cs2048, nomic):
hit@1 0.212, hit@10 0.774, ndcg@10 0.465, BERTScore F1 0.939.

| block | cell | hit@1 | hit@10 | ndcg@10 | BERTScore F1 |
|---|---|---|---|---|---|
| a | alpha 0 (BM25 only) | 0.120 | 0.634 | 0.341 | 0.871 |
| a | alpha 0.3 | 0.180 | 0.738 | 0.431 | 0.934 |
| b | Qwen3-Emb-4B @ α0.3 | 0.160 | 0.742 | 0.422 | 0.924 |
| c | **chunk size 3072** | 0.214 | **0.836** | **0.493** | 0.936 |
| d | top-k 20 | 0.210 | 0.770 | 0.462 | 0.943 |
| e | guardrails off | 0.214 | 0.770 | 0.464 | 0.939 |

## Transfer verdict (TechQA round-2 winners → EManual)

- **Transfers:** chunk size 3072 (+6.2 pp hit@10, +0.028 ndcg@10, +0.059 sentence-recall).
- **Does not transfer:** pure BM25 (α0, −0.154 hit@10), α0.3, Qwen3-Embedding-4B
  (below nomic baseline even at its TechQA-winning α0.3), top-k 20 at cs2048.
- **No effect:** guardrails (retrieval-identical, answer-identical).

Follow-up: `experiments/transfer/emanual-confirm.yaml` (see
`2026-12-03-emanual-confirm.md`) confirmed cs3072 stability and showed the
cs3072 × k20 cross improves answer quality (BERTScore 0.959, sent-recall 0.964).
New EManual best cell: cs3072/co64, nomic, hybrid α0.5, k20, refinement off.

Domain split vs. TechQA: both domains share large chunks (3072) and wide
top-k; hybrid alpha and the embedding model remain domain-specific.

## Migration

None. Manifests only; `.env` on the Spark was switched to
`MLFLOW_TRACKING_URI=sqlite:///mlflow.db` (local, gitignored) because the new
MLflow version rejects the `mlruns` file store.

## Verification

Run blocks on the Spark:

```bash
for b in a-alpha b-embedding c-chunk-size d-topk e-no-guardrails; do
  scripts/run_blueprint_rag.sh results/Enterprise-RAG/transfer-emanual-sweep-$b \
    experiments/transfer/emanual-sweep/$b.yaml
done
```

RAGAS rescore with the pinned critic is pending (deliberately deferred):
`python -m benchmark.reporting.ragas_rescore <run-dir> --manifest <manifest>`.
Done on 2026-12-26, see `2026-12-26-sweep-rescore-results.md`.

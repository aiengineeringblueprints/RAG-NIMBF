# Classic retriever metrics: credit each document once

Date: 2026-12-02

## Summary
The `classic_precision_at_k`, `classic_recall_at_k` and `classic_ndcg_at_k`
MLflow metrics counted every retrieved chunk of a target document as a separate
hit. With several chunks of one document in the top-k, nDCG and recall
exceeded 1 (sweep round 2: `classic_ndcg_at_10` 1.52–2.06). Fixes issue #83;
same bug as PR #33 fixed for the gold-doc nDCG.

## Changes
- `benchmark/tracking.py::_classic_retriever_metric_means`: hit count = number
  of distinct target documents in the top-k; nDCG reuses
  `benchmark/gold_retrieval_metrics._ndcg_at_k` (each target credited once, at
  its first rank).
- `tests/test_tracking.py`: duplicate-id regression tests
  (`[doc1, x, doc1, x, doc1]` → nDCG@5 = 1, recall = 1, precision = 1/5;
  `[x, doc1, doc1]` → nDCG@3 = 1/log2(3)).

## Behaviour changes and migration
`classic_*` values of runs before this fix are inflated whenever chunks of the
same document were retrieved (always with document-level ids on chunked
corpora). Do not compare them with new runs. Gold-doc metrics
(`custom_hit_at_k`, gold nDCG), used in reports and the regression protocol,
are unaffected.

## Verification
- `pytest tests/test_tracking.py` red before the fix (2 failed), green after.
- Full suite on the Spark (see PR).

## Follow-ups
- Recompute `classic_*` for older runs from stored samples only if needed.

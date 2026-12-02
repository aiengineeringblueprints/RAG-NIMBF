# EManual transfer-check manifest

Date: 2026-12-02

## Summary
Adds a two-cell manifest that re-runs the Blueprint's query-refinement
ablation on RAGBench EManual. All Blueprint findings so far come from one
domain (TechQA); this checks whether the main finding (refinement off is
better) transfers to a second technical-manual corpus before a larger sweep.

## Changes
- `experiments/transfer/emanual-refinement.yaml`: RAGBench `emanual` train
  split (≤ 500 questions), current-best retrieval cell (recursive 2048/64,
  top-k 10, nomic-embed-text, hybrid alpha 0.5), query refinement on vs. off.
  RAGAS off; gold_doc custom metrics and MLflow tracing on; critic pinned for a
  later `ragas_rescore`.

## Behaviour changes and migration
None. New manifest only.

## Verification
- Matrix expansion on the Spark (`load_experiment_spec` +
  `build_configs_from_spec`): 2 configs, `ragbench/emanual`, refinement
  True/False.
- Not run yet.

## Follow-ups
- Saturation check: if hit@10 ≈ 1.0 in both cells, EManual cannot separate
  configurations and a full sweep is not worthwhile.
- If the direction matches TechQA run8, add the result to
  `doc/enterprise-rag-blueprint-results.md` as a transfer check.

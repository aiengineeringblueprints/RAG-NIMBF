# 2026-12-01 — One-factor no-RAGAS sweep manifests

## What

- New `experiments/sweep-norag/` with five manifests (14 configs total), each
  varying exactly one factor of
  `experiments/blueprint-regression/current-best.yaml`:
  - `a-chunking.yaml`: chunk size [1024, 2048] × overlap [64, 128] (4)
  - `b-topk.yaml`: `retrieval_top_k` [5, 10, 15] (3)
  - `c-hybrid-alpha.yaml`: `retrieval_hybrid_alpha` [0.3, 0.5, 0.7] (3)
  - `d-embedding.yaml`: `nomic-embed-text` vs
    `ryanshillington/Qwen3-Embedding-4B` (2)
  - `e-refinement.yaml`: `enterprise_rag_mcp_query_refinement` on/off (2)
- All use the 500 dev questions of `datasets/blueprint_regression/v1`,
  `ragas_enabled: false`, and pin `eval_critic_*` plus `ragas_metrics`
  (`faithfulness`, `answer_correctness`, `context_recall`) for a later
  `python -m benchmark.reporting.ragas_rescore --manifest ...`.
- `doc/ragas-runtime.md` §4: table + run/rescore commands; index updated.

## Why

Fast generation sweeps without critic cost, scored afterwards with one fixed
critic. One factor per block keeps the grid at 14 configs instead of the
72-config cartesian product, and the current-best cell in every block measures
run-to-run noise. A fixed `sample_size` on `dev.jsonl` keeps questions and
corpus identical across blocks (a smaller `sample_size` would shrink the
per-question corpus and make retrieval easier).

## Migration

None. Run each block in a fresh run directory: config names contain neither
the dataset nor `ragas_enabled`, so worker resume would skip configs already
run with RAGAS in the same directory.

## Verification

- `tests/test_sweep_norag_manifests.py` (11 tests): the directory holds
  exactly these five manifests; each differs from current-best only in its
  varied keys (ignoring `ragas_enabled` / `ragas_metrics`) and keeps the
  current-best value; each expands to the expected number of distinct configs
  with RAGAS off, `dev.jsonl`, 500 rows and the pinned metric list.
- Full suite on the DGX Spark: 1205 passed, 1 failed (`test_results_dir_is_git_ignored`, needs `.git`, absent in the synced test copy; passes in a real checkout).

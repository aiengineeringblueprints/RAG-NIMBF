# 2026-12-05 — MultiHop-RAG MCP blocks a–c: internal multihop, fixed vs agentic MCP, decline judge

## What

New manifest series `experiments/transfer/multihop-mcp/` on MultiHop-RAG
(2556 queries / 609 news articles, queries need evidence from 2–4 articles; 301
null queries expect a decline). Geometry follows
`experiments/enterprise-rag-multihop-rag.yaml`: cs512/co64, top-k 30, hybrid
alpha 0.5, fetch_k 50, sample_size 1000 (seeded-mixed prefix ≈ 336 comparison /
314 inference / 233 temporal / 117 null). RAGAS off everywhere (rescore later).

- **a-internal.yaml** — internal pipeline, `retrieval_multihop` false vs true.
  Establishes the internal reference for block b and answers whether iterative
  internal retrieval helps on multi-article queries. Refinement pinned off
  (EManual block-m verdict).
- **b-agentic.yaml** — `mcp` adapter over `datasets/multihop_rag/corpus` via
  `examples/corpus_mcp_server.py` (same chunk geometry 512/64): fixed single
  search call vs agentic (search+lookup, up to 4 rounds, agent model
  qwen3.8-27b). EManual block n showed agentic best hit@1 (0.322); multi-hop is
  the natural habitat of iterative retrieval.
- **c-decline.yaml** — `enterprise_rag_mcp_decline_judge` false vs true. On
  EManual the judge had no effect at ~3x runtime; MultiHop's null queries make
  refusal behaviour measurable for the first time.

## Why

MCP agentic mode should shine on multi-hop queries (iterative search is the
point), and decline judging needs unanswerable samples to matter.

## Verification

- `python -m benchmark.worker plan` validates all three manifests (2 cells,
  1000 questions each).
- Dataset already in jsonl-shared layout; corpus articles are NOT committed —
  run `python datasets/multihop_rag/prepare.py` on the target machine first.

## Results

To be filled after the Spark queue completes (run dirs
`results/Enterprise-RAG/transfer-multihop-mcp-*`).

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

## Results (Spark, 2026-12-05/06)

Internal reference (block a, multihop on == off because rounds default to 1):
hit@1 0.674, hit@3 0.856, hit@10 0.982, recall@10 0.751, ndcg@10 0.655, BERT 0.762.

| Block | Cell | hit@1 | hit@3 | hit@10 | recall@10 | ndcg@10 | BERT | ctx/q |
|---|---|---|---|---|---|---|---|---|
| a | internal multihop off | 0.674 | 0.856 | 0.982 | 0.751 | 0.655 | 0.762 | ~60 |
| a | internal multihop on (rounds=1) | 0.675 | 0.856 | 0.982 | 0.751 | 0.655 | 0.760 | ~60 |
| b | MCP fixed search | 0.590 | 0.812 | 0.954 | 0.679 | 0.590 | 0.319 | 30.0 |
| b | MCP agentic 4 rounds | 0.581 | 0.744 | 0.831 | 0.530 | 0.495 | 0.752 | 45.5 |
| c | decline_judge off | 0.673 | 0.854 | 0.982 | 0.750 | 0.654 | 0.762 | — |
| c | decline_judge on | 0.675 | 0.855 | 0.982 | 0.751 | 0.656 | 0.767 | — |

- **b was re-run** after a config fix (PR #96): `mcp_command: python` has no
  system binary when the runner runs without an activated venv; pinned to
  `.venv/bin/python`.
- **a:** multihop on == off exactly — `retrieval_multihop_rounds` defaults to
  1, so the axis was de facto inactive. Block a2 sweeps rounds 2/3.
- **b fixed cell:** retrieval works (30 docs, correct gold docs) but the
  generator declines 679/1000 — concentrated on temporal (91%) and comparison
  (89%) queries whose questions name an outlet/scholar the 512-char chunk no
  longer identifies (title only in the corpus file header). On null queries
  the behaviour is near-perfect (116/117 decline). The low BERT (0.319) is the
  decline rate, not a formatting bug.
- **b agentic cell:** 229/1000 questions end with zero contexts — the agent
  burns all 4 rounds on re-phrased searches ("MCP agent exceeded 4 tool
  rounds"), median answer length 3 chars otherwise. The bottleneck on
  MultiHop is the purely lexical corpus-server search, not iteration; the
  internal hybrid pipeline wins clearly.
- **c:** decline judge does not move aggregate metrics (judge cost ~3x). Null
  query behaviour needs the per-category scripts
  (`scripts/retrieval_by_category.py`, `scripts/judge_answers.py`).
- `relevant_sentence_recall` is NaN by design: MultiHop has no RAGBench
  sentence labels.

## Follow-ups

- **a2-rounds.yaml** — internal multihop with `retrieval_multihop_rounds`
  [2, 3] (the axis block a meant to test).
- **d-host.yaml** — the Blueprint as MCP host (`enterprise_rag_mcp_enabled`
  off vs on, `enterprise_rag_mcp_retrieval: tool`) over the MultiHop corpus;
  needs `MCP_ENABLED=true` + `MCP_CONFIG_FILE` pointing at
  `~/.config/blueprint-bench/mcp_multihop_servers.json` on the runner host.
  sample_size 500 (4-5 Blueprint LLM calls per MCP-on question); compare
  against the first 500 of block a.

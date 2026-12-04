# 2026-12-04 — EManual MCP blocks m–p: refinement retest, agentic/answer MCP, decline judge

## What

New manifest series `experiments/transfer/emanual-mcp/`, queued on the Spark after the
chunk-confirm run confirmed cs8192/co64 as the best cell (hit@1 0.268, hit@10 0.854,
ndcg@10 0.539, BERT 0.961, sent-recall 0.990):

- **m-refinement.yaml** — `enterprise_rag_mcp_query_refinement` false vs true at cs8192.
  Refinement was only ever tested at cs2048 (off won); interaction retest at the new best
  cell. Standard ragbench dataset, enterprise adapter, 2 cells.
- **n-agentic.yaml** — `mcp` adapter in `mcp_execution_mode: agentic` over the exported
  EManual corpus; matrix on `mcp_max_agent_rounds` [2, 4]. No internal cell (baseline =
  block m off-cell / chunk-confirm on the same 500 questions).
- **o-answer.yaml** — `mcp` adapter with `mcp_result_mode: answer`: the corpus server's
  `answer` tool returns the final answer end to end. Single cell.
- **p-decline.yaml** — `enterprise_rag_mcp_decline_judge: true` on the best cell.
  Single cell; false baseline exists in every previous run.

## Why

MCP axes (`mcp_execution_mode`, `mcp_result_mode`, decline judge) had never been tested
on EManual; the refinement × chunk-size interaction was open.

## Dataset export

`scripts/export_emanual_mcp.py` exports RAGBench EManual (train, seeded shuffle seed 42,
same 500 rows as the ragbench adapter) to the jsonl-shared layout:
`datasets/emanual-mcp/questions.jsonl` + `datasets/emanual-mcp/corpus/<md5-12>.txt`
(one file per unique document). Questions carry `gold_doc_ids` and the sentence-label
metadata; the corpus stays metadata-free. The corpus MCP server
(`examples/corpus_mcp_server.py`) is launched with the same chunk geometry (8192/64) so
MCP and internal retrieval units match.

## Regenerate

```bash
python scripts/export_emanual_mcp.py            # writes datasets/emanual-mcp/
```

## Verification

- `python -m benchmark.worker plan` validates all four manifests (2/2/1/1 cells, 500
  questions each).
- MCP fairness validator: blocks n/o have no internal cell, so the pairwise fairness
  check is skipped by design; `mcp_corpus_path` matches `corpus_path`.

## Results

To be filled after the Spark overnight queue completes (run dirs
`results/Enterprise-RAG/transfer-emanual-mcp-*`).

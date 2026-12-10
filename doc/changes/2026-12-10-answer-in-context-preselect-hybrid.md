# 2026-12-10 — `answer_in_context` metric + corpus server `--preselect-docs` (block f prep)

## What

Two independent additions, both driven by the MultiHop MCP results from
blocks b/e:

1. **New deterministic metric `answer_in_context`** in
   `benchmark/custom_metrics.py` (`compute_custom_metrics`): fraction of
   answer tokens (case/punctuation-insensitive) found verbatim in the
   retrieved context. Refusal answers score `None` (no claim, metric not
   applicable). Accumulated under `custom_scores["answer_in_context"]`
   like the other custom metrics.
2. **Hybrid retrieval mode for the corpus MCP server**
   (`examples/corpus_mcp_server.py`): `--preselect-docs N`. The server
   scores whole documents first (length-normalized), then returns the best
   `--chunk-size` chunks of only the top-N preselected documents, each
   chunk tagged with its article title (`"[Title] ..."`). `0` (default)
   disables the hybrid and keeps the existing behavior exactly.

## Why

- Block e showed whole documents give the best fixed-mode retrieval
  (hit@1 0.669 vs 0.590 chunked block b) because the article title
  survives, but collapse agentic mode (0.343): 2–3k-token tool results
  crowd the agent context. The hybrid keeps the title (fixes block b's
  chunk title-loss) while keeping retrieval units small (fixes block e's
  agentic collapse). Block f (`experiments/transfer/multihop-mcp/
  f-hybrid-preselect.yaml`, 512/64 chunks of the top-5 docs) tests this.
- The `answer_in_context` metric is a cheap, deterministic hallucination
  signal to complement gold-based retrieval metrics: the known failure
  mode "gold *Gaza*, answer *Israel*" gets BERT-score 0.985 but
  `answer_in_context` ≈ 0 when the entity is not supported by context.

## Migration

No changes to existing manifests. To opt into the hybrid on the MCP
server, add `--preselect-docs <N>` (chunk geometry via the existing
`--chunk-size/--chunk-overlap` args). `answer_in_context` appears
automatically in `custom_scores` for every run with
`custom_metrics_enabled: true` — no config knob needed.

## Verification

- TDD: `tests/test_custom_metrics_answer_support.py` (entity present →
  1.0, absent → 0.0, partial → fraction, refusal → None,
  case/punctuation-insensitive) + `test_preselect_docs_*` tests in
  `tests/test_corpus_mcp_server.py` (title-tagged chunks restricted to
  preselected docs; `--preselect-docs 0` unchanged).
- Full suite: 1304 passed.
- `benchmark.worker plan` verified for block f (2 cells × 1000 questions).

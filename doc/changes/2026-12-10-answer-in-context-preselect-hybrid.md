# `answer_in_context` metric + corpus MCP server `--preselect-docs` hybrid retrieval (block f prep)

Date: 2026-12-10

## Summary

Two independent additions, both motivated by the MultiHop MCP results of
blocks b/e: a deterministic hallucination signal metric
(`answer_in_context`) and a hybrid retrieval mode for the corpus MCP server
(`--preselect-docs N`) that keeps article titles visible while keeping
retrieval units small. Block f
(`experiments/transfer/multihop-mcp/f-hybrid-preselect.yaml`) tests the
hybrid against the block-e reference points.

## Changes

- **`answer_in_context` metric** (`benchmark/custom_metrics.py`,
  `compute_custom_metrics`): fraction of answer tokens found verbatim in
  the retrieved context. Tokenisation is case- and punctuation-insensitive
  (Unicode word boundaries, `re.findall(r"[^\W_]+", ...)`). Empty answers
  score 0.0 (no tokens to support); refusal answers score `None` (no claim,
  metric not applicable). Accumulated under
  `custom_scores["answer_in_context"]` like the other custom metrics — no
  config knob needed. Empty answers count toward the run mean (fix
  2026-12-15: the review commit had set 0.0 per sample but dropped empties
  from the mean; the reported 0.518 agentic value predates that and matches
  the fixed behaviour). Why: gold-entity mismatches (gold *Gaza*, answer
  *Israel*) get BERTScore 0.985; this metric reports ≈ 0 when the answer's
  entities are not supported by the context.
- **Hybrid retrieval mode** (`examples/corpus_mcp_server.py`):
  `--preselect-docs N`. The server scores whole documents first
  (always length-normalized; both the document preselect and the chunk
  ranking ignore `--normalize-scores` in this mode), then returns the best `--chunk-size` chunks of only
  the top-N preselected documents, each chunk tagged with its article title
  (`"[Title] ..."` prefix; title from the first `#` heading via
  `_doc_title`). Chunks of selected documents are cached per source.
  `0` (default) keeps the existing behavior exactly, so block-b-style
  chunked runs stay reproducible. Why: block e showed whole documents fix
  the fixed mode (hit@1 0.669, title survives) but collapse agentic mode
  (0.343 — 2–3k-token tool results crowd the agent context); the hybrid
  keeps both properties.
- **Block f manifest** (`experiments/transfer/multihop-mcp/
  f-hybrid-preselect.yaml`): fixed+agentic MCP cells, cs512/co64,
  `--normalize-scores --preselect-docs 5`, top_k 10, 1000 questions, RAGAS
  off (rescored separately).

Durable guides updated: `doc/mcp-benchmarking.md` (§3.4 server options) and
`doc/implementation-overview.md` (adapter overview + evaluation stage).

## Behaviour changes and migration

No changes to existing manifests or runs. `answer_in_context` appears
automatically in `custom_scores` for every run with
`custom_metrics_enabled: true`. To opt into the hybrid, add
`--preselect-docs <N>` to the MCP server args (chunk geometry via the
existing `--chunk-size/--chunk-overlap` args).

## Verification

- TDD: `tests/test_custom_metrics_answer_support.py` — entity present →
  1.0, absent → 0.0, partial → fraction 0.5, refusal → None, empty → 0.0,
  case/ASCII-punctuation insensitive, Unicode punctuation insensitive.
  `test_preselect_docs_*` in `tests/test_corpus_mcp_server.py` —
  title-tagged chunks restricted to preselected docs; `--preselect-docs 0`
  unchanged.
- Full suite: 1307 passed.
- `benchmark.worker plan` verified for block f (2 cells × 1000 questions).

## Follow-ups

- Launch block f on the Spark and evaluate fixed vs agentic (reference
  points: b fixed 0.590 / b agentic 0.581, e fixed 0.669 / e agentic 0.343).
- RAGAS rescore (faithfulness + answer_correctness) over all MultiHop cells
  from saved samples, on the coassist judge endpoint.
- Deferred: judge_answers.py refusal analysis.

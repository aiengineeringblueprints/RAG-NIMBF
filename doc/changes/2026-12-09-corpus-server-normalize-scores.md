# 2026-12-09 — Corpus MCP server `--normalize-scores` (block e postmortem)

## What

`examples/corpus_mcp_server.py` gains an opt-in `--normalize-scores` flag:
search scores are damped by document length (`score / sqrt(doc tokens)`).
Default behavior (raw TF-IDF term-count scoring) is unchanged, so prior
block-b-style chunked runs stay reproducible.

## Why

MultiHop block e (whole-document retrieval, `--chunk-size 0`) failed twice
on the Spark with a context overflow: whole articles run 20–70k chars, and
raw term-count scoring lets the longest documents dominate every rank, so
`top_k 10` returned 503,702 chars (~125k tokens) against the model's
98,304-token limit — a deterministic 400 `BadRequestError` on every
generation call (147 identical errors, all `input_tokens=97793`).

Reproduction (same query, full 609-doc MultiHop corpus, top_k 10):
- raw scoring: 503,702 chars
- `--normalize-scores`: 85,113 chars (~21k tokens) ✓

Also documented: the run-1 diagnosis ("30 whole docs don't fit") was wrong —
the budget change (top_k 30→10) alone did not help because the ranker, not
the budget, selects the oversized documents.

## Migration

No behavior change for existing manifests. For whole-document retrieval
(`--chunk-size 0`), add `--normalize-scores` to the server args (see
`experiments/transfer/multihop-mcp/e-whole-doc.yaml`). Chunked setups may
enable it too, but chunk lengths are near-uniform so the effect is small.

## Verification

- TDD: new tests in `tests/test_corpus_mcp_server.py` — with
  `--normalize-scores` a short doc mentioning all query terms outranks a
  long doc mentioning them once in filler; without the flag the long doc
  still wins (default preserved).
- Corpus-scale probe: 503,702 → 85,113 chars for top_k 10 on the real
  MultiHop corpus.

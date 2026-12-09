# 2026-12-09 — Whole-document chunking sentinel (`chunk_size 0`)

## What

`chunk_size: 0` is now a first-class "whole document" sentinel across the
config stack (env grid, experiment manifests, per-config validation):

- `config.py` — matrix-level integer validation accepts `CHUNK_SIZES=0` /
  `CHUNK_OVERLAPS=0`; the `chunk_overlap < chunk_size` rule gains a
  whole-document exception (size 0 is only valid together with overlap 0,
  any other overlap still raises).
- `benchmark/orchestration/matrix.py:114-124` (`build_configs_from_spec`) —
  the same exception for the manifest path; config names record the mode as
  `_cs0_co0`.
- `tests/test_config.py` — 4 new tests: env-grid `cs0/co0` accepted with name
  check, `cs0` + overlap > 0 rejected in both the env grid and the manifest
  path, and a block-e-style manifest expands to both `mcp_execution_mode`
  cells.

## Why

MultiHop-RAG block b (fixed MCP, cs512/co64) declined 679/1000 answers
because 512-token chunks lose the article title, while the questions name
outlet/scholar. `examples/corpus_mcp_server.py` already supports
`--chunk-size 0` (whole documents, `_chunk_documents` early return), but the
config validation rejected `chunk_size 0` (`chunk_overlap must be less than
chunk_size`), so no manifest could honestly label a whole-document run. New
manifest: `experiments/transfer/multihop-mcp/e-whole-doc.yaml` — fixed vs
agentic MCP cells, corpus server launched with `--chunk-size 0`, matrix
`chunk_sizes: [0]` / `chunk_overlaps: [0]`, otherwise identical to block b
(1000 questions, top_k 30, RAGAS off).

## Migration

None for existing runs: chunk sizes ≥ 1 behave exactly as before. To run
whole-document retrieval, set both `chunk_sizes: [0]` and `chunk_overlaps:
[0]` in the manifest matrix **and** keep the server args in sync
(`mcp_args_json: [..., --chunk-size, "0"]` — drop `--chunk-overlap`, the
server ignores it when chunking is disabled).

## Verification

- Red→green: 2 new env-grid tests failed before the `config.py` change,
  pass after; full suite `pytest tests/` → 1295 passed.
- `python -m benchmark.worker plan experiments/transfer/multihop-mcp/e-whole-doc.yaml`
  expands to 2 configs / 2000 questions (was: `ValueError: chunk_overlap (0)
  must be less than chunk_size (0)`).

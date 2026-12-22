# HTTP adapter no longer sends `ground_truth`

Date: 2026-12-22

## Summary
`HttpRagAdapter` POSTed each sample's reference answer to the system under
test, which could echo it back and fake its scores (#39). The payload now omits
`ground_truth` unless a run explicitly opts in.

## Changes
- **Payload** (`benchmark/adapters/http.py`): `ground_truth` removed by default.
  With the opt-in it is added back and the adapter logs a warning.
- **Config** (`config.py`): new field `rag_http_send_ground_truth`, env
  `RAG_HTTP_SEND_GROUND_TRUTH`, default `false`.
- **Run identity** (`config.py`): with the opt-in, `BenchmarkConfig.name` ends
  in `_unsafe-gt`, so progress records, checkpoints and reports never mix these
  runs with valid ones. Default names are unchanged.
- **Coercion** (`benchmark/orchestration/matrix.py`, `benchmark/clearml_task.py`):
  the field is parsed as a bool from manifests and ClearML parameters, so the
  string `"false"` does not enable it.
- **Docs**: `.env.example`, `doc/env-vars.md`,
  `doc/External_RAG_System_Usage.md`, `doc/Benchmark_Your_RAG.md`.

## Behaviour changes and migration
- External services that read `ground_truth` from the request no longer get it.
  Set `RAG_HTTP_SEND_GROUND_TRUTH=true` only if the experiment needs it; such
  results are not valid benchmark scores.
- Earlier HTTP-adapter results were produced with the reference answer in the
  request. Trust them only if the service is known not to read it.
- Do not resume an HTTP-adapter `--run-dir` created before this change: the
  config name is the same, so its completed configs and checkpointed answers
  would be reused. Start a new run directory.

## Verification
- `tests/test_adapters.py`: exact default payload; opt-in payload and warning.
- `tests/test_config.py`: env default, `false`, `true`.
- `tests/test_orchestration.py`: manifest and ClearML string coercion;
  opted-in and default configs get different names.
- Full `pytest` run: 1477 passed, 0 failed (baseline before the change: 1469).
- `uvx ruff check` on the touched Python files: 32 findings both before and
  after the change.

## Follow-ups
- `metadata` is still forwarded with only the RAGBench sentence labels removed.
  Other gold labels (`supporting_facts`, `supporting_contexts`, `gold_doc_id`,
  `answer_patterns`, `forbidden_patterns`, `expected_behavior`,
  `expected_tools`) can still reach an HTTP system under test.

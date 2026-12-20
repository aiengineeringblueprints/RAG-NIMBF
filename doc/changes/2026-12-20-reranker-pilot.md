# Reranker pilot: registry, pool validation, latency metadata, pilot manifests

Date: 2026-12-20

## Summary
Issue #139 (spec #131, answers #23): the reranker becomes a provider-prefixed
registry with config-time validation of the provider and the candidate pool,
the internal adapter records reranker pool/final size and seconds per
question (and loads the model once per run instead of once per question),
the regression comparison reports the context budget and reranker latency
next to the primary metric, and four pinned cross-encoder screening arms are
committed against the screening baseline.

## Changes

### Reranker registry (`benchmark/reranker.py`)
- `register_reranker_provider(prefix, factory)`, `unregister_reranker_provider`,
  `reranker_providers()`, `parse_reranker_model`, `validate_reranker_model`
  (no weights loaded). `get_reranker` dispatches on the prefix; unknown or
  missing prefixes raise `Unsupported reranker provider '<p>'. Supported: ...` /
  `... needs a provider prefix ...`. Later kinds (MaxSim, listwise LLM, #143)
  register a new prefix.
- Built-in `huggingface` provider: `<model>[@<revision>]`; the revision is
  passed to `CrossEncoder(..., revision=...)` and pins the Hub commit.
- `CrossEncoderReranker.rerank` keeps the retrieval order on equal scores
  (stable sort), so results are deterministic.
- The `RERANKER_PROVIDERS` constant is gone; `scripts/capability_summary.py`
  reads `reranker_providers()`.

### Pool validation (`config.py`)
- `_validate_reranker` (called from `validate_benchmark_config`, i.e. for env
  configs and every expanded manifest config): with a reranker set, the
  provider must be registered, `reranker_top_k` positive and
  `reranker_top_k <= retrieval_top_k`. The reranker re-sorts the
  `retrieval_top_k` retrieved chunks (the pool) and keeps `reranker_top_k`;
  no new knob. Without a reranker nothing is checked.

### Run metadata (`benchmark/adapters/`, `benchmark/orchestration/runner.py`)
- `RetrievalResult.diagnostics` (new, default `{}`); the internal adapter's
  `generate()` carries it into `AdapterGenerationResult.diagnostics`, and the
  runner's retrieve-only path into `RagSystemOutput.diagnostics`.
- Internal adapter per-sample diagnostics: `reranker_seconds`,
  `reranker_pool_size`, `reranker_final_size` (only when a reranker ran).
  `diagnostic_stage_timings` maps the seconds to stage `rerank`;
  `aggregate_metrics` gives run-level `adapter_metrics`:
  `reranker_questions`, `reranker_seconds_total`,
  `reranker_seconds_per_question`, `reranker_pool_size_mean`,
  `reranker_final_size_mean`. Effective chunks per question remain
  `avg_contexts_per_question`. All of these already flow into the JSON report,
  per-sample sidecar and MLflow.
- Bug fix: the internal adapter called `get_reranker` on every question
  (reloading the cross-encoder each time); it now caches one instance per
  model string.

### Regression comparison (`benchmark/regression/`)
- Per-sample `context_chars` (characters handed to the generator) and
  `reranker_seconds`; both lower-is-better. Compared paired when both runs
  have them (the no-reranker baseline has no `reranker_seconds`, so that one
  is summary-only against it).
- New summary dimension `context` (`context_chars_mean`, `n_contexts_mean`,
  `reranker_pool_size_mean`, `reranker_final_size_mean`); `latency` adds
  `reranker_seconds_mean`/`_p95`.
- `load_run_results` on a `*.samples.json.gz` sidecar now inlines the
  contexts (`context_ids` → `contexts`), as `load_json_report` already did;
  both use the new `benchmark.reporting.exports.inline_sample_contexts`.

### Pilot manifests (`experiments/blueprint-regression/screening-reranker-*.yaml`)
- `minilm` (cross-encoder/ms-marco-MiniLM-L6-v2), `bge-v2-m3`,
  `qwen3-0.6b` (Qwen/Qwen3-Reranker-0.6B), `mxbai-large-v2`
  (mixedbread-ai/mxbai-rerank-large-v2, 1.5B); all apache-2.0, revisions
  pinned to full commit SHAs, license recorded in the header.
- Each is `screening-baseline.yaml` with pool `retrieval_top_k: 50` and
  `reranker_top_k: 12` (= the baseline's 12 chunks: equal context budget).
  The no-reranker arm is the existing screening baseline.
- Why one manifest per arm instead of the single matrix asked for in spec
  #131 story 4: the matrix is a cartesian product, so the no-reranker arm
  would also get `retrieval_top_k: 50` and hand the generator 50 chunks
  instead of 12 (unequal context budget); and `python -m benchmark.regression
  compare` maps a report to its config only for single-config runs
  (`find_run_config` returns `None` for matrix runs, leaving `config_check`
  unverified). Separate manifests keep each arm a one-component change that
  the regression comparison can verify.
- `generation_context_k` stays a separate field (spec #131) and is still only
  read by the RAGFlow adapter; the internal pipeline hands the generator all
  final chunks. Applying it to the internal adapter now would cut the
  screening baseline's 12 chunks to the default 6 and break comparability with
  existing runs, so the equal budget is set through `reranker_top_k` instead.

### Docs
- `doc/blueprint-regression-benchmark.md`: new section "Reranker pilot",
  dimension table rows for context budget and reranker latency, backlog
  rows 3 and 7 updated.
- `doc/env-vars.md`: `RERANKER_MODELS` prefix/revision syntax,
  `RERANKER_TOP_K` pool rule. `doc/00-README.md` index entry.

## Behaviour changes and migration
- Configs with a reranker and `reranker_top_k > retrieval_top_k` now fail at
  load time. Before, the reranker silently returned fewer chunks than
  `reranker_top_k`. Fix: raise `retrieval_top_k` (the pool) or lower
  `reranker_top_k`. Note the default `reranker_top_k` is 3.
- Unprefixed or unknown reranker strings fail at config load instead of at the
  first question.
- Code importing `benchmark.reranker.RERANKER_PROVIDERS` must call
  `reranker_providers()`.
- Regression summaries gain the `context` dimension (`unavailable` for runs
  without recorded contexts).

## Verification
- New tests: `tests/test_reranker.py` (registry, unknown/unprefixed
  provider, revision pinning, deterministic ties), `tests/test_config.py`
  `TestRerankerPoolValidation`, `tests/test_internal_adapter.py` (pool/final
  size, seconds, stage timing, aggregate metrics, single model load),
  `tests/test_regression_benchmark.py` (context/reranker metrics, sidecar
  contexts), `tests/test_reranker_pilot.py` (one-component difference,
  equal final size, pinned revisions).
- Full suite: 1461 passed.
- Smoke: `get_reranker("huggingface:cross-encoder/ms-marco-MiniLM-L6-v2@233902d…")`
  loads the pinned revision and ranks "Paris is the capital of France" above
  an unrelated sentence.

## Follow-ups
- Human step: run the four arms on the Spark (commands in the guide),
  compare each against the screening-baseline run, record `screen` verdicts,
  and post the go/no-go on #23.
- The Qwen3 and mxbai arms rely on the sentence-transformers `LogitScore`
  CrossEncoder head (present in the installed 5.6.1); not loaded locally.
- MaxSim / listwise LLM rerankers (#143) register as new providers.

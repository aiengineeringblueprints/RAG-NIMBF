# Radar evaluation protocol core

Date: 2026-12-20

## Summary

RAG Research Radar proposals (papers turned into one-axis configs,
implementation drafts and gap notes) had no defined path through the
Blueprint regression benchmark: no cheap screening reference, no durable
record of the outcome, no way to add RAGAS after the fact, and a
hand-written capability reference that had drifted. This change adds the
protocol core of spec #130 (issue #136): a screening baseline, verdict
records, RAGAS rescore ingestion in `compare`, a generated capability
summary, and the guide section with routing and a ranked backlog.

## Changes

### Screening baseline
- `experiments/blueprint-regression/screening-baseline.yaml`: `baseline.yaml`
  on the internal adapter with `ragas_enabled: false` (same dev split, corpus,
  chunking, embedder, top-k, generator, prompt, critic settings). Screening
  candidates are compared against a run of it, never against Blueprint runs.
- `tests/test_radar_protocol.py` builds both manifests and asserts they differ
  only in adapter fields and `ragas_enabled`.

### RAGAS rescore ingestion
- `benchmark/regression/rescore.py`: `sidecar_path(report_path)` locates
  `<run dir>/ragas_rescore.json` (written by `scripts/rescore_ragas.py`);
  `merge_rescore(report_path, results)` returns the results with
  `faithfulness`/`answer_correctness` merged and a status
  (`absent` / `partial` / `merged`). Rows are matched by index and checked by
  the sample key, question + reference answer (mismatch raises). A partial
  sidecar (missing rows, unrescorable samples, samples without a score for
  every rescored metric, error entry) merges nothing, so one comparison never
  mixes RAGAS and fallback rows.
- `scripts/rescore_ragas.py` records the reference answer per row and the
  judge (`evaluator`: critic LLM + embedding) per config.
- `compare` checks the rescore judges: different judges → `config_check`
  `invalid` and exit 1; a merged sidecar without a recorded judge →
  `unverified` (no verdict record).
- `benchmark/regression/cli.py` `compare` merges sidecars per run, warns on
  partial ones and records `ragas_rescore` statuses in `comparison.json`;
  `report.py` renders them.

### Verdict records
- `benchmark/regression/verdict.py`: `build_verdict_record(report, *,
  proposal_id, stage, against, radar_gap, manifests, gpu_hours, wall_hours,
  date)` turns a
  `comparison.json` into a record (verdict, provisional flag, primary metric
  delta/CI, breached/skipped guardrails, RAGAS status `pending` / `confirmed` /
  `vetoed`, runs, manifests, compute cost). It refuses comparisons whose
  `config_check` is not `ok`. `record_verdict(record, path)` upserts by
  `(proposal_id, stage)` and validates against
  `benchmark/regression/verdict.schema.json` (schema version 1).
- New CLI subcommand `python -m benchmark.regression verdict` (default output
  `doc/radar/verdicts.json`, created on first use).
- `benchmark/regression/compare.py`: `_verdict` is now public as `decide()`
  (the verdict module re-decides without RAGAS metrics to detect a veto);
  verdicts list `breached_guardrails`.
- `benchmark/orchestration/matrix.py`: the plural matrix keys are a shared
  `MATRIX_ALIASES` table (behaviour unchanged), which the capability summary
  lists.
- `benchmark/regression/metrics.py`: latency summary adds
  `total_seconds_sum` (compute cost of a run).

### Capability summary
- `scripts/capability_summary.py` generates the Radar's
  `reference/nimbf-capabilities.md` from code: config knobs (all
  `BenchmarkConfig` fields with type/default), RAG system adapters, retrieval
  strategies, reranker providers, chunking strategies, prompt templates,
  vector stores, dataset/parser adapters, RAGAS/custom/gold metric names;
  commit-stamped. Axis names match the Radar vault notes. Adapter plugins in
  `RAG_ADAPTER_MODULES` are imported first, as in the benchmark. Open Radar
  gap notes (`vault/Gaps/*.md` frontmatter, found next to the `reference/`
  directory of `--out` or given with `--gaps-dir`) become the "Not expressible
  today" list the gap notes cite.
- `config.py`: `RETRIEVAL_STRATEGIES` constant (used by the env validation);
  `benchmark/reranker.py`: `RERANKER_PROVIDERS` constant (used in the
  unsupported-provider error). Both are read by the generator.
- Radar repo (`OSWS_Hermes-Agent`, branch `nimbf-capabilities-refresh`,
  committed, not pushed): regenerated reference; `vault/Gaps/hybrid-fusion.md`
  notes that BM25 + dense RRF is now expressible (the old reference listed it
  as missing); the skill notes the file is generated.

### Guide
- `doc/blueprint-regression-benchmark.md`, new section "Radar proposals":
  routing table, screening funnel, verdict records, RAGAS as optional closing
  criterion, capability reference, ranked backlog.

## Behaviour changes and migration

- `compare` now merges a complete `ragas_rescore.json` next to a run's
  `configs/` automatically; earlier comparisons of runs with such a sidecar
  would now use RAGAS answer correctness as primary. Remove or rename the
  sidecar to reproduce an old comparison.
- `benchmark.regression.compare._verdict` was renamed to `decide`.
- Sidecars written before this change have no judge record: comparisons
  using them are `unverified` until the runs are rescored.
- `jsonschema` (already in `requirements.txt`) is now used at runtime by the
  verdict writer.

## Verification

- `tests/test_radar_protocol.py` (20 tests): manifest equivalence; sidecar
  merged / absent / partial (missing rows, judge failures) / foreign
  (other questions, other references); different and unrecorded judges; faithfulness veto; verdict accepted
  (provisional, RAGAS pending), rejected, inconclusive, confirmed, vetoed;
  unverified comparison refused; upsert; schema rejection; CLI.
- `tests/test_capability_summary.py` (5 tests): summary lists hybrid
  retrieval, `retrieval_hybrid_alpha`, reranker providers, all adapter and
  RAGAS metric names; the CLI writes a commit-stamped file and includes
  `RAG_ADAPTER_MODULES` plugins; open gap notes are listed as not
  expressible, closed ones are not.
- Full suite: `pytest` 1386 passed.

## Follow-ups

- Noise floor (#69) must be measured before thresholds are trusted for
  screening verdicts.
- The screening baseline also differs from `baseline.yaml` in
  `ragas_enabled` (screening runs never pay for RAGAS, spec #130 story 7);
  the equivalence test allows exactly this extra difference.
- Inconclusive verdicts do not yet state the sample size needed to decide
  (spec #130, story 20).
- Radar side: read `doc/radar/verdicts.json`, check the implementation drafts
  against the code, regenerate the capability reference after merges.

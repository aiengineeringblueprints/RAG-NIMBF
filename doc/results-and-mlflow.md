# Results, MLflow, and Post-Processing

## Storage policy (issue #66)

**MLflow is the durable record** for completed benchmark runs: parameters,
metrics, tags, provenance, and the canonical per-sample artifacts (per-sample
CSV under `data/`, lineage under `lineage/`) needed to audit, compare, and
re-score a run without rerunning generation.

**`results/runN/` is a temporary working area**: checkpoints, QA logs, and
per-config JSON files exist for resumability and recovery while a run is
active or resumable. They duplicate data already in MLflow once a config
finished and was fully logged.

**Git stores code and experiment definitions only.** `results/` is ignored by
`.gitignore`. Note that ignore rules prevent commits but do not reclaim disk
space, and they are not a backup: since MLflow is the authoritative record,
both the MLflow tracking database (`mlflow.db`) and the artifact store
(`mlruns/` or the tracking server's storage) need a backup plan.

Rules enforced by the code:

- Each config's full per-sample payload has exactly **one** canonical MLflow
  artifact (on the config run): `data/per_sample_results.csv`, which includes
  the retrieved contexts per sample (`contexts_json` column). Aggregate sweep
  runs log only sweep-level material (summary report, plots, reproducibility
  bundle, plus `config_run_links.json` mapping config names to their MLflow
  run IDs) and never re-upload the full per-sample `*.samples.json.gz`
  sidecars. Uploaded summary reports have dangling `samples_file` references
  stripped so downloaded copies load cleanly.
- The worker records each config's `mlflow_run_id` in
  `results/runN/progress.json` after logging. On resume, a completed record
  with a `mlflow_run_id` counts as completed even if its local working file
  was already cleaned up — MLflow is the source of truth. `config_run_links.json`
  is seeded from the ledger, so resumed sweeps link every config.
- Cleanup is **opt-in** and dry-run by default:

  ```bash
  python -m benchmark.cleanup results/runN                 # dry-run plan
  python -m benchmark.cleanup results/runN --execute       # remove verified files
  python -m benchmark.cleanup results/runN --execute --prune-samples
  ```

  Only configs whose progress record is `completed` **and** whose MLflow run
  verifies (status `FINISHED`, parameters logged, and the canonical
  `data/per_sample_results.csv` artifact present **with** a `contexts_json`
  column) are eligible. Failed, interrupted, or incompletely logged runs are
  always protected, and `progress.json` is never deleted. `--prune-samples`
  also removes sweep-level `*.samples.json.gz` sidecars — but only when
  `progress.json` exists and **every** completed RAG config has a verified
  MLflow record; otherwise the sidecars may be the only remaining copy of the
  retrieved contexts and are kept. Parsing-stage configs are exempt from this
  gate: they complete without an MLflow run and produce no per-sample
  contexts (the worker records them with `stage: "parsing"` in the ledger).
  Ledger entries written by older code carry no `stage` marker, so existing
  run dirs with parsing stages still block pruning until the sweep is
  re-run — the safe direction, not data loss. Retain the canonical per-sample record for any run used in
  reported comparisons or thesis work; use cleanup freely for smoke tests and
  discarded exploratory runs.
- The run output root can be moved outside the checkout with
  `BENCHMARK_RESULTS_DIR=/path/to/scratch`, the `run_results_dir` manifest
  setting, or `--run-dir`; a `results/` directory created inside the checkout
  is ignored by Git either way.
- MLflow tracing is opt-in (`MLFLOW_TRACING_ENABLED=true`) because traces
  materially increase storage on large sweeps.

## Output layout

Each run writes artifacts to `results/runN/`, including per-config JSON files,
QA logs, CSV/Markdown summaries, plots, reproducibility manifests, and MLflow
run data.

## Compacted reports

Each `benchmark_*.json` report holds only the summary; per-sample data
(answers, contexts, scores) sits next to it in `benchmark_*.samples.json.gz`
with each distinct context stored once. Load both with
`benchmark.reporting.exports.load_json_report(path)`. Older reports that still
inline `per_sample` load the same way and can be shrunk losslessly with
`python scripts/compact_results.py [results/...]` (`--dry-run` lists
candidates).

## RAGAS on finished runs

Runs made without RAGAS (or with another critic / fewer metrics) can be scored
afterwards from their stored answers with
`python -m benchmark.reporting.ragas_rescore results/runN`; outputs go to
`results/runN/ragas_rescore/<label>/`. See
[ragas-runtime.md](ragas-runtime.md#4-score-a-finished-run-afterwards-ragas_rescore).

## LLM Answer Judge (re-scoring finished runs)

`answer_match` is a deterministic string-match scorer. When references are
short labels ("Yes"/"no") and the system answers in prose, it under-scores
heavily. The LLM answer judge re-scores the answers of finished runs as
`correct`, `incorrect`, or `declined` — offline, without a new benchmark run:

```bash
python scripts/judge_answers.py results/run1 results/run2
```

The script uses `EVAL_CRITIC_LLM` and its endpoint from `.env` (`--critic`
overrides, `--workers` defaults to `EVAL_CRITIC_MAX_WORKERS`). Each distinct
`(question, answer)` pair is judged once; verdicts are appended to a JSONL
cache as they arrive, so an interrupted judging run resumes. Samples with
`expected_behavior: decline` count as correct when judged declined. The judge
reports per-variant and per-category `judge_correct`/`judge_incorrect`/
`judge_declined` rates next to the stored `answer_match` score and never
modifies the stored run data.

## NLG Re-scoring After the Refusal-Check Fix

Runs scored before issue #57 have ROUGE-L, BLEU, METEOR and BERTScore of 0 for
genuine answers that the old refusal check flagged. Re-score them from the
stored samples (BERTScore model as in the run, default `roberta-large`):

```bash
python scripts/rescore_nlg_refusals.py results/Enterprise-RAG/run8 [--bert-model roberta-large]
```

The script writes old and new per-config means to
`<run_dir>/nlg_rescore_issue57.json` and leaves the run's own files and the
MLflow metrics unchanged. run7 and run8 are re-scored on the DGX Spark
(`changes/2026-11-24-refusal-nlg-false-positives.md`).

## Tracking URI resolution

`MLFLOW_TRACKING_URI` (default `http://localhost:5000`) is resolved once in
`benchmark.tracking.resolve_tracking_uri()`, used by both experiment tracking
(`setup_mlflow()`) and tracing (`setup_tracing()`) (issue #77):

- Only `http://` / `https://` URIs are probed for a reachable MLflow server
  (`GET {uri}/api/2.0/mlflow/experiments/search`, 2 s timeout). If the probe
  fails, they fall back to `sqlite:///mlflow.db` in the repo root with a
  warning.
- Every other URI (`sqlite:`, `file:`, `postgresql://`, `mysql://`,
  `databricks`, ...) is used as-is, without probing. Before issue #77 these
  were silently replaced by the SQLite fallback.

## MLflow Run Comparison

Start the MLflow UI against the local SQLite store:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The framework requires MLflow ≥ 3.18. If MLflow reports an out-of-date
database schema (e.g. an `mlflow.db` created with an older version), back the
file up and migrate it once — the migration is one-way:

```bash
cp mlflow.db mlflow.db.backup-$(date +%Y%m%d)
mlflow db upgrade sqlite:///mlflow.db
```

See `changes/2026-11-17-mlflow-3-18-upgrade.md`.

In the `RAG-Benchmark` experiment you can compare per-config runs as a table by
selecting visible params, metrics, and tags. Each benchmark sweep also logs an
aggregate summary run named like `summary_runN_<timestamp>` with:

- `tables/`: `results_summary.csv` and `results_per_sample.csv`
- `reports/`: JSON and Markdown reports
- `plots/`: generated PNG and interactive HTML plots
- `reproducibility/`: manifest and package freeze

Use the aggregate run when you want all tables and plots for one sweep in one
place. MLflow utilities live in `scripts/` — see the scripts themselves for
usage; back up `mlflow.db` before running destructive cleanup scripts.

## Experiment lineage and paired comparisons

Every run records *what* was measured, so two runs can be compared without
guessing (issue #65). The lineage record lives in the JSON report
(`results[i].lineage`, plus `sample_id` / `category` on every per-sample row)
and in MLflow.

| Part | Content | Source |
| --- | --- | --- |
| `experiment` | `study_id`, `hypothesis`, `candidate_id`, `baseline_run_id`, `change_under_test`, `change_summary`, `issue_reference` | manifest `experiment:` block / `EXPERIMENT_METADATA_JSON` |
| `system` | `system_id`, `system_name`, `version_source`, `version`, `branch`, `remote` (credentials stripped), `dirty`, `diff_hash`, `status` | adapter hook `system_provenance(config)`, else manifest `system_provenance:` / `SYSTEM_PROVENANCE_JSON` |
| `dataset` | name, dataset `adapter`, `source` (HuggingFace ID or `local`), `version` (content hash of a local file; unknown for HuggingFace), subset, split (as configured, else the split the loader resolved), sample size, `sampling_method` (`none`, `head`, `seeded_shuffle`, or `unknown` when the source row count was not recorded), `sampling_seed` (`42`, only for `seeded_shuffle`; loaders subsample only when the sample size is smaller than the source), `num_samples`, ordered `question_set_hash`, `source_sha256`, order-independent `corpus_fingerprint` | computed from the loaded data |
| `scorer` | critic LLM/embedding/temperature/max tokens/thinking control, RAGAS on/metrics, custom metrics, BERTScore model, retrieval-metric mode, MLflow scorers, and `implementation`: SHA-256 of the framework's evaluator sources plus `ragas`, `bert-score`, `mlflow`, `langchain-openai` versions | config + installed packages |

Provenance `status` is one of `captured` (clean checkout read by the adapter),
`dirty` (uncommitted changes; only a SHA-256 `diff_hash` of the diff is kept,
never the diff), `user_supplied` (declared in the manifest), or
`not_available`. The built-in pipeline captures this repository's checkout,
the Enterprise RAG Blueprint adapters (`enterprise_rag`, `enterprise_rag_mcp`)
capture the Blueprint checkout; HTTP/MCP/managed systems need a declared
`system_provenance:` block. Plugin adapters opt in by implementing
`system_provenance(self, config) -> SystemProvenance`.

A `candidate_id` requires a non-empty `baseline_run_id`; config validation rejects a
candidate without one.

`sample_id` is a 16-hex SHA-256 of (question, ground truth, occurrence), so it
is stable across runs and re-derivable for reports written before lineage
existed. `question_id` hashes the question alone, so a question asked twice
with different reference answers shares it.

**MLflow.** Each config run gets searchable tags `experiment.*`, `system.*`,
`dataset.*` (hashes and identifiers only, never question text) and
`scorer.fingerprint`, plus the artifacts `lineage/lineage.json` and
`lineage/samples.json` (sample ID, question ID, category, answer validity,
metrics, run-level evaluation error; no text). Example
search: `tags."experiment.study_id" = 'retrieval-k'`.

**Comparing two runs.** A reference is a JSON report path
(`report.json`, or `report.json#<config_name>` for multi-config reports) or an
MLflow run ID:

```bash
python -m benchmark.lineage compare \
  --baseline results/run40/benchmark_x.json#<config> \
  --candidate <mlflow-run-id> [--out DIR] [--log-mlflow]
```

It writes `comparison.json` and `comparison.md` (default
`<baseline report dir>/comparisons/<baseline>__vs__<candidate>/`, or
`results/comparisons/` for MLflow references); `--log-mlflow` also logs them as
a `run_type=comparison` MLflow run with `delta.<metric>` metrics. The output
holds both sides' provenance, dataset and scorer fingerprints, and per metric
the baseline/candidate mean, delta, direction (`higher_is_better`,
`lower_is_better`, `neutral`), paired `n`, the number of distinct questions
(`clusters`), missing counts on each side, and a paired bootstrap 95% CI that
resamples whole questions (repeats with another reference answer are not
independent evidence); per-question deltas; a per-category summary; latency
(`total_seconds`, `ttft_seconds`), tokens, and cost; and per side the number of
invalid answers and the run's evaluation error (`errors`). Metrics come from the same
per-sample extraction as `benchmark.regression`.

| Status | Meaning |
| --- | --- |
| `paired` | Scorer and corpus verified identical on both sides, identical sample sets |
| `partially_paired` | Scorer and corpus verified identical, overlapping sample sets; statistics on the overlap only, counts in `pairing` |
| `unverified` | Shared samples, but the scorer identity or corpus fingerprint is unknown on one or both sides (e.g. a run from before lineage); deltas are shown, `reasons` says what could not be checked; do not read it as a paired comparison |
| `not_comparable` | Scorer identity or corpus fingerprint differs, or no shared samples; `reasons` lists why and no metrics are computed |

A metric missing on one side is counted in `missing_baseline` /
`missing_candidate`, never scored as 0. Dataset-name mismatches, dirty
checkouts, unknown provenance, a candidate without `experiment.baseline_run_id`,
and a candidate whose `baseline_run_id` names a different run are reported as
`warnings`. Scorer implementation versions are part of the scorer fingerprint,
so a run scored by changed evaluator code or another RAGAS version is
`not_comparable`. The CLI exits `2` for `not_comparable`. MLflow runs
logged before lineage have no artifacts; compare their JSON reports instead.

## MLflow Tracing

Opt-in per-sample tracing (issue #42). Enable it in the manifest:

```yaml
settings:
  mlflow_tracing_enabled: true   # env fallback: MLFLOW_TRACING_ENABLED=true; default off
```

Every sample then produces **one trace** in the `RAG-Benchmark` experiment,
identical in shape for the internal pipeline and external HTTP/MCP/plugin
adapters:

```
rag_sample            CHAIN      inputs: question · outputs: response · attrs: config name, dataset name, sample index, adapter, cached
├─ adapter.generate   LLM        client-side span around the adapter call; carries mlflow.chat.tokenUsage
│                                (and mlflow.llm.model when the adapter reports it) for external adapters;
│                                internal pipelines leave tokenUsage to their own LLM span (no double-counting)
│                                (adapter.retrieve CHAIN for benchmark_stage=retrieve)
│  ├─ vector_search   func       internal only; one per search round (multi-hop, hybrid dense leg)
│  ├─ rerank          RERANKER   internal only, when a reranker is configured
│  ├─ generate_answer LLM        internal / MCP context mode; mlflow.chat.tokenUsage + mlflow.llm.model
│  └─ agent_model_call LLM       MCP agentic mode, one per model round
└─ retrieved_contexts RETRIEVER  exactly the contexts the generator saw, as MLflow Documents
```

- There is exactly one RETRIEVER span per trace. It is built from the
  adapter's final contexts (after multi-hop merging, hybrid fusion and
  reranking), so MLflow retrieval judges see the generator's evidence.
  Document `id` comes from `doc_id` / `chunk_id` / `id` metadata, falling back
  to `ctx_<n>` for bare string contexts.
- Token usage fills the trace table's **Tokens** column (issue #48): the
  internal pipeline's `generate_answer` LLM span carries
  `mlflow.chat.tokenUsage` (input/output/total) and `mlflow.llm.model`
  (the config's `llm_model`). External adapters report tokens through
  `RagSystemOutput.input_tokens/output_tokens/total_tokens`; the runner
  writes them onto the `adapter.generate` span — an LLM-type span for the
  generate stage — as `mlflow.chat.tokenUsage` (plus `mlflow.llm.model` when
  the adapter reports a model). Internal adapters mark themselves with
  `traces_own_llm_span = True` so usage is not recorded twice: MLflow sums
  tokenUsage across a trace's spans.
  The Enterprise RAG MCP adapter maps the Blueprint's MCP-trace `usage` into
  these fields, so MCP-on runs show non-zero `total_tokens` run metrics and
  traces; the Blueprint's non-MCP (context) path reports no usage — tokens
  stay 0 there (Blueprint-side limitation, out of scope here).
- Traces carry `benchmark.config_name` / `benchmark.dataset_name` /
  `benchmark.sample_index` both as root-span attributes and as trace tags,
  so the UI's trace search can filter per config, dataset and question.
- All trace writes (token usage attributes, trace tags) are fail-open: a
  tracing failure is logged and never fails a benchmark sample.
- External adapters are black boxes: their spans are client-side only.
- Checkpoint-resumed samples are traced too (`benchmark.cached=true`).
- Traces are recorded while the worker's parent run is active and are then
  linked to the config's child run (`mlflow_tracing` run tag:
  `linked_<n>` or `link_failed`). Open a config run → *Traces* to see them.
- Outside the per-sample loop tracing is switched off, so ingestion and
  evaluation helpers (`chunk_documents`, `build_vector_store`, RAGAS) no
  longer create stray root traces — also when the setting is off, which now
  records no traces at all.
- Traces dominate `mlflow.db` growth; keep tracing off for large sweeps you
  do not intend to inspect.

### Ground-truth expectations on traces

After the per-sample loop, async trace logging is flushed and each trace gets
the sample's ground truth as MLflow **expectations** (issue #43), under
MLflow's reserved names so built-in judges pick them up:

| Expectation | Value | When |
|---|---|---|
| `expected_response` | reference answer (`ground_truth`, stripped) | always, unless blank |
| `expected_retrieved_context` | `[{"doc_uri": <gold doc id>, "content": <gold text>}]` | sample has `metadata.gold_doc_id` (per-sample datasets, deduplicated shared corpora) |
| `expected_retrieved_context` | `[{"doc_uri": <id>}, ...]` (ids only) | sample has `metadata.gold_doc_ids` (multi-hop; the context mixes in distractors) |

`doc_uri` uses the same ids as the RETRIEVER span's document `id`, so
retrieval can be compared by id. If a sample carries both keys,
`gold_doc_id` wins. `content` is the dataset's reference context: identical to
the indexed gold document for per-sample datasets and deduplicated corpora,
but for `jsonl-shared` it is whatever the manifest's context field holds and
may be only a passage of the corpus document — compare by `doc_uri` there.

Expectations are written only after the samples ran, so the system under test
never sees them — also when the run crashes mid-loop: traces persisted before
the crash still get their expectations. Their source is
`CODE` / `dataset:<dataset_name>`. A failed write logs a warning and never
fails the benchmark.

A run's traces can then be scored later without re-running the pipeline:

```python
import mlflow
traces = mlflow.search_traces(run_id="<config run id>", return_type="list")
for t in traces:
    expectations = {a.name: a.value for a in t.info.assessments if a.expectation}
```

or pass the DataFrame from `mlflow.search_traces(run_id=...)` to
`mlflow.genai.evaluate(data=..., scorers=[...])`.

Smoke manifest: `experiments/mlflow-tracing-smoke.yaml`.

### MLflow scorers (post-run judges)

Opt-in (issue #44). After a config run is logged, the worker scores that
run's traces with MLflow scorers — **no pipeline re-run**: answers, RETRIEVER
documents and ground-truth expectations all come from the stored traces.

Since issue #50 the post-run scoring step runs for every traced config run:
deterministic **code scorers** (below) are on by default and need no LLM,
while LLM judges remain opt-in via `mlflow_scorers`.

```yaml
settings:
  mlflow_tracing_enabled: true    # required: scorers read the traces
  mlflow_scorers:                 # env fallback: MLFLOW_SCORERS=a,b; default empty = off
    - retrieval_groundedness
    - correctness
    - ragas_faithfulness
```

| Name | Scorer | Needs |
|---|---|---|
| `retrieval_groundedness` | MLflow `RetrievalGroundedness` | RETRIEVER span |
| `retrieval_relevance` | MLflow `RetrievalRelevance` | RETRIEVER span |
| `retrieval_sufficiency` | MLflow `RetrievalSufficiency` | RETRIEVER span + `expected_response` |
| `correctness` | MLflow `Correctness` | `expected_response` |
| `answer_correctness` | Custom `make_judge` claim F1 (RAGAS `answer_correctness` semantics, see below) | `expected_response` |
| `relevance_to_query` | MLflow `RelevanceToQuery` | — |
| `ragas_faithfulness` | `mlflow.genai.scorers.ragas.Faithfulness` | RETRIEVER span |
| `ragas_context_precision` | RAGAS-via-MLflow `ContextPrecision` | RETRIEVER span + `expected_response` |
| `ragas_context_recall` | RAGAS-via-MLflow `ContextRecall` | RETRIEVER span + `expected_response` |
| `ragas_factual_correctness` | RAGAS-via-MLflow `FactualCorrectness` | `expected_response` |

**`answer_correctness` (custom judge, issue #45).** MLflow does not wrap
RAGAS `answer_correctness`, and the built-in `Correctness` judge only checks
that the expected facts are present — an answer with extra wrong claims still
passes. `answer_correctness` approximates the RAGAS semantics: a `make_judge`
call on the critic LLM splits answer and reference (`expected_response`) into
atomic claims and counts true positives (answer claims supported by the
reference), false positives (unsupported or contradicting answer claims) and
false negatives (reference facts missing from the answer). The framework, not
the LLM, computes the score:

```
score = TP / (TP + 0.5 * (FP + FN))
```

So both missing facts and wrong added content lower the score (0–1). The
trace assessment's rationale starts with `TP=…, FP=…, FN=…` followed by the
judge's claim lists. A trace without `expected_response` (judge not
called), unparsable, non-whole-number or negative counts, and a verdict
with no claims at all become assessment errors; MLflow leaves errored
assessments out of `answer_correctness/mean`, so they are not scored as 0. Differences from RAGAS:
no 0.25-weighted embedding similarity term (factuality F1 only), and claims
are classified in one judge call rather than RAGAS's separate
extraction/classification prompts. Example (local `gemma3:12b`, reference
"born in Warsaw in 1867"): an answer that adds "she was born in France" gets
`correctness` = yes but `answer_correctness` = 0.67.

RAGAS-via-MLflow scorers that need an embedding model (answer relevancy,
semantic similarity) are not offered: MLflow would default them to OpenAI
embeddings.

**Judge model.** The judge is the configured critic LLM (`eval_critic_llm`,
same base URL / key resolution as RAGAS). It is reached through MLflow's
`openai:/<model>` provider at the critic's OpenAI-compatible endpoint:
`ollama:` critics use `<eval_critic_ollama_base_url or ollama_base_url>/v1`,
`openai:` critics use their compat base URL as-is. `OPENAI_API_BASE` /
`OPENAI_API_KEY` are set only while scoring and restored afterwards; keyless
custom endpoints get a placeholder key. An `openai:` critic with no compat base
URL is the hosted OpenAI API: the environment's `OPENAI_API_BASE` /
`OPENAI_API_KEY` are left untouched (only a configured critic key overrides
the key). A failing scorer that yields no `<ScorerName>/mean` is logged and
skipped. Built-in judges also receive
`eval_critic_temperature` and `eval_critic_max_tokens`.

**Results.** One metric per scorer on the **same config run**:
`mlflow_judge_<name>_mean` (built-in yes/no judges: share of `yes`). They sit
next to the direct `ragas_*` metrics without clashing, so both can be
compared side by side. MLflow additionally logs its own
`<ScorerName>/mean` keys and attaches each judgement (with rationale) as an
assessment on its trace. Run tags: `mlflow_scorers` =
`logged` / `no_scores` / `skipped_no_traces` / `failed`, and
`mlflow_scorer_model`. The judge step's wall time is logged as
`mlflow_judge_seconds` (compare with the direct RAGAS stage,
`stage_ragas_eval_seconds`). Failures (judge unreachable, unparsable output) are
logged and tagged, never fail the benchmark.

**Calibration against direct RAGAS (issue #46).** With both `ragas_enabled`
and `mlflow_scorers` on, compare the two evaluators sample by sample:

```bash
python -m benchmark.reporting.judge_calibration \
  results/runN/configs/<config>.json --run-id <config run id> \
  --tracking-uri sqlite:///mlflow.db --out results/runN/judge_calibration.md
```

It pairs each sample's direct `ragas_scores` with the scorer assessment on
the trace with the same `benchmark.sample_index` (yes/no → 1/0;
`retrieval_relevance` uses the per-sample `retrieval_relevance/precision`;
errors → missing) and writes, per metric pair, mean Δ (judge − direct), mean
|Δ|, Pearson/Spearman, failure rates, plus both runtimes (Markdown + JSON).
Manifest: `experiments/ragas-mlflow-calibration.yaml`; results and decision:
[doc 14](14-ragas-vs-mlflow-calibration.md).

Each scorer makes at least one critic call per sample, so cost scales like
RAGAS — use a small `sample_size` for sweeps.

Smoke manifests: `experiments/mlflow-scorers-smoke.yaml` (all scorers),
`experiments/answer-correctness-smoke.yaml` (`correctness` vs. `answer_correctness`).

### Code scorers (issue #50)

Deterministic scorers judged in plain code — no critic LLM, no cost. They run
by default on every traced config run (default
`mlflow_code_scorers = gold_doc_hit,gold_doc_recall,answer_match`; env
`MLFLOW_CODE_SCORERS`, blank = off), mixed into the same post-run scoring
step as the LLM judges and reported under the same
`mlflow_judge_<name>_mean` metrics and trace assessments.

| Name | Score | Reads |
|---|---|---|
| `gold_doc_hit` | 1.0 when at least one gold document was retrieved, else 0.0 | RETRIEVER span ids vs. `expected_retrieved_context` |
| `gold_doc_recall` | fraction of gold documents retrieved | same |
| `answer_match` | 1.0 when the normalized reference appears in the normalized answer | `expected_response` vs. root-span `response` |

Traces missing the needed expectation (no gold documents, no reference
answer) get an errored assessment — they are skipped by the mean, not scored
as 0. Untraced configs skip the whole scoring step.

### Evaluation datasets (issue #50)

With `mlflow_eval_dataset_enabled` (env `MLFLOW_EVAL_DATASET_ENABLED`,
default `false`), the worker registers the benchmark dataset once per sweep
as an MLflow GenAI evaluation dataset (`mlflow.genai.datasets`): one record
per sample with `inputs = {"question": ...}` and the #43 expectations
(`expected_response`, `expected_retrieved_context`). The dataset name
encodes the sample identity — `benchmark_<dataset>_<subset>_n<size>` — and
tags carry dataset name, subset, sample size and a content digest of the
questions **and** their expectations, so a re-run with the same slice
reuses (and re-tags) the existing dataset instead of creating a new
version. Changed content under the same name/subset/size registers a
content-versioned variant (`<name>_v<digest8>`) rather than silently
misrepresenting stale records. Every config run is tagged
`mlflow_eval_dataset = <name>`, linking the run to its per-sample dataset in
the UI's Datasets tab (tag-based linkage; a native trace↔dataset-record
association is a known follow-up). Registration failures log a warning and
never fail the sweep.

### Re-scoring stored traces (issue #50)

Score traces of already-finished runs with a new scorer mix — the pipeline
is not re-run:

```bash
python -m benchmark.mlflow_scorers <RUN_ID> [<RUN_ID> ...] \
    --scorers gold_doc_hit,answer_match,correctness \
    --manifest experiments/<name>.yaml
```

Code scorers need no critic LLM; LLM judge names use the manifest's critic
settings. `--manifest` defaults to `BENCHMARK_CONFIG_FILE`. Metrics are
logged on each run; re-running with different scorers overwrites
`mlflow_judge_<name>_mean` for those names and leaves others untouched.

## MLflow DB maintenance

`mlflow.db` grows with every run (traces dominate) and SQLite never shrinks the
file on its own. Stop any `mlflow server` using the DB first, then:

```bash
# compact backup (also a dry run of VACUUM)
python -c "import sqlite3; sqlite3.connect('mlflow.db').execute(\"VACUUM INTO 'mlflow.db.backup-$(date +%Y%m%d)'\")"
# hard-delete runs that were deleted in the UI / via delete_run (also removes their artifacts)
mlflow gc --backend-store-uri sqlite:///mlflow.db --tracking-uri sqlite:///mlflow.db
# reclaim free pages
python -c "import sqlite3; sqlite3.connect('mlflow.db').execute('VACUUM')"
```

Runs stuck in `RUNNING` after a crashed worker can be closed with
`MlflowClient().set_terminated(run_id, status="KILLED")`. Keep parent runs
that still have children — deleting them flattens the run hierarchy in the UI.

# RAGAS Runtime: Metric Selection, Critic Workers, Sample Size

RAGAS with a critic LLM dominates runtime on long-form datasets. On RAGBench
TechQA (top-k 10) one config spends ~3 h of ~3.5 h in `ragas_eval`
(13 M input / 2.1 M output critic tokens per config, 500 questions); see
[enterprise-rag-techqa-refusal-analysis.md](enterprise-rag-techqa-refusal-analysis.md#3-runtime).
This guide lists the three levers and what each costs.

## 1. Select which RAGAS metrics run

| Setting | Where | Default |
|---|---|---|
| `ragas_metrics` | manifest `settings:` (list or comma string) | full set |
| `RAGAS_METRICS` | `.env` / environment (comma-separated) | full set |

Available names (the full set, in this order): `faithfulness`,
`answer_relevancy`, `answer_correctness`, `context_precision`,
`context_recall`, `semantic_similarity`.

```yaml
settings:
  ragas_enabled: true
  ragas_metrics: [faithfulness, answer_correctness, context_recall, semantic_similarity]
```

Rules:

- Blank or missing (`RAGAS_METRICS=` / `ragas_metrics: []`) means the full
  set. To skip RAGAS entirely use `ragas_enabled: false`.
- Unknown or duplicate names fail config validation.
- Put `ragas_metrics` under `settings:`, not `matrix:`. Under `matrix:` a list
  is expanded into one config per element, i.e. one metric per config.
- Skipped metrics are never built, so they cost no critic calls. They stay
  `None` in results: absent from MLflow, `null` in JSON, empty cells in CSV,
  dropped from the markdown RAGAS table and the report charts (comparison
  bars, radar, heatmap), and left out (not counted as 0) of composite
  rankings and paper charts.
- Resume (`worker --run-dir`) identifies configs by name, which does not
  include the metric selection. Changing `ragas_metrics` for an existing run
  directory does not re-evaluate completed configs; use a new run directory,
  or score the stored answers afterwards (section 4).

Relative critic cost per metric (TechQA, 10 contexts/question):

- `context_precision`: one critic call **per retrieved context** — the
  largest single cost at top-k 10–12, and it grows with top-k.
- `faithfulness`, `answer_correctness`, `context_recall`: statement
  extraction plus per-statement verdicts; grow with answer/reference length.
- `answer_relevancy`: generates several questions per answer plus embeddings.
- `semantic_similarity`: embeddings only, no critic LLM call.

## 2. `EVAL_CRITIC_MAX_WORKERS` against the hosted critic

`EVAL_CRITIC_MAX_WORKERS` (manifest `eval_critic_max_workers`) is the number
of parallel RAGAS critic jobs. Default `1` suits a local, serial critic; the
hosted coassist.de endpoint (`openai:deepseek-v4-flash`) ran with `8`.

### Measurement (2026-11-16)

Critic-only replay: the first 10 TechQA samples of
`results/Enterprise-RAG/run6/benchmark_20261111_180200.json` (stored Blueprint
answers, 10 contexts each) were fed straight into `evaluate_results`, so no
retrieval or generation time is included. Critic `openai:deepseek-v4-flash`
(thinking control `none`, max tokens 16384, retries 10), embeddings
`nomic-embed-text` on local Ollama. One repetition per setting, run from a
workstation.

| Setting | Workers | Metrics | Wall time | Critic input / output tokens | Errors |
|---|---|---|---|---|---|
| baseline | 8 | all 6 | 224 s (22.4 s/q) | 592 k / 39 k | none |
| more workers | 16 | all 6 | 184 s (18.4 s/q) | 592 k / 40 k | none |
| more workers, no `context_precision` | 16 | 5 | 105 s (10.5 s/q) | 332 k / 31 k | none |

The baseline matches run6 (10,692 s / 500 questions = 21.4 s/q at 8 workers).

Findings:

- 16 workers are 18 % faster than 8, not 2×. Every metric got a valid score
  for all 10 samples at 16 workers (RAGAS retries, if any, are not counted). With only 10
  samples (~60 metric jobs) the slowest jobs dominate the tail, so the gain on
  500 questions is likely somewhat larger, but expect well below linear.
- Dropping `context_precision` removes 44 % of critic input tokens and,
  together with 16 workers, halves the wall time (−53 % vs. baseline).
- Scores move between repetitions even at critic temperature 0
  (faithfulness 0.80 vs. 0.78, context recall 0.60 / 0.63 / 0.54 on the same
  10 samples). Treat differences below ~0.03–0.05 on small samples as noise.

### Recommendation

- Hosted critic (coassist.de, `deepseek-v4-flash`): set
  `EVAL_CRITIC_MAX_WORKERS=16`. Going higher is untested; try 24 only with a
  watch on 429/5xx retries in the logs.
- Local Ollama critic: keep `1`–`2`; Ollama serves requests mostly serially.
- Chunking / top-k sweeps: drop `context_precision`
  (`ragas_metrics: [faithfulness, answer_relevancy, answer_correctness, context_recall, semantic_similarity]`)
  and use `sample_size` 150 (section 3). Estimate per TechQA config:
  150 × 10.5 s ≈ 26 min of `ragas_eval` instead of ~3 h. Re-run the final
  candidates with the full set and 500 questions.

## 3. Smaller `sample_size` for sweeps

Critic cost is linear in the number of questions. For chunking / top-k sweeps
use `sample_size` 150–200, then re-run only the best configs with the full
500. Sampling is deterministic (fixed shuffle seed or first rows), so a
smaller `sample_size` gives the leading subset of the larger one and configs
with the same `sample_size` see the same questions. Pin `sample_size` in the
manifest — `.env` may carry another dataset's `DATASET_SAMPLE_SIZE`.

At ~21 s critic time per TechQA question with 8 workers (run6), 150 questions
take ~55 min of `ragas_eval` instead of ~3 h for 500.

## 4. Score a finished run afterwards (`ragas_rescore`)

A run started with `ragas_enabled: false` (fast generation sweep), with fewer
metrics, or with another critic can be scored later from its stored answers.
No retrieval or generation is repeated.

```bash
python -m benchmark.reporting.ragas_rescore results/runN \
    [--manifest experiments/<name>.yaml] \
    [--critic openai:deepseek-v4-flash] \
    [--metrics faithfulness,answer_correctness] \
    [--label deepseek]
```

- **Input**: every config report in `results/runN/configs/` (split layout
  with `*.samples.json.gz` is joined automatically; `*_qa.json` and
  `*_checkpoint.json` sidecars are ignored). Each sample's `question`,
  `ground_truth`, `answer` and stored `contexts` go to the critic.
- **Critic and metrics**: taken from `--manifest` (with `.env` fallback for
  omitted fields), otherwise from `.env` (`EVAL_CRITIC_LLM`, `RAGAS_METRICS`,
  `EVAL_CRITIC_*` endpoints, `EVAL_CRITIC_MAX_WORKERS`). `--critic` and
  `--metrics` override both. Unknown metric names are rejected. If the
  manifest has a `matrix:`, only its first combination supplies the critic
  settings — pin critic and metrics under `settings:`. The manifest is
  optional here (an exception to ADR-002's manifest-first rule, like
  `scripts/judge_answers.py`): this is a reporting pass over an existing run,
  not a new experiment.
- **Output**: `results/runN/ragas_rescore/<label>/<config>.json` per config
  with `metric_means`, `previous_metric_means` (the RAGAS means stored in the
  run, `null` where they were not computed), `samples_with_valid_scores`,
  critic token counts, `critic_llm`, and a `per_sample` list of
  `{sample_id, question, ragas_scores}` in the run's sample order. `<label>` defaults to the critic name (`:` and `/` become `_`).
  The run's own reports are not modified.
- **Resume**: configs that already have an output under the same label are
  skipped, so an interrupted rescore continues where it stopped. Use a new
  `--label` to score again with other settings.
- **Skipped / failed**: configs without stored answers (e.g.
  `benchmark_stage: retrieve`) are listed as `no_answers`. A critic error is
  printed as `error: ...`, writes no output (so the next call retries it),
  and makes the command exit with code 1; the same applies when the critic
  returns a different number of per-sample scores than there are samples.
  Samples with an empty answer are sent as `""`, as in the live run.
- Not yet logged to MLflow; the files under `ragas_rescore/` are the record.
- **Runs without stored contexts** (MCP runs that keep only retrieval
  metadata, e.g. the MultiHop-RAG wave-4 blocks): use
  `scripts/rescore_ragas.py --corpus <corpus>` instead, which rebuilds the
  contexts from the corpus (runs with stored contexts work there too, without
  `--corpus`; needed for the sidecar `benchmark.regression compare` reads). It also classifies answers (`answered` /
  `refusal` / `empty`) and reports `metric_means_answered` next to the raw
  means; report answered-only faithfulness together with the refusal rate.
  Running it again on the same run judges only the scores still missing and
  refuses to continue with another judge
  (`doc/changes/2026-12-27-ragas-rescore-coverage-threshold.md`).
  See `doc/changes/2026-12-13-rescore-answered-only-and-prompt-control.md`.
  A refusal (`benchmark.answer_match.classify_answer`) is a short decline
  (refusal phrase, at most 30 words) or a long answer that opens with a
  decline ("Based on the tool results, I cannot identify ...") and does not
  answer anyway; see `doc/changes/2026-12-19-long-prose-declines.md`.
- **Prompt-template comparisons with in-run RAGAS** (MultiHop blocks g/h):
  `scripts/analyze_prompt_block.py <run_dir> [--out file.json]` reads the
  stored per-sample scores (no judge calls) and reports one row per
  `prompt_template`: refusals split into correct / unnecessary, faithfulness
  and answer_correctness over all and answered samples with valid-score
  counts, answer_correctness on answerable vs "Insufficient information"
  questions, empty answers, median answer length, plus paired bootstrap 95%
  CIs for the difference of every template pair. See
  `doc/changes/2026-12-15-block-h-prompt-comparison.md`.
- **Agentic MCP rerun vs a rescored fixed cell** (MultiHop agentic
  reruns, #116/#117): `scripts/compare_agentic_rerun.py <rerun_dir>
  --baseline-run <old_run_dir> --baseline-config <config key suffix>
  [--out file.json]` takes the baseline scores from the old run's
  `ragas_rescore_v2.json` (matched by question), restricts the baseline to
  the rerun's questions, and reports both table rows of
  `scripts/analyze_prompt_block.py`, the paired bootstrap deltas, and the
  rerun's agent diagnostics: `failure_kind` counts, forced final answers,
  answers where the tool result budget truncated evidence, tool calls,
  answers that lead with a decline (`leads_with_decline`, which the
  refusal classifier counts since #125), and RAGAS means
  for forced vs other answers. See
  `doc/changes/2026-12-19-block-b-agentic-rerun-prep.md`.
- The config reports must still be in `configs/`: once
  `python -m benchmark.cleanup --execute` removed a config's working files,
  its answers live only in MLflow and that config is not picked up.

### Ready-made no-RAGAS sweep (`experiments/sweep-norag/`)

Five manifests, each varying one factor of
`experiments/blueprint-regression/current-best.yaml` on the 500 dev questions
of question set v1, with `ragas_enabled: false` and the critic + metrics
(`faithfulness`, `answer_correctness`, `context_recall`) pinned for the later
rescore. The current-best cell is part of every block, so the repeats show
run-to-run noise.

| Manifest | Varied | Configs |
|---|---|---|
| `a-chunking.yaml` | chunk size [1024, 2048] × overlap [64, 128] | 4 |
| `b-topk.yaml` | `retrieval_top_k` [5, 10, 15] | 3 |
| `c-hybrid-alpha.yaml` | `retrieval_hybrid_alpha` [0.3, 0.5, 0.7] | 3 |
| `d-embedding.yaml` | nomic vs `ryanshillington/Qwen3-Embedding-4B` | 2 |
| `e-refinement.yaml` | `enterprise_rag_mcp_query_refinement` on/off | 2 |

Give every block its own fresh run directory — config names include neither
the dataset nor `ragas_enabled`, so resuming into a directory that already
holds a RAGAS run of the same config would skip it.

```bash
scripts/run_blueprint_rag.sh results/Enterprise-RAG/<runN> experiments/sweep-norag/b-topk.yaml
python -m benchmark.reporting.ragas_rescore results/Enterprise-RAG/<runN> \
    --manifest experiments/sweep-norag/b-topk.yaml
```

Round-1 results (DGX Spark, 2026-12-01, `results/Enterprise-RAG/sweep-norag-<block>`,
custom metrics only — no critic): current-best repeated five times varied by
about ±0.005 in hit@k. Query refinement **off** was the largest gain
(hit@1 0.500 → 0.544, hit@10 0.942 → 0.972, BERTScore F1 0.67 → 0.75);
2048-character chunks beat 1024; alpha 0.3 was slightly better and 0.7 worse
than 0.5; Qwen3-Embedding-4B was better than nomic but took 67 instead of
29 minutes per config; top-k 15 raised `relevant_sentence_recall` but not
BERTScore / ROUGE.

Critic rescore of both rounds (2026-12-26,
`changes/2026-12-26-sweep-rescore-results.md`): no setting raised
`answer_correctness` clearly beyond noise; turning refinement off gave +0.021
(95 % CI includes zero) and lowered `faithfulness` by 0.038.

### Round 2 (`experiments/sweep-norag-r2/`)

Same layout around a new base: current-best with
`enterprise_rag_mcp_query_refinement: false` (the round-1 winner). The base
cell is not repeated — its result is round-1 block E, refinement off —
except in block F as a noise check. Reranker and prompt template are not
swept: the Blueprint adapter injects only chunker and embedder and answers
with its own retriever and prompts.

| Manifest | Varied | Configs |
|---|---|---|
| `f-alpha-embedding.yaml` | alpha [0.3, 0.5] × nomic vs Qwen3-Embedding-4B | 4 |
| `g-chunk-size.yaml` | chunk size [3072, 4096] | 2 |
| `h-topk.yaml` | `retrieval_top_k` [15, 20] | 2 |
| `i-bm25-alpha.yaml` | alpha [0.0, 0.1, 0.2] (0 = pure BM25) | 3 |
| `j-similarity.yaml` | `retrieval_strategy: similarity` (dense only) | 1 |
| `k-no-guardrails.yaml` | `enterprise_rag_mcp_guardrails: false` | 1 |

Block K changes refusal behaviour, so without a critic only refusal rate,
BERTScore and ROUGE are comparable there.

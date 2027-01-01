# Blueprint Regression Benchmark

A fixed, bounded evaluation for iterative changes to the Enterprise RAG
Blueprint (issue #64). Instead of re-running a full configuration sweep, every
change is a **candidate** that differs from a reference in one component and
is judged on a **versioned question set** against explicit improvement and
trade-off criteria.

| Piece | Where |
|---|---|
| Versioned question set (dev + holdout) | `datasets/blueprint_regression/v1/manifest.json` (split files are rebuilt, not committed) |
| Immutable reference baseline | `experiments/blueprint-regression/baseline.yaml` |
| Current best configuration | `experiments/blueprint-regression/current-best.yaml` |
| Example candidate (similarity → hybrid) | `experiments/blueprint-regression/candidate-hybrid.yaml` |
| Generator candidate (`qwen3.8-27b` → `qwen4:35b-a3b` on Ollama, thinking off) | `experiments/blueprint-regression/candidate-qwen4.yaml` |
| Smoke test | `experiments/blueprint-regression/smoke.yaml` |
| Improvement / trade-off criteria | `experiments/blueprint-regression/criteria.yaml` |
| Freeze, verify, compare | `python -m benchmark.regression` (package `benchmark/regression/`) |

## Question set v1

Built from RAGBench TechQA `train` with the loader's seeded shuffle
(`shuffle(seed=42)`), the same selection runs 7–9 used:

| Split | Size | Answerable | Unanswerable | sha256 of the split file |
|---|---|---|---|---|
| `dev` | 500 | 452 | 48 | `98b458f2…328f` |
| `holdout` | 200 | 182 | 18 | `51a02ab9…7939` |

(The hashes were re-pinned before the first reference runs: the lineage
stamping (PR #65) adds `metadata.dataset_rows` / `dataset_split` to every
row, which changes the split files' serialization — and therefore their
hashes — without changing questions, references, labels or corpus. The
pre-stamping hashes (`b7a4707d…f63c`, `7fd22497…9cd8`) were verified to
differ only by those two keys.)

- `dev` is the first 500 shuffled rows — **identical to the questions of
  `results/Enterprise-RAG/run7..run9`** (checked against run8: same 500
  question/reference pairs), so those runs can be compared directly.
- `holdout` takes the following rows whose question text is not in `dev`.
  It is reserved for the final confirmation of a candidate (see below).
- Categories: `answerable` / `unanswerable` from RAGBench's
  `all_relevant_sentence_keys` (empty = the documents do not support an
  answer). They are stored as `metadata.category` in each row.
- Corpus snapshot: the documents travel with each question (`context`), so
  the corpus of a run is the context set of its split. The files' hashes in
  the manifest pin questions, references, labels *and* corpus.
- **TechQA quirk**: every question appears twice with the same documents but a
  different reference answer, and 47 such pairs even carry different
  answerable labels. Samples are therefore identified by question **and**
  reference answer (`benchmark.regression.sample_keys`), never by question
  text alone.

### Rebuild and verify (once per machine)

Only `manifest.json` is committed (the split files are ~30 MB, mostly
documents, and gitignored). Rebuilding is deterministic; `freeze` refuses to
write files whose hashes differ from the committed manifest:

```bash
python -m benchmark.regression freeze --dataset ragbench --subset techqa \
  --split train --dev-size 500 --holdout-size 200 --slack 491 \
  --out datasets/blueprint_regression/v1
python -m benchmark.regression verify --question-set datasets/blueprint_regression/v1
```

`--slack` loads extra rows to replace holdout rows that repeat a dev question.
The total (`dev + holdout + slack` = 1191) must stay **below** the split size
(1192): the HF loader skips the seeded shuffle when the request covers the
whole split, and `freeze` aborts in that case.

A new question set is a new version directory (`v2`), never an edit of `v1`;
`freeze` refuses to overwrite a directory that already holds split files.

## Configurations

`baseline.yaml` is the **immutable reference**: the issue's example
configuration on the Blueprint (`enterprise_rag_mcp` adapter, plain RAG):

| Setting | Value |
|---|---|
| Generator | `openai:qwen3.8-27b` (temperature 0, `concise` prompt) |
| Embedding | `nomic-embed-text:latest` |
| Chunking | `recursive`, size 1000, overlap 200 |
| Retrieval | `similarity`, top-k 12, fetch-k 50, no reranker, no HyDE, no multi-hop |
| Blueprint | query refinement on, guardrails on |
| Judge | `openai:deepseek-v4-flash`, embeddings `ollama:nomic-embed-text:latest` |

Never edit it once it has a run; a new reference is a new file with its own
run. `current-best.yaml` holds the best known configuration (run7 grid
winner: recursive 2048/64, top-k 10, hybrid alpha 0.5). It is replaced (new
file) only when a candidate is accepted on dev **and** confirmed on holdout.
**`current-best.yaml` is provisional**: it was selected on the same 500 dev
questions (run7 grid), and its one holdout run did **not** confirm it: better
retrieval, no gain in `answer_correctness`, latency guardrail breached (see
[Reference runs](#reference-runs-69)). It stays as the second reference until
a candidate is confirmed on holdout.

Model versions: the reproducibility record of each run
(`<run>/reproducibility/manifest.json`) stores the full resolved config, git
commit and package versions. The served model weights behind a tag
(`qwen3.8-27b`, `nomic-embed-text:latest`) are not resolved to a digest by
the framework — record them with the run (e.g. `ollama show --modelfile`,
vLLM model path) when a model server changes.

## Protocol

1. Rebuild + `verify` the question set.
2. Run `baseline.yaml` and `current-best.yaml` once on `dev` (re-run only when
   the Blueprint code, model server or judge changes).
3. For each idea, copy `baseline.yaml` (or `current-best.yaml` when the idea
   builds on it) into `candidate-<name>.yaml` and change **one** component.
   `tests/test_regression_benchmark.py` checks that `candidate-hybrid.yaml`
   differs from the baseline only in the retrieval strategy.
4. Run the candidate with the same script and environment:

   ```bash
   scripts/run_blueprint_rag.sh results/Enterprise-RAG/<runN> \
     experiments/blueprint-regression/candidate-hybrid.yaml
   ```

5. Compare against both references:

   ```bash
   python -m benchmark.regression compare \
     --question-set datasets/blueprint_regression/v1 \
     --criteria experiments/blueprint-regression/criteria.yaml \
     --baseline <baseline run>/configs/<config>.json \
     --best <current-best run>/configs/<config>.json \
     --candidate <candidate run>/configs/<config>.json \
     --out results/Enterprise-RAG/<runN>/regression
   ```

   Report files (`<config>.json`) and their `<config>.samples.json.gz`
   sidecars are both accepted; `--best` is required. Writes
   `comparison.json` and `report.md`. `compare` refuses to run when:
   - the split file no longer matches its manifest sha256 (`verify` first);
   - the runs cover different questions or not the whole frozen split;
   - the runs were scored differently: it reads each run's
     `reproducibility/manifest.json` and requires equal dataset settings,
     judge (`eval_critic_llm`, `eval_critic_embedding`), BERTScore model,
     retrieval-metric mode and RAGAS settings. Runs without a single recorded
     config (matrix runs, bare sidecars) are compared with a warning
     (`config_check: unverified`). The report lists which system settings
     the candidate changes against each reference — it should be exactly one
     component.
6. If two accepted changes may interact (e.g. hybrid retrieval and a larger
   top-k), evaluate the combination as its own candidate instead of assuming
   the gains add up.
7. Before promoting a candidate to `current-best`, run it and the reference on
   `holdout` (manifest with `path: datasets/blueprint_regression/v1/holdout.jsonl`,
   `sample_size: 200`) and compare with `--split holdout`. Repeated wins on
   `dev` are not independent evidence — many candidates are tried against the
   same 500 questions; holdout is used once per promotion.

Rescoring without regeneration: the per-sample answers and contexts stay in
`<config>.samples.json.gz`; `scripts/rescore_nlg_refusals.py` and
`scripts/judge_answers.py` re-score them without calling the generator.

## Evaluation dimensions

| Dimension | Metric (`compare` name) | Implementation | Labels | Judge |
|---|---|---|---|---|
| Correctness / completeness | `answer_correctness` (primary), `bert_score_f1` (fallback) | RAGAS answer correctness; BERTScore F1 vs reference | reference answer | critic LLM + embedding (RAGAS); none (BERTScore) |
| Faithfulness | `faithfulness` | RAGAS faithfulness of the answer against the retrieved contexts | none | critic LLM |
| Retrieval | `hit@k`, `recall@k`, `ndcg@k`, `relevant_sentence_recall`, `supporting_fact_coverage@k` | gold-document metrics (`custom_retrieval_metrics_mode: gold_doc`) | gold document IDs; RAGBench relevant sentence keys | none |
| Abstention | `abstained` (on unanswerable), `false_refusal` (on answerable) | `benchmark.answer_match.declines` on the answer | `metadata.category` | none |
| Latency | `total_seconds`, `ttft_seconds`, `reranker_seconds` | per-sample wall-clock answer time (generation only); reranker wall-clock seconds from the adapter diagnostics (summary: `reranker_seconds_mean`/`_p95`) | — | — |
| Context budget | `context_chars` (paired); summary `context_chars_mean`, `n_contexts_mean`, `reranker_pool_size_mean`, `reranker_final_size_mean` | characters / chunks handed to the generator, reranker pool and final size (#139) | — | — |
| Cost | `estimated_cost_usd`, `total_tokens` | adapter token usage × pricing | — | — |
| Judge-free diagnostics (opt-in) | `copy_ceiling`, `answer_copy_gap`, `evidence_recall`, `evidence_precision`, `evidence_f1`, `unattributed_ratio`, `sufficient_context_share` (paired); `false_miss_rate`, `abstention_precision` (per run only) | [judge-free-metrics.md](judge-free-metrics.md); listed as dimension `judge_free` only when the runs recorded them | reference answer; `metadata.category` | run embedder (attribution only) |

- 47 TechQA questions appear twice with **conflicting** answerable labels
  (8 in dev = 16 rows, 2 in holdout = 4 rows). Their rows are `ambiguous` (derived when the
  split is read; the frozen files are unchanged) and count for neither
  `abstained` nor `false_refusal`; the summary reports `n_ambiguous`.
  Effective dev abstention labels: 444 answerable, 40 unanswerable.
- Retrieval metrics are computed on answerable questions with gold labels
  only; a dimension without data is reported as **unavailable** with the
  reason (e.g. RAGAS off, no unanswerable questions, adapter reports no
  tokens), never as 0.
- The Blueprint adapters report token usage (issue #71): the `enterprise_rag`
  adapter counts calls on the injected LLM (`_TokenCountingChatModel`
  wrapper); the `enterprise_rag_mcp` adapter reads usage from the Blueprint
  MCP trace when MCP is on and, on the in-process legacy path
  (`enterprise_rag_mcp_enabled: false`), counts every Blueprint LLM call at
  the `handle_llms.load_llm_model` chokepoint (answer chain, query
  refinement, guardrails). The cost
  dimension is measurable when pricing is configured
  (`LLM_INPUT_COST_PER_1M_USD` / `LLM_OUTPUT_COST_PER_1M_USD` or per-model
  pricing); without pricing, `estimated_cost_usd` is `None` and the
  dimension stays `total_tokens`-based. Real TTFT is still not reported:
  `rag_chain` is non-streaming (`ttft_seconds` stays 0; the MCP-host path
  reports `ttft_seconds == total_seconds`).
- `hit@k`, `recall@k` and `supporting_fact_coverage@k` coincide on TechQA
  (one gold document per question); they are kept because other datasets
  differentiate them.

## When is a candidate better?

`criteria.yaml` makes the rule explicit:

- **Primary**: the first metric of `primary` scored by both runs
  (`answer_correctness`, else `bert_score_f1`). For each metric `compare`
  reports the paired mean delta (candidate − reference), a paired 95% CI from
  a cluster bootstrap over questions (`n_boot` 2000, `seed` 0 in
  `criteria.yaml`; both TechQA copies of a question are drawn together, so
  duplicates do not narrow the CI) and, for 0/1 metrics, an exact sign test
  over questions (a question counts once, by the sign of its mean change;
  with one row per question this is McNemar's test).
- **accept**: CI of the primary delta above 0 **and** gain ≥
  `min_improvement` (0.03), **and** no guardrail breached.
- **reject**: CI entirely below 0, or a guardrail breached — the
  improvement does not outweigh the trade-off.
- **inconclusive**: anything else; keep the reference. Also when the
  decision changes once the [judge drift](#judge-drift) is subtracted.
- If the first `primary` metric is missing (RAGAS off, or
  [too few samples scored](#ragas-as-an-optional-closing-criterion)), the verdict uses the
  fallback and says so (`primary_fallback: true`, "(fallback)" in the
  report). BERTScore measures similarity, not correctness — treat such a
  verdict as provisional.
- **Guardrails** (worsening allowed at most, point estimate): faithfulness
  −0.03, `hit@5` −0.03, abstention on unanswerable −0.10, false refusals
  +0.02, `total_seconds` +25 %, cost +25 %. Guardrails whose metric is not
  scored in both runs, or a RAGAS metric below the coverage threshold, are
  skipped and listed in the report with the reason.

### Judge drift

The judge model is pinned by name only, and its scores shift between judging
sessions: in the reranker pilot the same question, reference and answer scored
up to 0.026 higher in `answer_correctness` in a later session, close to
`min_improvement`. The bootstrap CI does not cover such a shift of a whole run.
`compare` therefore handles each RAGAS metric it uses as follows (in-run and
rescored scores alike). It works on the pairs scored in both runs: the coverage
threshold applies first, a score missing on one side is not filled from the
other, and a metric below the threshold has no drift estimate.

- A pair with identical judge input gets **one judgment**: the reference run's
  score counts for both, so its delta is zero. Identical means the same answer
  for `answer_correctness`, and the same answer and recorded contexts for
  `faithfulness` (question and reference are equal for every pair). Pairs
  without recorded contexts never count as identical for `faithfulness`.
- From 30 identical pairs on (`MIN_DRIFT_PAIRS`), the mean difference the judge
  gave them is the measured drift (`judge_drift` in `comparison.json`:
  `identical`, `drift`). Below that, `drift` is `null`: single judgments scatter
  too much for a few pairs to describe a whole session.
- The drift is then also subtracted from the other pairs
  (`drift_corrected` per metric). A verdict holds only if it is the same with
  and without this; otherwise it is `inconclusive` and the reasons say why.

The estimate is as good as the number of identical pairs, which the report
shows. A candidate that changes (nearly) every answer (e.g. a new generator) has
too few: the drift is then not measured and nothing protects the verdict from it.

Judging the runs one after the other in one session is **not** enough: in the
reranker repeat the same 368 baseline answers averaged 0.446 in
`answer_correctness` on 2026-12-28 and 0.563 on 2026-12-29 under the same judge
name, and the level can move within hours. Judge runs that will be compared in
one mixed queue instead:

```bash
python scripts/rescore_ragas.py --interleave <baseline run> <candidate run> [...]
```

This changes verdicts: a refinement-off candidate accepted with +0.083 after
sequential judging had +0.017 when judged mixed
([results](changes/2027-01-01-mixed-rejudge-results.md)).

The samples are queued by sample index, the runs in random order within an
index, and judged `--batch-size` (default 100) samples at a time, so a moving
judge level hits every run alike. It adds no noise protection: single judgments
still scatter, which the bootstrap CI covers. Runs that already have a
`ragas_rescore.json` keep it: copy their `configs/` into a new directory and
judge the copies. A rerun judges only the missing scores; retried rows are
mixed only among themselves.

### Threshold rationale

`criteria.yaml` is an analysis policy, not a run setting
([ADR-006](adr/006-regression-criteria-are-an-analysis-policy.md)); it is
validated into `RegressionCriteria` and recorded in every report.

- `min_improvement` 0.03 comes from the measured run-to-run noise: two
  identical baseline runs on dev differed by +0.0204 in `answer_correctness`
  (95% CI 0.0010..0.0391), so the former 0.02 accepted noise as a gain. The CI
  only resamples questions, not repeated runs, so it does not protect against
  this. One repeat pair is a weak estimate: treat 0.03 as a lower bound.
- The same threshold applies to the `bert_score_f1` fallback, whose repeat
  difference was only +0.0018; screening verdicts are therefore stricter than
  its noise requires.
- The guardrails are judgment calls, unchanged because the repeat differences
  stayed well below them (faithfulness -0.012, `hit@5` +0.002, abstention 0,
  false refusals +0.005, `total_seconds` +3 %): quality losses (faithfulness,
  `hit@5`) of the size of the minimum gain; abstention 0.10 is about 4 of 40
  unanswerable rows; false refusals 0.02 about 9 of 444 answerable rows;
  latency/cost +25 % as an operational budget.
- Noise was not measured on holdout. With 200 rows (16 unambiguous
  unanswerable) it is likely larger than on dev.

## Radar proposals

The RAG Research Radar (separate repo, `OSWS_Hermes-Agent`) turns papers
into proposals: one-axis experiment configs, implementation drafts and gap
notes. This section is the protocol for judging them with this benchmark
(spec #130, issue #136). A proposal gets a **verdict record**; nothing is
promoted to `current-best` without one.

### Routing

Where a proposal is evaluated depends on what it changes:

| Proposal type | Example | Route |
|---|---|---|
| Pure metric or analysis | a new abstention or grounding score | Rescore existing Blueprint samples (`<config>.samples.json.gz`); no new run |
| Injectable component (the Blueprint can take it via adapter settings) | reranker, hybrid weighting, top-k | Screen on the internal pipeline, then confirm by injecting it into the Blueprint |
| Non-injectable, many variants | chunking strategy sweep, prompt families | Screen all variants internally; port only the best one to the Blueprint as one candidate |
| Small non-injectable port | one prompt change, one retrieval filter | Straight to a Blueprint candidate (`candidate-<name>.yaml`) |
| Blueprint-only | query refinement, guardrails, Blueprint MCP tools | Blueprint only (the internal pipeline has no equivalent) |

Rules: screening never replaces the Blueprint confirmation, it only picks
which variant is worth one; every Blueprint candidate still changes one
component against `baseline.yaml` or `current-best.yaml` (see
[Protocol](#protocol)).

### Screening funnel

1. Run `experiments/blueprint-regression/screening-baseline.yaml` once per
   generator/embedder change. It is `baseline.yaml` on the internal adapter
   with `ragas_enabled: false` (same frozen dev split, corpus, chunking,
   embedder, top-k, generator, prompt); `tests/test_radar_protocol.py` keeps
   the two field-for-field equivalent apart from the adapter and RAGAS.
2. A screening candidate copies `screening-baseline.yaml` and changes one
   component. Run it on `dev` and compare it against the screening baseline
   (pass the same run as `--baseline` and `--best`):

   ```bash
   python -m benchmark.regression compare --split dev \
     --question-set datasets/blueprint_regression/v1 \
     --criteria experiments/blueprint-regression/criteria.yaml \
     --baseline <screening-baseline run>/configs/<config>.json \
     --best <screening-baseline run>/configs/<config>.json \
     --candidate <screening candidate run>/configs/<config>.json \
     --out results/<runN>/regression
   ```

   Without RAGAS the primary metric is the `bert_score_f1` fallback, so a
   screening verdict is **provisional** — it decides whether a Blueprint
   run is worth it, not whether the change is better. Refusals score
   `bert_score_f1 = 0.0`, so this metric mostly follows the number of
   refusals and can rank two cells the wrong way round
   ([example](changes/2026-12-27-emanual-k20-drift-control.md)). Rescore
   `answer_correctness` of both runs before recording the verdict. `compare`
   uses it once at least 95 % of the judgeable samples are scored in both
   runs (see
   [RAGAS as an optional closing criterion](#ragas-as-an-optional-closing-criterion)).
3. Record the verdict (stage `screen`). Inconclusive or rejected proposals
   stop here; the record keeps the reason.
4. Confirmation (stage `confirm`): run the Blueprint candidate on `dev`,
   compare against the Blueprint baseline/current-best, record it; before
   promotion, run it once on `holdout` and compare with `--split holdout`
   (step 7 of the protocol). Screen on dev, confirm once on holdout — never
   tune on holdout.
5. Calibrate first: thresholds only mean something above the run-to-run
   noise floor of identical configs (#69).

### Reranker pilot

Issue #139 (spec #131) answers #23: does a cross-encoder bring the relevant
chunks into the top-k at the same small context budget? Four screening
candidates, each `screening-baseline.yaml` with one component changed — the
reranker (`tests/test_reranker_pilot.py` asserts it):

| Manifest | Reranker (`huggingface:`, revision pinned) | Size | License |
|---|---|---|---|
| `screening-baseline.yaml` | none (control arm) | — | — |
| `screening-reranker-minilm.yaml` | `cross-encoder/ms-marco-MiniLM-L6-v2` | 22M | apache-2.0 |
| `screening-reranker-bge-v2-m3.yaml` | `BAAI/bge-reranker-v2-m3` | 568M | apache-2.0 |
| `screening-reranker-qwen3-0.6b.yaml` | `Qwen/Qwen3-Reranker-0.6B` | 0.6B | apache-2.0 |
| `screening-reranker-mxbai-large-v2.yaml` | `mixedbread-ai/mxbai-rerank-large-v2` | 1.5B | apache-2.0 |

- **Pool and final size**: the reranker re-sorts `retrieval_top_k: 50`
  candidates (= `retrieval_fetch_k`) and keeps `reranker_top_k: 12`, the 12
  chunks the baseline hands the generator. The context budget is equal; only
  the choice of chunks changes. `config_check` therefore lists three changed
  fields (`reranker_model`, `reranker_top_k`, `retrieval_top_k`) — together
  they are the reranker component. Configs with `reranker_top_k >
  retrieval_top_k` or an unknown provider prefix are rejected at load time.
- **Model string**: `<provider>:<model>[@<revision>]`; the revision pins the
  Hub commit. New reranker kinds (MaxSim, listwise LLM) register another
  provider prefix (`benchmark.reranker.register_reranker_provider`).
- **What to read**: next to the primary metric (`bert_score_f1`, RAGAS off),
  `hit@k`, `relevant_sentence_recall` (when the dataset has sentence keys),
  `context_chars`, and the reranker latency. `total_seconds` is generation
  time only; reranker cost is `reranker_seconds` per question (summary
  `latency.reranker_seconds_mean`/`_p95`; run metadata
  `adapter_metrics.reranker_seconds_per_question`, stage timing `rerank`).
  The model is loaded once per run, so the seconds measure scoring, not
  loading.
- **Run on the Spark** (human step), one run per arm, then compare each
  against the screening-baseline run as in the funnel above. Record one
  `screen` verdict for the best arm: `verdicts.json` is keyed by
  `(proposal_id, stage)`, so a second arm would replace the first.

  ```bash
  for arm in minilm bge-v2-m3 qwen3-0.6b mxbai-large-v2; do
    python -m benchmark.worker run \
      experiments/blueprint-regression/screening-reranker-$arm.yaml \
      --keep-going --run-dir results/<runN>
  done
  ```

  The go/no-go answer for #23 is the best arm's verdict plus its
  `reranker_seconds_mean` against the latency guardrail.
- **Result (2026-12-28)**: all arms `inconclusive`. Qwen3-Reranker-0.6B is
  best (+0.034 `answer_correctness`, +0.026 without judge drift) at about 1.4 s
  of reranking per question; go/no-go open. See
  `changes/2026-12-28-reranker-pilot-results.md` and
  `changes/2026-12-28-compare-judge-drift.md`.

### Blueprint reranker candidate (#141)

The Blueprint takes the reranker through `chain/reranker.py`
(`RETRIEVER_RERANKER_MODEL`, `_POOL_SIZE`, `_TOP_K`; off by default). The
adapter maps the manifest the same way as the internal pipeline:
`reranker_models` is the model, `retrieval_top_k` the pool and
`reranker_top_k` the final size. It needs the in-process transport,
`enterprise_rag_mcp_apply_settings: true` and a Blueprint checkout with the
reranker (`dev` of `niclashart/Enterprise_RAG_Blueprint`).

- Manifest: `experiments/blueprint-regression/candidate-reranker.yaml`
  (baseline + Qwen3-Reranker-0.6B, pool 50, final 12).
- Run `baseline.yaml` again with the candidate (the Blueprint code changed)
  and judge both with `--interleave` ([Judge drift](#judge-drift)).
- Per question: `reranker_active`, `reranker_fallback`, `reranker_seconds`,
  pool and final size. Before comparing, check that every candidate question
  has `reranker_active: true`; a fallback answers from the retrieval order.
- Unlike the screening runs, `total_seconds` here includes the reranker, so
  the latency guardrail sees its cost.

### Verdict records

```bash
python -m benchmark.regression verdict \
  --comparison results/<runN>/regression/comparison.json \
  --proposal-id arxiv-2612.27849 --stage screen \
  --radar-gap hybrid-fusion \
  --manifest candidate=experiments/blueprint-regression/<candidate>.yaml \
  --gpu-hours 0.6 --wall-hours 1.5
```

- Appends or replaces the record for `(proposal_id, stage)` in
  `doc/radar/verdicts.json` (version-controlled; the Radar reads it). Each
  record is validated against `benchmark/regression/verdict.schema.json`.
- A record holds the verdict (`accepted` / `rejected` / `inconclusive`),
  whether it is `provisional` (screening on the fallback metric), the
  primary metric with delta and CI, breached and skipped guardrails, the
  RAGAS status, the number of samples left out per RAGAS metric
  (`ragas_coverage`), the compared runs, manifests and question-set hash, and the compute cost (summed sample
  seconds, estimated USD, optional GPU hours and wall time — sample seconds
  overlap under concurrency and leave out indexing, so pass `--wall-hours`
  for the elapsed run time).
- `--against best` judges the candidate against `current-best` instead of
  the baseline.
- Refused when `compare` could not verify that the runs were scored the
  same way (`config_check` not `ok`, e.g. matrix runs): an unverifiable
  comparison gets no verdict.

### RAGAS as an optional closing criterion

Screening and most Blueprint runs skip RAGAS (2–3 h per config). RAGAS is
added afterwards for the runs that matter, without regenerating answers:

1. `python scripts/rescore_ragas.py <run dir>` writes
   `<run dir>/ragas_rescore.json` (faithfulness + answer correctness per
   sample). Runs that stored their contexts, such as the internal-pipeline
   screening runs, are judged on exactly those. For runs that stored none, add
   `--corpus <corpus dir> --chunk-size 1000 --chunk-overlap 200`: contexts are
   then rebuilt from the corpus — whole documents when the run stored no chunk
   index, which overstates faithfulness. Each entry records which source was
   used (`contexts.source`: `stored` or `rebuilt`); `compare` does not check
   it, so make sure baseline and candidate used the same one.
   Run the same command again to retry scores the judge failed on: only the
   missing scores are judged, recorded ones are never judged again or
   replaced. The retry is refused (exit code 1, entry unchanged) when the
   judge or the chunking of rebuilt contexts differs from the recorded one,
   and it keeps the context source of the recorded scores. Sidecars without
   `per_sample` rows (older format) are left alone; rescore those with
   `--out-name` into a new file.
2. `compare` picks the sidecar up automatically (`<run dir>/ragas_rescore.json`
   next to `configs/`) and decides **per metric** whether it is used:
   - A RAGAS metric is used when at least **95 %** of the judgeable samples
     have a score for it in **both** runs (`MIN_RAGAS_COVERAGE`, a constant).
     It is then compared on the samples scored in both. The same rule applies
     to scores from in-run RAGAS.
   - Every non-empty answer is judgeable. A judge failure, a missing row and
     a sample without context count as missing. A pair with an empty answer
     in either run is not judgeable, even if in-run RAGAS scored it: it is
     left out of the metric and counted separately (`empty`). Check that
     number, because a candidate that often returns nothing is not penalised
     by the RAGAS metrics.
   - Below the threshold the metric is not used: the primary metric falls
     back, a guardrail is skipped, and the report says why. The other RAGAS
     metric is not affected.
   - The report and `ragas_coverage` in `comparison.json` give the judgeable,
     scored and left-out samples per metric. With 5 % left out, look at
     *which* answers are missing when a verdict is close: judge failures need
     not be random.

   A sidecar metric must also cover 95 % of its own run to be merged; it then
   replaces the in-run scores of that metric on every sample, so within a run
   one metric never mixes two judges. Rows are checked against the run's
   samples (question + reference answer); a sidecar of another run is an
   error. The report lists the sidecar status per run (`merged` = at least
   one metric merged, `partial` = none, `absent`).
   The sidecar records its judge (`EVAL_CRITIC_LLM` / `EVAL_CRITIC_EMBEDDING`
   at rescore time). Per metric, the judge behind the candidate's scores must
   be the one behind the reference run's scores, whether they come from a
   sidecar or from in-run RAGAS (then the judge of the run config). Different
   judges are refused — rescore all runs with the same judge. A judge that is
   not recorded (older sidecars) leaves the comparison `unverified`, so no
   verdict is recorded — rescore again.
3. The verdict record then reports RAGAS as:
   - `pending` — no RAGAS metric in the comparison yet (also when only one
     run is rescored), or `answer_correctness` is below the coverage
     threshold, so the verdict rests on the fallback metric;
   - `confirmed` — RAGAS is scored and does not overturn the verdict the
     other metrics give;
   - `vetoed` — the change would be accepted on the non-RAGAS metrics, but
     RAGAS (answer correctness as primary, or the faithfulness guardrail)
     turns the acceptance into a reject or inconclusive. A faithfulness
     breach vetoes even while `answer_correctness` is still `pending`.

### Capability reference

The Radar decides whether an idea is expressible from
`reference/nimbf-capabilities.md` in its repo. That file is generated, not
written: `python scripts/capability_summary.py --out
<radar repo>/reference/nimbf-capabilities.md` reads config knobs, RAG
system adapters, retrieval strategies, reranker providers, chunking
strategies, prompt templates, vector stores, dataset/parser adapters and
metric names from the code and stamps the commit. The open gap notes of the
Radar (`vault/Gaps/`, found next to `reference/`) become its "Not expressible
today" list. Regenerate it after merging a new capability or closing a gap.

### Ranked backlog

Snapshot of the Radar repo on 2026-12-20 (12 proposal configs, 26
implementation drafts, 18 gap notes; all drafts are unreviewed). Ranked for
**this** benchmark (Blueprint on TechQA): cheap and measurable first, then by
expected effect on the known weak spots (false refusals ~19 % on answerable
questions, faithfulness), then by Radar screening score. Effort is the
draft's estimate (S ≈ ≤ 1 day, M ≈ 2–3 days); "BP" = Blueprint repo.

| # | Proposal (Radar id) | Change | Effort | Expected effect (paper) | Route | Blockers |
|---|---|---|---|---|---|---|
| 1 | Better Retrievers, Worse Labels (`arxiv-2610.40966`) | abstention audit metric: LLM judge flags "missing evidence" refusals that are actually answerable | S/M | 62–67 % of false misses answered correctly | Pure metric → rescore existing Blueprint samples | judge quality; one small-LLM call per sample |
| 2 | Copy Ceiling (`2609.24885`) | `answer_vs_copy_gap` metric (ROUGE-L of a context-copy baseline) | S | copy baseline 0.964 vs models 0.022–0.067 below | Pure metric → rescore | approximates the paper's oracle |
| 3 | Cross-encoder reranker (`2609.38473`, config ready) | `reranker_model: huggingface:<cross-encoder>` vs none | 0 internal; BP S | cross-encoder among the strongest retrieval levers | Screen internally: [Reranker pilot](#reranker-pilot) manifests (#139), then Blueprint candidate | Blueprint needs a reranker hook (BP draft) |
| 4 | SEISMOS chunking (`arxiv-2612.17483`) | new LLM-free chunking strategy | S/M; BP S | beats fixed/recursive/semantic chunkers on 5 BEIR sets, 15–23× faster | Non-injectable, few variants → screen internally, port the best | sentence splitter differs from the paper |
| 5 | Embedding slot values (`arxiv-2612.01982` bge-m3; Nandi 150M/450M) | `embedding_models` swap | 0 (bge-m3); S (`trust_remote_code` opt-in for Nandi) | +3 pp recall@5 hypothesised; Nandi avg 74.22 vs Qwen3-0.6B 69.69 | Screen internally, Blueprint candidate for the winner only (re-index) | Nandi needs the `trust_remote_code` patch; re-index per model |
| 6 | FinVeriQA independent verification (`arxiv-2611.25071`) | second retrieval + judge checks the answer | NIMBF M; BP S | error catch 35 % → 77 % | Metric part → rescore; answer check is Blueprint-only | extra retrieval per sample; BP identity filters |
| 7 | Listwise LLM reranking (`arxiv-2611.02550`, `arxiv-2611.22392`, `arxiv-2612.18476`) | `llm:` reranker provider, optional candidate-pool depth | S/M–M each | 4B +3.11 NDCG@10; repair calls 59 % → 14 % | Injectable component → screen internally, confirm in Blueprint | needs an LLM reranker provider (register one with `benchmark.reranker.register_reranker_provider`; built in is only `huggingface`); JSON compliance of small LLMs |
| 8 | R3Trace evidence attribution (`arxiv-2612.18709`) | embedding-cosine attribution metric | M | +12 % evidence F1 (relative) | Pure metric → rescore | proxy, not comparable to the paper's LLM judge |
| 9 | Vernier evidence selection (`2611.40954`) | context selector stage before generation | M | +2.5–2.8 pp with 50–57 % fewer tokens | Injectable stage → screen internally, then Blueprint | 1.7B selector (GPU); weights id unverified |
| 10 | Conflict-aware ingestion gate (`arxiv-2611.41367`) | judge drops conflicting documents at ingestion | S/M (BP) | contamination 85 % → 18 % | Blueprint-only | needs a poisoned-corpus variant to measure; ingestion latency |
| 11 | RAGLog fault localization (`arxiv-2611.03725`) | per-stage fault labels from traces | M; BP S/M | F1 0.73 vs 0.58 | Analysis over existing runs (no verdict) | HTTP/MCP adapters lack span attributes |
| 12 | Late-interaction reranking (`2609.38473` ColBERT arm, `2612.13986`) | ColBERT/MaxSim reranker | M–L | ColBERTv2 beats dense; int4 loses up to 21 % nDCG@10 | Injectable component → screen internally | checkpoint layout, CPU speed |

Not on the list for this benchmark: OpticalRAG pixel compression
(`arxiv-2611.13675`; OCR encoder + unverified package, GPU), the index
deletion check (`arxiv-2611.11010`; tests index updates, not answer quality),
the generator swap `arxiv-2612.01130` (the Blueprint generator is fixed by
the reference baseline), and the domain-specific embedding/reranker
proposals whose datasets are not TechQA (ProSearch, Persian web, code QA,
biomedical, Italian; `arxiv-2610.41396`, Yalda, denserepr, OpenMed,
`arxiv-2612.08384`) — they belong in internal experiments on their own
datasets, not in the Blueprint regression loop.

The Radar operator should check each draft against the current code before
implementation (several drafts name functions that may not exist); that
review happens in the Radar repo.

## Model versions

Model tags are not digest-pinned (Ollama and the OpenAI-compatible server
resolve tags at request time). Digests on the Spark at freeze time
(2026-11-25): `nomic-embed-text:latest` = `0a109f422b47`; the generator
`qwen3.8-27b` is served remotely without a digest. Record `ollama list`
with each baseline run; after any model update, re-run baseline and current
best before comparing new candidates.

## Verification runs

- **Smoke** (`smoke.yaml`, first 5 dev questions, RAGAS off) on the DGX
  Spark: runs end to end; correctness (`bert_score_f1` 0.576), retrieval
  (`hit@k`, `relevant_sentence_recall` 0.914) and latency (mean 1.52 s) are
  reported, faithfulness/abstention/cost correctly marked unavailable. Its
  corpus is only the 5 questions' documents, so its retrieval scores are not
  comparable with full runs.
- **Compare on existing data**: run8 cells (all on the dev questions) fed to
  `compare` — candidate query refinement **on** (`managed-a6b2f4cd80`) vs
  refinement off (`managed-2c9672c978`), both hybrid alpha 0.5:
  `bert_score_f1` −0.056 (CI −0.098..−0.016, primary flagged as fallback
  because RAGAS was off), false refusals +0.063 on the 444 unambiguous
  answerable rows (sign test p < 0.001) → **reject**, consistent with the
  run8 analysis. run8 is a matrix run, so `config_check` is `unverified`.

## Reference runs (#69)

2026-12-22/23 on the DGX Spark. All five runs: framework `d9c1e1f4`, Blueprint
`8409d633` (`feat/hybrid-retrieval`), generator `qwen3.8-27b`, judge
`deepseek-v4-flash`, `nomic-embed-text:latest` = `0a109f422b47`. Both question
set splits passed `verify`; every comparison reports `config_check: ok`.

Run directories (on the Spark, not committed), under `results/Enterprise-RAG/`:

| Run directory | Manifest | Split |
|---|---|---|
| `regression-v1-baseline-r1` | `baseline.yaml` | dev |
| `regression-v1-current-best-r1` | `current-best.yaml` | dev |
| `regression-v1-baseline-r2` | `baseline.yaml` (noise repeat) | dev |
| `regression-v1-baseline-holdout-r1` | `baseline-holdout.yaml` | holdout |
| `regression-v1-current-best-holdout-r1` | `current-best-holdout.yaml` | holdout |

Reports (`report.md`, `comparison.json`) are in
`results/Enterprise-RAG/regression-v1-compare/<name>-min003/` (current
criteria); the directories without the suffix hold the same comparisons under
the former `min_improvement` 0.02.

Current best against baseline (paired means; delta with 95% CI):

| Metric | Dev baseline | Dev current best | Dev delta | Holdout baseline | Holdout current best | Holdout delta |
|---|---|---|---|---|---|---|
| `answer_correctness` | 0.538 | 0.559 | +0.021 (0.001..0.041) | 0.556 | 0.556 | +0.000 (-0.036..0.037) |
| `bert_score_f1` | 0.656 | 0.667 | +0.011 (-0.025..0.046) | 0.601 | 0.688 | +0.087 (0.023..0.155) |
| `faithfulness` | 0.862 | 0.858 | -0.004 (-0.029..0.019) | 0.851 | 0.874 | +0.023 (-0.018..0.066) |
| `hit@1` | 0.446 | 0.515 | +0.070 | 0.505 | 0.576 | +0.071 |
| `hit@5` | 0.791 | 0.896 | +0.104 | 0.880 | 0.902 | +0.022 |
| `hit@10` | 0.874 | 0.954 | +0.080 | 0.929 | 0.973 | +0.043 |
| `ndcg@10` | 0.665 | 0.744 | +0.078 | 0.727 | 0.780 | +0.053 |
| `relevant_sentence_recall` | 0.547 | 0.712 | +0.165 | 0.562 | 0.768 | +0.206 |
| `false_refusal` | 0.286 | 0.250 | -0.036 | 0.339 | 0.267 | -0.072 |
| `abstained` | 0.875 | 0.925 | +0.050 | 0.938 | 0.938 | 0.000 |
| `total_seconds` | 1.42 | 2.50 | +76 % | 1.41 | 2.03 | +44 % |
| `total_tokens` | 3391 | 5534 | +63 % | 3541 | 5685 | +61 % |

Verdicts (the two current-best verdicts are the same under `min_improvement`
0.02 and 0.03):

| Comparison | Verdict | Reason |
|---|---|---|
| current best vs baseline, dev | **reject** | `total_seconds` guardrail |
| current best vs baseline, holdout | **reject** | `total_seconds` guardrail |
| baseline repeat vs baseline, dev | accept at 0.02, **inconclusive** at 0.03 | run-to-run noise |

Reading:

- The retrieval gains hold on holdout; the `answer_correctness` gain of dev
  does not, and on dev it was as large as the run-to-run noise.
- `bert_score_f1` improves clearly on holdout but not on dev. It is not the
  primary metric when RAGAS is scored.
- The latency increase differs between the splits (+76 % vs +44 %); the cause
  was not investigated. Both exceed the guardrail.
- The RAGAS judge sometimes returns invalid JSON, so `answer_correctness` is
  paired on 475 of 500 dev rows and 190 of 200 holdout rows.
- `estimated_cost_usd` was not scored (no pricing configured), so that
  guardrail was skipped.
- Holdout has now been used for `current-best.yaml`.

## Proposed follow-up candidates

From runs 5–9 (see [Enterprise RAG Blueprint Results](enterprise-rag-blueprint-results.md)):
hybrid retrieval vs similarity (`candidate-hybrid.yaml`), query refinement
off, larger chunks (2048/64), top-k 10 vs 12, a reranker, and a different
refusal prompt (false refusal rate ~19 % on answerable questions).

Tracked: the hybrid candidate (#70), token usage for the cost dimension
(#71); reference runs and the holdout run are done (#69). Further
candidates get their own issue when picked up.

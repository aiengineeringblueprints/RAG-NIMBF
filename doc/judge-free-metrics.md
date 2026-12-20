# Judge-Free Metrics

LLM-free answer diagnostics (issue #137, spec #133). They need no critic
model, so they are cheap and repeatable. They complement RAGAS and BERTScore;
they do not replace them. All three families are **off by default**.

| Family | Switch (manifest / env) | Settings | Needs |
|---|---|---|---|
| Copy ceiling | `copy_ceiling_enabled` / `COPY_CEILING_ENABLED` | `copy_ceiling_max_window_sentences` (3) | reference answer |
| Evidence attribution | `evidence_attribution_enabled` / `EVIDENCE_ATTRIBUTION_ENABLED` | `evidence_attribution_threshold` (0.75) | the run's embedder |
| Answerability | `answerability_enabled` / `ANSWERABILITY_ENABLED` | `answerability_sufficiency_threshold` (0.8) | reference answer; `metadata.category` for the per-category split |

```yaml
copy_ceiling_enabled: true
evidence_attribution_enabled: true
answerability_enabled: true
```

The families run next to the custom metrics on every run path (internal and
external adapters) after generation. `custom_metrics_enabled` is the master
switch: with `CUSTOM_METRICS_ENABLED=false` no family runs, whatever its own
switch says. Their scores are stored
with the custom metrics: per sample in `custom_scores`, run means in
`custom_metric_means` (and in MLflow), with `custom_stats` summaries. A value
that does not apply to a sample is left out of the sample, never written as 0.
The stage time is `judge_free_metrics` in `stage_timings`.

## Copy ceiling

How far could a system get by copying the retrieved context?

- Context texts are deduplicated and split into sentences (at `.`, `!`, `?`,
  also before a closing quote or bracket, and at line breaks).
- `copy_ceiling` = the best ROUGE-L F1 between the reference answer and any
  run of 1..`copy_ceiling_max_window_sentences` consecutive sentences of one
  context text. Windows never span two chunks.
- `answer_copy_gap` = ROUGE-L(answer, reference) − `copy_ceiling`. Negative
  means the answer is further from the reference than the best copy.
- Run means also get `copy_ceiling_saturated_share` (share of samples with a
  ceiling above 0.9, where copying alone almost reproduces the reference) and
  `copy_ceiling_answerable` (mean over samples labelled `answerable`).

Edge cases: empty reference gives no score. Empty context gives a ceiling of
0.0. A refusal (`is_refusal_answer`) keeps its ceiling but gets no gap.

Example: the full reference copied into a context sentence gives 1.0. An
unrelated context gives about 0.

## Evidence attribution

How much of the answer is backed by a retrieved sentence?

- Answer spans are the quoted passages (`"…"` or `“…”`) with at least 3
  words. Without such quotes, the spans are the answer sentences with at
  least 3 words.
- A span is *supported* when its cosine similarity to some context sentence
  is at or above `evidence_attribution_threshold`. Equality counts as
  supported.
- `evidence_recall` = supported spans / spans; `unattributed_ratio` = 1 −
  recall.
- `evidence_precision` = supported answer sentences (at least 3 words) /
  checkable answer sentences. `evidence_f1` is the harmonic mean of the two.
- Every unique text of the run is embedded once, in batches of 64, with the
  run's embedding config (`embedding_provider` / `embedding_model`). The
  embedder and threshold are recorded in the run's scorer identity.

Edge cases: refusals, empty answers, answers without checkable spans, empty
context, and runs where the embedder cannot be built get no score. A missing
embedder prints a warning and skips only this family.

Example: an answer with two sentences, one of which is in the context, gives
recall 0.5.

## Answerability

Does the system refuse when, and only when, the context lacks the answer?

- The context is *sufficient* when at least
  `answerability_sufficiency_threshold` of the reference's word tokens occur
  in the (deduplicated) retrieved context. This is the `answer_in_context`
  overlap of the custom metrics, applied to the reference.
- Refusals are detected with `benchmark.answer_match.declines`, the same
  detector as `abstained` / `false_refusal` in the regression compare. An
  empty answer counts as a refusal.
- Per sample, 0/1 indicators whose run means are the rates:
  - `sufficient_context_share`: the context was sufficient.
  - `false_miss_rate`: refused although the context was sufficient (sufficient
    samples only). Lower is better.
  - `abstention_precision`: the context was really insufficient (refused
    samples only).
- Run means are also split by category: `<metric>_answerable`,
  `<metric>_unanswerable`, `<metric>_ambiguous`.

Edge case: a reference without word tokens gives no score.

## Comparing runs

`python -m benchmark.regression compare` and `python -m benchmark.lineage
compare` pair the per-sample scores when both runs recorded them:
`copy_ceiling`, `answer_copy_gap`, `evidence_recall`, `evidence_precision`,
`evidence_f1`, `unattributed_ratio`, `sufficient_context_share`.
`criteria.yaml` may name these as primary metrics or guardrails;
`unattributed_ratio` is lower-is-better. The default criteria do not use
them, and there is no default guardrail.

`false_miss_rate` and `abstention_precision` are rates over samples the run
itself selects (sufficient context, refused answer). A paired comparison on
the samples both runs scored would drop exactly the samples whose behaviour
changed, so they are **not** compared per sample and cannot be criteria. The
regression summary reports them per run in the `judge_free` dimension, which
appears only for runs that recorded judge-free scores. To guard refusals in
a verdict, use `false_refusal` / `abstained`, which are conditioned on fixed
question labels.

The evidence metrics are also missing on refusals, so a candidate that
refuses more is scored on fewer samples. Read them together with the
abstention dimension.

```yaml
guardrails:
  unattributed_ratio: {max_worsening: 0.05}
```

## Limits

- ROUGE-L and token overlap measure wording, not meaning. A correct
  paraphrase can have a low ceiling or look like an insufficient context.
- Cosine thresholds depend on the embedder. Scores from different embedders
  or thresholds are not comparable; the scorer identity makes such runs
  incomparable in lineage compare.
- Each span and context sentence is embedded from its first 8,000
  characters. Longer "sentences" (e.g. unsplit tables or logs) are compared
  on their beginning only.
- Sentence splitting is a regular expression. Abbreviations ("e.g.") can split
  a sentence.
- Sufficiency is lexical. A reference that the context only implies counts as
  insufficient.
- Not in this slice: post-hoc rescoring of finished runs, an optional local
  judge, noise measurement (later slices of spec #133).

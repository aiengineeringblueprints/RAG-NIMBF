# Reranker pilot results (#139, #23)

Date: 2026-12-28

> Superseded verdicts: `compare` now accounts for judge drift
> ([compare judge drift](2026-12-28-compare-judge-drift.md)). All four arms are
> `inconclusive`; the tables below are the values before that change.

## Summary

The four screening rerankers were run against `screening-baseline.yaml` on the
DGX Spark and judged with the RAGAS rescore. Only Qwen3-Reranker-0.6B improves
`answer_correctness` by at least 0.03, also after correcting for judge drift. It
costs about 1.4 s of reranking per question, which the latency guardrail does
not see.

## Changes

- `doc/radar/verdicts.json` (new): one `screen` record for proposal
  `arxiv-2609.38473`, the best arm (Qwen3), `accepted`.
- `doc/blueprint-regression-benchmark.md`: result pointer in "Reranker pilot";
  one verdict per proposal and stage instead of one per arm, because
  `verdicts.json` is keyed by `(proposal_id, stage)`.

## Setup

- Questions: `datasets/blueprint_regression/v1` dev split, 500 samples
  (392 unique questions). Internal adapter, generator `openai:qwen3.8-27b`.
- Pool `retrieval_top_k: 50`, final size 12 chunks; baseline `retrieval_top_k: 12`.
- Judge: `openai:deepseek-v4-flash`, embeddings `nomic-embed-text:latest`.
- Run directories on the Spark (not committed): `results/run-reranker-pilot-*`,
  comparisons in `results/run-reranker-pilot-compare/<arm>/`.
- The rescore was repeated three times for missing scores (the last round for
  MiniLM and mxbai only) until both RAGAS metrics reached the 95 % paired
  coverage threshold.

## Results

Candidate vs screening baseline, as reported by `compare`:

| Arm | `answer_correctness` delta (95 % CI) | `faithfulness` delta | `hit@5` | `false_refusal` | Reranker s/question (p95) | Verdict |
|---|---|---|---|---|---|---|
| baseline | 0.282 (absolute) | 0.457 (absolute) | 0.830 | 0.599 | none | control |
| MiniLM-L6-v2 | +0.009 (-0.012..0.032) | -0.010 | 0.846 | 0.601 | 0.09 (0.11) | inconclusive |
| bge-reranker-v2-m3 | +0.021 (0.000..0.042) | +0.026 | 0.852 | 0.588 | 1.28 (1.84) | inconclusive |
| Qwen3-Reranker-0.6B | +0.045 (0.025..0.066) | +0.118 | 0.883 | 0.520 | 1.37 (1.86) | accept |
| mxbai-rerank-large-v2 | +0.032 (0.017..0.048) | +0.068 | 0.837 | 0.583 | 1.71 (2.27) | accept (see below) |

### Judge drift

A sample whose answer is word for word the same in both runs has a true
`answer_correctness` delta of zero. The judge nevertheless scored these
candidate answers higher in the arms that were judged later in the day:

| Arm | Judged on 2026-12-27 | Identical answers | Mean delta on them |
|---|---|---|---|
| MiniLM | 16:24-17:27 | 300 | -0.004 |
| bge | 17:27-18:28 | 302 | +0.018 |
| Qwen3 | 18:28-19:30 | 281 | +0.020 |
| mxbai | 19:30-20:26 | 430 | +0.026 |

The baseline was judged 15:16-16:25. Setting the delta of identical answers to
zero (cluster bootstrap by question, 4000 resamples, seed 0, computed outside
`compare`) gives:

| Arm | Corrected delta (95 % CI) |
|---|---|
| MiniLM | +0.012 (-0.008..0.032) |
| bge | +0.010 (-0.008..0.029) |
| Qwen3 | +0.034 (0.016..0.053) |
| mxbai | +0.010 (-0.000..0.021) |

- The mxbai `accept` is an artifact of the drift: its 12 contexts overlap the
  baseline's by 88 % and most answers are unchanged. It is not recorded as a
  verdict.
- Qwen3 stays above `min_improvement` 0.03, with less margin than the recorded
  +0.045. The record in `verdicts.json` holds the uncorrected `compare` values.

## Behaviour changes and migration

None. No code, manifest or criteria change.

## Verification

- All five runs and all `compare` calls exited 0, `config_check: ok`.
- `verdict` validated the record against
  `benchmark/regression/verdict.schema.json`.

## Follow-ups

- **Go/no-go for #23 and #141 is open.** `total_seconds` excludes reranking, so
  the 25 % latency guardrail passes. With reranking, Qwen3 goes from about 0.40 s
  to about 1.8 s per question. The Spark GPU is shared, so the seconds are a
  rough figure.
- `compare` should not let judge drift decide a verdict, for example by judging
  identical answers once and reusing the score.
- The internal baseline is much weaker than the Blueprint reference
  (`answer_correctness` 0.28 vs 0.54), so the gain may not transfer (#141).
- mxbai changes few contexts. Its loading was not checked against the publisher's
  reference implementation.

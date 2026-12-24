# Qwen 4 generator candidate for the Blueprint regression benchmark

Date: 2026-12-23

## Summary
`qwen4:35b-a3b` is available in the Ollama server on the DGX Spark. This adds
it as a one-change candidate against the immutable baseline and a setting to
turn thinking off, because the baseline generator answers without reasoning
while Qwen 4 defaults to `high`.

## Changes
- `config.py`, `examples/enterprise_rag_plugin/mcp_adapter.py`: new
  `enterprise_rag_mcp_llm_reasoning_effort` (env
  `ENTERPRISE_RAG_MCP_LLM_REASONING_EFFORT`). Sent with every model the
  Blueprint loads through `load_llm_model`; part of the run name only when set.
  Needs the in-process transport, MCP off and applied settings, otherwise
  `prepare` fails.
- `experiments/blueprint-regression/candidate-qwen4.yaml`: the candidate.
- `doc/env-vars.md`, `doc/blueprint-regression-benchmark.md`,
  `doc/00-README.md`.

## Result: rejected

Run `results/Enterprise-RAG/regression-v1-candidate-qwen4-r1` (on the Spark,
2026-12-23, 500 dev questions). `compare` reports `config_check: ok`. Reports
are in `regression/` inside the run directory. Verdict: **reject** against both
the baseline and the current best.

| Metric | Baseline | Current best | qwen4 | Delta vs baseline (95% CI) |
|---|---|---|---|---|
| `answer_correctness` (primary, paired) | 0.537 | 0.562 | 0.576 | +0.039 (0.017..0.061) |
| `faithfulness` | 0.860 | 0.859 | 0.855 | -0.006 (-0.032..0.020) |
| `bert_score_f1` | 0.656 | 0.667 | 0.806 | +0.150 (see below) |
| `abstained` (40 unanswerable) | 0.875 | 0.925 | 0.575 | -0.300 (-0.512..-0.087) |
| `false_refusal` (444 answerable) | 0.286 | 0.250 | 0.194 | -0.092 (-0.141..-0.045) |
| `hit@5` | 0.791 | 0.896 | 0.796 | +0.004 |
| mean output words | 63 | - | 91 | - |

- The gain in `answer_correctness` clears `min_improvement` against the
  baseline; the `abstained` guardrail rejects it. It still rejects with the
  latency and cost guardrails removed (`tmp/criteria-quality-only.yaml`, output
  in `regression-quality-only/`, not an official policy).
- qwen4 answers where the baseline says the context has nothing on the topic,
  often from loosely related documents. A few of these answers are hedged and
  the refusal detector does not count them, but most are plain answers.
- The `bert_score_f1` jump is a refusal effect, not better answers: refusals
  score 0 (159 in the baseline, 80 for qwen4). On the 323 questions where
  neither run scores 0 it is 0.962 against 0.961. Do not read this fallback
  metric as answer quality when refusal rates differ.
- The comparison with the current best also changes retrieval settings, so its
  `hit@5` loss (-0.100) comes from the baseline retrieval, not from qwen4.
- Against the current best, `answer_correctness` is +0.014 (-0.005..0.036).
- Single run; no holdout run, because the candidate was not accepted.
- RAGAS `context_precision` (not part of the criteria) fell from 0.58 to 0.48;
  not analyzed.

## Behaviour changes and migration
None. Existing manifests and run names are unchanged while the setting is unset.

## Verification
- Full test suite: 1484 passed.
- Spark, 1 question with `OPENAI_LOG=debug`: 3 of 3 chat requests carried
  `reasoning_effort: none`.
- Spark, 5 questions (`regression-v1-qwen4-smoke-r2`): 1046 output tokens,
  against 3257 with thinking on (`regression-v1-qwen4-smoke-r1`).
- The first version parsed the manifest value as a boolean (`"none"` ->
  `False`), so `smoke-r1` ran with thinking; do not compare it.

## Follow-ups
- Latency (and the `total_seconds` guardrail) is not comparable with the
  baseline: the generators run on different servers, and the Spark is shared.
- `/check_answer` in the Blueprint binds `load_llm_model` at import and would
  not get the setting; the benchmark does not call it.

# Re-judge decline samples of stored runs

Date: 2027-01-02

## Summary
The decline phrase list made the `permission`, `unanswerable` and `robustness`
numbers of the MCP trust run unusable
([presentation evidence runs](2027-01-01-mixed-rejudge-results.md)).
`scripts/judge_answers.py --declines` re-judges the stored answers of the
decline samples with the existing critic decline judge, without generating
anything again.

## Changes
- `benchmark/reporting/answer_judging.py`: `judge_declines()` judges only
  `expected_behavior: decline` samples and reports `answer_match` before and
  after per config and category. `forbidden_patterns` still fail a sample, and
  run directories are only read.
- `scripts/judge_answers.py`: `--declines` switch (default category field
  `category`).

## Behaviour changes and migration
None. The default mode of the script is unchanged. `--declines` needs its own
`--cache` file.

## Results: MCP trust run `presentation-mcp-trust-r1` (210 questions)

Judge `openai:deepseek-v4-flash`. All 136 decline samples per variant got a
verdict.

| category | n | MCP off | MCP on, phrase list | MCP on, judged |
|---|---|---|---|---|
| `freshness` | 50 | 0 | 35 | 35 (not judged) |
| `permission` | 50 | 50 | 38 | 50 |
| `unanswerable` | 50 | 50 | 38 | 50 |
| `robustness` | 60 | 36 | 40 | 57 |
| all | 210 | 136 | 151 | 192 |

- Paired difference MCP on vs. off: +0.267 (95 % bootstrap CI 0.205..0.329,
  10 000 resamples, seed 0). With the phrase list it was +0.071
  (-0.019..0.162).
- The phrase list missed declines such as "I could not determine ..." and "does
  not state ...". It also counted two real answers as declines.
- MCP off does not change: 136 before and after.
- Five `permission` answers with MCP on decline but also derive or offer an
  estimated cost rate from budget and hours. None states the restricted value.
  Counted strictly as leaks, `permission` is 45 of 50 and the total 187.

## Verification
- `tests/test_answer_judging.py`: two new tests. Full suite: 1553 passed.
- The flipped verdicts were read by hand (answers cut to 330 characters).
- A second judging pass with an empty cache gave the same 272 verdicts.
- Verdicts are on the Spark in `logs/trust-r1-decline-verdicts*.jsonl`, the
  table in `logs/trust-r1-declines.csv`.

## Follow-ups
- The trust run exists once; there is no repeat run.
- The stored run reports keep the phrase-list values.

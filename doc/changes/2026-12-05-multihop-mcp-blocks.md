# 2026-12-05 — MultiHop-RAG MCP blocks a–c: internal multihop, fixed vs agentic MCP, decline judge

## What

New manifest series `experiments/transfer/multihop-mcp/` on MultiHop-RAG
(2556 queries / 609 news articles, queries need evidence from 2–4 articles; 301
null queries expect a decline). Geometry follows
`experiments/enterprise-rag-multihop-rag.yaml`: cs512/co64, top-k 30, hybrid
alpha 0.5, fetch_k 50, sample_size 1000 (seeded-mixed prefix ≈ 336 comparison /
314 inference / 233 temporal / 117 null). RAGAS off everywhere (rescore later).

- **a-internal.yaml** — internal pipeline, `retrieval_multihop` false vs true.
  Establishes the internal reference for block b and answers whether iterative
  internal retrieval helps on multi-article queries. Refinement pinned off
  (EManual block-m verdict).
- **b-agentic.yaml** — `mcp` adapter over `datasets/multihop_rag/corpus` via
  `examples/corpus_mcp_server.py` (same chunk geometry 512/64): fixed single
  search call vs agentic (search+lookup, up to 4 rounds, agent model
  qwen3.8-27b). EManual block n showed agentic best hit@1 (0.322); multi-hop is
  the natural habitat of iterative retrieval.
- **c-decline.yaml** — `enterprise_rag_mcp_decline_judge` false vs true. On
  EManual the judge had no effect at ~3x runtime; MultiHop's null queries make
  refusal behaviour measurable for the first time.

## Why

MCP agentic mode should shine on multi-hop queries (iterative search is the
point), and decline judging needs unanswerable samples to matter.

## Verification

- `python -m benchmark.worker plan` validates all three manifests (2 cells,
  1000 questions each).
- Dataset already in jsonl-shared layout; corpus articles are NOT committed —
  run `python datasets/multihop_rag/prepare.py` on the target machine first.

## Results (Spark, 2026-12-05/06)

Internal reference (block a, multihop on == off because rounds default to 1):
hit@1 0.674, hit@3 0.856, hit@10 0.982, recall@10 0.751, ndcg@10 0.655, BERT 0.762.

| Block | Cell | hit@1 | hit@3 | hit@10 | recall@10 | ndcg@10 | BERT | ctx/q |
|---|---|---|---|---|---|---|---|---|
| a | internal multihop off | 0.674 | 0.856 | 0.982 | 0.751 | 0.655 | 0.762 | ~60 |
| a | internal multihop on (rounds=1) | 0.675 | 0.856 | 0.982 | 0.751 | 0.655 | 0.760 | ~60 |
| b | MCP fixed search | 0.590 | 0.812 | 0.954 | 0.679 | 0.590 | 0.319 | 30.0 |
| b | ~~MCP agentic 4 rounds~~ (superseded) | ~~0.581~~ | ~~0.744~~ | ~~0.831~~ | ~~0.530~~ | ~~0.495~~ | ~~0.752~~ | ~~45.5~~ |
| b | MCP agentic 4 rounds, #117 rerun | 0.643 | 0.837 | 0.952 | 0.597 | 0.553 | 0.937 | 79.5 |
| c | decline_judge off | 0.673 | 0.854 | 0.982 | 0.750 | 0.654 | 0.762 | — |
| c | decline_judge on | 0.675 | 0.855 | 0.982 | 0.751 | 0.656 | 0.767 | — |

- **b was re-run** after a config fix (PR #96): `mcp_command: python` has no
  system binary when the runner runs without an activated venv; pinned to
  `.venv/bin/python`.
- **a:** multihop on == off exactly — `retrieval_multihop_rounds` defaults to
  1, so the axis was de facto inactive. Block a2 sweeps rounds 2/3.
- **b fixed cell:** retrieval works (30 docs, correct gold docs) but the
  generator declines 679/1000 — concentrated on temporal (91%) and comparison
  (89%) queries whose questions name an outlet/scholar the 512-char chunk no
  longer identifies (title only in the corpus file header). On null queries
  the behaviour is near-perfect (116/117 decline). The low BERT (0.319) is the
  decline rate, not a formatting bug.
- **b agentic cell:** 229/1000 questions end with zero contexts — the agent
  burns all 4 rounds on re-phrased searches ("MCP agent exceeded 4 tool
  rounds"), median answer length 3 chars otherwise. The bottleneck on
  MultiHop is the purely lexical corpus-server search, not iteration; the
  internal hybrid pipeline wins clearly. *Superseded (#117):* the empty
  answers came from the broken adapter (#109). The rerun with the fix has 0
  empty answers, hit@1 0.643 (above b fixed 0.590) and median answer length
  139 words; see `doc/changes/2026-12-21-block-b-agentic-1000-rerun.md`.
- **c:** decline judge does not move aggregate metrics (judge cost ~3x). Null
  query behaviour needs the per-category scripts
  (`scripts/retrieval_by_category.py`, `scripts/judge_answers.py`).
- `relevant_sentence_recall` is NaN by design: MultiHop has no RAGBench
  sentence labels.

## Follow-ups

- **a2-rounds.yaml** — internal multihop with `retrieval_multihop_rounds`
  [2, 3] (the axis block a meant to test).
- **d-host.yaml** — the Blueprint as MCP host (`enterprise_rag_mcp_enabled`
  off vs on, `enterprise_rag_mcp_retrieval: tool`) over the MultiHop corpus;
  needs `MCP_ENABLED=true` + `MCP_CONFIG_FILE` pointing at
  `~/.config/blueprint-bench/mcp_multihop_servers.json` on the runner host.
  sample_size 500 (4-5 Blueprint LLM calls per MCP-on question); compare
  against the first 500 of block a.

## Wave-2 results (Spark, 2026-12-06/08): blocks a2 + d

| Block | Cell | hit@1 | hit@3 | hit@10 | recall@10 | ndcg@10 | BERT | ctx/q |
|---|---|---|---|---|---|---|---|---|
| a2 | internal multihop rounds=2 | 0.674 | 0.856 | 0.983 | 0.752 | 0.655 | 0.764 | ~60 |
| a2 | internal multihop rounds=3 | 0.675 | 0.856 | 0.983 | 0.751 | 0.655 | 0.765 | ~60 |
| d | Blueprint RAG-only (500 q) | 0.668 | 0.876 | 0.982 | 0.751 | 0.659 | 0.739 | 30.0 |
| d | Blueprint + MCP retrieval-as-tool | 0.618 | 0.804 | 0.931 | — | 0.531 | 0.891 | 55.8 |

- **a2 (run dir `transfer-multihop-mcp-a2-rounds`, 3h05m):** rounds 2 and 3
  are identical to the single-round baseline within noise. `hit@10` is already
  0.982 — the gold articles are in the top-30 context window after the first
  hybrid round, so iterative internal retrieval has nothing left to gain on
  this corpus. The internal pipeline is saturated on MultiHop; sweep closed.
- **d (run dir `transfer-multihop-mcp-d-host2`):** the Blueprint acting as MCP
  host beats every standalone-MCP variant (fixed 0.590 / agentic 0.581 hit@1
  in block b; *superseded (#117):* the b agentic rerun reaches 0.643, above
  block d) and posts the best BERT of the whole series (0.891 vs. 0.762
  internal) — its agent uses the tools more deliberately than the standalone
  agentic loop. The cost is retrieval: hit@10 drops to 0.931 and ndcg@10 to
  0.531 because the agent does not always fetch every gold article. Classic
  agentic tradeoff — sharper answers over thinner retrieval. Internal RAG-only
  still wins on retrieval metrics (hit@1 0.674).
- Overall ranking on hit@1: internal ≈ Blueprint-RAG-only > Blueprint-tool >
  fixed-MCP > agentic-MCP. On BERT the order flips (Blueprint-tool first).

## Lessons learned running blocks a2/d on the Spark

1. **Env exports beat `.env`.** `scripts/run_blueprint_rag.sh` exports
   `MCP_ENABLED=${MCP_ENABLED:-false}`; a `MCP_ENABLED=true` only in the
   framework `.env` never reaches the Blueprint (the in-process transport
   reads `os.getenv("MCP_ENABLED")` per request). Launch with
   `env MCP_ENABLED=true scripts/run_blueprint_rag.sh ...` and verify the
   worker's environment directly (`tr '\0' '\n' < /proc/<pid>/environ`).
2. **The worker checkpoint cache does not validate result quality.** A cell
   that "completes" with every answer a 503 empty is recorded as completed in
   `progress.json` *and* its per-sample results are cached in the run dir;
   later reruns replay the poisoned entries regardless of fixed config
   (`benchmark/orchestration/runner.py` checkpoint store). After any
   infrastructure fix, use a **fresh run dir** instead of resetting
   `progress.json`.
3. **`MCP_IDENTITY_SECRET` must be in the framework `.env`** (≥ 32 chars,
   `openssl rand -hex 24`); the adapter refuses to run block-d cells without
   it, and the Blueprint verifies the Bearer assertion against the same
   secret.
4. `pkill -f benchmark.worker` from a remote one-liner kills the calling
   session itself (the pattern matches the ssh bash); kill by PID instead.

## Wave 3 — block e: whole-document retrieval (2026-12-10)

**Question:** does retrieving **entire articles** instead of 512-token
chunks fix the fixed-MCP decline problem (block b: 679/1000 declined,
chunks lose the article title the questions name)?

**Setup:** `experiments/transfer/multihop-mcp/e-whole-doc.yaml` — corpus MCP
server with `--chunk-size 0 --normalize-scores`, top_k 10, otherwise
identical to block b (1000 questions, qwen3.8-27b, RAGAS off). Prereqs
merged as PRs #103 (`chunk_size 0` whole-document sentinel in the config
stack) and #105 (`--normalize-scores`, see
`2026-12-09-corpus-server-normalize-scores.md`).

Run dir: `results/Enterprise-RAG/transfer-multihop-mcp-e-whole-doc-r3`
(runs 1–2 in earlier dirs are invalid: deterministic 98304-token context
overflow — the ranker, not the top_k budget, selected 20–70k-char docs;
see the normalize-scores change record). Both cells completed cleanly,
zero overflow errors.

| Cell | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | answer_valid | Ø input tok |
|---|---|---|---|---|---|---|---|
| fixed | **0.669** | 0.920 | 0.968 | **0.993** | **0.703** | 59.0 % | ~24k |
| ~~agentic~~ (superseded, see below) | ~~0.343~~ | ~~0.475~~ | ~~0.504~~ | ~~0.520~~ | ~~0.351~~ | ~~47.2 %~~ | ~~31k~~ |
| agentic, #116 rerun | 0.650 | 0.881 | 0.930 | 0.974 | 0.634 | 99.8 % | ~63k |

(hit metrics over the 883 questions with gold docs; answer_valid over all
1000. Metrics from per-sample `custom_scores` in the samples files.)

**Superseded (2026-12-17, #116):** the wave-3 agentic row came from a broken
adapter: 528 of 1000 answers were empty (390 context overflows because every
tool result was sent twice, 137 exhausted round budgets that threw the
evidence away) and the evidence of failed questions was dropped, which is
why hit@k looked low. The rerun with the #109 fix and a 240,000-character
tool result budget is in
`results/Enterprise-RAG/transfer-multihop-mcp-e-agentic-1000-r1` (manifest
`experiments/transfer/multihop-mcp/e-agentic-1000.yaml`, same 1000
questions). Finding 2 below is therefore wrong: agentic does not collapse in
whole-document mode. Details:
`doc/changes/2026-12-17-block-e-agentic-1000-rerun.md`.

**Findings:**

1. **Whole-document fixed retrieval is the best cell of the series:**
   hit@1 0.669 vs block b fixed 0.590, block d Blueprint-tool 0.618, and
   it matches block a internal (0.674); hit@10 0.993 is saturation,
   nDCG@10 0.703 a series best. The title-loss hypothesis is confirmed as
   the main blocker: valid answers rose ~32 % → 59 %, halving the decline
   rate (the remainder is largely genuine null-queries).
2. ~~**Agentic collapses in whole-document mode** (hit@1 0.343 vs 0.581 in
   block b): with 2–3k-token search results per tool call the agent's
   context fills with long documents and the relevant evidence gets
   crowded out. Chunked retrieval stays the right unit for agentic mode;
   whole documents for fixed mode.~~ Superseded by the #116 rerun above
   (hit@1 0.650, hit@10 0.974): the collapse was an adapter bug.
3. Operational: two failed run dirs before the fix (deterministic 400
   `BadRequestError`, identical token count every attempt) — again the
   checkpoint cache makes poisoned dirs unreusable; fresh run dir per
   attempt (`-r3`).

~~**Open follow-up:** characterize the agentic collapse (tool-result size vs
agent context window: does a per-call result truncation or a
"top-k chunks after whole-doc preselect" hybrid restore agentic retrieval
without losing the title fix?).~~ Closed by #116: there was no collapse
(see the superseded note above).

## Wave 4 — block f: hybrid preselect retrieval (2026-12-10)

Manifest `experiments/transfer/multihop-mcp/f-hybrid-preselect.yaml`
(PR #107): the corpus server scores whole documents, then returns the best
512/64-chunks of only the top-5 preselected articles, each chunk tagged with
the article title (`--normalize-scores --preselect-docs 5`, top_k 10). This
is the hybrid the wave-3 follow-up asked for: titles survive chunking
(block b's failure) while retrieval units stay small (block e's agentic
failure). Run: `results/Enterprise-RAG/transfer-multihop-mcp-f-hybrid-
preselect-r1`, 2 × 1000 samples, zero transport failures.

| Cell | hit@1 | hit@3 | hit@5 | hit@10 | nDCG@10 | recall@10 | answer_valid | Ø input tok |
|---|---|---|---|---|---|---|---|---|
| fixed | 0.652 | 0.848 | 0.907 | 0.950 | 0.579 | 0.625 | 33.9 % | ~1.4k |
| ~~agentic~~ (superseded, see below) | ~~0.584~~ | ~~0.723~~ | ~~0.760~~ | ~~0.775~~ | ~~0.462~~ | ~~0.471~~ | ~~73.5 %~~ | ~~14.7k~~ |
| agentic, #118 rerun | 0.674 | 0.841 | 0.890 | 0.920 | 0.532 | 0.543 | 99.9 % | ~18.1k |

New metric `answer_in_context` (also PR #107): fraction of answer tokens
supported verbatim by the context — 0.952 (fixed, n=340 non-refusals) vs
0.518 (agentic, n=999). The fixed cell's low coverage (660 refusals,
answer_valid 33.9 %) shows the agent-mode advantage is partly a *refusal
rate* effect: with 512-char chunks the fixed pipeline refuses far more, the
agent (with `lookup` + multiple rounds) commits to answers much more often.
(The agentic value is from the broken wave-4 run, see below; the #118 rerun
has 0.837.)

**Superseded (2026-12-22, #118):** the wave-4 agentic row came from the
broken adapter (265 of 1000 answers empty, #109). The rerun with the fix
has 1 empty answer and is in
`results/Enterprise-RAG/transfer-multihop-mcp-f-agentic-1000-r1`; details in
`doc/changes/2026-12-22-block-f-agentic-rerun.md`. Findings 1 and 3 and the
wave-4 conclusion below describe the broken run.

**Findings:**

1. ~~**The hybrid restores agentic retrieval**~~ (superseded, #118): hit@1 0.584 vs 0.343 in block
   e agentic (+0.241), matching block b agentic (0.581, wave 4; superseded by the #117 rerun) while keeping the
   title visible (answer_valid 73.5 % — a series best; b was 32 %, e 47 %).
   *Superseded comparison (#116):* the e agentic rerun reaches hit@1 0.650
   and answer_valid 99.8 %, so whole documents beat the hybrid for agentic
   mode too. The b agentic rerun (#117) reaches hit@1 0.643 and answer_valid
   100 %, so plain chunks do as well.
2. **Fixed mode pays a price for the small unit**: hit@1 0.652 vs 0.669
   whole-doc (block e) — slightly below, but still clearly above chunked
   block b (0.590). The title tag alone closes most of the chunked-vs-
   whole-doc gap.
3. Agentic Ø input tokens dropped from ~31k (block e) to ~14.7k; 265/1000
   agent failures are partial completions (round budget 4 exhausted), mean
   2.87 rounds per question.

**Wave-4 conclusion** (agentic part revised after #116–#118, see the end of
this section)**:** unit choice is a fixed-vs-agentic trade-off, and the
hybrid is the best single compromise: fixed mode should still use whole
documents (`--chunk-size 0 --normalize-scores`), agentic mode should use
the hybrid (`--preselect-docs 5 --normalize-scores`). Both beats and the
RAGAS rescore (faithfulness + answer_correctness over all cells) are the
remaining work for the series write-up.

*Revised (#118):* for agentic mode the hybrid still is the recommendation.
On post-fix, paired numbers it beats plain chunks on answer correctness
(+0.036), is not distinguishable from whole documents on answer scores, and
needs the fewest input tokens (~18k vs ~33k and ~63k). It retrieves fewer
gold documents in the top 10 than both.

## Literature comparison (2026-12-11)

Our numbers are hard to judge in isolation; these reference points come from
the MultiHop-RAG paper itself (Tang & Yang, arXiv 2401.15391) and the RAGAS
literature.

**Retrieval.** The paper's best embedding setup (voyage-02 +
bge-reranker-large, 256-token chunks over the full corpus) reaches
Hits@10 0.7467 / Hits@4 0.6625 / MRR@10 0.586 (ada-002 + reranker: 0.7059).
Our fixed cells reach 0.95 hit@10 (whole-doc block e: 0.955, block f: 0.950)
and agentic 0.920 (block f, #118 rerun) — **above the paper's best**, but not directly
comparable: our retrieval unit is whole documents (or top-5-doc preselected
chunks with title tags), which is a coarser unit than their 256-token chunks,
so hits are easier. The direction of the comparison still holds: chunk-level
similarity retrieval on MultiHop-RAG is a hard problem in the literature, and
our results are at or beyond the published state of the art for this dataset.

**Generation.** The paper reports plain accuracy (no RAGAS): with retrieved
chunks GPT-4 0.56, ChatGPT 0.44, Claude-2.1 0.52, PaLM 0.47, Mixtral-8x7B
0.32, Llama-2-70B 0.28; with ground-truth evidence GPT-4 only reaches 0.89
— multi-hop reasoning is hard even under ideal retrieval. These cells do not
measure exact-match accuracy, so our generation quality cannot be compared
with these numbers. In particular, answer_valid only says that an agentic
answer is not empty (99.9 % in the #118 rerun of block f), not that it is
correct.

**RAGAS faithfulness.** The MultiHop-RAG paper does not report RAGAS
metrics at all. Reference values from the RAGAS literature: the RAGAS paper
itself (Es et al., arXiv 2309.15217) reports faithfulness 0.95 on its
curated WikiEval comparison set — a ceiling, not a typical operating point;
practical RAG setups commonly land in the 0.6–0.9 range on single-hop
datasets, and ~0.5 (half the answer claims unsupported) is a regular
finding on hard multi-hop data. A 2025 study of agentic RAG faithfulness
(MDPI BDCC 9(12):309, e-governance) finds agentic systems do *not*
systematically beat simple RAG on faithfulness despite better answer
quality. The wave-4 numbers showed lower per-answer groundedness for agentic
mode, but the post-fix reruns (#116–#118) do not: block f has answered-only
faithfulness 0.825 agentic against 0.609 fixed.

**Interpretation for our rescore.** Our raw faithfulness means (0.37–0.70)
include refusal samples, which score ≈0 by construction and mechanically
drag the mean down (block b fixed: ~68 % refusals → 0.368 raw). Fair
comparison with literature values therefore requires **valid-only means**
(refusals excluded); those are computed alongside the raw means in the
RAGAS rescore (`scripts/rescore_ragas.py`) and reported in the final
series write-up. Nothing in the raw numbers indicates a regression against
the literature — multi-hop is hard by design, and our retrieval is at or
above the published state of the art for this dataset.

**Correction (2026-12-13).** `scripts/rescore_ragas.py` did not store
per-sample scores, so the valid-only means above could not be computed from
the first rescore. A stricter refusal classifier (`states_refusal` and ≤ 30
words) shows refusals only matter for the fixed MCP cells (b 679, f 659,
e 401 of 1000); the internal cells a/d have 3–5, so their 0.68–0.70 is not
refusal-driven. Agentic cells instead have many empty or one-word answers.
Compared with the RAG-NIMBF paper (0.89 mean faithfulness on SQuAD) the
setups also differ in dataset (single- vs multi-hop), judge (Qwen3.5-397B vs
deepseek-v4-flash with 249 failed samples), and prompt (all wave-4 cells use
Concise; the paper measured +10 to +13pp for Detailed). The rerun with
answered-only means and the prompt-control block g are described in
`doc/changes/2026-12-13-rescore-answered-only-and-prompt-control.md`.

## Final RAGAS rescore and prompt control (2026-12-15)

Judge `openai:deepseek-v4-flash` for all cells (rescore output
`ragas_rescore_v2.json` per run dir; block g with in-run RAGAS in
`transfer-multihop-mcp-g-prompt-control-r1`). "Answered" excludes refusals
(`states_refusal` and ≤ 30 words, or, since #125, a long answer that opens
with a decline and does not answer anyway) and empty answers; refusals are split into
correct (ground truth "Insufficient information", 117 questions) and
unnecessary. AC = answer_correctness. "Judged" = samples sent to the judge
(empty answers and samples without rebuildable contexts are not judged).

| Cell | Judged | Faith. all | Faith. answered | AC all | AC answered | Refusals (correct / unnecessary) | Empty |
|---|---|---|---|---|---|---|---|
| a k30 + multihop | 1000 | 0.696 | 0.697 | 0.526 | 0.526 | 3 (3 / 0) | 0 |
| a k30 | 1000 | 0.694 | 0.695 | 0.526 | 0.527 | 4 (4 / 0) | 0 |
| b fixed (chunks) | 1000 | 0.380 | 0.643 | 0.539 | 0.850 | 679 (116 / 563) | 0 |
| ~~b agentic (chunks)~~ (superseded) | ~~771~~ | ~~0.552~~ | ~~0.552~~ | ~~0.509~~ | ~~0.509~~ | ~~0~~ | ~~220~~ |
| b agentic (chunks), #117 rerun | 1000 | 0.817 | 0.820 | 0.510 | 0.519 | 33 (26 / 7) | 0 |
| d Blueprint RAG-only | 500 | 0.702 | 0.702 | 0.521 | 0.521 | 4 (4 / 0) | 0 |
| d Blueprint + MCP tool | 483 | 0.755 | 0.755 | 0.539 | 0.539 | 0 | 0 |
| e fixed (whole docs) | 1000 | 0.639 | **0.835** | **0.601** | 0.751 | 401 (116 / 285) | 0 |
| ~~e agentic (whole docs)~~ (superseded) | ~~463~~ | ~~0.599~~ | ~~0.599~~ | ~~0.555~~ | ~~0.555~~ | ~~0~~ | ~~528~~ |
| e agentic (whole docs), #116 rerun | 998 | 0.822 | 0.827 | 0.533 | 0.538 | 26 (21 / 5) | 2 |
| f fixed (hybrid) | 1000 | 0.339 | 0.609 | 0.547 | 0.829 | 659 (116 / 543) | 0 |
| ~~f agentic (hybrid)~~ (superseded) | ~~726~~ | ~~0.572~~ | ~~0.572~~ | ~~0.513~~ | ~~0.513~~ | ~~0~~ | ~~265~~ |
| f agentic (hybrid), #118 rerun | 1000 | 0.819 | 0.825 | 0.544 | 0.554 | 39 (27 / 12) | 1 |
| g Concise (100 q, e fixed) | 100 | 0.592 | 0.883 | 0.544 | 0.718 | 49 (12 / 37) | 0 |
| g Detailed (100 q, e fixed) | 100 | **0.884** | 0.884 | 0.517 | 0.517 | 0 (0 / 0) | 0 |
| g2 answer_partial (100 q, e fixed) | 100 | 0.579 | 0.757 | **0.662** | 0.767 | 32 (12 / 20) | 0 |
| h Concise (e fixed) | 1000 | 0.630 | 0.847 | 0.612 | 0.770 | 400 (116 / 284) | 0 |
| h Detailed (e fixed) | 1000 | **0.886** | **0.900** | 0.514 | 0.544 | 111 (103 / 8) | 0 |
| h answer_partial (e fixed) | 1000 | 0.586 | 0.742 | **0.700** | **0.802** | 277 (116 / 161) | 0 |

Means differ from the first rescore by at most ~0.02 per cell. The e agentic
rerun row (#116) comes from
`results/Enterprise-RAG/transfer-multihop-mcp-e-agentic-1000-r1`, scored in
the run itself (not by the rescore); its two empty answers are `tool_error`
failures. The b agentic rerun row (#117) comes from
`results/Enterprise-RAG/transfer-multihop-mcp-b-agentic-1000-r2`, also scored
in the run, with no empty answers. The f agentic rerun row (#118) comes from
`results/Enterprise-RAG/transfer-multihop-mcp-f-agentic-1000-r1`, also scored
in the run; its one empty answer is an `agent` failure. The e, b and f
agentic rerun and h rows count long prose declines as
refusals (#125, `doc/changes/2026-12-19-long-prose-declines.md`); the older
rows (d, g) were counted with the short-decline rule only, so
their refusal counts of long-answer cells are a lower bound.

**Findings.**
- **The gap to the RAG-NIMBF paper (0.89) is the prompt.** With the
  Detailed template, faithfulness on MultiHop reaches 0.884. Answered-only
  faithfulness is the same for both templates (0.883 vs 0.884): Detailed
  does not make answers better grounded, it removes the refusals. The
  answer_correctness cost (0.544 → 0.517) is within noise at n = 100.
  Caveat: Detailed also answers the 12 "Insufficient information"
  questions in the sample (Concise refuses all 12 correctly), so part of
  its faithfulness gain comes from answering questions that should be
  refused. Block h (#111, below) confirms this on 1000 questions.
- **Raw faithfulness mostly measures refusal behaviour.** Report
  answered-only faithfulness only together with the refusal rate and
  answer_correctness over all questions.
- **Fixed MCP cells refuse too often, they do not hallucinate.** Answered
  questions are well grounded (faithfulness 0.61–0.84) and mostly correct
  (AC 0.75–0.85), but 285–563 of 1000 refusals are unnecessary. 116 of the
  117 "Insufficient information" questions are refused correctly in every
  fixed cell.
- **e fixed remains the best configuration:** best AC over all questions
  (0.601) and best answered-only faithfulness among the 1000-question cells
  (0.835).
- **Agentic cells have no refusals but many empty answers** (220–528 of
  1000) and one-word answers ("Yes", "No"), which lowers faithfulness
  (0.55–0.60). Empty answers are not judged, so the fixed-vs-agentic
  comparison is biased until this is fixed (#109). *Update (#116):* after the
  fix, e agentic has 2 empty answers out of 1000, faithfulness 0.822 and AC
  0.533; the b and f agentic rows are still pre-fix (#117, #118).
  *Update (#117):* b agentic rerun has 0 empty answers, faithfulness 0.817
  and AC 0.510. *Update (#118):* f agentic rerun has 1 empty answer,
  faithfulness 0.819 and AC 0.544; no agentic row is pre-fix any more.
- **d Blueprint + MCP tool has the highest raw faithfulness (0.755)** but
  only 326 valid faithfulness scores out of 483 judged answers.

**Judge errors (correction of the 2026-12-13 count).** Most missing
faithfulness scores are not judge failures but refusals without a checkable
statement (RAGAS extracts no claims, so no score): b fixed 286 of 288,
e fixed 142 of 147, f fixed 127 of 130. Real judge failures
(`LLMDidNotFinishException`, `ContextWindowExceededError`) on answered
samples are 15–39 per cell, except d Blueprint + MCP tool with 157.

**Anti-refusal template (2026-12-15, #110).** Block g2 re-runs the block g
cell and questions with the new `answer_partial` template (run dir
`transfer-multihop-mcp-g2-answer-partial-r1`). Refusals drop from 49 to 32
(unnecessary 37 → 20) while all 12 "Insufficient information" questions are
still refused. answer_correctness over all questions rises from 0.544 to
0.662 (answerable questions only: 0.584 → 0.673), but the extra answers are
less grounded: answered-only faithfulness falls from 0.883 to 0.757. Details:
`doc/changes/2026-12-15-answer-partial-prompt-template.md`.

**Block h: prompt comparison on 1000 questions (2026-12-16, #111).** The
block g/g2 cell (e fixed: whole documents, top_k 10, in-run RAGAS with
`openai:deepseek-v4-flash`) with all three templates on the same 1000
questions as the wave-4 cells (manifest
`experiments/transfer/multihop-mcp/h-prompt-1000.yaml`, run dir
`transfer-multihop-mcp-h-prompt-1000-r1`, table from
`scripts/analyze_prompt_block.py`). Concise reproduces the e fixed rescore
(faithfulness 0.630 vs 0.639, AC 0.612 vs 0.601, 400 vs 401 refusals).

Split by ground truth (117 "Insufficient information" questions, 883
answerable) and answer length:

| Template | AC answerable | AC insufficient | Faith. answerable | Faith. insufficient | Valid faith. / AC | Median answer (words) |
|---|---|---|---|---|---|---|
| Concise | 0.657 | 0.267 | 0.670 | 0.070 | 840 / 981 | 7 |
| Detailed | 0.545 | 0.281 | **0.903** | **0.756** | 983 / 965 | 111 |
| answer_partial | **0.729** | **0.481** | 0.640 | 0.162 | 981 / 978 | 1 |

Paired differences (candidate − baseline, 95% bootstrap CI, 10 000
resamples, paired by question; n = questions both cells scored):

| Comparison | Faithfulness | AC all | AC answerable | Refusal rate | Unnecessary refusal rate |
|---|---|---|---|---|---|
| Concise → Detailed | +0.264 [0.238, 0.291] (n 828) | −0.100 [−0.120, −0.079] | −0.114 [−0.136, −0.092] | −0.289 [−0.317, −0.261] | −0.313 [−0.343, −0.282] |
| Concise → answer_partial | −0.004 [−0.031, 0.023] (n 828) | +0.092 [0.070, 0.114] | +0.076 [0.053, 0.099] | −0.123 [−0.148, −0.098] | −0.139 [−0.168, −0.112] |
| answer_partial → Detailed | +0.303 [0.279, 0.328] (n 964) | −0.189 [−0.210, −0.169] | −0.186 [−0.208, −0.164] | −0.166 [−0.190, −0.143] | −0.173 [−0.198, −0.148] |

- **Detailed wins faithfulness and loses correctness.** The +0.26
  faithfulness gain over Concise holds at n = 1000, but answer_correctness
  falls by 0.10 (CI clearly below zero), which block g could not resolve at
  n = 100. With the short-decline rule (refusal phrase and ≤ 30 words)
  Detailed had no refusals, but on the 117 "Insufficient information"
  questions most of its answers do decline in prose ("The provided context does not contain
  …", "Based on the provided context, there is …") and then restate what
  the context says. Those long declines score faithfulness 0.756 because
  RAGAS finds supported claims in them, and AC only 0.281. The block g
  caveat ("Detailed answers the 12 insufficient questions") is therefore
  partly a classifier artefact. Since #125 these long declines count as
  refusals: Detailed refuses 111 questions (103 correct, 8 unnecessary)
  instead of 0, and its answered-only faithfulness / AC are 0.900 / 0.544.
  Faithfulness alone would still pick the wrong template.
- **answer_partial is the best template for correctness.** AC +0.09 over
  Concise at equal faithfulness (difference within ±0.03), 123 fewer
  refusals (unnecessary 284 → 161), and still 116 of 117 correct refusals.
  Its higher AC on the insufficient subset (0.481 vs 0.267) is wording,
  not behaviour: it refuses with exactly "Insufficient information." (116
  of 117), which matches the ground truth, while Concise says "I cannot
  answer from the provided context". Answers are very short (median one
  word; 327 of 1000 are "Yes."), which explains the low answered-only
  faithfulness (0.742): one-word answers give RAGAS few claims to check.
- **Reporting rule confirmed:** report faithfulness only together with
  answer_correctness, the refusal split and the ground-truth split.

**Next steps:** ~~#109 (empty agentic answers)~~ done, ~~#116 (e agentic
rerun)~~ done (row above), ~~#110 (prompt template against
unnecessary refusals)~~ done (block g2 above), ~~#111 (block h: Concise /
Detailed / new template on all 1000 questions)~~ done (block h above), #112
(write-up with reporting rule).

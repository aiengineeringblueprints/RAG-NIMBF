# Environment Variables Reference

Full reference for every environment variable the framework reads. YAML-first
runs should set `BENCHMARK_CONFIG_FILE` and keep secrets/service URLs in
`.env`. Workflow fields such as datasets, models, retrieval, chunking, prompt
templates, vector backend, and evaluator settings belong in `experiments/*.yaml`
— every manifest field not set falls back to its env var.

## Core

| Variable | Description |
| --- | --- |
| `BENCHMARK_CONFIG_FILE` | JSON/YAML manifest for `python main.py` and `python -m benchmark.worker`; required for `python main.py` unless a manifest path is passed explicitly. |
| `BENCHMARK_RESULTS_DIR` | Base directory for new `runN` output (default `results/` inside the checkout). Set it to scratch space outside the repository to keep generated results out of the checkout entirely. |
| `RAG_SYSTEM_ADAPTER` | `internal`, `http`, `mcp`, `ragflow` (managed, alias `optimaiserag`), or any adapter registered via a plugin module (`RAG_ADAPTER_MODULES`); defaults to `internal`. |
| `RAG_ADAPTER_MODULES` | Optional comma-separated Python modules to import before RAG adapter validation. There is no manifest-level field for plugin modules. |

## HTTP adapter

| Variable | Description |
| --- | --- |
| `RAG_HTTP_ENDPOINT_URL` | Required when `RAG_SYSTEM_ADAPTER=http`. |
| `RAG_HTTP_TIMEOUT_SECONDS` | HTTP request timeout; defaults to `60`. |
| `RAG_HTTP_ANSWER_FIELD` | Dotted response path for the answer; defaults to `answer`. |
| `RAG_HTTP_CONTEXTS_FIELD` | Dotted response path for contexts; defaults to `contexts`. |
| `RAG_HTTP_METADATA_FIELD` | Dotted response path for retrieval metadata; defaults to `metadata`. |
| `RAG_HTTP_TIMINGS_FIELD` | Dotted response path for timing data; defaults to `timings`. |
| `RAG_HTTP_SEND_GROUND_TRUTH` | Adds `ground_truth` to the request payload; defaults to `false`. Invalidates benchmark integrity. |

Details, request/response contract, auth: [External_RAG_System_Usage.md](External_RAG_System_Usage.md).

## Document parsers

| Variable | Description |
| --- | --- |
| `PARSER_ADAPTER` | Document parser adapter name (`http` or a registered plugin name); unset means no parser. |
| `PARSER_HTTP_ENDPOINT_URL` | Required when `PARSER_ADAPTER=http`; OpenAI-compatible `chat/completions` endpoint. |
| `PARSER_HTTP_MODEL` | Model ID sent in chat-completions payloads. |
| `PARSER_HTTP_PROMPT` | Per-page parsing instruction; defaults to a Markdown-conversion prompt. |
| `PARSER_HTTP_TIMEOUT_SECONDS` | Per-page HTTP timeout; defaults to `60`. |
| `PARSER_HTTP_HEADERS` | Extra JSON headers for parser requests. |
| `PARSER_PLUGIN_MODULE` / `PARSER_PLUGIN_ATTRIBUTE` | Import path and class name of a local parser plugin (takes precedence over `PARSER_ADAPTER`). |
| `PARSER_ADAPTER_MODULES` | Optional comma-separated Python modules to import before parser adapter validation. |
| `PARSER_VERSION` | Optional parser version pinned into run metadata. |

Details: [Benchmark_Your_Parser.md](Benchmark_Your_Parser.md).

## Internal retrieval pipeline

| Variable | Description |
| --- | --- |
| `RETRIEVAL_STRATEGY` | `similarity` (default), `mmr`, or `hybrid` (dense + BM25 fusion). |
| `RETRIEVAL_HYBRID_ALPHA` | Hybrid fusion weight: `1.0` pure dense, `0.0` pure BM25; defaults to `0.5`. |
| `RETRIEVAL_TOP_K` | Number of retrieved passages per question. |
| `RETRIEVAL_FETCH_K` | Candidates fetched from the vector store before filtering; defaults to a multiple of `RETRIEVAL_TOP_K`. |
| `RETRIEVAL_CANDIDATE_K` | Hybrid retrieval dense candidate pool size; defaults to `1024`. |
| `RETRIEVAL_VECTOR_SIMILARITY_WEIGHT` | Weight of the dense similarity score in hybrid RRF fusion; between `0` and `1`, defaults to `0.3`. |
| `RETRIEVAL_MMR_LAMBDA` | MMR diversity/divergence trade-off for `RETRIEVAL_STRATEGY=mmr`; between `0` and `1`, defaults to `0.5`. |
| `RETRIEVAL_SIMILARITY_THRESHOLD` | Minimum similarity score for retrieved contexts; between `0` and `1`, defaults to `0.2`. |
| `RETRIEVAL_USE_HYDE` | Set to `true` to rewrite the question into a hypothetical document before retrieval (HyDE). |
| `RETRIEVAL_MULTIHOP` | Set to `true` for iterative multi-hop retrieval: an LLM generates follow-up questions from the first-round contexts and retrieves again. |
| `RETRIEVAL_MULTIHOP_ROUNDS` | Total retrieval rounds when `RETRIEVAL_MULTIHOP=true`; defaults to `1` (one follow-up round). |
| `RERANKER_MODELS` | Comma-separated reranker models `<provider>:<model>[@<revision>]` applied after retrieval (empty disables reranking). Built-in provider: `huggingface` (sentence-transformers CrossEncoder); unknown prefixes are rejected at config load. |
| `RERANKER_TOP_K` | Number of passages kept after reranking; defaults to `3`. The reranker re-sorts the `RETRIEVAL_TOP_K` retrieved passages (the pool), so `RERANKER_TOP_K` must not exceed `RETRIEVAL_TOP_K`. |

Multi-hop details: [multihop-retrieval.md](multihop-retrieval.md). Hybrid
retrieval background: `doc/changes/2026-11-06-hybrid-retrieval.md`.

## Datasets and corpus

| Variable | Description |
| --- | --- |
| `DATASET_NAME` | Dataset adapter to benchmark; built-ins include `jsonl` and `csv` for local files. |
| `DATASET_PATH` | Required for `DATASET_NAME=jsonl` or `csv`. |
| `DATASET_QUESTION_FIELD` | Local dataset question field; defaults to `question`. |
| `DATASET_GROUND_TRUTH_FIELD` | Local dataset answer field; defaults to `ground_truth`. |
| `DATASET_CONTEXT_FIELD` | Local dataset context field; defaults to `context`. |
| `DATASET_METADATA_FIELD` | Local dataset metadata field; defaults to `metadata`. |
| `DATASET_SUBSET` | Optional dataset subset/config. |
| `DATASET_SAMPLE_SIZE` | Number of benchmark samples. |
| `DATASET_SPLIT` | HuggingFace split to load (manifest: `dataset: split:`); unset keeps the adapter's default split. A split missing from the dataset is an error. |
| `DATASET_LICENSE` | Dataset/corpus license pinned into run metadata; defaults to the dataset adapter's license when it declares one. |
| `CORPUS_PARSER` | Registered parser name for RAG corpus ingestion; when set, documents under `DATASET_CORPUS_PATH` are parsed to Markdown before chunking (requires `DATASET_NAME=jsonl-shared`). |

## MCP adapter

| Variable | Description |
| --- | --- |
| `MCP_TRANSPORT` | `stdio` or `streamable_http`; defaults to `stdio`. |
| `MCP_COMMAND` / `MCP_ARGS_JSON` | Executable and JSON argument array for a stdio MCP server. |
| `MCP_SERVER_URL` | MCP endpoint required by `streamable_http`. |
| `MCP_TOOL_NAME` | Tool invoked for each benchmark question. |
| `MCP_RESULT_MODE` | `context` (MCP evidence + framework LLM) or `answer` (tool is full QA system). |
| `MCP_RESULT_FIELD` | Optional dotted path inside structured tool output, such as `contexts`. |
| `MCP_EXECUTION_MODE` | `fixed` or `agentic`; defaults to `fixed`. |
| `MCP_ALLOWED_TOOLS_JSON` | Optional JSON tool-name allowlist for agentic mode. |
| `MCP_MAX_AGENT_ROUNDS` | Maximum model/tool rounds; defaults to `4`. |
| `MCP_AGENT_TOOL_RESULT_CHAR_BUDGET` | Agentic only: per-question character budget for tool results sent to the model; results past it are truncated or omitted. `0` (default) disables it. |
| `MCP_MAX_RETRIES` | Transport exception retries per tool call; defaults to `1`. |
| `MCP_CONTINUE_ON_ERROR` | Record a failed sample and continue instead of aborting; defaults to `true`. |
| `MCP_CORPUS_PATH` | Declares the MCP corpus for RAG-vs-MCP fairness validation. |

Details and full metric reference: [mcp-benchmarking.md](mcp-benchmarking.md).

## Enterprise RAG Blueprint plugins

| Variable | Description |
| --- | --- |
| `ENTERPRISE_RAG_BLUEPRINT_PATH` | Blueprint checkout for the `enterprise_rag` / `enterprise_rag_mcp` plugins. |
| `ENTERPRISE_RAG_MCP_TRANSPORT` | `inprocess` (default) or `http` for `enterprise_rag_mcp`. |
| `ENTERPRISE_RAG_MCP_ENDPOINT_URL` | Blueprint `/call_llm` URL; required for the `http` transport. |
| `ENTERPRISE_RAG_MCP_ENABLED` | Send `use_mcp: true`; `false` benchmarks the Blueprint without MCP. Defaults to `true`. |
| `ENTERPRISE_RAG_MCP_RETRIEVAL` | Blueprint retrieval with MCP on: `context` (default, documents preloaded), `tool` (the model calls a document-search tool) or `none` (MCP alone). |
| `ENTERPRISE_RAG_MCP_DECLINE_JUDGE` | `true` lets the critic LLM (`EVAL_CRITIC_LLM`) judge declines next to the phrase list. Defaults to `false`. |
| `ENTERPRISE_RAG_MCP_ROLES` | Comma-separated roles in the signed identity; defaults to `General`. |
| `ENTERPRISE_RAG_MCP_SUBJECT` | Identity subject; defaults to `benchmark`. |
| `ENTERPRISE_RAG_MCP_PROMPT_KEY` | `rag_source` (default), `rag_summary` or `rag_weekly_report`. |
| `ENTERPRISE_RAG_MCP_USED_MODEL` | Optional Blueprint LLM source key sent as `used_model`. |
| `ENTERPRISE_RAG_MCP_TIMEOUT_SECONDS` | Blueprint request timeout; defaults to `120`. |
| `ENTERPRISE_RAG_MCP_INDEX_CORPUS` | Rebuild the Blueprint index from the dataset corpus; defaults to `true`. |
| `ENTERPRISE_RAG_MCP_APPLY_SETTINGS` | Run the Blueprint with the config's LLM, embedding model, top-k and temperature (in-process only); defaults to `true`. |
| `ENTERPRISE_RAG_MCP_LLM_API_KEY_ENV` | Name of the env var holding the Blueprint LLM's API key (e.g. `ANTHROPIC_API_KEY`); unset uses the generator LLM key. |
| `ENTERPRISE_RAG_MCP_QUERY_REFINEMENT` | Blueprint query refinement with applied settings; defaults to `true`. |
| `ENTERPRISE_RAG_MCP_LLM_REASONING_EFFORT` | `reasoning_effort` sent with the Blueprint's LLM calls (e.g. `none` turns thinking off on Ollama); unset keeps the server default. In-process, MCP off, applied settings only. |
| `ENTERPRISE_RAG_MCP_GUARDRAILS` | Blueprint input guardrails with applied settings; defaults to `true`. |
| `MCP_IDENTITY_SECRET` | Blueprint identity signing secret (≥ 32 chars) for `enterprise_rag_mcp`; must match the Blueprint. |

Details: [mcp-host-benchmarking.md](mcp-host-benchmarking.md),
[enterprise-rag-blueprint-setup.md](enterprise-rag-blueprint-setup.md).

## Embeddings

| Variable | Description |
| --- | --- |
| `EMBEDDING_MODELS` | Comma-separated embedding models for the internal pipeline; defaults to `nomic-embed-text:latest`. Names without a prefix or with `ollama:` use Ollama; `huggingface:<repo>` loads the model locally through Hugging Face (also valid in manifest `embedding_models`). |
| `EMBEDDING_OLLAMA_BASE_URL` | Ollama host for embeddings; falls back to `OLLAMA_BASE_URL`. |
| `EMBEDDING_OLLAMA_API_KEY` | API key for the embedding Ollama host; falls back to `OLLAMA_API_KEY`. |
| `EMBEDDING_MAX_TEXT_CHARS` | Character cap applied to every Ollama embedding input; defaults to `6000` (tuned for `nomic-embed-text`'s 2048-token context). Raise it for long-context models such as `bge-m3`. Longer inputs are truncated and a warning is logged once per process. Env-only for now; a `BenchmarkConfig` field is tracked in issue #34. |

Ollama embeddings are hardened against runner crashes: empty inputs are
replaced with a non-whitespace placeholder, requests are sent in batches of 64,
and transient errors (5xx, connection failures) are retried per batch with
exponential backoff. Background: `doc/changes/2026-11-14-resilient-ollama-embeddings.md`
and `doc/changes/2026-11-15-pr33-review-fixes.md`.

## Generation and vector store

| Variable | Description |
| --- | --- |
| `VECTOR_DB_BACKEND` | Vector store backend for the internal pipeline; defaults to `chroma`. |
| `LANCEDB_PATH` | Local path for the `lance` vector store backend. |
| `GENERATION_TEMPERATURE` | Internal generator sampling temperature; between `0` and `2`, defaults to `0.1`. |
| `GENERATION_TOP_P` | Internal generator nucleus-sampling cut-off; between `0` and `1`, defaults to `0.3`. |
| `MAX_NEW_TOKENS` | Maximum tokens the internal generator may produce; defaults to `256`. |
| `LLM_ANSWER_STRIP_MODE` | How generated answers are stripped before scoring: `tags_only` (default), `full`, or `off`. |
| `LLM_ANSWER_VALUE_FALLBACK` | Fall back to the raw answer when tag stripping finds nothing; defaults to `true`. |

## Evaluation

| Variable | Description |
| --- | --- |
| `RAGAS_ENABLED` | Set to `false` to skip RAGAS critic metrics. |
| `RAGAS_METRICS` | Comma-separated RAGAS metrics to run (manifest: `ragas_metrics`, list or string). Blank = full set: `faithfulness,answer_relevancy,answer_correctness,context_precision,context_recall,semantic_similarity`. Skipped metrics are absent from results, not 0. See [ragas-runtime.md](ragas-runtime.md). |
| `CUSTOM_METRICS_ENABLED` | Set to `false` to skip custom embedding/BERTScore metrics. |
| `COPY_CEILING_ENABLED` | Set to `true` to score the extractive copy ceiling: `copy_ceiling` and `answer_copy_gap` per sample (manifest: `copy_ceiling_enabled`). Default `false`. No LLM; runs only with `CUSTOM_METRICS_ENABLED=true`. See [judge-free-metrics.md](judge-free-metrics.md). |
| `COPY_CEILING_MAX_WINDOW_SENTENCES` | Longest run of consecutive context sentences the copy ceiling tries; defaults to `3`, at least `1`. |
| `EVIDENCE_ATTRIBUTION_ENABLED` | Set to `true` to score evidence attribution with the run's embedder: `evidence_recall`, `evidence_precision`, `evidence_f1`, `unattributed_ratio` (manifest: `evidence_attribution_enabled`). Default `false`. No LLM; needs `CUSTOM_METRICS_ENABLED=true`. |
| `EVIDENCE_ATTRIBUTION_THRESHOLD` | Cosine at or above which a context sentence supports an answer span; defaults to `0.75`, in (0, 1]. |
| `ANSWERABILITY_ENABLED` | Set to `true` to score answerability: `sufficient_context_share`, `false_miss_rate`, `abstention_precision`, plus per-category means (manifest: `answerability_enabled`). Default `false`. No LLM; needs `CUSTOM_METRICS_ENABLED=true`. |
| `ANSWERABILITY_SUFFICIENCY_THRESHOLD` | Share of the reference's word tokens the retrieved context must contain to count as sufficient; defaults to `0.8`, in (0, 1]. |
| `MLFLOW_TRACING_ENABLED` | Set to `true` to record one MLflow trace per sample with a single RETRIEVER span (manifest: `mlflow_tracing_enabled`). Default `false`. See [results-and-mlflow.md](results-and-mlflow.md#mlflow-tracing). |
| `MLFLOW_SCORERS` | Comma-separated post-run MLflow scorers judged by the critic LLM over each config run's traces (manifest: `mlflow_scorers`, list or string). Blank = off. Requires `MLFLOW_TRACING_ENABLED=true`. Names: `retrieval_groundedness`, `retrieval_relevance`, `retrieval_sufficiency`, `correctness`, `answer_correctness`, `relevance_to_query`, `ragas_faithfulness`, `ragas_context_precision`, `ragas_context_recall`, `ragas_factual_correctness`. Metrics: `mlflow_judge_<name>_mean`. Replaces the removed `MLFLOW_GENAI_JUDGES_ENABLED` / `MLFLOW_GENAI_JUDGE_MODEL`. See [results-and-mlflow.md](results-and-mlflow.md#mlflow-scorers-post-run-judges). |
| `MLFLOW_CODE_SCORERS` | Comma-separated deterministic code scorers run over each traced config run's traces (manifest: `mlflow_code_scorers`, list or string). Default `gold_doc_hit,gold_doc_recall,answer_match`; blank = off. No LLM, no critic needed. Metrics use the same `mlflow_judge_<name>_mean` prefix. See [results-and-mlflow.md](results-and-mlflow.md#code-scorers-issue-50). |
| `MLFLOW_EVAL_DATASET_ENABLED` | Set to `true` to register each benchmark dataset once as an MLflow GenAI evaluation dataset (`mlflow.genai.datasets`) and tag config runs with `mlflow_eval_dataset`. Default `false`. See [results-and-mlflow.md](results-and-mlflow.md#evaluation-datasets-issue-50). |
| `EVAL_CRITIC_LLM` | Critic model used for RAGAS evaluation and as the judge of `MLFLOW_SCORERS`. |
| `EVAL_CRITIC_EMBEDDING` | Embedding model used by evaluator metrics. |
| `EVAL_CRITIC_THINKING_CONTROL` | How reasoning is disabled on an OpenAI-compatible critic: `chat_template_kwargs` (default, vLLM/SGLang), `reasoning_effort_low` (e.g. GLM behind LiteLLM, which leaks reasoning into the answer otherwise), or `none`. |
| `EVAL_CRITIC_TEMPERATURE` | Critic sampling temperature; defaults to `0.0`. Set to `none` to omit it from requests for models that reject it (e.g. Claude Opus 5.5). |
| `EVAL_CRITIC_MAX_WORKERS` | Parallel RAGAS critic jobs; defaults to `1` (local models). Raise for hosted endpoints; `16` recommended for the hosted `deepseek-v4-flash` critic (measured in [ragas-runtime.md](ragas-runtime.md)). |
| `EVAL_CRITIC_MAX_RETRIES` | RAGAS retries per failed critic call (e.g. proxy 500s); defaults to `2`. |

## Experiment lineage

| Variable | Description |
| --- | --- |
| `EXPERIMENT_METADATA_JSON` | JSON object describing the experiment a run belongs to (manifest: top-level `experiment:` block or `experiment_metadata_json`). Keys: `study_id`, `hypothesis`, `candidate_id`, `baseline_run_id`, `change_under_test`, `change_summary`, `issue_reference`; unknown keys are rejected. Logged as `experiment.*` MLflow tags. See [results-and-mlflow.md](results-and-mlflow.md#experiment-lineage-and-paired-comparisons). |
| `SYSTEM_PROVENANCE_JSON` | JSON object with the version of the system under test when the adapter cannot capture it (manifest: top-level `system_provenance:` block or `system_provenance_json`). Keys: `system_id`, `system_name`, `version_source` (`git`, `container`, `deployment`, `user`, `not_available`), `version`, `branch`, `dirty`; unknown keys are rejected, so secrets cannot slip in. Adapter-captured provenance (Blueprint checkout, built-in pipeline) wins. |

## Cost and resource monitoring

| Variable | Description |
| --- | --- |
| `ELECTRICITY_PRICE_EUR_PER_KWH` | Electricity price (€/kWh) for local energy-cost estimates. Falls back to `ELECTRICITY_PRICE_USD_PER_KWH`. |
| `ELECTRICITY_PRICE_USD_PER_KWH` | Electricity price (USD/kWh) for local energy-cost estimates. |
| `BENCHMARK_RESOURCE_MONITOR` | `true` to sample GPU power/CPU/mem to CSV traces (enables per-second `gpu_power_w`). |

## Benchmark stages

`BENCHMARK_STAGE=index` is only supported by the built-in adapter. External
HTTP systems own their own indexing lifecycle.

`BENCHMARK_STAGE=parsing` runs the parser evaluation runner (OCR-06): the
manifest declares `parser_adapters` × document GT datasets, the worker parses
and scores each document resumably (per-document checkpoints), and a
leaderboard report (`parsing_leaderboard_<timestamp>.json` with per-parser,
per-category, and per-page text/TEDS scores) lands in the run dir plus MLflow
as nested child runs.

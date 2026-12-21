"""Single-configuration benchmark execution.

This module owns running one ``BenchmarkConfig`` through the adapter seam:
preparation, generation/retrieval, evaluation, and aggregation. The
orchestration loop over multiple configs lives in
``benchmark.orchestration.worker``.
"""

import json
import logging
import os
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from rich.console import Console

from benchmark.adapters import (
    PreparedTarget,
    RagSystemOutput,
    adapter_aggregate_metrics,
    adapter_stage_timings,
    build_injected_components,
    cleanup_adapter,
    generate_adapter,
    get_rag_adapter,
    inject_components,
    prepare_adapter,
    retrieve_adapter,
)
from benchmark.checkpoint import CheckpointStore, generation_result_from_record
from benchmark.custom_metrics import CustomMetricsResult, compute_custom_metrics
from benchmark.dataset_adapters import strip_sentence_label_metadata
from benchmark.evaluation import (
    EvaluationResult,
    critic_kwargs_from_config,
    evaluate_results,
)
from benchmark.lineage.record import build_run_lineage, write_lineage_record
from benchmark.generation import GenerationResult
from benchmark.gold_retrieval_metrics import (
    compute_gold_doc_retrieval_metrics,
    compute_relevant_sentence_recall,
)
from benchmark.metrics import estimate_energy_cost_usd, read_host_energy_joules
from benchmark.reporting.models import (
    BenchmarkResultExtended,
    PerSampleResult,
    compute_stats,
)
from benchmark.resource_monitor import ResourceMonitor
from benchmark.tracing import expectations_logged_on_exit, trace_sample, tracing_state
from config import BenchmarkConfig

console = Console()
logger = logging.getLogger(__name__)


def _energy_price_usd() -> float | None:
    """Return configured electricity price per kWh (USD or EUR).

    Reads ``ELECTRICITY_PRICE_EUR_PER_KWH`` first, then
    ``ELECTRICITY_PRICE_USD_PER_KWH``. The returned cost inherits the
    currency of the configured price. Returns ``None`` when unset, in which
    case energy is still measured but no cost is estimated.
    """
    eur = os.getenv("ELECTRICITY_PRICE_EUR_PER_KWH")
    if eur:
        try:
            return float(eur)
        except ValueError:
            pass
    usd = os.getenv("ELECTRICITY_PRICE_USD_PER_KWH")
    if usd:
        try:
            return float(usd)
        except ValueError:
            pass
    return None


@contextmanager
def _stage_timer(
    stage_timings: dict[str, float],
    name: str,
    resource_monitor: ResourceMonitor | None = None,
):
    started = time.perf_counter()
    if resource_monitor is not None:
        resource_monitor.stage_start(name)
    try:
        yield
    finally:
        stage_timings[name] = stage_timings.get(name, 0.0) + (
            time.perf_counter() - started
        )
        if resource_monitor is not None:
            resource_monitor.stage_end(name)


@lru_cache(maxsize=2)
def _get_bert_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


def _generation_result_from_adapter(adapter_result) -> GenerationResult:
    return GenerationResult(
        answer=adapter_result.answer,
        ttft_seconds=adapter_result.ttft_seconds,
        total_seconds=adapter_result.total_seconds,
        token_count=adapter_result.token_count,
        tokens_per_second=adapter_result.tokens_per_second,
        gpu_usage=adapter_result.gpu_usage,
        input_tokens=getattr(adapter_result, "input_tokens", 0),
        output_tokens=getattr(adapter_result, "output_tokens", adapter_result.token_count),
        total_tokens=getattr(adapter_result, "total_tokens", 0),
        estimated_cost_usd=getattr(adapter_result, "estimated_cost_usd", None),
        raw_content=adapter_result.raw_content,
        raw_reasoning=adapter_result.raw_reasoning,
        answer_valid=adapter_result.answer_valid,
    )


def _metadata_doc_ids(metadata_list: list[dict]) -> tuple[str, ...]:
    doc_ids: list[str] = []
    for metadata in metadata_list:
        doc_id = metadata.get("doc_id") if metadata else None
        if doc_id is not None:
            doc_ids.append(str(doc_id))
    return tuple(doc_ids)


def run_single_benchmark(
    config: BenchmarkConfig, data: list[dict], run_dir: Path | None = None,
    corpus: list[dict] | None = None,
    load_data_seconds: float | None = None,
    resource_monitor: ResourceMonitor | None = None,
) -> BenchmarkResultExtended:
    """Run one configuration and always release its managed target.

    Cleanup lives in this thin wrapper so exceptions from generation or
    evaluation cannot bypass the provider lifecycle. A cleanup error is
    surfaced on successful runs, but does not hide the original benchmark
    failure.
    """
    cleanup_registry: list[tuple[Any, PreparedTarget, BenchmarkConfig]] = []
    failed = False
    try:
        # Only the per-sample loop may record traces (issue #42); ingestion
        # and evaluation helpers carry @mlflow.trace but must not leak stray
        # root traces into the experiment.
        with tracing_state(False):
            return _run_single_benchmark_impl(
                config,
                data,
                run_dir=run_dir,
                corpus=corpus,
                load_data_seconds=load_data_seconds,
                resource_monitor=resource_monitor,
                cleanup_registry=cleanup_registry,
            )
    except BaseException:
        failed = True
        raise
    finally:
        for adapter, target, target_config in reversed(cleanup_registry):
            try:
                cleanup_adapter(adapter, target, target_config)
            except Exception as exc:
                if not failed:
                    raise
                console.print(
                    f"[yellow]Managed adapter cleanup also failed: {exc}[/yellow]"
                )


def _run_single_benchmark_impl(
    config: BenchmarkConfig, data: list[dict], run_dir: Path | None = None,
    corpus: list[dict] | None = None,
    load_data_seconds: float | None = None,
    resource_monitor: ResourceMonitor | None = None,
    cleanup_registry: list[tuple[Any, PreparedTarget, BenchmarkConfig]] | None = None,
) -> BenchmarkResultExtended:
    run_start = time.perf_counter()
    stage_timings: dict[str, float] = {}
    if load_data_seconds is not None:
        stage_timings["load_data"] = load_data_seconds

    host_energy_start = read_host_energy_joules()
    console.print(f"\n[bold yellow]>>> Starting: {config.name}[/bold yellow]")

    # Every system — the built-in pipeline included — crosses the adapter
    # seam: the registry hands out an adapter for any configured name.
    rag_adapter = get_rag_adapter(config)
    prepared_target = None
    run_lineage = build_run_lineage(rag_adapter, config, data, corpus)

    # Prepare QA log path if run_dir is provided
    qa_log: list[dict] = []
    qa_log_path: Path | None = None
    checkpoint_store: CheckpointStore | None = None
    if run_dir is not None:
        configs_dir = run_dir / "configs"
        configs_dir.mkdir(parents=True, exist_ok=True)
        safe_name = config.name.replace(":", "_").replace("/", "_")
        qa_log_path = configs_dir / f"{safe_name}_qa.json"
        checkpoint_store = CheckpointStore(configs_dir / f"{safe_name}_checkpoint.json")
        write_lineage_record(run_dir, safe_name, run_lineage)

    # 1. Chunk + 2. Embed (adapter-owned ingestion)
    # The orchestrator only hands over the adapter and a component bundle;
    # the injection policy lives in the adapter infrastructure.
    inject_components(rag_adapter, build_injected_components(rag_adapter, config), console)
    with _stage_timer(stage_timings, "adapter_prepare", resource_monitor):
        prepared_target = prepare_adapter(rag_adapter, config, data, corpus=corpus)
    if cleanup_registry is not None:
        cleanup_registry.append((rag_adapter, prepared_target, config))
    console.print(f"  [dim]Using RAG adapter: {rag_adapter.name}[/dim]")
    num_chunks = int(
        (prepared_target.metadata or {}).get("chunk_count") or 0
    )

    if config.benchmark_stage == "index":
        total_time = time.perf_counter() - run_start
        stage_timings["total"] = total_time
        console.print(
            f"[bold green]<<< Indexed: {config.name} in {total_time:.1f}s[/bold green]"
        )
        host_energy_end = read_host_energy_joules()
        host_energy_kwh = (
            (host_energy_end - host_energy_start) / 3.6e6
            if host_energy_end is not None and host_energy_start is not None
            else None
        )
        energy_price = _energy_price_usd()
        energy_kwh = host_energy_kwh  # GPU idle/host-only during indexing
        index_result = BenchmarkResultExtended(
            config_name=config.name,
            llm_model=config.llm_model,
            embedding_model=config.embedding_model,
            prompt_template=config.prompt_template,
            chunking_strategy=config.chunking_strategy,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            num_chunks=num_chunks,
            num_questions=len(data),
            avg_ttft_seconds=0,
            avg_tokens_per_second=0,
            avg_gpu_utilization_pct=None,
            avg_gpu_memory_used_mb=None,
            avg_gpu_power_w=None,
            gpu_power_stats=None,
            ragas_faithfulness=None,
            ragas_answer_relevancy=None,
            ragas_answer_correctness=None,
            ragas_context_precision=None,
            ragas_context_recall=None,
            ragas_semantic_similarity=None,
            total_time_seconds=total_time,
            per_sample=(),
            ttft_stats=None,
            tps_stats=None,
            gpu_util_stats=None,
            gpu_mem_stats=None,
            ragas_faithfulness_stats=None,
            ragas_answer_relevancy_stats=None,
            ragas_answer_correctness_stats=None,
            ragas_context_precision_stats=None,
            ragas_context_recall_stats=None,
            ragas_semantic_similarity_stats=None,
            retrieval_strategy=config.retrieval_strategy,
            retrieval_top_k=config.retrieval_top_k,
            dataset_name=config.dataset_name,
            dataset_sample_size=config.dataset_sample_size,
            stage_timings=stage_timings,
            vector_db_backend=config.vector_db_backend,
            energy_kwh=energy_kwh,
            host_energy_kwh=host_energy_kwh,
            estimated_energy_cost_usd=estimate_energy_cost_usd(energy_kwh, energy_price),
            corpus_parser=config.corpus_parser or None,
            parser_version=config.parser_version,
            dataset_license=config.dataset_license,
            lineage=run_lineage.as_dict(),
        )
        return index_result

    # 3. Generate answers (through the adapter seam)
    questions: list[str] = []
    ground_truths: list[str] = []
    all_contexts: list[list[str]] = []
    all_retrieved_metadata: list[list[dict]] = []
    gold_doc_ids: list[str | None] = []
    all_sample_metadata: list[dict] = []
    all_adapter_diagnostics: list[dict[str, Any]] = []
    gen_results: list[GenerationResult] = []

    tracing_enabled = bool(getattr(config, "mlflow_tracing_enabled", False))
    adapter_name = str(getattr(rag_adapter, "name", config.rag_system_adapter))
    # The run is traced-off by default (see run_single_benchmark); only the
    # per-sample loop records traces, one per sample, when enabled. Ground
    # truth goes onto the traces only after the samples ran (also when the
    # loop crashes), so the system under test never sees it (issue #43).
    with expectations_logged_on_exit(
        source_id=f"dataset:{config.dataset_name}"
    ) as traced_samples, tracing_state(tracing_enabled):
        for i, sample in enumerate(data):
            cached_entry = (
                checkpoint_store.entry_for(i, sample["question"])
                if checkpoint_store is not None
                else None
            )
            # RAGBench sentence labels are evaluation ground truth: the system
            # under test must never see them. Strip them from the sample handed
            # to adapters and checkpoints; the full metadata stays on ``sample``
            # for the metric. (The reference ``ground_truth`` answer is a
            # separate, pre-existing exposure of HTTP adapters — tracked in
            # issue #39.)
            adapter_sample = {
                **sample,
                "metadata": strip_sentence_label_metadata(
                    sample.get("metadata", {}) or {}
                ),
            }
            with trace_sample(
                enabled=tracing_enabled,
                question=sample["question"],
                config_name=config.name,
                adapter_name=adapter_name,
                index=i,
                cached=cached_entry is not None,
                dataset_name=str(getattr(config, "dataset_name", "") or ""),
            ) as sample_trace:
                if cached_entry is not None:
                    console.print(
                        f"  [dim cyan]({i + 1}/{len(data)}) [cached][/dim cyan] {sample['question'][:80]}{'...' if len(sample['question']) > 80 else ''}"
                    )
                    context_texts = cached_entry["contexts"]
                    retrieved_metadata = cached_entry["retrieved_metadata"]
                    adapter_diagnostics = dict(cached_entry.get("adapter_diagnostics") or {})
                    result = generation_result_from_record(cached_entry)
                else:
                    with _stage_timer(stage_timings, "external_rag", resource_monitor):
                        if prepared_target is None:
                            raise RuntimeError("RAG adapter target was not prepared.")
                        retrieve_only = config.benchmark_stage == "retrieve"
                        with sample_trace.adapter_call(
                            retrieve_only=retrieve_only
                        ) as adapter_span_usage:
                            if retrieve_only:
                                retrieval_result = retrieve_adapter(
                                    rag_adapter, prepared_target, adapter_sample, config
                                )
                                adapter_result = RagSystemOutput(
                                    answer="",
                                    contexts=retrieval_result.contexts,
                                    metadata=retrieval_result.metadata,
                                    raw_response=(
                                        retrieval_result.raw_response
                                        if isinstance(retrieval_result.raw_response, dict)
                                        else None
                                    ),
                                    total_seconds=retrieval_result.total_seconds,
                                    answer_valid=True,
                                    diagnostics=dict(retrieval_result.diagnostics),
                                )
                            else:
                                adapter_result = generate_adapter(
                                    rag_adapter, prepared_target, adapter_sample, config
                                )
                                if not getattr(
                                    rag_adapter, "traces_own_llm_span", False
                                ):
                                    # External adapters call their LLM remotely;
                                    # their usage goes onto adapter.generate here.
                                    # Internal pipelines emit their own LLM span —
                                    # duplicating usage would double-count (#48).
                                    adapter_span_usage.update({
                                        "input_tokens": adapter_result.input_tokens,
                                        "output_tokens": adapter_result.output_tokens,
                                        "total_tokens": adapter_result.total_tokens,
                                    })
                    context_texts = adapter_result.contexts
                    retrieved_metadata = adapter_result.metadata
                    result = _generation_result_from_adapter(adapter_result)
                    adapter_diagnostics = dict(getattr(adapter_result, "diagnostics", {}) or {})
                    # Uniform, adapter-agnostic stage-timing contributions; the
                    # orchestrator never reads adapter-internal diagnostic keys.
                    for stage_name, seconds in adapter_stage_timings(
                        rag_adapter, adapter_diagnostics
                    ).items():
                        stage_timings[stage_name] = stage_timings.get(stage_name, 0.0) + seconds
                sample_trace.record(result.answer, context_texts, retrieved_metadata)
            if sample_trace.trace_id is not None:
                traced_samples.append((sample_trace.trace_id, sample))

            questions.append(sample["question"])
            ground_truths.append(sample["ground_truth"])
            all_contexts.append(context_texts)
            all_retrieved_metadata.append(retrieved_metadata)
            gold_doc_ids.append(sample.get("metadata", {}).get("gold_doc_id"))
            all_sample_metadata.append(sample.get("metadata", {}) or {})
            all_adapter_diagnostics.append(adapter_diagnostics)
            gen_results.append(result)

            # Stream QA pair to log file after each answer
            if qa_log_path is not None:
                qa_log.append({
                    "index": i,
                    "question": sample["question"],
                    "answer": result.answer,
                    "raw_content": result.raw_content,
                    "raw_reasoning": result.raw_reasoning,
                })
                qa_log_path.write_text(json.dumps(qa_log, indent=2, ensure_ascii=False))

            if checkpoint_store is not None and cached_entry is None:
                checkpoint_store.save(checkpoint_store.build_record(
                    index=i,
                    question=sample["question"],
                    contexts=context_texts,
                    retrieved_metadata=retrieved_metadata,
                    gold_doc_id=gold_doc_ids[-1],
                    sample_metadata=adapter_sample["metadata"],
                    adapter_diagnostics=adapter_diagnostics,
                    result=result,
                ))

    console.print(f"  [dim]Generated {len(gen_results)} answers[/dim]       ")

    # 4. Evaluate with RAGAS using a separate critic model
    if config.ragas_enabled and config.benchmark_stage != "retrieve":
        console.print(
            f"  [dim]Running RAGAS evaluation (critic: {config.eval_critic_llm}; "
            f"metrics: {', '.join(config.ragas_metrics)})...[/dim]"
        )
        with _stage_timer(stage_timings, "ragas_eval", resource_monitor):
            eval_result = evaluate_results(
                questions, ground_truths,
                [r.answer for r in gen_results],
                all_contexts,
                **critic_kwargs_from_config(config),
            )

        if eval_result.error:
            console.print(f"  [red]RAGAS evaluation failed: {eval_result.error}[/red]")
        else:
            console.print("  [dim]RAGAS evaluation complete[/dim]")
    else:
        console.print("  [dim]RAGAS evaluation disabled[/dim]")
        eval_result = EvaluationResult(metric_means={}, per_sample_scores=[])

    ragas_means = eval_result.metric_means
    per_sample_ragas = eval_result.per_sample_scores

    # 4b. Compute custom (non-RAGAS) metrics
    if (
        config.benchmark_stage == "retrieve"
        and config.custom_retrieval_metrics_mode == "gold_doc"
    ):
        gold_result = compute_gold_doc_retrieval_metrics(
            gold_doc_ids,
            all_retrieved_metadata,
            sample_metadata=all_sample_metadata,
            retrieved_contexts=all_contexts,
            # Explicit cutoffs so hit@10 is actually reported (the function
            # default only computes k=1,3,5).
            k_values=[1, 3, 5, 10],
        )
        custom_result = CustomMetricsResult(
            metric_means=gold_result.metric_means,
            per_sample=gold_result.per_sample,
            samples_with_valid_scores=gold_result.samples_with_valid_scores,
            error=(
                f"Gold-doc retrieval metrics skipped {gold_result.skipped_samples} "
                "sample(s) without gold identifiers."
                if gold_result.skipped_samples
                else None
            ),
        )
        console.print("  [dim]Computed retrieval-only gold metrics[/dim]")
    elif config.custom_metrics_enabled:
        console.print("  [dim]Computing custom metrics (IR + NLG)...[/dim]")

        # Reuse or create embedding model for IR relevance detection + context_relevance
        from benchmark.embedding import get_embedding_model
        with _stage_timer(stage_timings, "custom_metrics", resource_monitor):
            _emb_model = get_embedding_model(
                config.embedding_model,
                config.embedding_base_url(),
                config.embedding_api_key(),
                provider=config.embedding_provider,
            )
            _embed_fn = _emb_model.embed_query

            _bert_model = (
                _get_bert_model(config.custom_metrics_bert_model)
                if config.custom_metrics_bert_model
                else None
            )

            custom_result = compute_custom_metrics(
                questions, ground_truths,
                [r.answer for r in gen_results],
                all_contexts,
                embed_fn=_embed_fn,
                bert_model=_bert_model,
            )
            if config.custom_retrieval_metrics_mode == "gold_doc":
                custom_result = _with_gold_doc_retrieval_metrics(
                    custom_result,
                    gold_doc_ids,
                    all_retrieved_metadata,
                    sample_metadata=all_sample_metadata,
                    retrieved_contexts=all_contexts,
                )
        if custom_result.error:
            console.print(f"  [yellow]Custom metrics error: {custom_result.error}[/yellow]")
        else:
            console.print(f"  [dim]Custom metrics computed: {', '.join(custom_result.metric_means.keys())}[/dim]")
    else:
        console.print("  [dim]Custom metrics disabled[/dim]")
        custom_result = CustomMetricsResult(
            metric_means={},
            per_sample=[{} for _ in questions],
            samples_with_valid_scores={},
        )

    # relevant_sentence_recall is a cheap label lookup computed on every
    # path — including with custom metrics disabled, so RAGBench runs with
    # CUSTOM_METRICS_ENABLED=false (e.g. smoke tests) still report it.
    # Datasets without sentence labels simply keep the metric absent.
    custom_result = _with_relevant_sentence_recall(
        custom_result, all_sample_metadata, all_contexts
    )
    # Judge-free families sit next to the custom metrics (spec #133): the
    # master switch is custom_metrics_enabled, each family has its own.
    if config.custom_metrics_enabled and _judge_free_metrics_enabled(config):
        with _stage_timer(stage_timings, "judge_free_metrics", resource_monitor):
            custom_result = _with_judge_free_metrics(
                custom_result,
                config,
                ground_truths,
                [r.answer for r in gen_results],
                all_contexts,
                [sample.category for sample in run_lineage.samples],
            )

    total_time = time.perf_counter() - run_start
    stage_timings["total"] = total_time
    console.print(f"[bold green]<<< Finished: {config.name} in {total_time:.1f}s[/bold green]")

    # 5. Build per-sample results
    per_sample_custom = custom_result.per_sample
    all_retrieved_doc_ids = [
        _metadata_doc_ids(metadata_list)
        for metadata_list in all_retrieved_metadata
    ]
    all_ground_truth_doc_ids = [
        (str(doc_id),) if doc_id else ()
        for doc_id in gold_doc_ids
    ]
    per_sample = tuple(
        PerSampleResult(
            question=q,
            ground_truth=gt,
            answer=gr.answer,
            contexts=tuple(ctx),
            ttft_seconds=gr.ttft_seconds,
            total_seconds=gr.total_seconds,
            token_count=gr.token_count,
            tokens_per_second=gr.tokens_per_second,
            gpu_usage=gr.gpu_usage,
            ragas_scores=per_sample_ragas[i] if i < len(per_sample_ragas) else {},
            input_tokens=gr.input_tokens,
            output_tokens=gr.output_tokens,
            total_tokens=gr.total_tokens,
            estimated_cost_usd=gr.estimated_cost_usd,
            custom_scores=per_sample_custom[i] if i < len(per_sample_custom) else {},
            answer_valid=gr.answer_valid,
            retrieved_doc_ids=all_retrieved_doc_ids[i]
            if i < len(all_retrieved_doc_ids)
            else (),
            ground_truth_doc_ids=all_ground_truth_doc_ids[i]
            if i < len(all_ground_truth_doc_ids)
            else (),
            retrieval_metadata=tuple(all_retrieved_metadata[i])
            if i < len(all_retrieved_metadata)
            else (),
            adapter_diagnostics=all_adapter_diagnostics[i]
            if i < len(all_adapter_diagnostics)
            else None,
            sample_id=run_lineage.samples[i].sample_id,
            category=run_lineage.samples[i].category,
        )
        for i, (q, gt, ctx, gr) in enumerate(
            zip(questions, ground_truths, all_contexts, gen_results)
        )
    )

    invalid_count = sum(1 for s in per_sample if not s.answer_valid)
    if invalid_count:
        console.print(f"  [yellow]{invalid_count}/{len(per_sample)} answers were empty/invalid[/yellow]")

    # 6. Aggregate metrics
    ttfts = [s.ttft_seconds for s in per_sample]
    tps_list = [s.tokens_per_second for s in per_sample]
    gpu_utils = [
        s.gpu_usage["gpu_utilization_pct"]
        for s in per_sample
        if s.gpu_usage and "gpu_utilization_pct" in s.gpu_usage
    ]
    gpu_mems = [
        s.gpu_usage["memory_used_mb"]
        for s in per_sample
        if s.gpu_usage and "memory_used_mb" in s.gpu_usage
    ]
    gpu_powers = [
        s.gpu_usage["power_draw_w"]
        for s in per_sample
        if s.gpu_usage and s.gpu_usage.get("power_draw_w") is not None
    ]

    def _ragas_stat_samples(key: str) -> list[float]:
        vals = []
        for s in per_sample:
            v = s.ragas_scores.get(key)
            if v is not None:
                vals.append(v)
        return vals

    def _custom_stat_samples(key: str) -> list[float]:
        vals = []
        for s in per_sample:
            if s.custom_scores:
                v = s.custom_scores.get(key)
                if v is not None:
                    vals.append(v)
        return vals

    context_counts = [len(s.contexts) for s in per_sample]
    context_chars = [sum(len(text) for text in s.contexts) for s in per_sample]

    priced_costs = [s.estimated_cost_usd for s in per_sample if s.estimated_cost_usd is not None]
    total_estimated_cost = sum(priced_costs) if priced_costs else None

    # Energy / cost (local models): GPU power sampled per sample + host RAPL delta
    avg_gpu_power_w = sum(gpu_powers) / len(gpu_powers) if gpu_powers else None
    host_energy_end = read_host_energy_joules()
    host_energy_kwh = (
        (host_energy_end - host_energy_start) / 3.6e6
        if host_energy_end is not None and host_energy_start is not None
        else None
    )
    gpu_energy_kwh = (
        avg_gpu_power_w * total_time / 3600 / 1000
        if avg_gpu_power_w is not None
        else 0.0
    )
    energy_kwh = (
        gpu_energy_kwh + host_energy_kwh
        if host_energy_kwh is not None
        else gpu_energy_kwh
    ) or None
    energy_price = _energy_price_usd()
    estimated_energy_cost = estimate_energy_cost_usd(energy_kwh, energy_price)

    custom_means = custom_result.metric_means
    custom_stat_summaries = {
        key: compute_stats(_custom_stat_samples(key))
        for key in custom_means
    }

    benchmark_result = BenchmarkResultExtended(
        trace_ids=tuple(trace_id for trace_id, _ in traced_samples),
        config_name=config.name,
        llm_model=config.llm_model,
        embedding_model=config.embedding_model,
        prompt_template=config.prompt_template,
        chunking_strategy=config.chunking_strategy,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        num_chunks=num_chunks,
        num_questions=len(data),
        avg_ttft_seconds=sum(ttfts) / len(ttfts) if ttfts else 0,
        avg_tokens_per_second=sum(tps_list) / len(tps_list) if tps_list else 0,
        avg_gpu_utilization_pct=sum(gpu_utils) / len(gpu_utils) if gpu_utils else None,
        avg_gpu_memory_used_mb=sum(gpu_mems) / len(gpu_mems) if gpu_mems else None,
        avg_gpu_power_w=avg_gpu_power_w,
        gpu_power_stats=compute_stats(gpu_powers),
        ragas_faithfulness=ragas_means.get("faithfulness"),
        ragas_answer_relevancy=ragas_means.get("answer_relevancy"),
        ragas_answer_correctness=ragas_means.get("answer_correctness"),
        ragas_context_precision=ragas_means.get("context_precision"),
        ragas_context_recall=ragas_means.get("context_recall"),
        ragas_semantic_similarity=ragas_means.get("semantic_similarity"),
        total_time_seconds=total_time,
        per_sample=per_sample,
        ttft_stats=compute_stats(ttfts),
        tps_stats=compute_stats(tps_list),
        gpu_util_stats=compute_stats(gpu_utils),
        gpu_mem_stats=compute_stats(gpu_mems),
        ragas_faithfulness_stats=compute_stats(_ragas_stat_samples("faithfulness")),
        ragas_answer_relevancy_stats=compute_stats(_ragas_stat_samples("answer_relevancy")),
        ragas_answer_correctness_stats=compute_stats(_ragas_stat_samples("answer_correctness")),
        ragas_context_precision_stats=compute_stats(_ragas_stat_samples("context_precision")),
        ragas_context_recall_stats=compute_stats(_ragas_stat_samples("context_recall")),
        ragas_semantic_similarity_stats=compute_stats(_ragas_stat_samples("semantic_similarity")),
        evaluation_error=eval_result.error,
        ragas_valid_sample_counts=eval_result.samples_with_valid_scores or None,
        custom_metric_means=custom_means if custom_means else None,
        custom_stats=custom_stat_summaries if custom_stat_summaries else None,
        reranker_model=config.reranker_model,
        reranker_top_k=config.reranker_top_k if config.reranker_model else None,
        retrieval_strategy=config.retrieval_strategy,
        retrieval_top_k=config.retrieval_top_k,
        dataset_name=config.dataset_name,
        dataset_sample_size=config.dataset_sample_size,
        stage_timings=stage_timings,
        vector_db_backend=config.vector_db_backend,
        total_input_tokens=sum(s.input_tokens for s in per_sample),
        total_output_tokens=sum(s.output_tokens for s in per_sample),
        total_tokens=sum(s.total_tokens for s in per_sample),
        critic_input_tokens=eval_result.critic_input_tokens,
        critic_output_tokens=eval_result.critic_output_tokens,
        critic_total_tokens=eval_result.critic_total_tokens,
        total_estimated_cost_usd=total_estimated_cost,
        avg_estimated_cost_per_answer_usd=(
            total_estimated_cost / len(priced_costs) if priced_costs else None
        ),
        energy_kwh=energy_kwh,
        host_energy_kwh=host_energy_kwh,
        estimated_energy_cost_usd=estimated_energy_cost,
        adapter_metrics=adapter_aggregate_metrics(rag_adapter, all_adapter_diagnostics),
        avg_contexts_per_question=(
            sum(context_counts) / len(context_counts) if context_counts else None
        ),
        max_contexts_per_question=max(context_counts) if context_counts else None,
        avg_context_chars_per_question=(
            sum(context_chars) / len(context_chars) if context_chars else None
        ),
        corpus_parser=config.corpus_parser or None,
        parser_version=config.parser_version,
        dataset_license=config.dataset_license,
        lineage=run_lineage.as_dict(),
    )
    return benchmark_result


def _merge_custom_metric_results(
    custom_result: CustomMetricsResult,
    metric_means: dict[str, float],
    per_sample: list[dict[str, float | None]],
    samples_with_valid_scores: dict[str, int],
    error_note: str | None = None,
    skip_none: bool = False,
) -> CustomMetricsResult:
    """Merge extra metric scores into a ``CustomMetricsResult``.

    Shared by the gold-doc retrieval metrics and ``relevant_sentence_recall``
    merges so both stay in sync. ``skip_none`` drops ``None`` entries (metrics
    that are invalid for a sample) instead of carrying them into the per-sample
    scores; ``error_note`` is appended to the result's error message.
    """
    merged_means = dict(custom_result.metric_means)
    merged_means.update(metric_means)

    merged_valid = dict(custom_result.samples_with_valid_scores)
    merged_valid.update(samples_with_valid_scores)

    merged_per_sample: list[dict[str, float | None]] = []
    max_len = max(len(custom_result.per_sample), len(per_sample))
    for i in range(max_len):
        scores: dict[str, float | None] = {}
        if i < len(custom_result.per_sample):
            scores.update(custom_result.per_sample[i])
        if i < len(per_sample):
            for key, value in per_sample[i].items():
                if skip_none and value is None:
                    continue
                scores[key] = value
        merged_per_sample.append(scores)

    error = custom_result.error
    if error_note:
        error = f"{error}; {error_note}" if error else error_note

    return CustomMetricsResult(
        metric_means=merged_means,
        per_sample=merged_per_sample,
        samples_with_valid_scores=merged_valid,
        error=error,
    )


def _with_relevant_sentence_recall(
    custom_result: CustomMetricsResult,
    sample_metadata: list[dict],
    retrieved_contexts: list[list[str]],
) -> CustomMetricsResult:
    """Merge ``relevant_sentence_recall`` into custom metrics when RAGBench
    sentence labels are present.

    Datasets without ``all_relevant_sentence_keys`` / ``documents_sentences``
    metadata contribute no scores, so the metric simply stays absent instead
    of erroring or reporting zeros.
    """
    recall_result = compute_relevant_sentence_recall(
        retrieved_contexts, sample_metadata
    )
    if not recall_result.metric_means:
        return custom_result

    console.print(
        "  [dim]relevant_sentence_recall: "
        f"{recall_result.metric_means['relevant_sentence_recall']:.3f} "
        f"(over {recall_result.samples_with_valid_scores} "
        "sample(s) with relevant sentences)[/dim]"
    )
    per_sample: list[dict[str, float | None]] = []
    for value in recall_result.per_sample:
        per_sample.append(
            {} if value is None else {"relevant_sentence_recall": value}
        )
    return _merge_custom_metric_results(
        custom_result,
        metric_means=recall_result.metric_means,
        per_sample=per_sample,
        samples_with_valid_scores={
            "relevant_sentence_recall": recall_result.samples_with_valid_scores
        },
        skip_none=True,
    )


def _judge_free_metrics_enabled(config) -> bool:
    return any(
        getattr(config, switch, False)
        for switch in (
            "copy_ceiling_enabled",
            "evidence_attribution_enabled",
            "answerability_enabled",
        )
    )


def _judge_free_embedder(config):
    """The run's embedder (by its embedding config) for evidence attribution."""
    from benchmark.embedding import get_embedding_model

    return get_embedding_model(
        config.embedding_model,
        config.embedding_base_url(),
        config.embedding_api_key(),
        provider=config.embedding_provider,
    )


def _with_judge_free_metrics(
    custom_result: CustomMetricsResult,
    config,
    ground_truths: list[str],
    answers: list[str],
    contexts: list[list[str]],
    categories: list[str | None],
) -> CustomMetricsResult:
    """Merge the enabled judge-free metric families (#137) into custom metrics.

    None of them calls an LLM; only evidence attribution embeds text. An
    embedder that cannot be built leaves attribution absent with a warning.
    """
    from benchmark.judge_free_metrics import (
        compute_answerability_metrics,
        compute_copy_ceiling_metrics,
        compute_evidence_attribution_metrics,
    )

    results = []
    notes: list[str] = []
    if config.copy_ceiling_enabled:
        results.append(
            compute_copy_ceiling_metrics(
                ground_truths,
                answers,
                contexts,
                max_window=config.copy_ceiling_max_window_sentences,
                categories=categories,
            )
        )
    if config.evidence_attribution_enabled:
        try:
            embed_documents = _judge_free_embedder(config).embed_documents
        except Exception as exc:  # noqa: BLE001 - a missing embedder is a skip
            embed_documents = None
            notes.append(f"Evidence attribution skipped: no embedder ({exc})")
        results.append(
            compute_evidence_attribution_metrics(
                answers,
                contexts,
                embed_documents=embed_documents,
                threshold=config.evidence_attribution_threshold,
                embedder_name=f"{config.embedding_provider}/{config.embedding_model}",
            )
        )
    if config.answerability_enabled:
        results.append(
            compute_answerability_metrics(
                ground_truths,
                answers,
                contexts,
                categories=categories,
                threshold=config.answerability_sufficiency_threshold,
            )
        )

    for result in results:
        if result.metric_means:
            console.print(
                "  [dim]Judge-free metrics: "
                + ", ".join(
                    f"{key}={value:.3f}" for key, value in result.metric_means.items()
                )
                + "[/dim]"
            )
        custom_result = _merge_custom_metric_results(
            custom_result,
            metric_means=result.metric_means,
            per_sample=result.per_sample,
            samples_with_valid_scores=result.samples_with_valid_scores,
            skip_none=True,
        )
    for note in notes:
        console.print(f"  [yellow]{note}[/yellow]")
    return custom_result


def _with_gold_doc_retrieval_metrics(
    custom_result: CustomMetricsResult,
    gold_doc_ids: list[str | None],
    retrieved_metadata: list[list[dict]],
    sample_metadata: list[dict] | None = None,
    retrieved_contexts: list[list[str]] | None = None,
) -> CustomMetricsResult:
    gold_result = compute_gold_doc_retrieval_metrics(
        gold_doc_ids,
        retrieved_metadata,
        sample_metadata=sample_metadata,
        retrieved_contexts=retrieved_contexts,
        k_values=[1, 3, 5, 10],
    )
    error_note = (
        f"Gold-doc retrieval metrics skipped {gold_result.skipped_samples} "
        "sample(s) without gold_doc_id."
        if gold_result.skipped_samples
        else None
    )
    return _merge_custom_metric_results(
        custom_result,
        metric_means=gold_result.metric_means,
        per_sample=gold_result.per_sample,
        samples_with_valid_scores=gold_result.samples_with_valid_scores,
        error_note=error_note,
    )


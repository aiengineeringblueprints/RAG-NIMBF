"""MLflow experiment tracking for RAG benchmark runs."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import mlflow

from benchmark.gold_retrieval_metrics import doc_ndcg_at_k, doc_recall_at_k
from benchmark.lineage.runs import (
    LINEAGE_ARTIFACT_DIR,
    LINEAGE_FILE,
    SAMPLES_FILE,
    lineage_samples,
    lineage_tags,
)
from benchmark.reporting.models import BenchmarkResultExtended

logger = logging.getLogger(__name__)

_FALLBACK_TRACKING_URI = "sqlite:///mlflow.db"
_DEFAULT_TRACKING_URI = "http://localhost:5000"


def resolve_tracking_uri() -> str:
    """Resolve the MLflow tracking URI from the environment.

    Only ``http://``/``https://`` URIs are probed for a reachable MLflow
    server; if the probe fails, the repo-root SQLite store is used as a
    fallback with a warning. Every other URI (``sqlite:``, ``file:``,
    ``postgresql://``, ``databricks``, ...) is used as-is, without probing.
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", _DEFAULT_TRACKING_URI)

    if not tracking_uri.startswith(("http://", "https://")):
        return tracking_uri

    try:
        import requests

        requests.get(
            f"{tracking_uri}/api/2.0/mlflow/experiments/search", timeout=2
        )
    except Exception:
        logger.warning(
            "MLflow server at %s unreachable, falling back to %s",
            tracking_uri,
            _FALLBACK_TRACKING_URI,
        )
        tracking_uri = _FALLBACK_TRACKING_URI
    return tracking_uri


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def setup_mlflow() -> str:
    """Configure MLflow experiment settings after tracing is initialized.

    Sets the experiment name to RAG-Benchmark. Called after setup_tracing()
    which handles the tracking URI.
    """
    configured_uri = os.getenv("MLFLOW_TRACKING_URI", _DEFAULT_TRACKING_URI)
    # Try server connection for HTTP URIs, fall back to SQLite. Non-HTTP URIs
    # (e.g. an explicitly configured SQLite URI, pinned by tests via conftest)
    # are used as-is.
    tracking_uri = resolve_tracking_uri()
    if tracking_uri != configured_uri:
        mlflow.set_tracking_uri(tracking_uri)

    if os.getenv("MLFLOW_ENABLE_SYSTEM_METRICS", "false").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        try:
            mlflow.enable_system_metrics_logging()
            logger.info("MLflow system metrics logging enabled")
        except Exception as exc:
            logger.warning("Could not enable MLflow system metrics logging: %s", exc)

    mlflow.set_experiment("RAG-Benchmark")
    logger.info("MLflow experiment: RAG-Benchmark (URI: %s)", tracking_uri)
    return tracking_uri


def _flatten_ragas_stats(
    result: BenchmarkResultExtended,
) -> dict[str, float | None]:
    """Return flat ``{metric_stat: value}`` dict for RAGAS stat summaries."""
    flat: dict[str, float | None] = {}
    for key, stats in [
        ("ragas_faithfulness", result.ragas_faithfulness_stats),
        ("ragas_answer_relevancy", result.ragas_answer_relevancy_stats),
        ("ragas_answer_correctness", result.ragas_answer_correctness_stats),
        ("ragas_context_precision", result.ragas_context_precision_stats),
        ("ragas_context_recall", result.ragas_context_recall_stats),
        ("ragas_semantic_similarity", result.ragas_semantic_similarity_stats),
    ]:
        if stats is None:
            flat[f"{key}_mean"] = None
            flat[f"{key}_std"] = None
            flat[f"{key}_median"] = None
            flat[f"{key}_min"] = None
            flat[f"{key}_max"] = None
        else:
            flat[f"{key}_mean"] = stats.mean
            flat[f"{key}_std"] = stats.std
            flat[f"{key}_median"] = stats.median
            flat[f"{key}_min"] = stats.min
            flat[f"{key}_max"] = stats.max
    return flat


def _make_run_name(result: BenchmarkResultExtended) -> str:
    """Generate a structured run name from config parameters."""
    llm = result.llm_model.split("/")[-1].replace(":", "_")
    retrieval = result.retrieval_strategy or "unknown"
    template = result.prompt_template
    if result.chunking_strategy == "semantic":
        chunk_label = "semantic"
    else:
        chunk_label = f"cs{result.chunk_size}_co{result.chunk_overlap}"
    return f"{llm}_{result.chunking_strategy}_{chunk_label}_{retrieval}_{template}"


def _make_tags(result: BenchmarkResultExtended) -> dict[str, str]:
    """Build MLflow tags from benchmark result."""
    tags: dict[str, str] = {
        "llm_model": result.llm_model,
        "embedding_model": result.embedding_model,
        "chunking_strategy": result.chunking_strategy,
        "prompt_template": result.prompt_template,
    }
    if result.reranker_model:
        tags["reranker_model"] = result.reranker_model
    if result.retrieval_strategy:
        tags["retrieval_strategy"] = result.retrieval_strategy
    if result.retrieval_top_k is not None:
        tags["retrieval_top_k"] = str(result.retrieval_top_k)
    if result.dataset_name:
        tags["dataset_name"] = result.dataset_name
    if result.vector_db_backend:
        tags["vector_db_backend"] = result.vector_db_backend
    if result.corpus_parser:
        tags["corpus_parser"] = result.corpus_parser
    if result.parser_version:
        tags["parser_version"] = result.parser_version
    if result.dataset_license:
        tags["dataset_license"] = result.dataset_license
    return tags


def _reproducibility_tags(reproducibility_dir: Path | None) -> dict[str, str]:
    """Load searchable MLflow tags from a reproducibility manifest."""
    if reproducibility_dir is None:
        return {}
    manifest_path = reproducibility_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        logger.warning("Could not read reproducibility manifest: %s", exc)
        return {}

    git = manifest.get("git") or {}
    python_info = manifest.get("python") or {}
    tags: dict[str, str] = {
        "reproducibility_hash": hashlib.sha256(raw).hexdigest()[:16],
    }
    if git.get("commit"):
        tags["git_commit"] = str(git["commit"])
    if git.get("branch"):
        tags["git_branch"] = str(git["branch"])
    tags["git_dirty"] = str(bool(git.get("dirty"))).lower()
    if python_info.get("platform"):
        tags["python_platform"] = str(python_info["platform"])[:250]
    return tags


def log_benchmark_run(
    result: BenchmarkResultExtended,
    reproducibility_dir: Path | None = None,
    *,
    nested: bool | None = None,
) -> str | None:
    """Log a single benchmark configuration as one MLflow run.

    Parameters
    ----------
    result:
        The fully aggregated benchmark result for one config.
    reproducibility_dir:
        Optional directory containing manifest/package artifacts for reruns.
    nested:
        Whether to create this as a nested child run. ``None`` auto-nests
        when a parent MLflow run is already active.
    """
    experiment_name = "RAG-Benchmark"
    mlflow.set_experiment(experiment_name)

    tags = _make_tags(result)
    tags.update(_reproducibility_tags(reproducibility_dir))
    tags.update(lineage_tags(result.lineage, result.config_name))

    params: dict[str, Any] = {
        "chunk_size": result.chunk_size if result.chunk_size is not None else "n/a",
        "chunk_overlap": result.chunk_overlap if result.chunk_overlap is not None else "n/a",
        "num_chunks": result.num_chunks,
        "num_questions": result.num_questions,
    }
    if result.reranker_top_k is not None:
        params["reranker_top_k"] = result.reranker_top_k
    if result.retrieval_strategy:
        params["retrieval_strategy"] = result.retrieval_strategy
    if result.retrieval_top_k is not None:
        params["retrieval_top_k"] = result.retrieval_top_k
    if result.dataset_name:
        params["dataset_name"] = result.dataset_name
    if result.dataset_sample_size is not None:
        params["dataset_sample_size"] = result.dataset_sample_size
    if result.vector_db_backend:
        params["vector_db_backend"] = result.vector_db_backend

    metrics: dict[str, float] = {
        "avg_ttft_seconds": result.avg_ttft_seconds,
        "avg_tokens_per_second": result.avg_tokens_per_second,
        "total_time_seconds": result.total_time_seconds,
        "total_input_tokens": result.total_input_tokens,
        "total_output_tokens": result.total_output_tokens,
        "total_tokens": result.total_tokens,
        "critic_input_tokens": result.critic_input_tokens,
        "critic_output_tokens": result.critic_output_tokens,
        "critic_total_tokens": result.critic_total_tokens,
    }

    # Optional GPU metrics
    if result.avg_gpu_utilization_pct is not None:
        metrics["avg_gpu_utilization_pct"] = result.avg_gpu_utilization_pct
    if result.avg_gpu_memory_used_mb is not None:
        metrics["avg_gpu_memory_used_mb"] = result.avg_gpu_memory_used_mb
    if result.total_estimated_cost_usd is not None:
        metrics["total_estimated_cost_usd"] = result.total_estimated_cost_usd
    if result.avg_estimated_cost_per_answer_usd is not None:
        metrics["avg_estimated_cost_per_answer_usd"] = result.avg_estimated_cost_per_answer_usd
    for key in (
        "avg_contexts_per_question",
        "max_contexts_per_question",
        "avg_context_chars_per_question",
    ):
        value = getattr(result, key)
        if value is not None:
            metrics[key] = float(value)
    if result.avg_gpu_power_w is not None:
        metrics["avg_gpu_power_w"] = result.avg_gpu_power_w
    if result.energy_kwh is not None:
        metrics["energy_kwh"] = result.energy_kwh
    if result.host_energy_kwh is not None:
        metrics["host_energy_kwh"] = result.host_energy_kwh
    if result.estimated_energy_cost_usd is not None:
        metrics["estimated_energy_cost_usd"] = result.estimated_energy_cost_usd
    if result.gpu_power_stats is not None:
        for stat_name, stat_value in [
            ("gpu_power_mean", result.gpu_power_stats.mean),
            ("gpu_power_std", result.gpu_power_stats.std),
            ("gpu_power_median", result.gpu_power_stats.median),
            ("gpu_power_min", result.gpu_power_stats.min),
            ("gpu_power_max", result.gpu_power_stats.max),
        ]:
            metrics[stat_name] = stat_value

    if result.stage_timings:
        for key, value in result.stage_timings.items():
            metrics[f"stage_{key}_seconds"] = value

    if result.llm_performance_metrics:
        for key, value in result.llm_performance_metrics.items():
            if math.isfinite(value):
                metrics[f"llm_perf_{key}"] = value
    if result.adapter_metrics:
        for key, value in result.adapter_metrics.items():
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                metrics[f"adapter_{key}"] = float(value)

    # RAGAS mean metrics
    for key, value in [
        ("ragas_faithfulness", result.ragas_faithfulness),
        ("ragas_answer_relevancy", result.ragas_answer_relevancy),
        ("ragas_answer_correctness", result.ragas_answer_correctness),
        ("ragas_context_precision", result.ragas_context_precision),
        ("ragas_context_recall", result.ragas_context_recall),
        ("ragas_semantic_similarity", result.ragas_semantic_similarity),
    ]:
        if value is not None:
            metrics[key] = value

    # RAGAS detailed stats (mean, std, min, max, median)
    for stat_name, stat_value in _flatten_ragas_stats(result).items():
        if stat_value is not None:
            metrics[stat_name] = stat_value

    def _mlflow_safe(key: str) -> str:
        """Sanitize metric key for MLflow (no ``@`` allowed)."""
        return key.replace("@", "_at_")

    # Custom metrics (IR + NLG) means
    if result.custom_metric_means:
        for key, value in result.custom_metric_means.items():
            metrics[f"custom_{_mlflow_safe(key)}"] = value

    # Custom metrics stats
    if result.custom_stats:
        for key, stats in result.custom_stats.items():
            if stats is not None:
                safe = _mlflow_safe(key)
                metrics[f"custom_{safe}_mean"] = stats.mean
                metrics[f"custom_{safe}_std"] = stats.std
                metrics[f"custom_{safe}_median"] = stats.median
                metrics[f"custom_{safe}_min"] = stats.min
                metrics[f"custom_{safe}_max"] = stats.max

    # Latency / throughput stats
    for prefix, stats in [
        ("ttft", result.ttft_stats),
        ("tps", result.tps_stats),
        ("gpu_util", result.gpu_util_stats),
        ("gpu_mem", result.gpu_mem_stats),
    ]:
        if stats is not None:
            metrics[f"{prefix}_mean"] = stats.mean
            metrics[f"{prefix}_std"] = stats.std
            metrics[f"{prefix}_median"] = stats.median
            metrics[f"{prefix}_min"] = stats.min
            metrics[f"{prefix}_max"] = stats.max

    run_name = _make_run_name(result)
    nested_run = bool(mlflow.active_run()) if nested is None else nested
    with mlflow.start_run(run_name=run_name, tags=tags, nested=nested_run) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        # Log per-sample results as a CSV artifact
        if result.per_sample:
            _log_per_sample_csv(result, run.info.run_id)

        if reproducibility_dir is not None and reproducibility_dir.exists():
            mlflow.log_artifacts(str(reproducibility_dir), artifact_path="reproducibility")

        _log_lineage(result)

        if result.evaluation_error:
            mlflow.set_tag("evaluation_error", result.evaluation_error)
        if result.llm_performance_error:
            mlflow.set_tag("llm_performance_error", result.llm_performance_error[:5000])
        if result.llm_performance_artifact:
            artifact_path = Path(result.llm_performance_artifact)
            if artifact_path.exists():
                mlflow.log_artifact(str(artifact_path), artifact_path="llm_performance")

        _link_sample_traces(result, run.info.run_id)
        _log_classic_retriever_metrics(result)

        logger.info(
            "Logged MLflow run %s for config '%s'", run.info.run_id, result.config_name
        )
        return run.info.run_id


def _log_lineage(result: BenchmarkResultExtended) -> None:
    """Lineage + text-free per-sample metrics, so runs compare by run ID (#65)."""
    if result.lineage is None:
        return
    mlflow.log_dict(result.lineage, f"{LINEAGE_ARTIFACT_DIR}/{LINEAGE_FILE}")
    samples = lineage_samples([dataclasses.asdict(s) for s in result.per_sample])
    mlflow.log_dict(
        {"samples": samples, "run_errors": {"evaluation_error": result.evaluation_error}},
        f"{LINEAGE_ARTIFACT_DIR}/{SAMPLES_FILE}",
    )


def _link_sample_traces(result: BenchmarkResultExtended, run_id: str) -> None:
    """Link per-sample traces (issue #42) to this config's run.

    Traces are recorded while the worker's parent run is active, i.e. before
    the config run exists; linking makes them show up on the config run.
    """
    if not result.trace_ids:
        return
    try:
        client = mlflow.MlflowClient()
        trace_ids = list(result.trace_ids)
        # The tracking API caps a single link call at 100 traces.
        for start in range(0, len(trace_ids), 100):
            client.link_traces_to_run(trace_ids[start:start + 100], run_id)
        mlflow.set_tag("mlflow_tracing", f"linked_{len(trace_ids)}")
    except Exception as exc:
        mlflow.set_tag("mlflow_tracing", "link_failed")
        logger.warning("Linking traces to run %s failed (non-fatal): %s", run_id, exc)


def _log_per_sample_csv(result: BenchmarkResultExtended, run_id: str) -> None:
    """Write per-sample data to a CSV and log it as an artifact."""
    import csv
    import tempfile
    from pathlib import Path

    ragas_keys = [
        "faithfulness",
        "semantic_similarity",
        "context_recall",
        # "answer_relevancy",
        # "answer_correctness",
        # "context_precision",
    ]

    # Collect all custom metric keys across samples
    custom_keys: list[str] = []
    seen_custom: set[str] = set()
    for sample in result.per_sample:
        if sample.custom_scores:
            for k in sample.custom_scores:
                if k not in seen_custom:
                    custom_keys.append(k)
                    seen_custom.add(k)

    tmpdir = Path(tempfile.mkdtemp())
    csv_path = tmpdir / "per_sample_results.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [
            "question",
            "ground_truth",
            "answer",
            "contexts_json",
            "ttft_seconds",
            "total_seconds",
            "token_count",
            "tokens_per_second",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "estimated_cost_usd",
            "retrieval_metadata_json",
            "adapter_diagnostics_json",
        ] + [f"ragas_{k}" for k in ragas_keys] + [f"custom_{k}" for k in custom_keys]
        writer.writerow(header)

        for sample in result.per_sample:
            row = [
                sample.question,
                sample.ground_truth,
                sample.answer,
                json.dumps(
                    list(sample.contexts), ensure_ascii=False, default=str
                ),
                sample.ttft_seconds,
                sample.total_seconds,
                sample.token_count,
                sample.tokens_per_second,
                sample.input_tokens,
                sample.output_tokens,
                sample.total_tokens,
                sample.estimated_cost_usd if sample.estimated_cost_usd is not None else "",
                json.dumps(sample.retrieval_metadata, ensure_ascii=False, default=str),
                json.dumps(sample.adapter_diagnostics or {}, ensure_ascii=False, default=str),
            ] + [sample.ragas_scores.get(k, "") for k in ragas_keys] + [
                (sample.custom_scores or {}).get(k, "") for k in custom_keys
            ]
            writer.writerow(row)

    mlflow.log_artifact(str(csv_path), artifact_path="data")
    logger.debug("Logged per-sample CSV artifact to run %s", run_id)


def _log_classic_retriever_metrics(result: BenchmarkResultExtended) -> None:
    """Log MLflow retrieval metrics when gold and retrieved doc IDs exist."""
    if not _env_flag("MLFLOW_CLASSIC_RETRIEVER_METRICS_ENABLED", True):
        mlflow.set_tag("mlflow_classic_retriever_metrics", "disabled")
        return
    rows = [
        {
            "query": sample.question,
            "retrieved_doc_ids": list(sample.retrieved_doc_ids),
            "ground_truth_doc_ids": list(sample.ground_truth_doc_ids),
        }
        for sample in result.per_sample
        if sample.retrieved_doc_ids and sample.ground_truth_doc_ids
    ]
    if not rows:
        mlflow.set_tag("mlflow_classic_retriever_metrics", "skipped_no_doc_ids")
        return

    try:
        k = result.retrieval_top_k or max(len(row["retrieved_doc_ids"]) for row in rows)
        metric_values = _classic_retriever_metric_means(rows, k)
        mlflow.log_metrics(metric_values)
        mlflow.set_tag("mlflow_classic_retriever_metrics", "logged")
        logger.info(
            "Logged classic retriever metrics: %s metrics",
            len(metric_values),
        )
    except Exception as exc:
        mlflow.set_tag("mlflow_classic_retriever_metrics", "failed")
        logger.warning("Classic MLflow retriever metrics failed (non-fatal): %s", exc)


def _classic_retriever_metric_means(rows: list[dict[str, Any]], k: int) -> dict[str, float]:
    """Compute retrieval metrics without MLflow's deprecated evaluator API."""
    if k <= 0:
        raise ValueError("k must be positive for retriever metrics")

    precision_scores: list[float] = []
    recall_scores: list[float] = []
    ndcg_scores: list[float] = []

    for row in rows:
        retrieved = [str(doc_id) for doc_id in row["retrieved_doc_ids"][:k]]
        targets = {str(doc_id) for doc_id in row["ground_truth_doc_ids"]}
        if not targets:
            continue

        # Several chunks of one document share its id: credit each target
        # document once, at its first rank, so no metric can exceed 1 (#83).
        precision_scores.append(len(targets.intersection(retrieved)) / k)
        recall_scores.append(doc_recall_at_k(targets, retrieved, k))
        ndcg_scores.append(doc_ndcg_at_k(targets, retrieved, k))

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        f"classic_precision_at_{k}": mean(precision_scores),
        f"classic_recall_at_{k}": mean(recall_scores),
        f"classic_ndcg_at_{k}": mean(ndcg_scores),
    }


def log_genai_eval(result: BenchmarkResultExtended) -> None:
    """Log a GenAI evaluation dataset for the MLflow eval-monitor dashboard.

    Creates an eval DataFrame from per-sample results and logs it via
    mlflow.evaluate() with built-in scorers. This is additive — it does
    not replace the RAGAS or custom metrics computation.
    """
    if not result.per_sample:
        logger.warning("No per-sample data — skipping GenAI eval logging")
        return

    try:
        import pandas as pd

        eval_data = pd.DataFrame({
            "inputs": [s.question for s in result.per_sample],
            "predictions": [s.answer for s in result.per_sample],
            "contexts": [list(s.contexts) for s in result.per_sample],
            "ground_truth": [s.ground_truth for s in result.per_sample],
        })

        with mlflow.start_run(
            run_name=_make_run_name(result) + "_eval",
            tags=_make_tags(result),
            nested=bool(mlflow.active_run()),
        ):
            eval_result = mlflow.evaluate(
                data=eval_data,
                targets="ground_truth",
                predictions="predictions",
                evaluators="default",
            )
            logger.info(
                "GenAI eval logged: %s metrics", len(eval_result.metrics)
            )
    except Exception as e:
        logger.warning("GenAI eval logging failed (non-fatal): %s", e)


def log_plots_to_mlflow(results_dir: Path, run_name_prefix: str = "plots") -> None:
    """Backward-compatible wrapper for aggregate artifact logging."""
    log_aggregate_artifacts_to_mlflow(results_dir, run_name=run_name_prefix)


def _strip_samples_file_references(obj: Any) -> Any:
    """Recursively remove ``samples_file`` keys (sidecars not uploaded)."""
    if isinstance(obj, dict):
        return {
            k: _strip_samples_file_references(v)
            for k, v in obj.items()
            if k != "samples_file"
        }
    if isinstance(obj, list):
        return [_strip_samples_file_references(v) for v in obj]
    return obj


def log_aggregate_artifacts_to_mlflow(
    results_dir: Path,
    *,
    run_name: str = "run_summary",
    reproducibility_dir: Path | None = None,
    config_run_ids: dict[str, str | None] | None = None,
) -> None:
    """Log sweep-level material, not full per-config payloads (issue #66).

    The aggregate run keeps summary reports, plots, the reproducibility
    bundle, and a ``config_run_links.json`` map from config name to its
    MLflow run ID. Full per-sample data stays on each configuration run
    (canonical per-sample artifacts there); the heavy
    ``*.samples.json.gz`` sidecars are deliberately NOT re-uploaded here.
    """
    if not results_dir.exists():
        logger.warning("Results directory does not exist: %s", results_dir)
        return

    artifact_groups: list[tuple[Path, str]] = []

    for path in sorted(results_dir.glob("benchmark_*.json")):
        artifact_groups.append((path, "reports"))

    repro_dir = reproducibility_dir or (results_dir / "reproducibility")

    try:
        tags = {"type": "aggregate", "results_dir": str(results_dir)}
        tags.update(_reproducibility_tags(repro_dir))
        with mlflow.start_run(
            run_name=run_name,
            tags=tags,
            nested=bool(mlflow.active_run()),
        ) as run:
            for path, artifact_path in artifact_groups:
                if artifact_path == "reports" and path.suffix == ".json":
                    # Strip dangling ``samples_file`` references: the
                    # heavy samples sidecars are not uploaded (#66), so
                    # a downloaded copy must still load cleanly.
                    try:
                        payload = _strip_samples_file_references(
                            json.loads(path.read_text())
                        )
                    except (OSError, json.JSONDecodeError) as exc:
                        logger.warning(
                            "Could not sanitize %s (%s); uploading as-is",
                            path,
                            exc,
                        )
                        mlflow.log_artifact(str(path), artifact_path=artifact_path)
                    else:
                        mlflow.log_dict(payload, f"{artifact_path}/{path.name}")
                else:
                    mlflow.log_artifact(str(path), artifact_path=artifact_path)
            if config_run_ids:
                links = {
                    name: run_id
                    for name, run_id in config_run_ids.items()
                    if run_id
                }
                if links:
                    mlflow.log_dict(links, "reports/config_run_links.json")
            if repro_dir.exists():
                mlflow.log_artifacts(str(repro_dir), artifact_path="reproducibility")
            mlflow.log_metric("num_logged_artifacts", float(len(artifact_groups)))
            logger.info(
                "Logged %d aggregate artifacts to MLflow run %s",
                len(artifact_groups),
                run.info.run_id,
            )
    except Exception as e:
        logger.warning("Failed to log aggregate artifacts to MLflow (non-fatal): %s", e)


def log_parsing_run(
    summary: dict[str, Any],
    reproducibility_dir: Path | None = None,
    *,
    nested: bool | None = None,
) -> str | None:
    """Log one parsing benchmark cell as a nested MLflow child run.

    Mirrors the RAG-run hierarchy: the worker opens the parent run and each
    parser×dataset cell becomes a nested child with per-cell metrics and
    provenance tags (parser identity, dataset license, match algorithm).
    """
    experiment_name = "RAG-Benchmark"
    mlflow.set_experiment(experiment_name)

    dataset = summary.get("dataset") or {}
    match_algorithm = summary.get("match_algorithm") or {}
    tags: dict[str, str] = {
        "type": "parsing_cell",
        "benchmark_stage": "parsing",
        "config_name": str(summary.get("config_name", "")),
        "parser": str(summary.get("parser", "")),
    }
    if summary.get("parser_version") is not None:
        tags["parser_version"] = str(summary["parser_version"])
    if dataset.get("license"):
        tags["dataset_license"] = str(dataset["license"])
        tags["dataset_research_only"] = str(
            bool(dataset.get("research_only"))
        )
    if match_algorithm.get("version"):
        tags["match_algorithm"] = str(match_algorithm["version"])

    params: dict[str, Any] = {
        "dataset_name": dataset.get("name"),
        "num_documents": summary.get("num_documents"),
        "num_scored_documents": summary.get("num_scored_documents"),
    }

    metrics = {
        str(name): float(value)
        for name, value in (summary.get("metrics") or {}).items()
        if isinstance(value, (int, float))
    }
    for category, entry in (summary.get("per_category") or {}).items():
        for name, value in (entry.get("metrics") or {}).items():
            if isinstance(value, (int, float)):
                metrics[f"{category}_{name}"] = float(value)

    auto_nest = nested if nested is not None else bool(mlflow.active_run())
    try:
        with mlflow.start_run(
            run_name=f"parsing_{summary.get('config_name', 'cell')}",
            tags={key: value[:250] for key, value in tags.items()},
            nested=auto_nest,
        ) as run:
            mlflow.log_params(params)
            if metrics:
                mlflow.log_metrics(metrics)
            if reproducibility_dir and Path(reproducibility_dir).exists():
                mlflow.log_artifacts(
                    str(reproducibility_dir), artifact_path="reproducibility"
                )
            return run.info.run_id
    except Exception as e:
        logger.warning("Failed to log parsing run to MLflow (non-fatal): %s", e)
        return None

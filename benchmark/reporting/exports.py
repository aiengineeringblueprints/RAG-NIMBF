from __future__ import annotations

import gzip
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from benchmark.reporting.models import (
    BenchmarkResultExtended,
    BenchmarkRun,
    StatSummary,
)
from benchmark.reporting.analysis import RankTable


def _stats_to_dict(s: StatSummary | None) -> dict | None:
    if s is None:
        return None
    return {
        "mean": s.mean,
        "std": s.std,
        "min": s.min,
        "max": s.max,
        "median": s.median,
        "count": s.count,
    }


def _result_to_dict(r: BenchmarkResultExtended) -> dict:
    d = {}
    # Old fields (backward compatible keys)
    for key in (
        "config_name", "llm_model", "embedding_model", "prompt_template",
        "chunking_strategy",
        "chunk_size", "chunk_overlap", "num_chunks", "num_questions",
        "ragas_faithfulness", "ragas_answer_relevancy", "ragas_answer_correctness",
        "ragas_context_precision", "ragas_context_recall", "ragas_semantic_similarity",
    ):
        val = getattr(r, key)
        d[key] = val
    d["stage_timings"] = r.stage_timings or {}
    d["vector_db_backend"] = r.vector_db_backend
    d["total_input_tokens"] = r.total_input_tokens
    d["total_output_tokens"] = r.total_output_tokens
    d["total_tokens"] = r.total_tokens
    d["critic_input_tokens"] = r.critic_input_tokens
    d["critic_output_tokens"] = r.critic_output_tokens
    d["critic_total_tokens"] = r.critic_total_tokens
    d["total_estimated_cost_usd"] = r.total_estimated_cost_usd
    d["avg_estimated_cost_per_answer_usd"] = r.avg_estimated_cost_per_answer_usd
    d["llm_performance_metrics"] = r.llm_performance_metrics or {}
    d["llm_performance_artifact"] = r.llm_performance_artifact
    d["llm_performance_error"] = r.llm_performance_error
    d["adapter_metrics"] = r.adapter_metrics or {}
    d["avg_contexts_per_question"] = r.avg_contexts_per_question
    d["max_contexts_per_question"] = r.max_contexts_per_question
    d["avg_context_chars_per_question"] = r.avg_context_chars_per_question

    # Stats summary (quality metrics only)
    d["stats"] = {
        "ragas_faithfulness": _stats_to_dict(r.ragas_faithfulness_stats),
        "ragas_answer_relevancy": _stats_to_dict(r.ragas_answer_relevancy_stats),
        "ragas_answer_correctness": _stats_to_dict(r.ragas_answer_correctness_stats),
        "ragas_context_precision": _stats_to_dict(r.ragas_context_precision_stats),
        "ragas_context_recall": _stats_to_dict(r.ragas_context_recall_stats),
        "ragas_semantic_similarity": _stats_to_dict(r.ragas_semantic_similarity_stats),
    }

    # Per-sample data
    d["per_sample"] = [
        {
            "question": s.question,
            "ground_truth": s.ground_truth,
            "answer": s.answer,
            "contexts": list(s.contexts),
            "retrieval_metadata": list(s.retrieval_metadata),
            "adapter_diagnostics": s.adapter_diagnostics or {},
            "retrieved_doc_ids": list(s.retrieved_doc_ids),
            "ground_truth_doc_ids": list(s.ground_truth_doc_ids),
            "ragas_scores": s.ragas_scores,
            "custom_scores": s.custom_scores or {},
            "answer_valid": s.answer_valid,
            "ttft_seconds": s.ttft_seconds,
            "total_seconds": s.total_seconds,
            "token_count": s.token_count,
            "tokens_per_second": s.tokens_per_second,
            "input_tokens": s.input_tokens,
            "output_tokens": s.output_tokens,
            "total_tokens": s.total_tokens,
            "estimated_cost_usd": s.estimated_cost_usd,
            "sample_id": s.sample_id,
            "category": s.category,
        }
        for s in r.per_sample
    ]
    d["lineage"] = r.lineage

    # Custom metrics (IR + NLG) — averages at top level alongside RAGAS
    if r.custom_metric_means:
        for key, value in r.custom_metric_means.items():
            d[key] = value
    if r.custom_stats:
        d["custom_stats"] = {
            key: _stats_to_dict(stats) for key, stats in r.custom_stats.items()
        }

    return d


def _run_to_dict(run: BenchmarkRun) -> dict:
    return {
        "timestamp": run.timestamp,
        "num_configs": len(run.results),
        "dataset": {
            "name": run.dataset_name,
            "subset": run.dataset_subset,
            "sample_size": run.dataset_sample_size,
        },
        "system_info": run.system_info,
        "results": [_result_to_dict(r) for r in run.results],
    }


def save_json_report(run: BenchmarkRun, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    filepath = results_dir / f"benchmark_{run.timestamp}.json"
    return write_json_report(run, filepath)


def write_json_report(run: BenchmarkRun, filepath: Path) -> Path:
    """Write ``run`` in the benchmark JSON schema to an explicit path.

    The JSON keeps only the summary; per-sample data goes to a gzipped
    sidecar (see ``samples_path``). ``load_json_report`` joins both again.
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    _write_split_report(_run_to_dict(run), filepath)
    return filepath


def samples_path(filepath: Path) -> Path:
    """Sidecar holding the per-sample data of the report at ``filepath``."""
    return filepath.with_name(f"{filepath.stem}.samples.json.gz")


def _write_split_report(report: dict, filepath: Path) -> None:
    # Retrieved contexts dominate the size and repeat across samples and
    # configs, so each distinct text is stored once and referenced by index.
    contexts: dict[str, int] = {}
    per_result = []
    summary_results = []
    for result in report.get("results", []):
        if "per_sample" not in result:
            per_result.append(None)
            summary_results.append(result)
            continue
        samples = []
        for sample in result["per_sample"]:
            sample = dict(sample)
            if "contexts" in sample:
                sample["context_ids"] = [
                    contexts.setdefault(c, len(contexts))
                    for c in sample.pop("contexts")
                ]
            samples.append(sample)
        per_result.append(samples)
        summary_results.append({k: v for k, v in result.items() if k != "per_sample"})

    sidecar = samples_path(filepath)
    payload = {"format": 1, "contexts": list(contexts), "results": per_result}
    with gzip.open(sidecar, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"), default=str)

    summary = {**report, "samples_file": sidecar.name, "results": summary_results}
    tmp = filepath.with_name(filepath.name + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    tmp.replace(filepath)


def inline_sample_contexts(samples: list[dict] | None, contexts: list[str]) -> None:
    """Expand a sidecar's ``context_ids`` back into ``contexts``, in place."""
    for sample in samples or []:
        if "context_ids" in sample:
            sample["contexts"] = [contexts[i] for i in sample.pop("context_ids")]


def load_json_report(filepath: Path) -> dict:
    """Load a benchmark report with ``per_sample`` inlined in every result.

    Reads both the split layout and legacy reports with inline samples.
    """
    report = json.loads(Path(filepath).read_text(encoding="utf-8"))
    samples_file = report.pop("samples_file", None)
    if not samples_file:
        return report
    with gzip.open(Path(filepath).with_name(samples_file), "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    contexts = payload["contexts"]
    for result, samples in zip(report["results"], payload["results"]):
        if samples is None:
            continue
        inline_sample_contexts(samples, contexts)
        result["per_sample"] = samples
    return report


def compact_json_report(filepath: Path) -> bool:
    """Rewrite a legacy inline report into the split layout, losslessly.

    Returns False when the report is already split.
    """
    filepath = Path(filepath)
    original = filepath.read_text(encoding="utf-8")
    report = json.loads(original)
    if "samples_file" in report:
        return False
    _write_split_report(report, filepath)
    if load_json_report(filepath) != report:
        filepath.write_text(original, encoding="utf-8")
        samples_path(filepath).unlink(missing_ok=True)
        raise RuntimeError(f"Compacted report {filepath} does not round-trip")
    return True


def save_csv_report(
    results: list[BenchmarkResultExtended], results_dir: Path
) -> tuple[Path, Path | None]:
    results_dir.mkdir(parents=True, exist_ok=True)

    # Summary CSV: one row per config
    summary_rows: list[dict] = []
    for r in results:
        row = {
            "config_name": r.config_name,
            "llm_model": r.llm_model,
            "embedding_model": r.embedding_model,
            "prompt_template": r.prompt_template,
            "chunking_strategy": r.chunking_strategy,
            "chunk_size": r.chunk_size,
            "chunk_overlap": r.chunk_overlap,
            "num_chunks": r.num_chunks,
            "num_questions": r.num_questions,
            "avg_ttft_seconds": r.avg_ttft_seconds,
            "avg_tokens_per_second": r.avg_tokens_per_second,
            "avg_gpu_utilization_pct": r.avg_gpu_utilization_pct,
            "avg_gpu_memory_used_mb": r.avg_gpu_memory_used_mb,
            "avg_gpu_power_w": r.avg_gpu_power_w,
            "energy_kwh": r.energy_kwh,
            "host_energy_kwh": r.host_energy_kwh,
            "estimated_energy_cost_usd": r.estimated_energy_cost_usd,
            "ragas_faithfulness": r.ragas_faithfulness,
            "ragas_answer_relevancy": r.ragas_answer_relevancy,
            "ragas_answer_correctness": r.ragas_answer_correctness,
            "ragas_context_precision": r.ragas_context_precision,
            "ragas_context_recall": r.ragas_context_recall,
            "ragas_semantic_similarity": r.ragas_semantic_similarity,
            "total_time_seconds": r.total_time_seconds,
            "vector_db_backend": r.vector_db_backend,
            "total_input_tokens": r.total_input_tokens,
            "total_output_tokens": r.total_output_tokens,
            "total_tokens": r.total_tokens,
            "critic_input_tokens": r.critic_input_tokens,
            "critic_output_tokens": r.critic_output_tokens,
            "critic_total_tokens": r.critic_total_tokens,
            "total_estimated_cost_usd": r.total_estimated_cost_usd,
            "avg_estimated_cost_per_answer_usd": r.avg_estimated_cost_per_answer_usd,
            "llm_performance_artifact": r.llm_performance_artifact,
            "llm_performance_error": r.llm_performance_error,
            "avg_contexts_per_question": r.avg_contexts_per_question,
            "max_contexts_per_question": r.max_contexts_per_question,
            "avg_context_chars_per_question": r.avg_context_chars_per_question,
        }
        if r.llm_performance_metrics:
            for key, val in r.llm_performance_metrics.items():
                row[f"llm_perf_{key}"] = val
        if r.stage_timings:
            for key, val in r.stage_timings.items():
                row[f"stage_{key}_seconds"] = val
        if r.adapter_metrics:
            for key, val in r.adapter_metrics.items():
                row[f"adapter_{key}"] = (
                    json.dumps(val, ensure_ascii=False)
                    if isinstance(val, (dict, list))
                    else val
                )
        # Custom metric means
        if r.custom_metric_means:
            for key, val in r.custom_metric_means.items():
                row[f"custom_{key}"] = val
        # Add stat summaries
        for metric, stats in (
            ("ttft", r.ttft_stats),
            ("tps", r.tps_stats),
            ("gpu_util", r.gpu_util_stats),
            ("gpu_mem", r.gpu_mem_stats),
            ("faithfulness", r.ragas_faithfulness_stats),
            ("answer_relevancy", r.ragas_answer_relevancy_stats),
            ("answer_correctness", r.ragas_answer_correctness_stats),
            ("context_precision", r.ragas_context_precision_stats),
            ("context_recall", r.ragas_context_recall_stats),
            ("semantic_similarity", r.ragas_semantic_similarity_stats),
        ):
            if stats:
                row[f"{metric}_std"] = stats.std
                row[f"{metric}_min"] = stats.min
                row[f"{metric}_max"] = stats.max
                row[f"{metric}_median"] = stats.median
        summary_rows.append(row)

    summary_path = results_dir / "results_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    # Per-sample CSV
    sample_rows: list[dict] = []
    for r in results:
        for s in r.per_sample:
            sample_rows.append({
                "config_name": r.config_name,
                "question": s.question[:200],
                "ground_truth": s.ground_truth[:200],
                "answer": s.answer[:500],
                "ttft_seconds": s.ttft_seconds,
                "total_seconds": s.total_seconds,
                "token_count": s.token_count,
                "tokens_per_second": s.tokens_per_second,
                "input_tokens": s.input_tokens,
                "output_tokens": s.output_tokens,
                "total_tokens": s.total_tokens,
                "estimated_cost_usd": s.estimated_cost_usd,
                "faithfulness": s.ragas_scores.get("faithfulness"),
                "answer_relevancy": s.ragas_scores.get("answer_relevancy"),
                "answer_correctness": s.ragas_scores.get("answer_correctness"),
                "context_precision": s.ragas_scores.get("context_precision"),
                "context_recall": s.ragas_scores.get("context_recall"),
                "semantic_similarity": s.ragas_scores.get("semantic_similarity"),
                "answer_valid": s.answer_valid,
                "retrieved_doc_ids": ";".join(s.retrieved_doc_ids),
                "ground_truth_doc_ids": ";".join(s.ground_truth_doc_ids),
                "retrieval_metadata_json": json.dumps(
                    s.retrieval_metadata, ensure_ascii=False, default=str
                ),
                "adapter_diagnostics_json": json.dumps(
                    s.adapter_diagnostics or {}, ensure_ascii=False, default=str
                ),
                **{
                    f"custom_{k}": v
                    for k, v in (s.custom_scores or {}).items()
                },
            })

    sample_path: Path | None = None
    if sample_rows:
        sample_path = results_dir / "results_per_sample.csv"
        pd.DataFrame(sample_rows).to_csv(sample_path, index=False)

    return summary_path, sample_path


def save_markdown_report(
    results: list[BenchmarkResultExtended],
    rankings: RankTable,
    results_dir: Path,
    timestamp: str = "",
    dataset_name: str = "",
    dataset_subset: str = "",
    dataset_sample_size: int = 0,
) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    filepath = results_dir / "report.md"

    lines: list[str] = []
    lines.append("# RAG Benchmark Report")
    lines.append("")
    if timestamp:
        lines.append(f"**Date:** {timestamp}")
    if dataset_name or dataset_subset:
        label = dataset_name or "unknown"
        if dataset_subset:
            label += f"/{dataset_subset}"
        lines.append(f"**Dataset:** {label} ({dataset_sample_size} samples)")
    lines.append(f"**Configurations:** {len(results)}")
    lines.append("")

    # Summary table
    lines.append("## Performance Summary")
    lines.append("")
    lines.append("| Config | TTFT (s) | Tok/s | GPU % | Total (s) |")
    lines.append("|--------|----------|-------|-------|-----------|")
    for r in results:
        ttft = _fmt_md(r.avg_ttft_seconds)
        tps = _fmt_md(r.avg_tokens_per_second, ".1f")
        gpu = _fmt_md(r.avg_gpu_utilization_pct, ".1f")
        total = _fmt_md(r.total_time_seconds, ".1f")
        lines.append(f"| {_short(r.config_name)} | {ttft} | {tps} | {gpu} | {total} |")
    lines.append("")

    # RAGAS table: only metrics at least one config computed (a metric
    # deselected via ragas_metrics is absent, not reported as N/A or 0).
    ragas_columns = [
        (label, attr)
        for label, attr in (
            ("Faithfulness", "ragas_faithfulness"),
            ("Semantic Sim.", "ragas_semantic_similarity"),
            ("Ctx Recall", "ragas_context_recall"),
            ("Answer Rel.", "ragas_answer_relevancy"),
            ("Answer Corr.", "ragas_answer_correctness"),
            ("Ctx Precision", "ragas_context_precision"),
        )
        if any(getattr(r, attr) is not None for r in results)
    ]
    if ragas_columns:
        lines.append("## RAGAS Scores")
        lines.append("")
        lines.append("| Config | " + " | ".join(label for label, _ in ragas_columns) + " |")
        lines.append("|--------" + "|------" * len(ragas_columns) + "|")
        for r in results:
            vals = [_fmt_md(getattr(r, attr)) for _, attr in ragas_columns]
            lines.append(f"| {_short(r.config_name)} | " + " | ".join(vals) + " |")
        lines.append("")

    # Custom metrics table
    if results and any(r.custom_metric_means for r in results):
        lines.append("## Custom Metrics (IR + NLG)")
        lines.append("")
        # Collect all metric keys across results
        all_custom_keys: list[str] = []
        seen: set[str] = set()
        for r in results:
            if r.custom_metric_means:
                for k in r.custom_metric_means:
                    if k not in seen:
                        all_custom_keys.append(k)
                        seen.add(k)
        header = "| Config | " + " | ".join(all_custom_keys) + " |"
        sep = "|--------" + ("|----------" * len(all_custom_keys)) + "|"
        lines.append(header)
        lines.append(sep)
        for r in results:
            vals = [_short(r.config_name)]
            if r.custom_metric_means:
                for k in all_custom_keys:
                    vals.append(_fmt_md(r.custom_metric_means.get(k)))
            else:
                vals.extend(["N/A"] * len(all_custom_keys))
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    # Insights
    if rankings.insights:
        lines.append("## Insights")
        lines.append("")
        for insight in rankings.insights:
            lines.append(f"- {insight}")
        lines.append("")

    # Per-config stats
    lines.append("## Detailed Statistics")
    lines.append("")
    for r in results:
        lines.append(f"### {_short(r.config_name)}")
        lines.append("")
        if r.ttft_stats:
            lines.append(f"- TTFT: {r.ttft_stats.mean:.3f}s +/- {r.ttft_stats.std:.3f}s (range: {r.ttft_stats.min:.3f}-{r.ttft_stats.max:.3f})")
        if r.tps_stats:
            lines.append(f"- Throughput: {r.tps_stats.mean:.1f} tok/s +/- {r.tps_stats.std:.1f}")
        for label, stats in (
            ("Faithfulness", r.ragas_faithfulness_stats),
            ("Answer Relevancy", r.ragas_answer_relevancy_stats),
            ("Answer Correctness", r.ragas_answer_correctness_stats),
            ("Context Precision", r.ragas_context_precision_stats),
            ("Context Recall", r.ragas_context_recall_stats),
            ("Semantic Similarity", r.ragas_semantic_similarity_stats),
        ):
            if stats:
                lines.append(f"- {label}: {stats.mean:.3f} +/- {stats.std:.3f} (range: {stats.min:.3f}-{stats.max:.3f})")
        lines.append("")

    filepath.write_text("\n".join(lines))
    return filepath


def _fmt_md(val: float | None, fmt: str = ".3f") -> str:
    if val is None:
        return "N/A"
    return f"{val:{fmt}}"


def _short(name: str, max_len: int = 30) -> str:
    if len(name) <= max_len:
        return name
    return name[: max_len - 3] + "..."

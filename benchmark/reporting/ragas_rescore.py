"""Post-hoc RAGAS evaluation of a finished run directory.

Usage::

    python -m benchmark.reporting.ragas_rescore results/runN \\
        [--manifest experiments/x.yaml] [--critic MODEL] \\
        [--metrics faithfulness,answer_relevancy] [--label NAME]


Reads the stored answers and contexts of every config report in
``<run_dir>/configs/`` and scores them with RAGAS. The run's own files are
only read (``results/`` is append-only); scores go to
``<run_dir>/ragas_rescore/<label>/<config>.json``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from benchmark.evaluation import EvaluationResult, evaluate_results
from benchmark.reporting.exports import load_json_report
from config import (
    RAGAS_METRIC_NAMES,
    BenchmarkConfig,
    parse_ragas_metrics,
    validate_benchmark_config,
)


def _critic_kwargs(config: BenchmarkConfig) -> dict:
    return {
        "llm_model": config.llm_model,
        "embedding_model": config.embedding_model,
        "critic_llm_model": config.eval_critic_llm,
        "critic_embedding_model": config.eval_critic_embedding,
        "ollama_base_url": config.ollama_base_url,
        "ollama_api_key": config.ollama_api_key,
        "openai_compat_base_url": config.openai_compat_base_url,
        "openai_compat_api_key": config.openai_compat_api_key,
        "critic_ollama_base_url": config.eval_critic_ollama_base_url,
        "critic_ollama_api_key": config.eval_critic_ollama_api_key,
        "critic_openai_compat_base_url": config.eval_critic_openai_compat_base_url,
        "critic_openai_compat_api_key": config.eval_critic_openai_compat_api_key,
        "critic_max_tokens": config.eval_critic_max_tokens,
        "critic_thinking_control": config.eval_critic_thinking_control,
        "critic_temperature": config.eval_critic_temperature,
        "critic_max_workers": config.eval_critic_max_workers,
        "critic_max_retries": config.eval_critic_max_retries,
    }


def rescore_run(
    run_dir: Path,
    config: BenchmarkConfig,
    *,
    label: str,
    metric_names: tuple[str, ...],
    evaluate: Callable[..., EvaluationResult] = evaluate_results,
) -> dict:
    run_dir = Path(run_dir)
    out_dir = run_dir / "ragas_rescore" / label
    summary: dict = {"label": label, "metrics": list(metric_names), "configs": {}}
    for path in sorted((run_dir / "configs").glob("*.json")):
        report = _load_report(path)
        if report is None:
            continue
        for result in report["results"]:
            name = result["config_name"]
            out_path = out_dir / path.name
            if out_path.exists():
                summary["configs"][name] = "already_scored"
                continue
            samples = result.get("per_sample") or []
            if not samples or not any(s.get("answer") for s in samples):
                summary["configs"][name] = "no_answers"
                continue
            evaluation = evaluate(
                [s["question"] for s in samples],
                [s["ground_truth"] for s in samples],
                [s["answer"] for s in samples],
                [list(s["contexts"]) for s in samples],
                metric_names=metric_names,
                **_critic_kwargs(config),
            )
            if evaluation.error:
                summary["configs"][name] = f"error: {evaluation.error}"
                continue
            record = {
                "config_name": name,
                "critic_llm": config.eval_critic_llm,
                "metric_means": evaluation.metric_means,
                "previous_metric_means": {
                    m: result.get(f"ragas_{m}") for m in metric_names
                },
                "samples_with_valid_scores": evaluation.samples_with_valid_scores,
                "critic_input_tokens": evaluation.critic_input_tokens,
                "critic_output_tokens": evaluation.critic_output_tokens,
                "critic_total_tokens": evaluation.critic_total_tokens,
                "per_sample": [
                    {"sample_id": s.get("sample_id"), "question": s["question"],
                     "ragas_scores": scores}
                    for s, scores in zip(samples, evaluation.per_sample_scores)
                ],
            }
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(record, indent=2))
            tmp.replace(out_path)
            summary["configs"][name] = "scored"
    return summary


def _load_report(path: Path) -> dict | None:
    """Return the config report at ``path``, or None for sidecar JSON.

    ``configs/`` also holds ``*_qa.json`` logs and ``*_checkpoint.json``
    stores; only files with a ``results`` list are reports.
    """
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("results"), list):
        return None
    return load_json_report(path)


def _resolve_config(manifest: Path | None) -> BenchmarkConfig:
    """Critic settings come from the manifest (with .env fallback) or .env."""
    from benchmark.orchestration.matrix import (
        build_configs_from_spec,
        load_experiment_spec,
    )

    spec = load_experiment_spec(manifest) if manifest else None
    return build_configs_from_spec(spec)[0]


def _default_label(critic: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", critic)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m benchmark.reporting.ragas_rescore",
        description="Score the stored answers of a finished run with RAGAS.",
    )
    parser.add_argument("run_dir", type=Path, help="results/runN directory")
    parser.add_argument("--manifest", type=Path, help="experiment manifest for critic settings")
    parser.add_argument("--critic", help="critic LLM (overrides manifest/.env)")
    parser.add_argument(
        "--metrics",
        help=f"comma-separated RAGAS metrics (available: {', '.join(RAGAS_METRIC_NAMES)})",
    )
    parser.add_argument(
        "--label", help="output folder under ragas_rescore/ (default: critic name)"
    )
    args = parser.parse_args(argv)
    if not (args.run_dir / "configs").is_dir():
        parser.error(f"{args.run_dir} has no configs/ directory")
    if args.metrics is not None:
        unknown = [m for m in parse_ragas_metrics(args.metrics) if m not in RAGAS_METRIC_NAMES]
        if unknown:
            parser.error(
                f"unknown metric(s): {', '.join(unknown)}. "
                f"Available: {', '.join(RAGAS_METRIC_NAMES)}"
            )
    return args


def main(
    argv: Sequence[str] | None = None,
    *,
    rescore: Callable[..., dict] = rescore_run,
) -> int:
    args = _parse_args(argv)
    config = _resolve_config(args.manifest)
    if args.critic:
        config = replace(config, eval_critic_llm=args.critic)
    if args.metrics is not None:
        config = replace(config, ragas_metrics=parse_ragas_metrics(args.metrics))
    config = validate_benchmark_config(config)

    label = args.label or _default_label(config.eval_critic_llm)
    summary = rescore(
        args.run_dir, config, label=label, metric_names=config.ragas_metrics
    )
    failed = 0
    for name, status in summary["configs"].items():
        print(f"{status:>16}  {name}")
        failed += status.startswith("error")
    print(f"Outputs: {Path(args.run_dir) / 'ragas_rescore' / label}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

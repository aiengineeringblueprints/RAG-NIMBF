"""Generate a commit-stamped summary of what RAG-NIMBF can benchmark today.

The RAG Research Radar (OSWS_Hermes-Agent) keeps ``reference/nimbf-capabilities.md``
to decide whether a paper's idea is already expressible in an experiment manifest.
A hand-written copy drifts (it listed hybrid BM25 + dense fusion as missing long
after ``retrieval_strategy: hybrid`` shipped), so this script reads every list
from the live code instead: config knobs, RAG system adapters, retrieval
strategies, reranker providers, chunking strategies, prompt templates, vector
stores, dataset and parser adapters, and metric names.

Usage::

    python scripts/capability_summary.py --out <radar-repo>/reference/nimbf-capabilities.md

Open gap notes of the Radar (``vault/Gaps/``, found next to ``reference/`` or
given with ``--gaps-dir``) are listed as "Not expressible today".

RAG adapter plugins listed in ``RAG_ADAPTER_MODULES`` (env or ``.env``) are
imported first, as the benchmark does, so they appear when importable.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.adapters import RAG_ADAPTER_REGISTRY
from benchmark.chunking import STRATEGY_MAP
from benchmark.custom_metrics import compute_custom_metrics
from benchmark.dataset_adapters import REGISTRY as DATASET_ADAPTERS
from benchmark.gold_retrieval_metrics import compute_gold_doc_retrieval_metrics
from benchmark.orchestration.matrix import MATRIX_ALIASES
from benchmark.parsing import PARSER_ADAPTER_REGISTRY
from benchmark.prompt_templates import BUILTIN_TEMPLATES
from benchmark.regression.metrics import RETRIEVAL_PREFIXES
from benchmark.reranker import reranker_providers
from benchmark.retrieval import available_vector_store_backends
from config import RAGAS_METRIC_NAMES, RETRIEVAL_STRATEGIES, BenchmarkConfig

# Chunking strategies get_chunker() handles outside STRATEGY_MAP.
EXTRA_CHUNKING_STRATEGIES = ("paragraph", "semantic")

def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _code(names) -> str:
    return ", ".join(f"`{name}`" for name in names)


def _custom_metric_names() -> list[str]:
    """Per-sample custom metric names, read from one tiny live computation."""
    result = compute_custom_metrics(["q a"], ["a b"], ["a b"], [["a b c"]])
    return list(result.per_sample[0])


def _gold_metric_names() -> list[str]:
    result = compute_gold_doc_retrieval_metrics(
        ["d1"],
        [[{"doc_id": "d1"}]],
        sample_metadata=[{"supporting_facts": {"title": ["d1"]}}],
        retrieved_contexts=[["c"]],
    )
    return list(result.per_sample[0])


def _type_name(field: dataclasses.Field) -> str:
    kind = field.type
    return kind if isinstance(kind, str) else getattr(kind, "__name__", str(kind))


def _default(field: dataclasses.Field) -> str:
    if field.default is not dataclasses.MISSING:
        value = field.default
    elif field.default_factory is not dataclasses.MISSING:
        value = field.default_factory()
    else:
        return "required"
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _knobs(*prefixes: str) -> str:
    return _code(f.name for f in dataclasses.fields(BenchmarkConfig) if f.name.startswith(prefixes))


def _axes() -> list[tuple[str, str, str]]:
    """(axis, supported values, knobs) rows; axis names match the Radar vault notes."""
    return [
        (
            "Chunking",
            _code(sorted(STRATEGY_MAP) + list(EXTRA_CHUNKING_STRATEGIES)),
            _knobs("chunk", "semantic_breakpoint_"),
        ),
        (
            "Embedding",
            "`ollama:<model>` (or bare Ollama name), `huggingface:<hf-id>`",
            _knobs("embedding_"),
        ),
        (
            "Retrieval",
            (
                f"{_code(RETRIEVAL_STRATEGIES)}; `hybrid` = BM25 + dense with reciprocal rank fusion "
                "(k=60), weighted by `retrieval_hybrid_alpha`; multi-hop rounds; managed-system "
                "candidate/threshold/keyword knobs; `retrieval_mode: direct` = no-retrieval baseline"
            ),
            _knobs("retrieval_", "custom_retrieval_"),
        ),
        ("Query-Transformation", "HyDE on/off; multi-hop follow-up queries (see Retrieval)", _knobs("retrieval_use_hyde")),
        (
            "Reranking",
            f"none or cross-encoder `<provider>:<model>` with provider {_code(reranker_providers())}",
            _knobs("reranker_"),
        ),
        ("Prompting", _code(sorted(BUILTIN_TEMPLATES)), _knobs("prompt_", "llm_answer_")),
        (
            "Generator",
            "`ollama:<model>`, `openai:<model>` (OpenAI-compatible endpoint)",
            _knobs("llm_model", "max_new_tokens", "generation_"),
        ),
        ("Vector-Store", _code(available_vector_store_backends()), _knobs("vector_db_", "lancedb_")),
        (
            "RAG-System",
            f"{_code(sorted(RAG_ADAPTER_REGISTRY))}; more via plugin modules (`RAG_ADAPTER_MODULES` env)",
            _knobs("rag_", "mcp_", "enterprise_rag_", "ingestion_"),
        ),
        ("Datasets", _code(sorted(DATASET_ADAPTERS)), _knobs("dataset_")),
        (
            "Document-Parsing",
            f"parser adapters {_code(sorted(PARSER_ADAPTER_REGISTRY))} or a plugin; `benchmark_stage: parsing`",
            _knobs("parser_", "corpus_parser"),
        ),
        (
            "Evaluation",
            "RAGAS, custom and gold-label metrics (see [Metrics](#metrics)), MLflow scorers",
            _knobs("ragas_", "eval_critic_", "custom_metrics_", "mlflow_scorers", "mlflow_code_scorers"),
        ),
        ("Efficiency", "LLM load test, latency, token cost", _knobs("llm_performance_")),
    ]


CLOSED_GAP_STATUSES = ("closed", "shipped", "done", "wontfix")


def read_gap_notes(gaps_dir: Path) -> list[dict]:
    """Open gap notes (``vault/Gaps/<gap>.md`` frontmatter) of the Radar repo."""
    gaps = []
    for path in sorted(gaps_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue  # the Gaps.md index has no frontmatter
        meta = yaml.safe_load(text.split("---", 2)[1]) or {}
        if str(meta.get("status", "open")).lower() in CLOSED_GAP_STATUSES:
            continue
        gaps.append({
            "file": f"vault/Gaps/{path.name}",
            "title": meta.get("title") or path.stem,
            "axis": meta.get("axis", ""),
            "papers": meta.get("papers", ""),
        })
    return gaps


def _gap_section(gaps: list[dict]) -> list[str]:
    if not gaps:
        return []
    return [
        "## Not expressible today",
        "",
        "Open gap notes of the RAG Research Radar (read from `vault/Gaps/` when this file was",
        "generated). Papers that need one of these get evidence in the gap note, not a proposal.",
        "",
        "| Gap | Axis | Papers | Note |",
        "|---|---|---|---|",
        *(f"| {g['title']} | {g['axis']} | {g['papers']} | `{g['file']}` |" for g in gaps),
        "",
    ]


def render_capability_summary(
    *, commit: str, branch: str, date: str, gaps: list[dict] | None = None
) -> str:
    """Return the Markdown capability summary for the given source revision.

    ``gaps`` (from :func:`read_gap_notes`) adds the "Not expressible today" list.
    """
    lines = [
        "# RAG-NIMBF capabilities",
        "",
        f"Generated from RAG-NIMBF {branch}@{commit} on {date} by `scripts/capability_summary.py`.",
        "Do not edit by hand: regenerate after pulling RAG-NIMBF.",
        "",
        "## How an experiment manifest works",
        "",
        "`experiments/*.yaml` has `settings:` (applied to every run) and `matrix:` (lists, expanded",
        "as a cartesian product). Both accept any `BenchmarkConfig` field listed under",
        "[Config knobs](#config-knobs). Plural matrix aliases: "
        + ", ".join(f"`{alias}` → `{field}`" for alias, field in MATRIX_ALIASES.items())
        + ".",
        "Model IDs take a provider prefix (generators `ollama:`, `openai:`; embeddings and rerankers `huggingface:`); unprefixed means Ollama.",
        "Run with `python -m benchmark.worker run experiments/<name>.yaml --run-dir results/<runN>`.",
        "",
        "Anything not listed here is not expressible today. In the RAG Research Radar such",
        "capabilities are tracked as gap notes (`vault/Gaps/`), not in this file.",
        "",
        "## Axes",
        "",
        "| Axis | Supported values | Knobs |",
        "|---|---|---|",
        *(f"| {axis} | {values} | {knobs} |" for axis, values, knobs in _axes()),
        "",
        *_gap_section(gaps or []),
        "## Metrics",
        "",
        f"- RAGAS (LLM critic, `ragas_metrics` selects a subset): {_code(RAGAS_METRIC_NAMES)}",
        f"- Custom per-sample metrics (`custom_metrics_enabled`): {_code(_custom_metric_names())}",
        f"- Gold-label retrieval metrics (datasets with gold doc IDs): {_code(_gold_metric_names())}",
        f"- Regression benchmark retrieval prefixes (`benchmark.regression`): {_code(RETRIEVAL_PREFIXES)}",
        "",
        "## Config knobs",
        "",
        "| Field | Type | Default |",
        "|---|---|---|",
    ]
    for field in dataclasses.fields(BenchmarkConfig):
        default = _default(field).replace("|", "\\|")
        lines.append(f"| `{field.name}` | {_type_name(field)} | `{default}` |")
    lines.append("")
    return "\n".join(lines)


def _import_adapter_plugins() -> None:
    """Import RAG_ADAPTER_MODULES like config.get_env_combinations does."""
    import importlib

    from config import _parse_list, load_dotenv

    load_dotenv()
    for module in _parse_list(os.getenv("RAG_ADAPTER_MODULES", "")):
        importlib.import_module(module)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="Markdown file to write")
    parser.add_argument(
        "--gaps-dir",
        help="Radar gap notes to list as not expressible "
        "(default: vault/Gaps next to the reference/ directory of --out, if present)",
    )
    args = parser.parse_args(argv)

    _import_adapter_plugins()
    out = Path(os.path.expanduser(args.out))
    gaps_dir = Path(os.path.expanduser(args.gaps_dir)) if args.gaps_dir else out.parent.parent / "vault" / "Gaps"
    summary = render_capability_summary(
        commit=_git("rev-parse", "--short", "HEAD"),
        branch=_git("rev-parse", "--abbrev-ref", "HEAD"),
        date=datetime.date.today().isoformat(),
        gaps=read_gap_notes(gaps_dir) if gaps_dir.is_dir() else None,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(summary, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

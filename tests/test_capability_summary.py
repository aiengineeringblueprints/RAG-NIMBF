"""Commit-stamped capability summary for the Radar reference (issue #136)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from benchmark.adapters import RAG_ADAPTER_REGISTRY
from config import RAGAS_METRIC_NAMES, RETRIEVAL_STRATEGIES

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "capability_summary.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("capability_summary_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summary_lists_what_the_live_code_supports():
    summary = _load_script().render_capability_summary(commit="0123abc", branch="dev", date="2026-12-20")

    assert "0123abc" in summary and "dev" in summary
    assert "hybrid" in RETRIEVAL_STRATEGIES
    for strategy in RETRIEVAL_STRATEGIES:
        assert f"`{strategy}`" in summary
    assert "`retrieval_hybrid_alpha`" in summary
    assert "`huggingface`" in summary  # reranker provider
    for adapter in RAG_ADAPTER_REGISTRY:
        assert f"`{adapter}`" in summary
    for metric in RAGAS_METRIC_NAMES:
        assert f"`{metric}`" in summary
    assert "`bert_score_f1`" in summary  # regression benchmark metric
    assert "`answer_in_context`" in summary  # config knob


def test_summary_is_written_with_the_current_commit(tmp_path):
    out = tmp_path / "capabilities.md"

    assert _load_script().main(["--out", str(out)]) == 0

    text = out.read_text()
    assert "Generated from RAG-NIMBF" in text
    assert "@" in text.splitlines()[2]

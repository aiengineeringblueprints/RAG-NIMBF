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


def test_summary_includes_adapter_plugins_from_rag_adapter_modules(tmp_path, monkeypatch):
    (tmp_path / "radar_plugin_probe.py").write_text(
        "from benchmark.adapters import register_rag_adapter\n"
        "register_rag_adapter('radar_probe', lambda config: None)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("RAG_ADAPTER_MODULES", "radar_plugin_probe")
    out = tmp_path / "capabilities.md"
    registry = dict(RAG_ADAPTER_REGISTRY)
    try:
        assert _load_script().main(["--out", str(out)]) == 0
    finally:
        RAG_ADAPTER_REGISTRY.clear()
        RAG_ADAPTER_REGISTRY.update(registry)

    assert "`radar_probe`" in out.read_text()


def _write_gap(gaps_dir, name, title, axis, status="open"):
    (gaps_dir / f"{name}.md").write_text(
        f'---\ngap: {name}\ntitle: "{title}"\naxis: {axis}\nstatus: {status}\npapers: 3\n---\n# Gap: {title}\n'
    )


def test_summary_lists_open_radar_gap_notes_as_not_expressible(tmp_path):
    radar = tmp_path / "radar"
    gaps = radar / "vault" / "Gaps"
    gaps.mkdir(parents=True)
    (gaps / "Gaps.md").write_text("# Gap backlog\n")
    _write_gap(gaps, "graph-retrieval", "Graph / knowledge-graph retrieval", "Retrieval")
    _write_gap(gaps, "old-gap", "Already shipped", "Retrieval", status="closed")
    out = radar / "reference" / "nimbf-capabilities.md"

    assert _load_script().main(["--out", str(out)]) == 0

    text = out.read_text()
    assert "## Not expressible today" in text
    assert "Graph / knowledge-graph retrieval" in text
    assert "vault/Gaps/graph-retrieval.md" in text
    assert "Already shipped" not in text


def test_summary_without_gap_notes_has_no_gap_list():
    summary = _load_script().render_capability_summary(commit="0123abc", branch="dev", date="2026-12-20")

    assert "## Not expressible today" not in summary

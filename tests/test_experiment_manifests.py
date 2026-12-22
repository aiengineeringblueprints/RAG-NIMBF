"""Stage-gate: experiment manifests for the three v1 OCR GT datasets (OCR-08).

The manifests must expand into a valid parsing-stage config matrix and carry
the dataset license flags pinned by the dataset adapters.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmark.orchestration.matrix import (
    build_configs_from_spec,
    load_experiment_spec,
)

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent / "experiments"

# manifest → (dataset name, license, research_only)
OCR_MANIFESTS = {
    "ocr_parser_omnidocbench.yaml": ("omnidocbench", "research-only", True),
    "ocr_parser_dp_bench.yaml": ("dp-bench", "MIT", False),
    "ocr_parser_olmocr_bench.yaml": ("olmocr-bench", "Apache-2.0", False),
}


@pytest.mark.parametrize("manifest", sorted(OCR_MANIFESTS))
def test_ocr_manifest_expands_to_parsing_matrix(manifest):
    dataset_name, license_name, research_only = OCR_MANIFESTS[manifest]

    spec = load_experiment_spec(EXPERIMENTS_DIR / manifest)
    assert spec.dataset["name"] == dataset_name

    configs = build_configs_from_spec(spec)

    assert configs, "manifest must expand to at least one config cell"
    for config in configs:
        assert config.benchmark_stage == "parsing"
        assert config.parser_adapter, "parsing cells need a parser adapter"
        assert config.dataset_license == license_name
        assert config.dataset_research_only is research_only
        # Evaluator LLMs must stay off for parsing-only runs.
        assert config.ragas_enabled is False
        assert config.custom_metrics_enabled is False


def test_multihop_block_h_manifest_compares_three_prompts_on_1000_questions():
    """Block h (#111): block-e fixed cell, three prompt templates, in-run RAGAS."""
    spec = load_experiment_spec(
        EXPERIMENTS_DIR / "transfer" / "multihop-mcp" / "h-prompt-1000.yaml"
    )
    configs = build_configs_from_spec(spec)

    assert sorted(c.prompt_template for c in configs) == [
        "answer_partial", "concise", "detailed",
    ]
    for config in configs:
        assert config.dataset_sample_size == 1000
        assert config.retrieval_top_k == 10
        assert config.chunk_size == 0
        assert config.mcp_execution_mode == "fixed"
        assert config.ragas_enabled is True
        assert list(config.ragas_metrics) == ["faithfulness", "answer_correctness"]
        assert config.eval_critic_llm == "openai:deepseek-v4-flash"


def test_multihop_block_e_agentic_rerun_manifest_uses_budget_on_1000_questions():
    """#116: block-e agentic cell rerun on 1000 questions with the #109 fix."""
    spec = load_experiment_spec(
        EXPERIMENTS_DIR / "transfer" / "multihop-mcp" / "e-agentic-1000.yaml"
    )
    configs = build_configs_from_spec(spec)

    assert len(configs) == 1
    (config,) = configs
    assert config.dataset_sample_size == 1000
    assert config.mcp_execution_mode == "agentic"
    assert config.mcp_max_agent_rounds == 2
    assert config.mcp_agent_tool_result_char_budget == 240000
    assert config.retrieval_top_k == 10
    assert config.chunk_size == 0
    assert config.prompt_template == "concise"
    assert config.ragas_enabled is True
    assert list(config.ragas_metrics) == ["faithfulness", "answer_correctness"]
    assert config.eval_critic_llm == "openai:deepseek-v4-flash"


def test_multihop_block_b_agentic_budget_sample_manifest_uses_budget_on_100_questions():
    """#117: block-b agentic cell, 100-question sample to choose the budget."""
    spec = load_experiment_spec(
        EXPERIMENTS_DIR / "transfer" / "multihop-mcp" / "b-agentic-117.yaml"
    )
    configs = build_configs_from_spec(spec)

    assert len(configs) == 1
    (config,) = configs
    assert config.dataset_sample_size == 100
    assert config.mcp_execution_mode == "agentic"
    assert config.mcp_max_agent_rounds == 4
    assert config.mcp_agent_tool_result_char_budget == 240000
    assert config.retrieval_top_k == 30
    assert config.chunk_size == 512
    assert config.chunk_overlap == 64
    assert config.prompt_template == "concise"
    assert config.ragas_enabled is True
    assert list(config.ragas_metrics) == ["faithfulness", "answer_correctness"]
    assert config.eval_critic_llm == "openai:deepseek-v4-flash"


def test_multihop_block_b_agentic_rerun_manifest_uses_budget_on_1000_questions():
    """#117: block-b agentic cell rerun on 1000 questions with the #109 fix."""
    spec = load_experiment_spec(
        EXPERIMENTS_DIR / "transfer" / "multihop-mcp" / "b-agentic-1000.yaml"
    )
    configs = build_configs_from_spec(spec)

    assert len(configs) == 1
    (config,) = configs
    assert config.dataset_sample_size == 1000
    assert config.mcp_execution_mode == "agentic"
    assert config.mcp_max_agent_rounds == 4
    assert config.mcp_agent_tool_result_char_budget == 240000
    assert config.retrieval_top_k == 30
    assert config.chunk_size == 512
    assert config.chunk_overlap == 64
    assert config.prompt_template == "concise"
    assert config.ragas_enabled is True
    assert list(config.ragas_metrics) == ["faithfulness", "answer_correctness"]
    assert config.eval_critic_llm == "openai:deepseek-v4-flash"


def _assert_block_f_agentic_config(config, sample_size, budget):
    assert config.dataset_sample_size == sample_size
    assert config.mcp_execution_mode == "agentic"
    assert config.mcp_max_agent_rounds == 4
    assert config.mcp_agent_tool_result_char_budget == budget
    assert config.retrieval_top_k == 10
    assert config.chunk_size == 512
    assert config.chunk_overlap == 64
    assert config.prompt_template == "concise"
    assert config.ragas_enabled is True
    assert list(config.ragas_metrics) == ["faithfulness", "answer_correctness"]
    assert config.eval_critic_llm == "openai:deepseek-v4-flash"
    assert "--preselect-docs" in config.mcp_args_json


def test_multihop_block_f_agentic_budget_sample_manifest_uses_budget_on_100_questions():
    """#118: block-f agentic cell, 100-question sample to choose the budget."""
    spec = load_experiment_spec(
        EXPERIMENTS_DIR / "transfer" / "multihop-mcp" / "f-agentic-118.yaml"
    )
    configs = build_configs_from_spec(spec)

    assert len(configs) == 1
    _assert_block_f_agentic_config(configs[0], 100, 240000)


def test_multihop_block_f_agentic_rerun_manifest_uses_budget_on_1000_questions():
    """#118: block-f agentic cell rerun on 1000 questions with the #109 fix."""
    spec = load_experiment_spec(
        EXPERIMENTS_DIR / "transfer" / "multihop-mcp" / "f-agentic-1000.yaml"
    )
    configs = build_configs_from_spec(spec)

    assert len(configs) == 1
    _assert_block_f_agentic_config(configs[0], 1000, 240000)

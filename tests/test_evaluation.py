"""Tests for benchmark.evaluation — RAGAS evaluation pipeline."""

import math

import pytest
from unittest.mock import patch, MagicMock

from benchmark.evaluation import evaluate_results, EvaluationResult


class TestEvaluateResultsEmpty:
    def test_empty_questions_returns_error(self):
        result = evaluate_results(
            questions=[],
            ground_truths=[],
            answers=[],
            contexts=[],
        )
        assert isinstance(result, EvaluationResult)
        assert result.error == "No questions provided for evaluation."
        assert result.metric_means == {}
        assert result.per_sample_scores == []


class TestEvaluateResultsMetricSet:
    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_all_six_ragas_metrics_are_evaluated(self, mock_evaluate, *_mocks):
        mock_result = MagicMock()
        mock_result.scores = [{"faithfulness": 0.9}]
        mock_evaluate.return_value = mock_result

        evaluate_results(
            questions=["q1"],
            ground_truths=["gt1"],
            answers=["a1"],
            contexts=[["ctx1"]],
        )

        metric_names = {m.name for m in mock_evaluate.call_args[1]["metrics"]}
        assert metric_names == {
            "faithfulness",
            "answer_relevancy",
            "answer_correctness",
            "context_precision",
            "context_recall",
            "semantic_similarity",
        }


class TestEvaluateResultsMetricSelection:
    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_only_selected_metrics_are_evaluated(self, mock_evaluate, *_mocks):
        mock_evaluate.return_value = MagicMock(
            scores=[{"faithfulness": 0.9, "context_recall": 0.5}]
        )

        result = evaluate_results(
            questions=["q1"],
            ground_truths=["gt1"],
            answers=["a1"],
            contexts=[["ctx1"]],
            metric_names=("faithfulness", "context_recall"),
        )

        metric_names = [m.name for m in mock_evaluate.call_args[1]["metrics"]]
        assert metric_names == ["faithfulness", "context_recall"]
        assert set(result.metric_means) == {"faithfulness", "context_recall"}
        assert "context_precision" not in result.per_sample_scores[0]

    def test_every_configurable_metric_can_be_built(self):
        from benchmark.evaluation import build_ragas_metrics
        from config import RAGAS_METRIC_NAMES

        built = [m.name for m in build_ragas_metrics(RAGAS_METRIC_NAMES)]

        assert built == list(RAGAS_METRIC_NAMES)

    def test_unknown_metric_name_rejected(self):
        with pytest.raises(ValueError, match="bogus"):
            evaluate_results(
                questions=["q1"],
                ground_truths=["gt1"],
                answers=["a1"],
                contexts=[["ctx1"]],
                metric_names=("bogus",),
            )


class TestEvaluateResultsMetricIsolation:
    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_each_call_gets_metrics_without_a_previous_critic(
        self, mock_evaluate, *_mocks
    ):
        """RAGAS only binds the critic to metrics whose llm is None. Reused
        metric instances keep the first config's critic in multi-config runs."""

        def bind_like_ragas(**kwargs):
            for m in kwargs["metrics"]:
                if hasattr(m, "llm"):
                    m.llm = kwargs["llm"]
            return MagicMock(scores=[{"faithfulness": 0.9}])

        mock_evaluate.side_effect = bind_like_ragas
        call = dict(questions=["q1"], ground_truths=["gt1"], answers=["a1"], contexts=[["ctx1"]])

        evaluate_results(**call)
        second_metrics_before = []

        def capture(**kwargs):
            second_metrics_before.extend(
                m.name for m in kwargs["metrics"] if getattr(m, "llm", None) is not None
            )
            return bind_like_ragas(**kwargs)

        mock_evaluate.side_effect = capture
        evaluate_results(**call)

        assert second_metrics_before == []


class TestEvaluateResultsCriticRuntime:
    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_critic_runtime_settings_reach_model_and_ragas(
        self, mock_evaluate, mock_chat, *_mocks
    ):
        mock_evaluate.return_value = MagicMock(scores=[{"faithfulness": 0.9}])

        evaluate_results(
            questions=["q1"],
            ground_truths=["gt1"],
            answers=["a1"],
            contexts=[["ctx1"]],
            critic_llm_model="openai:glm-5.3-flash",
            critic_thinking_control="reasoning_effort_low",
            critic_max_workers=8,
            critic_max_retries=5,
        )

        assert mock_chat.call_args[1]["thinking_control"] == "reasoning_effort_low"
        run_config = mock_evaluate.call_args[1]["run_config"]
        assert run_config.max_workers == 8
        assert run_config.max_retries == 5

    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_critic_runtime_defaults_stay_serial(
        self, mock_evaluate, mock_chat, *_mocks
    ):
        mock_evaluate.return_value = MagicMock(scores=[{"faithfulness": 0.9}])

        evaluate_results(
            questions=["q1"],
            ground_truths=["gt1"],
            answers=["a1"],
            contexts=[["ctx1"]],
        )

        assert mock_chat.call_args[1]["thinking_control"] == "chat_template_kwargs"
        assert mock_chat.call_args[1]["temperature"] == 0.0
        run_config = mock_evaluate.call_args[1]["run_config"]
        assert run_config.max_workers == 1
        assert run_config.max_retries == 2

    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_critic_temperature_none_reaches_model(
        self, mock_evaluate, mock_chat, *_mocks
    ):
        mock_evaluate.return_value = MagicMock(scores=[{"faithfulness": 0.9}])

        evaluate_results(
            questions=["q1"],
            ground_truths=["gt1"],
            answers=["a1"],
            contexts=[["ctx1"]],
            critic_llm_model="openai:claude-opus-5-5",
            critic_temperature=None,
        )

        assert mock_chat.call_args[1]["temperature"] is None


class TestEvaluateResultsModelInit:
    """Test that provider routing works during critic model initialization."""

    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_ollama_critic_routes_correctly(self, mock_evaluate, mock_get_chat, mock_llm_wrap, mock_get_emb, mock_emb_wrap):
        mock_get_chat.return_value = MagicMock()
        mock_llm_wrap.return_value = MagicMock()
        mock_get_emb.return_value = MagicMock()
        mock_emb_wrap.return_value = MagicMock()

        mock_result = MagicMock()
        mock_result.scores = [{"faithfulness": 0.9, "answer_relevancy": 0.8}]
        mock_evaluate.return_value = mock_result

        result = evaluate_results(
            questions=["q1"],
            ground_truths=["gt1"],
            answers=["a1"],
            contexts=[["ctx1"]],
            critic_llm_model="ollama:gemma3:12b",
            ollama_base_url="http://server:11434",
            ollama_api_key="mykey",
        )

        call_kwargs = mock_get_chat.call_args[1]
        assert call_kwargs["provider"] == "ollama"
        assert call_kwargs["base_url"] == "http://server:11434"
        assert call_kwargs["api_key"] == "mykey"

    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_openai_critic_routes_correctly(self, mock_evaluate, mock_get_chat, mock_llm_wrap, mock_get_emb, mock_emb_wrap):
        mock_get_chat.return_value = MagicMock()
        mock_llm_wrap.return_value = MagicMock()
        mock_get_emb.return_value = MagicMock()
        mock_emb_wrap.return_value = MagicMock()

        mock_result = MagicMock()
        mock_result.scores = [{"faithfulness": 0.9}]
        mock_evaluate.return_value = mock_result

        result = evaluate_results(
            questions=["q1"],
            ground_truths=["gt1"],
            answers=["a1"],
            contexts=[["ctx1"]],
            critic_llm_model="openai:Qwen/Qwen3-32B-AWQ",
            ollama_base_url="http://server:11434",
            openai_compat_base_url="https://api.example.com/v1",
            openai_compat_api_key="sk-test",
        )

        call_kwargs = mock_get_chat.call_args[1]
        assert call_kwargs["provider"] == "openai"
        assert call_kwargs["base_url"] == "https://api.example.com/v1"
        assert call_kwargs["api_key"] == "sk-test"

    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_embedding_factory_called_with_provider(self, mock_evaluate, mock_get_chat, mock_llm_wrap, mock_get_emb, mock_emb_wrap):
        mock_get_chat.return_value = MagicMock()
        mock_llm_wrap.return_value = MagicMock()
        mock_get_emb.return_value = MagicMock()
        mock_emb_wrap.return_value = MagicMock()

        mock_result = MagicMock()
        mock_result.scores = [{"faithfulness": 0.9}]
        mock_evaluate.return_value = mock_result

        evaluate_results(
            questions=["q1"],
            ground_truths=["gt1"],
            answers=["a1"],
            contexts=[["ctx1"]],
            embedding_model="huggingface:BAAI/bge-small-en-v1.5",
            ollama_base_url="http://server:11434",
            ollama_api_key="bearer-token",
        )

        # Verify get_embedding_model was called with huggingface provider
        emb_call_kwargs = mock_get_emb.call_args[1]
        assert emb_call_kwargs["provider"] == "huggingface"
        assert mock_get_emb.call_args[0][0] == "BAAI/bge-small-en-v1.5"

    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_fallback_to_generator_model(self, mock_evaluate, mock_get_chat, mock_llm_wrap, mock_get_emb, mock_emb_wrap):
        """When critic_llm_model is None, it should fall back to llm_model."""
        mock_get_chat.return_value = MagicMock()
        mock_llm_wrap.return_value = MagicMock()
        mock_get_emb.return_value = MagicMock()
        mock_emb_wrap.return_value = MagicMock()

        mock_result = MagicMock()
        mock_result.scores = [{"faithfulness": 0.9}]
        mock_evaluate.return_value = mock_result

        evaluate_results(
            questions=["q1"],
            ground_truths=["gt1"],
            answers=["a1"],
            contexts=[["ctx1"]],
            llm_model="openai:base-model",
            critic_llm_model=None,
            openai_compat_base_url="https://api.example.com/v1",
        )

        call_kwargs = mock_get_chat.call_args[1]
        assert call_kwargs["provider"] == "openai"
        assert call_kwargs["model_name"] == "base-model"


class TestEvaluateResultsScoreParsing:
    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_nan_scores_filtered(self, mock_evaluate, mock_get_chat, mock_llm_wrap, mock_get_emb, mock_emb_wrap):
        mock_get_chat.return_value = MagicMock()
        mock_llm_wrap.return_value = MagicMock()
        mock_get_emb.return_value = MagicMock()
        mock_emb_wrap.return_value = MagicMock()

        mock_result = MagicMock()
        mock_result.scores = [
            {"faithfulness": 0.9, "answer_relevancy": math.nan},
            {"faithfulness": 0.7, "answer_relevancy": 0.8},
        ]
        mock_evaluate.return_value = mock_result

        result = evaluate_results(
            questions=["q1", "q2"],
            ground_truths=["gt1", "gt2"],
            answers=["a1", "a2"],
            contexts=[["c1"], ["c2"]],
        )

        assert result.error is None
        assert result.metric_means["faithfulness"] == pytest.approx(0.8)
        assert result.metric_means["answer_relevancy"] == pytest.approx(0.8)
        assert result.per_sample_scores[0]["answer_relevancy"] is None
        assert result.per_sample_scores[1]["answer_relevancy"] == 0.8

    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_valid_sample_counts(self, mock_evaluate, mock_get_chat, mock_llm_wrap, mock_get_emb, mock_emb_wrap):
        mock_get_chat.return_value = MagicMock()
        mock_llm_wrap.return_value = MagicMock()
        mock_get_emb.return_value = MagicMock()
        mock_emb_wrap.return_value = MagicMock()

        mock_result = MagicMock()
        mock_result.scores = [
            {"faithfulness": 0.9, "answer_relevancy": 0.8},
            {"faithfulness": 0.7, "answer_relevancy": None},
        ]
        mock_evaluate.return_value = mock_result

        result = evaluate_results(
            questions=["q1", "q2"],
            ground_truths=["gt1", "gt2"],
            answers=["a1", "a2"],
            contexts=[["c1"], ["c2"]],
        )

        assert result.samples_with_valid_scores["faithfulness"] == 2
        assert result.samples_with_valid_scores["answer_relevancy"] == 1


class TestCriticTokenFields:
    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_evaluation_result_carries_critic_token_fields(
        self, mock_evaluate, mock_get_chat, mock_llm_wrap, mock_get_emb, mock_emb_wrap
    ):
        mock_get_chat.return_value = MagicMock()
        mock_llm_wrap.return_value = MagicMock()
        mock_get_emb.return_value = MagicMock()
        mock_emb_wrap.return_value = MagicMock()
        mock_result = MagicMock()
        mock_result.scores = [{"faithfulness": 0.9}]
        mock_evaluate.return_value = mock_result

        result = evaluate_results(
            questions=["q1"],
            ground_truths=["gt1"],
            answers=["a1"],
            contexts=[["ctx1"]],
        )

        assert result.critic_input_tokens == 0
        assert result.critic_output_tokens == 0
        assert result.critic_total_tokens == 0


def _llm_result(finish_reason, content="partial", output_tokens=16384):
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    message = AIMessage(
        content=content,
        response_metadata={"finish_reason": finish_reason},
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": output_tokens,
            "total_tokens": 100 + output_tokens,
        },
    )
    return LLMResult(
        generations=[[ChatGeneration(
            message=message,
            generation_info={"finish_reason": finish_reason},
        )]]
    )


class TestCriticIsFinished:
    def test_stop_counts_as_finished(self):
        from benchmark.evaluation import critic_is_finished

        assert critic_is_finished(_llm_result("stop")) is True

    def test_truncated_response_is_unfinished_and_logs_why(self, caplog):
        from benchmark.evaluation import critic_is_finished

        with caplog.at_level("WARNING", logger="benchmark.evaluation"):
            finished = critic_is_finished(
                _llm_result("length", content="The answer is the answer is")
            )

        assert finished is False
        assert "finish_reason=length" in caplog.text
        assert "output_tokens=16384" in caplog.text
        assert "The answer is the answer is" in caplog.text

    @patch("benchmark.evaluation.LangchainEmbeddingsWrapper")
    @patch("benchmark.evaluation.get_embedding_model")
    @patch("benchmark.evaluation.LangchainLLMWrapper")
    @patch("benchmark.evaluation.get_chat_model")
    @patch("benchmark.evaluation.evaluate")
    def test_critic_wrapper_uses_logging_finish_check(
        self, mock_evaluate, _chat, mock_llm_wrapper, *_mocks
    ):
        from benchmark.evaluation import critic_is_finished

        mock_evaluate.return_value = MagicMock(scores=[{"faithfulness": 0.9}])

        evaluate_results(
            questions=["q1"], ground_truths=["gt1"],
            answers=["a1"], contexts=[["ctx1"]],
        )

        assert (
            mock_llm_wrapper.call_args.kwargs["is_finished_parser"]
            is critic_is_finished
        )


class TestCriticOutputFix:
    """RAGAS re-prompts the critic to fix unparsable JSON and expects the
    fix wrapped as ``{"text": "<json>"}``. deepseek returns the fixed JSON
    object directly, which RAGAS used to reject as an invalid ``StringIO``.
    """

    def test_bare_fixed_json_from_critic_is_accepted(self):
        import asyncio

        from langchain_core.language_models.fake_chat_models import (
            FakeListChatModel,
        )
        from pydantic import BaseModel
        from ragas.llms import LangchainLLMWrapper
        from ragas.prompt.pydantic_prompt import RagasOutputParser
        from langchain_core.prompt_values import StringPromptValue

        import benchmark.evaluation  # noqa: F401  (installs the fix)

        class Statements(BaseModel):
            statements: list[str]

        critic = LangchainLLMWrapper(FakeListChatModel(
            responses=['{"statements": ["Open is now called Sky Active."]}']
        ))

        parsed = asyncio.run(
            RagasOutputParser(pydantic_object=Statements).parse_output_string(
                output_string="Statements: Open is now called Sky Active.",
                prompt_value=StringPromptValue(text="Break the answer into statements."),
                llm=critic,
                callbacks=None,
                retries_left=1,
            )
        )

        assert parsed == Statements(statements=["Open is now called Sky Active."])


def test_critic_kwargs_from_config_maps_onto_evaluate_results_params():
    import inspect

    from benchmark.evaluation import critic_kwargs_from_config, evaluate_results
    from test_config import _make_config

    config = _make_config(eval_critic_llm="qwen3:32b", eval_critic_max_workers=8)
    kwargs = critic_kwargs_from_config(config)

    params = inspect.signature(evaluate_results).parameters
    assert set(kwargs) <= set(params)
    assert kwargs["critic_llm_model"] == "qwen3:32b"
    assert kwargs["critic_max_workers"] == 8
    assert kwargs["metric_names"] == config.ragas_metrics

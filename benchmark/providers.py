"""Provider factory — routes model creation to Ollama or OpenAI-compatible backends."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def parse_model_id(model_string: str) -> tuple[str, str]:
    """Parse a ``provider:model_name`` string.

    Returns ``(provider, model_name)``.  Unprefixed strings default to
    ``"ollama"`` for backwards compatibility.

    Examples::

        >>> parse_model_id("ollama:gemma3:4b")
        ('ollama', 'gemma3:4b')
        >>> parse_model_id("openai:Qwen/Qwen3-32B-AWQ")
        ('openai', 'Qwen/Qwen3-32B-AWQ')
        >>> parse_model_id("huggingface:BAAI/bge-small-en-v1.5")
        ('huggingface', 'BAAI/bge-small-en-v1.5')
        >>> parse_model_id("nomic-embed-text:latest")
        ('ollama', 'nomic-embed-text:latest')
    """
    if ":" not in model_string:
        return ("ollama", model_string)

    prefix, _, rest = model_string.partition(":")
    if prefix in ("ollama", "openai", "huggingface"):
        return (prefix, rest)

    # Colons in the model name itself (e.g. "gemma3:4b") → treat as ollama
    return ("ollama", model_string)


THINKING_CONTROLS = ("chat_template_kwargs", "reasoning_effort_low", "none")


def get_chat_model(
    *,
    provider: str,
    model_name: str,
    base_url: str,
    api_key: str | None = None,
    max_tokens: int = 256,
    temperature: float | None = 0.0,
    thinking_control: str = "chat_template_kwargs",
) -> BaseChatModel:
    """Create a chat model for the given provider.

    Parameters
    ----------
    provider:
        ``"ollama"`` or ``"openai"``.
    model_name:
        Model identifier understood by the backend.
    base_url:
        Base URL of the provider API.
    api_key:
        Bearer token / API key (used by OpenAI-compatible; optional for Ollama).
    max_tokens:
        Maximum tokens to generate.
    temperature:
        Sampling temperature. ``None`` omits the parameter from the request
        (required by models that reject it, e.g. Claude Opus 5.5).
    thinking_control:
        OpenAI-compatible only. How reasoning is disabled: one of
        ``THINKING_CONTROLS`` (``"chat_template_kwargs"``,
        ``"reasoning_effort_low"``, ``"none"``).

    Returns
    -------
    BaseChatModel
        A LangChain chat model instance.
    """
    if thinking_control not in THINKING_CONTROLS:
        raise ValueError(
            f"Unknown thinking_control '{thinking_control}'. "
            f"Supported: {', '.join(THINKING_CONTROLS)}."
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs: dict[str, Any] = dict(
            model=model_name,
            base_url=base_url,
            streaming=False,
            num_predict=max_tokens,
            temperature=temperature,
        )
        if api_key:
            kwargs["client_kwargs"] = {"headers": {"Authorization": f"Bearer {api_key}"}}

        llm = ChatOllama(**kwargs)

        # Disable thinking mode for reasoning models (Qwen3/3.5, DeepSeek-R1, etc.)
        # so the actual answer lands in message.content instead of being consumed
        # by chain-of-thought reasoning that exhausts the token budget.
        try:
            return llm.bind(think=False)
        except Exception:
            return llm

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        openai_kwargs: dict[str, Any] = dict(
            model=model_name,
            base_url=base_url,
            api_key=api_key or "not-needed",
            max_tokens=max_tokens,
            temperature=temperature,
            stream_usage=True,
            # LiteLLM proxies emit bursts of 500 "Connection error" during
            # upstream hiccups; the SDK default (2) gives up before they clear.
            max_retries=6,
        )
        # How to suppress chain-of-thought differs per backend. vLLM/SGLang
        # honor chat_template_kwargs; GLM behind LiteLLM ignores it and dumps
        # its reasoning into message.content, but respects reasoning_effort.
        if thinking_control == "chat_template_kwargs":
            openai_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }
        elif thinking_control == "reasoning_effort_low":
            openai_kwargs["reasoning_effort"] = "low"
        return ChatOpenAI(**openai_kwargs)

    raise ValueError(
        f"Unknown provider '{provider}'. Supported: 'ollama', 'openai'."
    )


class _ContentAsStringChatModel(BaseChatModel):
    """Wrapper that ensures ``message.content`` is always a string.

    Some OpenAI-compatible servers (vLLM serving Qwen3) return JSON content
    that ``langchain-openai`` auto-parses into a Python dict.  RAGAS expects
    raw strings and crashes with ``OutputParserException`` / ``StringIO``
    validation errors.  This wrapper coerces any non-string content back to
    a JSON string before passing it to RAGAS.
    """

    _wrapped: BaseChatModel

    def __init__(self, wrapped: BaseChatModel) -> None:
        super().__init__()
        self._wrapped = wrapped

    @property
    def _llm_type(self) -> str:
        return getattr(self._wrapped, "_llm_type", "content-as-string-wrapper")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        result = self._wrapped._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        return self._coerce_result(result)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        result = await self._wrapped._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        return self._coerce_result(result)

    @staticmethod
    def _coerce_result(result: ChatResult) -> ChatResult:
        new_gens: list[ChatGeneration] = []
        for gen in result.generations:
            msg = gen.message
            if not isinstance(msg.content, str):
                # Serialize dicts/lists back to a JSON string
                text = json.dumps(msg.content) if isinstance(msg.content, (dict, list)) else str(msg.content)
                msg = AIMessage(
                    content=text,
                    additional_kwargs=msg.additional_kwargs,
                    response_metadata=msg.response_metadata,
                    id=msg.id,
                )
                new_gens.append(ChatGeneration(message=msg, generation_info=gen.generation_info))
            else:
                new_gens.append(gen)
        result.generations = new_gens
        return result


def wrap_for_ragas(llm: BaseChatModel) -> BaseChatModel:
    """Wrap an LLM so that ``message.content`` is always a string.

    Apply this to critic / evaluator LLMs before passing them to RAGAS.
    Generator LLMs (question answering) do not need it.
    """
    return _ContentAsStringChatModel(llm)


class _TokenCountingChatModel(BaseChatModel):
    """Transparent wrapper that accumulates token usage of inner LLM calls.

    RAGAS invokes the critic LLM internally, so usage never surfaces at the
    call site.  Wrapping the critic with this class records the aggregate
    ``input_tokens`` / ``output_tokens`` / ``total_tokens`` across every
    call RAGAS makes.
    """

    _wrapped: BaseChatModel
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def __init__(self, wrapped: BaseChatModel) -> None:
        super().__init__()
        self._wrapped = wrapped
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    @property
    def _llm_type(self) -> str:
        return getattr(self._wrapped, "_llm_type", "token-counting-wrapper")

    def reset(self) -> None:
        """Zero the accumulated counters (start a new measurement window)."""
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        result = self._wrapped._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        for gen in result.generations:
            self._accumulate(gen.message)
        return result

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        result = await self._wrapped._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        for gen in result.generations:
            self._accumulate(gen.message)
        return result

    def _accumulate(self, message: BaseMessage) -> None:
        usage = getattr(message, "usage_metadata", None) or {}
        if not usage:
            usage = (getattr(message, "response_metadata", None) or {}).get("token_usage") or {}
        self.input_tokens += _usage_key(usage, "input_tokens", "prompt_tokens")
        self.output_tokens += _usage_key(usage, "output_tokens", "completion_tokens")
        self.total_tokens += _usage_key(usage, "total_tokens")

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        """Bind the inner model's tool arguments to this wrapper.

        A chat model's ``bind_tools`` returns a binding whose ``kwargs`` carry
        the tool schemas. Binding them here keeps counting on this instance
        and forwards them through ``_generate``; wrapping the binding instead
        would silently drop the tools.
        """
        return self.bind(**self._wrapped.bind_tools(tools, **kwargs).kwargs)


def _usage_key(usage: dict, *keys: str) -> int:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, (int, float)):
            return int(value)
    return 0

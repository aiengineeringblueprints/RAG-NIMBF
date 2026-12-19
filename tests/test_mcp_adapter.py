from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from benchmark.adapters.mcp import McpRagAdapter
from benchmark.generation import GenerationResult
from benchmark.prompt_templates.types import PromptTemplate


class FakeToolResult:
    def __init__(self, *, structured=None, texts=(), is_error=False):
        self.structuredContent = structured
        self.content = [SimpleNamespace(text=text) for text in texts]
        self.isError = is_error

    def model_dump(self, **kwargs):
        del kwargs
        # Mirrors mcp.types.CallToolResult: text content and structured
        # content are both serialized.
        return {
            "content": [
                {"type": "text", "text": item.text} for item in self.content
            ],
            "structuredContent": self.structuredContent,
            "isError": self.isError,
        }


class FakeRunner:
    def __init__(self, responses=(), tools=("search",), failures=0, **kwargs):
        del kwargs
        self.responses = list(responses)
        self.failures = failures
        self.closed = False
        self.calls = []
        self.tools = [
            SimpleNamespace(
                name=name,
                description=f"{name} tool",
                inputSchema={"type": "object", "properties": {}},
            )
            for name in tools
        ]

    def start(self):
        return 0.125

    def list_tools(self):
        return self.tools

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self.failures:
            self.failures -= 1
            raise TimeoutError("temporary timeout")
        return self.responses.pop(0)

    def close(self):
        self.closed = True


class FakeAgentModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.schemas = None
        self.calls = []

    def bind_tools(self, schemas, **kwargs):
        self.schemas = schemas
        return _BoundFakeModel(self, kwargs.get("tool_choice"))

    def invoke(self, messages):
        # Called without bound tools (forced final answer fallback, #119).
        return _BoundFakeModel(self, "unbound").invoke(messages)


class _BoundFakeModel:
    def __init__(self, model, tool_choice):
        self.model = model
        self.tool_choice = tool_choice

    def invoke(self, messages):
        self.model.calls.append(
            {"messages": list(messages), "tool_choice": self.tool_choice}
        )
        response = self.model.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@dataclass
class Config:
    retrieval_top_k: int = 3
    llm_answer_strip_mode: str = "tags_only"
    llm_answer_value_fallback: bool = True
    prompt_template: str = "concise"
    llm_model: str = "model"


def _adapter(
    *responses,
    result_mode="answer",
    result_field="answer",
    execution_mode="fixed",
    tools=("search",),
    failures=0,
    continue_on_error=True,
):
    runner = FakeRunner(responses, tools=tools, failures=failures)
    adapter = McpRagAdapter(
        transport="stdio",
        tool_name="search",
        result_mode=result_mode,
        execution_mode=execution_mode,
        timeout_seconds=5,
        question_argument="query",
        top_k_argument="top_k",
        tool_arguments={"collection": "docs"},
        result_field=result_field,
        command="python",
        command_args=["server.py"],
        max_retries=1,
        retry_backoff_seconds=0,
        continue_on_error=continue_on_error,
        session_factory=lambda **kwargs: runner,
    )
    return adapter, runner


def test_prepare_rejects_missing_tool_and_closes_session():
    adapter, runner = _adapter(tools=("other",))

    with pytest.raises(ValueError, match="server tools: other"):
        adapter.prepare(Config(), [])

    assert runner.closed is True


def test_answer_mode_reuses_session_and_records_cold_and_warm_calls():
    adapter, runner = _adapter(
        FakeToolResult(structured={"answer": "42", "source": "NF-001.md"}),
        FakeToolResult(structured={"answer": "43", "source": "NF-002.md"}),
    )
    adapter.prepare(Config(), [])

    first = adapter.answer({"question": "First?"}, Config())
    second = adapter.answer({"question": "Second?"}, Config())

    assert first.answer == "42"
    assert second.answer == "43"
    assert first.metadata[0]["doc_id"] == "NF-001"
    assert first.diagnostics["cold_start"] is True
    assert first.diagnostics["connection_seconds"] == 0.125
    assert second.diagnostics["cold_start"] is False
    assert second.diagnostics["connection_seconds"] == 0.0
    assert len(runner.calls) == 2


def test_context_mode_generates_with_mcp_evidence(monkeypatch):
    result = FakeToolResult(
        structured={
            "contexts": [{"text": "Evidence", "source": "NF-001.md", "score": 2.5}]
        }
    )
    adapter, _ = _adapter(result, result_mode="context", result_field="contexts")
    adapter.llm = object()
    adapter.prompt_template = PromptTemplate("test", "system", "{context} {question}")
    adapter.prepare(Config(), [])
    captured = {}

    def fake_generate(llm, question, contexts, **kwargs):
        captured.update(llm=llm, question=question, contexts=contexts, kwargs=kwargs)
        return GenerationResult(
            answer="42",
            ttft_seconds=0.1,
            total_seconds=0.2,
            token_count=1,
            tokens_per_second=5.0,
            gpu_usage=None,
            input_tokens=10,
            output_tokens=1,
            total_tokens=11,
            raw_content="42",
        )

    monkeypatch.setattr("benchmark.adapters.mcp.generate_answer", fake_generate)

    output = adapter.answer({"question": "What?", "ground_truth": "42"}, Config())

    assert captured["contexts"] == ["Evidence"]
    assert output.contexts == ["Evidence"]
    assert output.metadata[0]["doc_id"] == "NF-001"
    assert output.metadata[0]["score"] == 2.5
    assert output.input_tokens == 10
    assert output.diagnostics["generation_seconds"] == 0.2


def test_timeout_is_retried_and_counted():
    adapter, runner = _adapter(FakeToolResult(structured={"answer": "42"}), failures=1)
    adapter.prepare(Config(), [])

    output = adapter.answer({"question": "What?"}, Config())

    assert output.answer == "42"
    assert output.diagnostics["retry_count"] == 1
    assert output.diagnostics["tool_calls"][0]["timeout_attempts"] == 1
    assert "TimeoutError" in output.diagnostics["tool_calls"][0]["attempt_errors"][0]
    assert len(runner.calls) == 2


def test_tool_errors_are_recorded_without_fabricating_answer():
    adapter, _ = _adapter(
        FakeToolResult(texts=["access denied"], is_error=True),
        continue_on_error=True,
    )
    adapter.prepare(Config(), [])

    output = adapter.answer({"question": "What?"}, Config())

    assert output.answer == ""
    assert output.answer_valid is False
    assert output.diagnostics["error_type"] == "RuntimeError"
    assert output.diagnostics["partial_completion"] is True


def test_agentic_mode_can_call_multiple_discovered_tools():
    search_result = FakeToolResult(
        structured={"contexts": [{"text": "Evidence", "source": "NF-001.md"}]}
    )
    adapter, runner = _adapter(
        search_result,
        result_mode="context",
        result_field="contexts",
        execution_mode="agentic",
        tools=("search", "lookup"),
    )
    adapter.llm = FakeAgentModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "search", "args": {"query": "capacity"}, "id": "1"}
                ],
            ),
            AIMessage(
                content="42",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 1,
                    "total_tokens": 11,
                },
            ),
        ]
    )
    adapter.prepare(Config(), [])

    output = adapter.answer({"question": "What capacity?"}, Config())

    assert output.answer == "42"
    assert output.contexts == ["Evidence"]
    assert output.metadata[0]["doc_id"] == "NF-001"
    assert output.diagnostics["agent_rounds"] == 2
    assert runner.calls[0][1]["top_k"] == 3
    assert {schema["name"] for schema in adapter.llm.schemas} == {"search", "lookup"}


def _evidence(text="Evidence"):
    return FakeToolResult(structured={"contexts": [{"text": text}]})


def _call(name, call_id, **args):
    return {"name": name, "args": args, "id": call_id}


def _agentic_adapter(
    *tool_results, model_responses, tools=("search", "lookup"), schemas=None
):
    adapter, runner = _adapter(
        *tool_results,
        result_mode="context",
        result_field="contexts",
        execution_mode="agentic",
        tools=tools,
    )
    for tool in runner.tools:
        if schemas and tool.name in schemas:
            tool.inputSchema = schemas[tool.name]
    adapter.llm = FakeAgentModel(model_responses)
    adapter.prepare(Config(), [])
    return adapter, runner


def test_aggregate_reports_tool_calls_and_agent_rounds_per_question():
    adapter, _ = _agentic_adapter(
        _evidence(),
        _evidence(),
        _evidence(),
        _evidence(),
        model_responses=[
            # Question 1: one call, answered in round 2.
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            AIMessage(content="first"),
            # Question 2: two calls, then one more, answered in round 3.
            AIMessage(
                content="",
                tool_calls=[
                    _call("search", "2", query="b"),
                    _call("lookup", "3", id="x"),
                ],
            ),
            AIMessage(content="", tool_calls=[_call("lookup", "4", id="y")]),
            AIMessage(content="second"),
        ],
    )

    outputs = [
        adapter.answer({"question": "One?"}, Config()),
        adapter.answer({"question": "Two?"}, Config()),
    ]
    metrics = adapter.aggregate_metrics([o.diagnostics for o in outputs])

    assert metrics["tool_calls_per_sample_mean"] == 2.0
    assert metrics["tool_calls_per_sample_max"] == 3
    assert metrics["agent_rounds_mean"] == 2.5
    assert metrics["agent_rounds_max"] == 3


def test_aggregate_counts_repeated_identical_calls_within_a_question():
    adapter, _ = _agentic_adapter(
        _evidence(),
        _evidence(),
        _evidence(),
        _evidence(),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            # Same tool + same arguments again: a loop symptom.
            AIMessage(content="", tool_calls=[_call("search", "2", query="a")]),
            # Same tool, different arguments: legitimate follow-up.
            AIMessage(content="", tool_calls=[_call("search", "3", query="b")]),
            AIMessage(content="first"),
            # A new question may repeat the earlier question's call.
            AIMessage(content="", tool_calls=[_call("search", "4", query="a")]),
            AIMessage(content="second"),
        ],
    )

    outputs = [
        adapter.answer({"question": "One?"}, Config()),
        adapter.answer({"question": "Two?"}, Config()),
    ]
    metrics = adapter.aggregate_metrics([o.diagnostics for o in outputs])

    assert metrics["duplicate_tool_call_count"] == 1
    assert metrics["duplicate_tool_call_rate"] == 0.25


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_aggregate_reports_tool_latency_percentiles(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr("benchmark.adapters.mcp.time", clock)
    durations = [float(seconds) for seconds in range(1, 11)]
    adapter, runner = _adapter(
        *[FakeToolResult(structured={"answer": "42"}) for _ in durations]
    )
    original_call = runner.call_tool

    def timed_call(name, arguments):
        clock.now += durations[len(runner.calls)]
        return original_call(name, arguments)

    runner.call_tool = timed_call
    adapter.prepare(Config(), [])

    diagnostics = [
        adapter.answer({"question": f"Q{i}?"}, Config()).diagnostics
        for i in range(len(durations))
    ]
    metrics = adapter.aggregate_metrics(diagnostics)

    # Nearest-rank percentiles over the per-call latencies 1s..10s.
    assert metrics["tool_latency_p50_seconds"] == 5.0
    assert metrics["tool_latency_p95_seconds"] == 10.0
    assert metrics["tool_latency_max_seconds"] == 10.0


def test_aggregate_separates_tool_errors_from_transport_failures():
    # Two failing attempts exhaust max_retries=1 for the first question.
    adapter, _ = _adapter(
        FakeToolResult(texts=["access denied"], is_error=True),
        FakeToolResult(structured={"answer": "42"}),
        failures=2,
    )
    adapter.prepare(Config(), [])

    diagnostics = [
        adapter.answer({"question": f"Q{i}?"}, Config()).diagnostics
        for i in range(3)
    ]
    metrics = adapter.aggregate_metrics(diagnostics)

    assert [d.get("failure_kind") for d in diagnostics] == [
        "transport",
        "tool_error",
        None,
    ]
    assert metrics["transport_failure_count"] == 1
    assert metrics["tool_error_count"] == 1
    assert metrics["agent_failure_count"] == 0
    assert metrics["failure_count"] == 2


def test_aggregate_counts_agent_failures_separately():
    adapter, _ = _agentic_adapter(
        model_responses=[
            AIMessage(content="", tool_calls=[_call("delete_everything", "1")]),
        ],
        tools=("search",),
    )

    output = adapter.answer({"question": "What?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    assert output.diagnostics["failure_kind"] == "agent"
    assert metrics["agent_failure_count"] == 1
    assert metrics["transport_failure_count"] == 0


_LOOKUP_SCHEMA = {
    "type": "object",
    "properties": {"source_id": {"type": "string"}},
    "required": ["source_id"],
}
# Verbatim error text the FastMCP corpus server returned in the #116 rerun.
_FASTMCP_ARGUMENT_ERROR = (
    "Error executing tool lookup: 1 validation error for lookupArguments\n"
    "source_id\n  Field required [type=missing, input_value={}, input_type=dict]"
)


def test_agentic_returns_tool_argument_errors_to_the_model():
    adapter, runner = _agentic_adapter(
        FakeToolResult(texts=[_FASTMCP_ARGUMENT_ERROR], is_error=True),
        _evidence("Alpha uses hydrogen."),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("lookup", "1")]),
            AIMessage(content="", tool_calls=[_call("lookup", "2", source_id="a")]),
            AIMessage(content="Hydrogen"),
        ],
        schemas={"lookup": _LOOKUP_SCHEMA},
    )

    output = adapter.answer({"question": "What powers Alpha?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    error_message = adapter.llm.calls[1]["messages"][-1]
    assert error_message.tool_call_id == "1"
    assert "source_id" in error_message.content
    assert "Field required" in error_message.content
    assert output.answer == "Hydrogen"
    assert output.answer_valid is True
    assert output.contexts == ["Alpha uses hydrogen."]
    assert len(runner.calls) == 2
    assert "failure_kind" not in output.diagnostics
    assert output.diagnostics["tool_argument_error_count"] == 1
    assert metrics["tool_argument_error_count"] == 1
    assert metrics["tool_error_count"] == 0
    assert metrics["failure_count"] == 0


def test_agentic_recognises_server_side_argument_validation_errors():
    # The server rejects the arguments although no input schema was published.
    adapter, _ = _agentic_adapter(
        FakeToolResult(texts=[_FASTMCP_ARGUMENT_ERROR], is_error=True),
        _evidence(),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("lookup", "1")]),
            AIMessage(content="", tool_calls=[_call("lookup", "2", source_id="a")]),
            AIMessage(content="42"),
        ],
    )

    output = adapter.answer({"question": "What?"}, Config())

    assert output.answer == "42"
    assert output.diagnostics["tool_argument_error_count"] == 1


def test_agentic_server_tool_errors_still_fail_the_question():
    adapter, _ = _agentic_adapter(
        FakeToolResult(texts=["index unavailable"], is_error=True),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
        ],
    )

    output = adapter.answer({"question": "What?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    assert output.answer_valid is False
    assert output.diagnostics["failure_kind"] == "tool_error"
    assert "index unavailable" in output.diagnostics["error"]
    assert output.diagnostics["tool_argument_error_count"] == 0
    assert metrics["tool_error_count"] == 1
    assert metrics["tool_argument_error_count"] == 0


def test_agentic_server_error_fails_even_when_arguments_violate_the_schema():
    # Schema-invalid arguments do not prove they caused this server failure.
    adapter, _ = _agentic_adapter(
        FakeToolResult(texts=["index unavailable"], is_error=True),
        model_responses=[AIMessage(content="", tool_calls=[_call("lookup", "1")])],
        schemas={"lookup": _LOOKUP_SCHEMA},
    )

    output = adapter.answer({"question": "What?"}, Config())

    assert output.diagnostics["failure_kind"] == "tool_error"
    assert output.diagnostics["tool_argument_error_count"] == 0


def test_agentic_argument_errors_reach_the_model_after_the_result_budget_is_spent():
    adapter, _ = _agentic_adapter(
        _evidence("x" * 50),
        FakeToolResult(texts=[_FASTMCP_ARGUMENT_ERROR], is_error=True),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            AIMessage(content="", tool_calls=[_call("lookup", "2")]),
            AIMessage(content="42"),
        ],
    )
    adapter.tool_result_char_budget = 10

    output = adapter.answer({"question": "What?"}, Config())

    error_message = adapter.llm.calls[2]["messages"][-1]
    assert "source_id" in error_message.content
    assert "Field required" in error_message.content
    assert output.diagnostics["tool_result_truncated_count"] == 1


def test_agentic_argument_error_retries_are_bounded_by_the_round_budget():
    adapter, _ = _agentic_adapter(
        FakeToolResult(texts=[_FASTMCP_ARGUMENT_ERROR], is_error=True),
        FakeToolResult(texts=[_FASTMCP_ARGUMENT_ERROR], is_error=True),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("lookup", "1")]),
            AIMessage(content="", tool_calls=[_call("lookup", "2")]),
            AIMessage(content="I could not look it up."),
        ],
        schemas={"lookup": _LOOKUP_SCHEMA},
    )
    adapter.max_agent_rounds = 2

    output = adapter.answer({"question": "What?"}, Config())

    assert output.answer == "I could not look it up."
    assert output.diagnostics["forced_final_answer"] is True
    assert output.diagnostics["tool_argument_error_count"] == 2
    assert output.contexts == []


def test_fixed_mode_argument_errors_still_fail_the_question():
    adapter, _ = _adapter(
        FakeToolResult(texts=[_FASTMCP_ARGUMENT_ERROR], is_error=True)
    )
    adapter.prepare(Config(), [])

    output = adapter.answer({"question": "What?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    assert output.answer_valid is False
    assert output.diagnostics["failure_kind"] == "tool_error"
    assert "tool_argument_error_count" not in output.diagnostics
    assert metrics["tool_error_count"] == 1


def test_schema_invalid_arguments_are_recorded_but_still_sent():
    search_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
        "required": ["query"],
    }
    adapter, runner = _agentic_adapter(
        _evidence(),
        _evidence(),
        model_responses=[
            # Wrong argument name: the schema requires "query".
            AIMessage(content="", tool_calls=[_call("search", "1", q="capacity")]),
            AIMessage(content="", tool_calls=[_call("search", "2", query="capacity")]),
            AIMessage(content="42"),
        ],
        schemas={"search": search_schema},
    )

    output = adapter.answer({"question": "What capacity?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    calls = output.diagnostics["tool_calls"]
    assert [call["schema_valid"] for call in calls] == [False, True]
    assert "query" in calls[0]["schema_errors"][0]
    assert len(runner.calls) == 2
    assert metrics["schema_invalid_call_count"] == 1
    assert metrics["schema_invalid_call_rate"] == 0.5


def test_agentic_mode_reports_tool_schema_overhead_per_model_call():
    adapter, _ = _agentic_adapter(
        _evidence(),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            AIMessage(content="42"),
        ],
        tools=("search",),
    )
    # Compact JSON of the tool definitions the model sees on every call.
    exposed = (
        '[{"description":"search tool","name":"search",'
        '"parameters":{"properties":{},"type":"object"}}]'
    )

    output = adapter.answer({"question": "What?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    assert output.diagnostics["model_calls"] == 2
    assert output.diagnostics["tool_schema_chars"] == 2 * len(exposed)
    assert metrics["tool_schema_chars_total"] == 2 * len(exposed)
    assert metrics["tool_schema_chars_per_sample_mean"] == 2 * len(exposed)


def test_fixed_mode_aggregate_has_no_agent_round_metrics():
    adapter, _ = _adapter(FakeToolResult(structured={"answer": "42"}))
    adapter.prepare(Config(), [])

    output = adapter.answer({"question": "What?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    assert metrics["tool_calls_per_sample_mean"] == 1.0
    assert metrics["agent_rounds_mean"] is None
    assert metrics["tool_schema_chars_total"] is None


def test_agentic_mode_rejects_disallowed_tool_call():
    adapter, _ = _adapter(
        result_mode="context",
        result_field="contexts",
        execution_mode="agentic",
        tools=("search",),
        continue_on_error=True,
    )
    adapter.llm = FakeAgentModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "delete_everything", "args": {}, "id": "1"}],
            )
        ]
    )
    adapter.prepare(Config(), [])

    output = adapter.answer({"question": "What?"}, Config())

    assert output.answer_valid is False
    assert "disallowed" in output.diagnostics["error"]


def _fastmcp_result(structured):
    """A dict-returning FastMCP tool fills both text and structured content."""
    return FakeToolResult(
        structured=structured, texts=[json.dumps(structured, ensure_ascii=False)]
    )


def test_agentic_tool_message_carries_the_tool_payload_only_once():
    document = "Station Alpha runs on a hydrogen fuel cell. " * 20
    adapter, _ = _agentic_adapter(
        _fastmcp_result({"contexts": [{"text": document, "source": "a.md"}]}),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            AIMessage(content="Hydrogen"),
        ],
        tools=("search",),
    )

    output = adapter.answer({"question": "What powers Alpha?"}, Config())

    tool_message = adapter.llm.calls[1]["messages"][-1]
    assert output.answer == "Hydrogen"
    assert tool_message.content.count("Station Alpha runs on") == 20


def test_agentic_answers_from_gathered_evidence_when_tool_rounds_run_out():
    adapter, _ = _agentic_adapter(
        _evidence("Alpha uses hydrogen."),
        _evidence("Beta uses diesel."),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            AIMessage(content="", tool_calls=[_call("search", "2", query="b")]),
            AIMessage(content="Hydrogen"),
        ],
        tools=("search",),
    )
    adapter.max_agent_rounds = 2

    output = adapter.answer({"question": "What powers Alpha?"}, Config())

    final_call = adapter.llm.calls[-1]
    assert output.answer == "Hydrogen"
    assert output.answer_valid is True
    assert output.contexts == ["Alpha uses hydrogen.", "Beta uses diesel."]
    assert final_call["tool_choice"] == "none"
    assert "Beta uses diesel." in final_call["messages"][-2].content
    assert output.diagnostics["forced_final_answer"] is True
    assert output.diagnostics["agent_rounds"] == 2
    assert output.diagnostics["model_calls"] == 3
    assert "error" not in output.diagnostics


def test_agentic_reports_round_limit_when_forced_final_answer_is_empty():
    adapter, _ = _agentic_adapter(
        _evidence(),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            # A provider that ignores tool_choice="none" and keeps calling.
            AIMessage(content="", tool_calls=[_call("search", "2", query="b")]),
        ],
        tools=("search",),
    )
    adapter.max_agent_rounds = 1

    output = adapter.answer({"question": "What?"}, Config())

    assert output.answer == ""
    assert output.answer_valid is False
    assert output.diagnostics["failure_kind"] == "agent"
    assert "no final answer" in output.diagnostics["error"]


class BadRequestError(Exception):
    """Stand-in for openai.BadRequestError (HTTP 400)."""


def test_agentic_classifies_context_window_overflow():
    overflow = BadRequestError(
        "Error code: 400 - {'error': {'message': \"This model's maximum context "
        "length is 98304 tokens. However, you requested 512 output tokens and "
        "your prompt contains at least 97793 input tokens.\"}}"
    )
    adapter, _ = _agentic_adapter(
        _evidence(),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            overflow,
        ],
        tools=("search",),
    )

    output = adapter.answer({"question": "What?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    assert output.answer_valid is False
    assert output.diagnostics["failure_kind"] == "context_overflow"
    assert metrics["context_overflow_count"] == 1
    assert metrics["other_failure_count"] == 0


def test_agentic_tool_results_are_cut_to_the_per_question_budget():
    first = {"contexts": [{"text": "A" * 300, "source": "a.md"}]}
    second = {"contexts": [{"text": "B" * 300, "source": "b.md"}]}
    third = {"contexts": [{"text": "C" * 300, "source": "c.md"}]}
    adapter, _ = _agentic_adapter(
        _fastmcp_result(first),
        _fastmcp_result(second),
        _fastmcp_result(third),
        model_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call("search", "1", query="a"),
                    _call("search", "2", query="b"),
                    _call("search", "3", query="c"),
                ],
            ),
            AIMessage(content="A"),
        ],
        tools=("search",),
    )
    adapter.tool_result_char_budget = 500

    output = adapter.answer({"question": "What?"}, Config())

    tool_messages = adapter.llm.calls[1]["messages"][-3:]
    sent = [message.content for message in tool_messages]
    assert sent[0] == json.dumps(first)
    assert sent[1].startswith(json.dumps(second)[: 500 - len(sent[0])])
    assert "truncated" in sent[1]
    assert "B" * 300 not in sent[1]
    assert "C" not in sent[2] and "omitted" in sent[2]
    assert output.answer == "A"
    assert output.diagnostics["tool_result_truncated_count"] == 2
    # Contexts keep what the tool returned; retrieval metrics are unaffected.
    assert output.contexts == ["A" * 300, "B" * 300, "C" * 300]


def test_agentic_tool_results_are_sent_whole_without_a_budget():
    payload = {"contexts": [{"text": "A" * 5000, "source": "a.md"}]}
    adapter, _ = _agentic_adapter(
        _fastmcp_result(payload),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            AIMessage(content="A"),
        ],
        tools=("search",),
    )

    output = adapter.answer({"question": "What?"}, Config())

    assert adapter.llm.calls[1]["messages"][-1].content == json.dumps(payload)
    assert output.diagnostics["tool_result_truncated_count"] == 0


def test_agentic_empty_final_answer_is_a_classified_agent_failure():
    adapter, _ = _agentic_adapter(
        model_responses=[AIMessage(content="")],
        tools=("search",),
    )

    output = adapter.answer({"question": "What?"}, Config())

    assert output.answer == ""
    assert output.answer_valid is False
    assert output.diagnostics["failure_kind"] == "agent"
    assert "empty final answer" in output.diagnostics["error"]


def test_failed_forced_final_answer_is_not_counted_as_forced_answer():
    adapter, _ = _agentic_adapter(
        _evidence(),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            BadRequestError("This model's maximum context length is 98304 tokens."),
        ],
        tools=("search",),
    )
    adapter.max_agent_rounds = 1

    output = adapter.answer({"question": "What?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    assert output.diagnostics["failure_kind"] == "context_overflow"
    assert metrics["forced_final_answer_count"] == 0


def test_context_overflow_in_forced_final_answer_with_budget_is_classified():
    first = {"contexts": [{"text": "A" * 300, "source": "a.md"}]}
    second = {"contexts": [{"text": "B" * 300, "source": "b.md"}]}
    adapter, _ = _agentic_adapter(
        _fastmcp_result(first),
        _fastmcp_result(second),
        model_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call("search", "1", query="a"),
                    _call("search", "2", query="b"),
                ],
            ),
            BadRequestError("This model's maximum context length is 98304 tokens."),
        ],
        tools=("search",),
    )
    adapter.max_agent_rounds = 1
    adapter.tool_result_char_budget = 400

    output = adapter.answer({"question": "What?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    forced_call = adapter.llm.calls[1]
    assert forced_call["tool_choice"] == "none"
    # The forced call already saw the budget-cut tool results.
    assert "truncated" in forced_call["messages"][-2].content
    assert output.answer == ""
    assert output.answer_valid is False
    assert output.diagnostics["failure_kind"] == "context_overflow"
    assert output.diagnostics["tool_result_truncated_count"] == 1
    assert metrics["context_overflow_count"] == 1
    assert metrics["forced_final_answer_count"] == 0


def _tool_choice_rejection():
    return BadRequestError(
        "Error code: 400 - {'error': {'message': \"'tool_choice' value 'none' "
        "is not supported by this endpoint\"}}"
    )


def test_rejected_tool_choice_falls_back_to_unbound_forced_answer():
    adapter, _ = _agentic_adapter(
        _evidence("Alpha uses hydrogen."),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            _tool_choice_rejection(),
            AIMessage(content="Hydrogen"),
        ],
        tools=("search",),
    )
    adapter.max_agent_rounds = 1

    output = adapter.answer({"question": "What powers Alpha?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    rejected_call, fallback_call = adapter.llm.calls[1:]
    assert rejected_call["tool_choice"] == "none"
    assert fallback_call["tool_choice"] == "unbound"
    # The fallback sees the same evidence and forced-answer prompt.
    assert fallback_call["messages"] == rejected_call["messages"]
    assert output.answer == "Hydrogen"
    assert output.answer_valid is True
    assert output.diagnostics["forced_final_answer"] is True
    assert output.diagnostics["tool_choice_fallback"] is True
    assert "tool_choice" in output.diagnostics["tool_choice_error"]
    assert "failure_kind" not in output.diagnostics
    assert metrics["tool_choice_fallback_count"] == 1
    assert metrics["forced_final_answer_count"] == 1
    assert metrics["failure_count"] == 0


def test_failed_fallback_after_rejected_tool_choice_has_its_own_failure_kind():
    adapter, _ = _agentic_adapter(
        _evidence(),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            _tool_choice_rejection(),
            BadRequestError("Error code: 400 - tools are required here"),
        ],
        tools=("search",),
    )
    adapter.max_agent_rounds = 1

    output = adapter.answer({"question": "What?"}, Config())
    metrics = adapter.aggregate_metrics([output.diagnostics])

    assert len(adapter.llm.calls) == 3  # retried once, not more
    assert output.answer_valid is False
    assert output.diagnostics["failure_kind"] == "tool_choice_rejected"
    assert "tool_choice" in output.diagnostics["tool_choice_error"]
    assert metrics["tool_choice_rejected_count"] == 1
    assert metrics["other_failure_count"] == 0
    assert metrics["forced_final_answer_count"] == 0
    assert metrics["tool_choice_fallback_count"] == 0


def test_rejected_tool_choice_with_empty_fallback_answer_is_an_agent_failure():
    adapter, _ = _agentic_adapter(
        _evidence(),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            _tool_choice_rejection(),
            AIMessage(content=""),
        ],
        tools=("search",),
    )
    adapter.max_agent_rounds = 1

    output = adapter.answer({"question": "What?"}, Config())

    assert output.diagnostics["failure_kind"] == "agent"
    assert "no final answer" in output.diagnostics["error"]


def test_context_overflow_in_forced_answer_is_not_mistaken_for_tool_choice():
    adapter, _ = _agentic_adapter(
        _evidence(),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            BadRequestError(
                "maximum context length is 98304 tokens (tool_choice=none)"
            ),
        ],
        tools=("search",),
    )
    adapter.max_agent_rounds = 1

    output = adapter.answer({"question": "What?"}, Config())

    assert len(adapter.llm.calls) == 2  # no fallback
    assert output.diagnostics["failure_kind"] == "context_overflow"
    assert "tool_choice_error" not in output.diagnostics


class InternalServerError(Exception):
    """Stand-in for openai.InternalServerError (HTTP 500)."""

    status_code = 500


def test_server_error_echoing_tool_choice_is_not_a_rejection():
    adapter, _ = _agentic_adapter(
        _evidence(),
        model_responses=[
            AIMessage(content="", tool_calls=[_call("search", "1", query="a")]),
            InternalServerError(
                "Error code: 500 - worker crashed (request: tool_choice='none')"
            ),
        ],
        tools=("search",),
    )
    adapter.max_agent_rounds = 1

    output = adapter.answer({"question": "What?"}, Config())

    assert len(adapter.llm.calls) == 2  # no fallback
    assert output.diagnostics["failure_kind"] == "other"
    assert "tool_choice_error" not in output.diagnostics


def test_agentic_final_answer_is_not_cut_by_the_value_fallback():
    final = (
        "**Google**\n\nThe Verge covered the trial in 2023; see ruling "
        "2023-034."
    )
    adapter, _ = _agentic_adapter(
        model_responses=[AIMessage(content=final)],
        tools=("search",),
    )

    output = adapter.answer({"question": "Which company?"}, Config())

    assert Config.llm_answer_value_fallback is True
    assert output.answer == final.strip()
    assert output.answer_valid is True

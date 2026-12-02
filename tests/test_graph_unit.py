"""Unit tests for src/graph.py: tool loop, conditional edges, SqliteSaver, v3 trace.

Inline fixtures only (scripted fake chat model + stub tools) — no real providers,
no real MCP, no gitignored paths. The real-runtime tests live in tests/test_graph.py
(T05).
"""

from __future__ import annotations

import sqlite3
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.errors import GraphRecursionError

from src.graph import build_graph, run_stream, run_stream_async


class ScriptedModel(BaseChatModel):
    """Fake chat model returning queued AIMessages; counts invocations (LLM call count)."""

    responses: list[AIMessage]
    calls: int = 0

    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self.bind(tools=tools, **kwargs)

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls += 1
        msg = self.responses[min(self.calls - 1, len(self.responses) - 1)]
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _tool_call_msg(name: str, query: str, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {"query": query}, "id": call_id}],
    )


def make_auto_retrieve_tool(payloads: list[str], raise_on: int | None = None):
    """Stub auto_retrieve tool returning scripted payloads; raises on index `raise_on`."""

    from langchain_core.tools import tool

    seen: list[str] = []

    @tool
    def auto_retrieve(query: str) -> str:
        """Search the project knowledge base for documents matching the query."""
        seen.append(query)
        idx = len(seen) - 1
        if raise_on is not None and idx == raise_on:
            raise ValueError("simulated connection loss")
        return payloads[min(idx, len(payloads) - 1)]

    return auto_retrieve, seen


KB_PAYLOAD = (
    '{"task":"x","results":[{"relevance_score":0.8,"source":"docs/a.md",'
    '"content":"alpha doc","project_id":"p"}]}'
)
EMPTY_PAYLOAD = '{"task":"x","results":[]}'


def test_tool_loop_trace_events(tmp_path):
    """tool_call -> observation -> final_answer; conditional edge loops back to llm_call."""
    model = ScriptedModel(
        responses=[
            _tool_call_msg("auto_retrieve", "alpha", "call-1"),
            AIMessage(content="Found docs/a.md: alpha doc."),
        ]
    )
    tool, _seen = make_auto_retrieve_tool([KB_PAYLOAD])
    graph = build_graph(model, [tool], str(tmp_path / "state.db"))

    events = list(run_stream("what is alpha?", graph=graph))
    kinds = [e["event"] for e in events]
    assert kinds == ["tool_call", "observation", "final_answer"]
    assert events[0]["tool_name"] == "auto_retrieve"
    assert events[0]["input"] == {"query": "alpha"}
    assert "docs/a.md" in events[1]["output"]
    assert events[2]["text"] == "Found docs/a.md: alpha doc."
    assert model.calls == 2  # llm_call ran again after tool_node
    state = graph.get_state({"configurable": {"thread_id": "default"}})
    assert isinstance(state.values["messages"][-2], ToolMessage)


async def test_tool_loop_trace_events_async(tmp_path):
    """Async variant uses astream_events(version='v3') and yields the same trace shape."""
    model = ScriptedModel(
        responses=[
            _tool_call_msg("auto_retrieve", "alpha", "call-1"),
            AIMessage(content="async answer"),
        ]
    )
    tool, _seen = make_auto_retrieve_tool([KB_PAYLOAD])
    graph = build_graph(model, [tool], str(tmp_path / "state.db"))

    events = [e async for e in run_stream_async("q", graph=graph)]
    assert [e["event"] for e in events] == ["tool_call", "observation", "final_answer"]
    assert events[2]["text"] == "async answer"


def test_retry_on_empty_results_is_model_decided(tmp_path):
    """R009: empty retrieval triggers a model-decided second tool call (retry)."""
    model = ScriptedModel(
        responses=[
            _tool_call_msg("auto_retrieve", "exact phrase", "call-1"),
            _tool_call_msg("auto_retrieve", "broader phrase", "call-2"),
            AIMessage(content="No documents found after retry."),
        ]
    )
    tool, seen = make_auto_retrieve_tool([EMPTY_PAYLOAD, EMPTY_PAYLOAD])
    graph = build_graph(model, [tool], str(tmp_path / "state.db"))

    events = list(run_stream("missing topic", graph=graph))
    tool_calls = [e for e in events if e["event"] == "tool_call"]
    assert len(tool_calls) == 2
    assert tool_calls[0]["input"] != tool_calls[1]["input"]
    assert seen == ["exact phrase", "broader phrase"]
    assert events[-1]["event"] == "final_answer"


def test_tool_error_becomes_error_observation_and_model_recovers(tmp_path):
    """D006: ToolErrorMiddleware turns tool exceptions into ToolMessage(status='error')."""
    model = ScriptedModel(
        responses=[
            _tool_call_msg("auto_retrieve", "anything", "call-1"),
            AIMessage(content="Retrieval failed; answering without KB data."),
        ]
    )
    tool, _seen = make_auto_retrieve_tool([KB_PAYLOAD], raise_on=0)
    graph = build_graph(model, [tool], str(tmp_path / "state.db"))

    events = list(run_stream("q", graph=graph))
    obs = events[1]
    assert obs["event"] == "observation"
    assert obs["error"]  # tools-mode emits the raw tool exception text
    assert "auto_retrieve" in obs["tool_name"]
    assert events[-1]["text"].startswith("Retrieval failed")
    state = graph.get_state({"configurable": {"thread_id": "default"}})
    tool_msg = state.values["messages"][2]
    assert isinstance(tool_msg, ToolMessage) and tool_msg.status == "error"
    assert "ValueError" in tool_msg.content  # middleware names type, not raw message


def test_recursion_limit_guard(tmp_path):
    """Infinite tool loop is halted by recursion_limit, error bubbles, no hang."""
    model = ScriptedModel(
        responses=[_tool_call_msg("auto_retrieve", "loop", f"call-{i}") for i in range(50)]
    )
    tool, _seen = make_auto_retrieve_tool([EMPTY_PAYLOAD])
    graph = build_graph(model, [tool], str(tmp_path / "state.db"))

    with pytest.raises(GraphRecursionError):
        list(run_stream("loop forever", graph=graph, config={"recursion_limit": 4}))


def test_sqlite_checkpoints_inspectable_between_iterations(tmp_path):
    """Checkpointer persists state rows; sqlite file is inspectable between iterations."""
    db = tmp_path / "state.db"
    model = ScriptedModel(
        responses=[
            _tool_call_msg("auto_retrieve", "alpha", "call-1"),
            AIMessage(content="done"),
        ]
    )
    tool, _seen = make_auto_retrieve_tool([KB_PAYLOAD])
    graph = build_graph(model, [tool], str(db))
    list(run_stream("q", graph=graph, config={"configurable": {"thread_id": "sess-1"}}))

    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(
            "SELECT count(*) FROM checkpoints WHERE thread_id = 'sess-1'"
        ).fetchone()[0]
        versions = conn.execute(
            "SELECT count(DISTINCT checkpoint_id) FROM checkpoints WHERE thread_id = 'sess-1'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert rows >= 2
    assert versions >= 3  # at least input + after llm_call + after tool_node

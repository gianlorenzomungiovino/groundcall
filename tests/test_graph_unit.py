"""Unit tests for src/graph.py: tool loop, conditional edges, SqliteSaver, v3 trace.

Inline fixtures only (scripted fake chat model + stub tools) — no real providers,
no real MCP, no gitignored paths. The real-runtime tests live in tests/test_graph.py
(T05).
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.errors import GraphRecursionError
from pydantic import Field, ValidationError

from src.graph import (
    _answer_turn_messages,
    _apply_window_drop,
    _count_retrievals,
    _estimate_tokens,
    _message_estimate,
    _message_text,
    _model_view_messages,
    build_graph,
    clear_thread,
    run_stream,
    run_stream_async,
)
from src.config import ContextConfig
from src.retrieval import (
    COMPRESSED_EMPTY_MARKER,
    SnippetTruncation,
    compress_auto_retrieve,
)


class ScriptedModel(BaseChatModel):
    """Fake chat model returning queued AIMessages; counts invocations (LLM call count)."""

    responses: list[AIMessage]
    calls: int = 0
    # Each model invocation's assembled input, for prefix-stability assertions.
    recorded: list[Any] = Field(default_factory=list)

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
        self.recorded.append(list(messages))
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


# --- M002-S01 T02: deterministic ToolMessage compression at model-input assembly ---


def _serialize(msg: Any) -> tuple[Any, ...]:
    """Byte-identity signature for one assembled message."""
    return (
        getattr(msg, "type", ""),
        _message_text(getattr(msg, "content", "")),
        getattr(msg, "tool_calls", None),
    )


def test_llm_call_input_is_compressed_but_state_keeps_raw(tmp_path):
    """Model view: compressed ToolMessage (snippet+source_path); SqliteSaver keeps raw JSON."""
    model = ScriptedModel(
        responses=[
            _tool_call_msg("auto_retrieve", "alpha", "call-1"),
            AIMessage(content="done"),
        ]
    )
    tool, _seen = make_auto_retrieve_tool([KB_PAYLOAD])
    graph = build_graph(model, [tool], str(tmp_path / "state.db"))
    list(run_stream("what is alpha?", graph=graph))

    second = model.recorded[1]  # llm_call after tool_node
    tool_msgs = [m for m in second if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    compressed = tool_msgs[0].content
    assert isinstance(compressed, str)
    assert "docs/a.md" in compressed
    assert "alpha doc" in compressed
    # Raw JSON metadata must never reach the model view.
    assert "relevance_score" not in compressed
    assert '"task"' not in compressed

    persisted = graph.get_state({"configurable": {"thread_id": "default"}}).values["messages"][2]
    assert isinstance(persisted, ToolMessage)
    assert persisted.content == KB_PAYLOAD  # full raw JSON retained in state.db


def test_prefix_byte_stable_across_turns(tmp_path):
    """Turn-2 assembled prefix is byte-identical to turn-1's model view (cache-friendly)."""
    model = ScriptedModel(
        responses=[
            _tool_call_msg("auto_retrieve", "alpha", "call-1"),
            AIMessage(content="answer 1"),
            _tool_call_msg("auto_retrieve", "beta", "call-2"),
            AIMessage(content="answer 2"),
        ]
    )
    tool, _seen = make_auto_retrieve_tool([KB_PAYLOAD])
    graph = build_graph(model, [tool], str(tmp_path / "state.db"))
    cfg = {"configurable": {"thread_id": "shared"}}
    list(run_stream("q1", graph=graph, config=cfg))
    list(run_stream("q2", graph=graph, config=cfg))

    turn1_view = model.recorded[1]  # [system, human1, ai1(tool call), tool1-compressed]
    turn2_view = model.recorded[2]  # [system, human1, ai1, tool1, ai-answer1, human2]
    assert len(turn2_view) == len(turn1_view) + 2
    assert [_serialize(m) for m in turn2_view[: len(turn1_view)]] == [
        _serialize(m) for m in turn1_view
    ]


def test_error_tool_message_not_compressed(tmp_path):
    """status='error' ToolMessages pass through unmodified (their text is not a payload)."""
    model = ScriptedModel(
        responses=[
            _tool_call_msg("auto_retrieve", "anything", "call-1"),
            AIMessage(content="recovered"),
        ]
    )
    tool, _seen = make_auto_retrieve_tool([KB_PAYLOAD], raise_on=0)
    graph = build_graph(model, [tool], str(tmp_path / "state.db"))
    list(run_stream("q", graph=graph))

    tool_msgs = [m for m in model.recorded[1] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].status == "error"
    assert "ValueError" in tool_msgs[0].content
    assert tool_msgs[0].content != COMPRESSED_EMPTY_MARKER


def test_model_view_helper_is_deterministic():
    """_model_view_messages over the same state yields identical compressed bytes twice."""
    state = {
        "messages": [
            ToolMessage(content=KB_PAYLOAD, tool_call_id="c1", name="auto_retrieve")
        ]
    }
    first = _model_view_messages(state)
    second = _model_view_messages(state)
    assert first[0].content == second[0].content
    assert "relevance_score" not in first[0].content


def test_answer_turn_citations_are_compressed():
    """Plain answer path sees compressed citations, never raw JSON."""
    state = {
        "messages": [
            HumanMessage(content="q"),
            AIMessage(
                content="", tool_calls=[{"name": "auto_retrieve", "args": {}, "id": "c1"}]
            ),
            ToolMessage(content=KB_PAYLOAD, tool_call_id="c1", name="auto_retrieve"),
        ]
    }
    body = _answer_turn_messages(state)[2]["content"]
    assert "docs/a.md" in body
    assert "relevance_score" not in body


class TestSnippetTruncation:
    def test_rejects_invalid_bounds(self):
        with pytest.raises(ValidationError):
            SnippetTruncation(max_chars=0)
        with pytest.raises(ValidationError):
            SnippetTruncation(max_chars=5000)

    def test_truncation_is_deterministic(self):
        t = SnippetTruncation(max_chars=10)
        out = t.truncate("x" * 25)
        assert out == t.truncate("x" * 25)
        assert out.startswith("x" * 10)
        assert out.endswith("[truncated]")

    def test_short_content_untouched(self):
        assert SnippetTruncation(max_chars=10).truncate("short") == "short"

    def test_non_string_never_malformed(self):
        t = SnippetTruncation()
        assert t.truncate(None) == ""
        assert t.truncate({"weird": True}) == ""


class TestPerTurnRetrievalBudget:
    """_count_retrievals bounds ONE turn's tool loop, not the whole conversation."""

    @staticmethod
    def _retr_msg(call_id: str, payload: str = KB_PAYLOAD) -> ToolMessage:
        return ToolMessage(content=payload, tool_call_id=call_id, name="auto_retrieve")

    def test_count_restarts_at_last_human(self):
        msgs = [
            HumanMessage(content="q1"),
            self._retr_msg("c1"),
            self._retr_msg("c2"),
            HumanMessage(content="q2"),
            self._retr_msg("c3"),
        ]
        # Only the observation after the last human message counts.
        assert _count_retrievals(msgs) == 1

    def test_earlier_turns_do_not_exhaust_budget(self):
        msgs = [
            HumanMessage(content="q1"),
            self._retr_msg("c1"),
            AIMessage(content="a1"),
            HumanMessage(content="q2"),
        ]
        # Fresh turn: budget is empty even though the thread holds retrievals.
        assert _count_retrievals(msgs) == 0

    def test_error_and_unparseable_not_counted(self):
        err = ToolMessage(content="boom", tool_call_id="c9", name="auto_retrieve", status="error")
        msgs = [HumanMessage(content="q"), self._retr_msg("c1"), err,
                self._retr_msg("c2", EMPTY_PAYLOAD)]
        assert _count_retrievals(msgs) == 1  # error + empty results skipped


class TestCompressAutoRetrieve:
    def test_malformed_payload_returns_marker(self):
        for bad in ("not json", None, {"results": "weird"}, "null", [{"type": "other"}]):
            assert compress_auto_retrieve(bad) == COMPRESSED_EMPTY_MARKER

    def test_empty_results_returns_marker(self):
        assert compress_auto_retrieve(EMPTY_PAYLOAD) == COMPRESSED_EMPTY_MARKER

    def test_null_content_falls_back_to_summary(self):
        payload = json.dumps(
            {
                "results": [
                    {
                        "relevance_score": 1,
                        "source": "docs/a.md",
                        "content": None,
                        "summary": "s",
                        "project_id": "p",
                    }
                ]
            }
        )
        assert compress_auto_retrieve(payload) == "1. docs/a.md (project=p, score=1.000)\ns"

    def test_wrapped_mcp_blocks_compressed(self):
        out = compress_auto_retrieve([{"type": "text", "text": KB_PAYLOAD}])
        assert "docs/a.md" in out
        assert "relevance_score" not in out

    def test_repeated_compression_is_identical(self):
        assert compress_auto_retrieve(KB_PAYLOAD) == compress_auto_retrieve(KB_PAYLOAD)

    def test_long_snippet_truncated(self):
        payload = json.dumps(
            {
                "results": [
                    {
                        "relevance_score": 0.5,
                        "source": "docs/a.md",
                        "content": "L" * 5000,
                        "project_id": "p",
                    }
                ]
            }
        )
        out = compress_auto_retrieve(payload)
        assert "[truncated]" in out
        assert len(out) < 5000

    def test_missing_project_shows_no_project(self):
        payload = json.dumps({"results": [{"relevance_score": 0.2, "source": "x", "content": "c"}]})
        assert "project=no project" in compress_auto_retrieve(payload)


# --- M002-S01 T03: token-budget oldest-first window drop ---


def test_estimate_tokens_is_deterministic_and_safe():
    """Pure chars/4 estimate: repeatable, never raises, never zero."""
    assert _estimate_tokens("abcdefgh") == 2
    assert _estimate_tokens("abc") == 1
    assert _estimate_tokens(_estimate_tokens.__doc__) == _estimate_tokens(_estimate_tokens.__doc__)
    # Non-str content never estimates garbage — it coerces via _message_text.
    assert _estimate_tokens(None) >= 1
    assert _estimate_tokens([{"type": "text", "text": "hello"}]) == _estimate_tokens("hello")
    # Tool-call args are counted with sort_keys=True, so stable across assemblies.
    calls = [{"name": "auto_retrieve", "args": {"b": 1, "a": 2}, "id": "c1"}]
    msg = AIMessage(content="", tool_calls=calls)
    assert _message_estimate(msg) == _message_estimate(msg)
    assert _message_estimate({"content": "hello"}) == _message_estimate(
        HumanMessage(content="hello")
    )


def test_context_config_bounds_validated():
    """Pydantic-validated budget: 0/negative/above-ceiling rejected, default sane."""
    assert ContextConfig().max_tokens == 12_000
    with pytest.raises(ValidationError):
        ContextConfig(max_tokens=0)
    with pytest.raises(ValidationError):
        ContextConfig(max_tokens=-5)
    with pytest.raises(ValidationError):
        ContextConfig(max_tokens=2_000_000)


def test_window_drop_noop_under_budget_returns_same_object():
    """Under-budget contexts produce ZERO drops: view returned unchanged (identity)."""
    view = [HumanMessage(content="short question")]
    assert _apply_window_drop(view, 10_000) is view
    big = [HumanMessage(content="x" * 400), AIMessage(content="y" * 400)]
    assert _apply_window_drop(big, 10_000) is big


def test_window_drop_empty_view_never_crashes():
    assert _apply_window_drop([], 1) == []


def test_window_drop_drops_oldest_and_keeps_byte_identical_suffix():
    """Over budget: oldest groups dropped once; retained suffix is a slice, not rewritten."""
    msgs = [
        HumanMessage(content="oldest turn" * 10),
        AIMessage(content="middle answer" * 10),
        HumanMessage(content="newest question"),
    ]
    # Budget that fits exactly the two newest messages.
    budget = _message_estimate(msgs[1]) + _message_estimate(msgs[2])
    out = _apply_window_drop(msgs, budget)
    assert out == msgs[1:]
    # Byte identity: retained objects are the originals, unchanged.
    assert out[0] is msgs[1] and out[1] is msgs[2]
    # Deterministic: repeated assembly yields the same cutoff.
    assert _apply_window_drop(msgs, budget) == out


def test_window_drop_keeps_last_group_even_when_budget_is_one():
    """Last group (current question) is never dropped — empty model input is worse."""
    msgs = [HumanMessage(content="old" * 100), AIMessage(content="answer" * 100)]
    out = _apply_window_drop(msgs, 1)
    assert out == msgs[1:]


def test_window_drop_keeps_tool_call_pairing():
    """AIM(tool_calls) + its ToolMessage drop together: no orphan tool result."""
    ai = AIMessage(
        content="",
        tool_calls=[{"name": "auto_retrieve", "args": {"query": "alpha"}, "id": "c1"}],
    )
    tool = ToolMessage(content="x" * 400, tool_call_id="c1", name="auto_retrieve")
    msgs = [HumanMessage(content="old turn" * 30), ai, tool, HumanMessage(content="newest")]
    total = sum(_message_estimate(m) for m in msgs)
    # Budget that can keep the tool group + last question but not the oldest turn.
    budget = _message_estimate(ai) + _message_estimate(tool) + _message_estimate(msgs[3])
    out = _apply_window_drop(msgs, budget)
    assert out == msgs[1:]
    # Extreme: everything droppable removed — never a ToolMessage alone.
    out = _apply_window_drop(msgs, 1)
    assert out == msgs[3:]
    for m in out:
        assert not isinstance(m, ToolMessage)


def test_llm_call_window_drop_applied_only_over_budget(tmp_path):
    """Tiny budget: assembled model input shrinks to the last group; state keeps everything."""
    model = ScriptedModel(
        responses=[
            _tool_call_msg("auto_retrieve", "alpha", "call-1"),
            AIMessage(content="answer 1"),
            _tool_call_msg("auto_retrieve", "beta", "call-2"),
            AIMessage(content="answer 2"),
        ]
    )
    tool, _seen = make_auto_retrieve_tool([KB_PAYLOAD])
    graph = build_graph(
        model, [tool], str(tmp_path / "state.db"), context_max_tokens=150
    )
    cfg = {"configurable": {"thread_id": "shared"}}
    list(run_stream("q1", graph=graph, config=cfg))
    list(run_stream("q2", graph=graph, config=cfg))

    # Turn-2 assembly (3rd invocation) exceeds the budget -> oldest groups dropped;
    # the newest turn survives, never a compressed retrieval group. The system
    # prompt is always retained OUTSIDE the view budget, so only the view portion
    # must fit within context_max_tokens.
    turn2_view = model.recorded[2]
    # ChatModel normalizes input dicts to BaseMessages, so inspect via type.
    assert getattr(turn2_view[0], "type", "") == "system"
    assert getattr(turn2_view[-1], "content", "") == "q2"
    assert not any(isinstance(m, ToolMessage) for m in turn2_view)
    assert len(turn2_view) < len(model.recorded[1]) + 3
    assert sum(_message_estimate(m) for m in turn2_view[1:]) <= 150

    # Persisted state is untouched: raw JSON + full history remain in SqliteSaver.
    persisted = graph.get_state(cfg).values["messages"]
    assert any(
        isinstance(m, ToolMessage) and m.content == KB_PAYLOAD for m in persisted
    )
    assert any(getattr(m, "content", "") == "q1" for m in persisted)


def test_llm_call_no_drop_with_generous_budget(tmp_path):
    """A generous explicit budget behaves exactly like None: prefix stays identical."""
    model = ScriptedModel(
        responses=[
            _tool_call_msg("auto_retrieve", "alpha", "call-1"),
            AIMessage(content="answer 1"),
            _tool_call_msg("auto_retrieve", "beta", "call-2"),
            AIMessage(content="answer 2"),
        ]
    )
    tool, _seen = make_auto_retrieve_tool([KB_PAYLOAD])
    graph = build_graph(
        model, [tool], str(tmp_path / "state.db"), context_max_tokens=100_000
    )
    cfg = {"configurable": {"thread_id": "shared"}}
    list(run_stream("q1", graph=graph, config=cfg))
    list(run_stream("q2", graph=graph, config=cfg))

    turn1_view = model.recorded[1]
    turn2_view = model.recorded[2]
    assert len(turn2_view) == len(turn1_view) + 2
    assert [_serialize(m) for m in turn2_view[: len(turn1_view)]] == [
        _serialize(m) for m in turn1_view
    ]


def test_answer_turn_drops_oldest_citations_only_over_budget():
    """Answer path: over-budget digest drops oldest citations; question never dropped."""
    def payload(source: str) -> str:
        return json.dumps(
            {
                "results": [
                    {
                        "relevance_score": 0.5,
                        "source": source,
                        "content": "L" * 1500,
                        "project_id": "p",
                    }
                ]
            }
        )

    state = {
        "messages": [
            HumanMessage(content="what is the design"),
            AIMessage(content="", tool_calls=[{"name": "auto_retrieve", "args": {}, "id": "c1"}]),
            ToolMessage(content=payload("docs/a.md"), tool_call_id="c1", name="auto_retrieve"),
            AIMessage(content="", tool_calls=[{"name": "auto_retrieve", "args": {}, "id": "c2"}]),
            ToolMessage(content=payload("docs/b.md"), tool_call_id="c2", name="auto_retrieve"),
            AIMessage(content="", tool_calls=[{"name": "auto_retrieve", "args": {}, "id": "c3"}]),
            ToolMessage(content=payload("docs/c.md"), tool_call_id="c3", name="auto_retrieve"),
        ]
    }

    # Generous budget: nothing dropped.
    generous = _answer_turn_messages(state, context_max_tokens=100_000)[2]["content"]
    assert "docs/a.md" in generous and "docs/c.md" in generous

    # Tight budget: oldest citations dropped, newest kept, question intact.
    tight = _answer_turn_messages(state, context_max_tokens=300)[2]["content"]
    assert "Question: what is the design" in tight
    assert "docs/c.md" in tight
    assert "docs/a.md" not in tight and "docs/b.md" not in tight
    # Deterministic slice: repeated assembly yields identical bytes.
    assert tight == _answer_turn_messages(state, context_max_tokens=300)[2]["content"]


# --- M002-S01 T04: multi-turn persistence on one fixed thread ---


def test_multi_turn_turn2_sees_persisted_compressed_context(tmp_path):
    """Turn 2 answers grounded from turn 1's persisted compressed ToolMessage.

    One fixed thread_id: after request 1 (tool_call -> answer), request 2's
    assembled model view carries turn 1's ToolMessage in compressed form
    (snippet + source_path), never the raw JSON; SqliteSaver keeps the raw JSON
    untouched. The stub tool is called exactly once across both turns.
    """
    model = ScriptedModel(
        responses=[
            _tool_call_msg("auto_retrieve", "alpha", "call-1"),
            AIMessage(content="Turn 1 cites docs/a.md."),
            AIMessage(content="Turn 2 grounded on the persisted citation docs/a.md."),
        ]
    )
    tool, seen = make_auto_retrieve_tool([KB_PAYLOAD])
    graph = build_graph(model, [tool], str(tmp_path / "state.db"))
    cfg = {"configurable": {"thread_id": "shared"}}
    list(run_stream("q1", graph=graph, config=cfg))
    events2 = list(run_stream("q2", graph=graph, config=cfg))

    assert model.calls == 3
    assert events2[-1]["text"] == "Turn 2 grounded on the persisted citation docs/a.md."
    assert seen == ["alpha"], "turn 2 must reuse persisted context, not re-retrieve"

    turn2_view = model.recorded[2]
    tool_msgs = [m for m in turn2_view if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "docs/a.md" in tool_msgs[0].content
    assert "alpha doc" in tool_msgs[0].content
    assert "relevance_score" not in tool_msgs[0].content  # compressed, never raw

    persisted = graph.get_state(cfg).values["messages"]
    assert any(isinstance(m, ToolMessage) and m.content == KB_PAYLOAD for m in persisted)


def test_clear_thread_removes_only_target_thread(tmp_path):
    """clear_thread DELETEs checkpoints+writes for thread_id, leaving others intact."""
    db = str(tmp_path / "state.db")
    tool, _seen = make_auto_retrieve_tool([KB_PAYLOAD])

    graph_a = build_graph(
        ScriptedModel(
            responses=[
                _tool_call_msg("auto_retrieve", "alpha", "call-1"),
                AIMessage(content="a done"),
            ]
        ),
        [tool],
        db,
    )
    graph_b = build_graph(
        ScriptedModel(responses=[AIMessage(content="b done")]), [tool], db
    )
    list(run_stream("q", graph=graph_a, config={"configurable": {"thread_id": "a"}}))
    list(run_stream("q", graph=graph_b, config={"configurable": {"thread_id": "b"}}))

    removed = clear_thread(db, "a")
    assert removed["checkpoints_removed"] > 0
    conn = sqlite3.connect(db)
    try:
        assert conn.execute(
            "SELECT count(*) FROM checkpoints WHERE thread_id = 'a'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT count(*) FROM writes WHERE thread_id = 'a'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT count(*) FROM checkpoints WHERE thread_id = 'b'"
        ).fetchone()[0] > 0
    finally:
        conn.close()

    # Idempotent: clearing an already-cleared thread removes zero rows, no error.
    assert clear_thread(db, "a") == {"checkpoints_removed": 0, "writes_removed": 0}


def test_clear_thread_missing_tables_is_a_noop(tmp_path):
    """A fresh DB (never chatted) has no tables -> zero rows cleared, no exception."""
    assert clear_thread(str(tmp_path / "fresh.db"), "groundcall-main") == {
        "checkpoints_removed": 0,
        "writes_removed": 0,
    }


def test_clear_thread_corrupt_file_raises_without_touching_it(tmp_path):
    """A corrupt DB raises sqlite3.DatabaseError and the file is never modified."""
    bad = tmp_path / "broken.db"
    bad.write_bytes(b"not a sqlite database")
    with pytest.raises(sqlite3.DatabaseError):
        clear_thread(str(bad), "groundcall-main")
    assert bad.read_bytes() == b"not a sqlite database"


def test_answer_turn_single_citation_survives_tiny_budget():
    """At least one citation always survives, even with a budget smaller than it."""
    payload = json.dumps(
        {"results": [{"relevance_score": 0.5, "source": "docs/a.md", "content": "L" * 1500}]}
    )
    state = {
        "messages": [
            HumanMessage(content="q"),
            AIMessage(content="", tool_calls=[{"name": "auto_retrieve", "args": {}, "id": "c1"}]),
            ToolMessage(content=payload, tool_call_id="c1", name="auto_retrieve"),
        ]
    }
    body = _answer_turn_messages(state, context_max_tokens=1)[2]["content"]
    assert "docs/a.md" in body


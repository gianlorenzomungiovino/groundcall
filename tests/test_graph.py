"""Deterministic integration tests for src/graph.py (T05 slice proof, no services).

Per the replan contract every assertion runs against fakes from tests/conftest.py:
a scripted fake chat model (ScriptedModel) that emits an `auto_retrieve` tool_call
and a final answer, and a stub `auto_retrieve` BaseTool whose payload parses via
`src.retrieval.parse_auto_retrieve`. No real MCPAdapter, no provider, no network,
no gitignored paths, no secrets. The real-runtime tests are kept in
tests/test_graph_live.py (skipif-gated on localhost Strata/Qdrant).

Assertions (R001 / R009 / R008):
1. at least one tool_call to `auto_retrieve` appears in the v3 trace
2. retrieved docs are non-empty when parsed from the observation payload
3. LLM call count > 1 (llm_call re-enters after tool_node)
4. empty-result retry is model-decided: a stub returning [] yields a second
   tool_call with different arguments
5. recursion_limit guards an infinite loop (no hang)
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from conftest import tool_call_msg
from src.graph import build_graph, run_stream
from src.retrieval import RetrievalResult, parse_auto_retrieve


def _tc(name: str, task: str, cid: str) -> AIMessage:
    return tool_call_msg(name, task, cid)


def test_tool_loop_trace_and_llm_call_count(tmp_path, scripted_model_factory, auto_retrieve_stub_factory, kb_payload):
    """tool_call -> observation -> final_answer; conditional edge loops back to llm_call."""
    model = scripted_model_factory([
        _tc("auto_retrieve", "langgraph tool loop", "call-1"),
        AIMessage(content="Found src/graph.py: StateGraph tool loop."),
    ])
    stub, seen = auto_retrieve_stub_factory([kb_payload])
    graph = build_graph(model, [stub], str(tmp_path / "state.db"))

    events = list(run_stream("what is the tool loop?", graph=graph))
    kinds = [e["event"] for e in events]
    assert kinds == ["tool_call", "observation", "final_answer"]
    assert events[0]["tool_name"] == "auto_retrieve"
    assert events[0]["input"] == {"task": "langgraph tool loop"}

    # R008/R001: observation payload parses into non-empty validated docs.
    docs = parse_auto_retrieve(events[1]["output"])
    assert docs, "retrieved docs empty"
    assert all(isinstance(d, RetrievalResult) for d in docs)
    assert any(d.source_path == "src/graph.py" for d in docs)
    assert any(d.score > 0 for d in docs)

    # R001: LLM call count > 1 (llm_call ran again after tool_node).
    assert model.calls > 1
    assert seen == ["langgraph tool loop"]

    state = graph.get_state({"configurable": {"thread_id": "default"}})
    ai_msgs = [m for m in state.values["messages"] if isinstance(m, AIMessage)]
    assert len(ai_msgs) > 1
    assert any(isinstance(m, ToolMessage) for m in state.values["messages"])


def test_retry_on_empty_results_is_model_decided(tmp_path, scripted_model_factory, auto_retrieve_stub_factory, empty_payload):
    """R009: empty retrieval triggers a model-decided second tool call with a new query."""
    model = scripted_model_factory([
        _tc("auto_retrieve", "exact phrase", "call-1"),
        _tc("auto_retrieve", "broader phrase", "call-2"),
        AIMessage(content="No documents found after retry."),
    ])
    stub, seen = auto_retrieve_stub_factory([empty_payload, empty_payload])
    graph = build_graph(model, [stub], str(tmp_path / "state.db"))

    events = list(run_stream("missing topic", graph=graph))
    tool_calls = [e for e in events if e["event"] == "tool_call"]
    assert len(tool_calls) == 2
    assert tool_calls[0]["input"] != tool_calls[1]["input"]
    assert seen == ["exact phrase", "broader phrase"]
    assert parse_auto_retrieve(events[1]["output"]) == []
    assert events[-1]["event"] == "final_answer"


def test_recursion_limit_guard(tmp_path, scripted_model_factory, auto_retrieve_stub_factory, empty_payload):
    """Infinite tool loop halted by recursion_limit — error bubbles, never hangs."""
    model = scripted_model_factory([
        _tc("auto_retrieve", "loop", f"call-{i}") for i in range(50)
    ])
    stub, _seen = auto_retrieve_stub_factory([empty_payload])
    graph = build_graph(model, [stub], str(tmp_path / "state.db"))

    with pytest.raises(GraphRecursionError):
        list(run_stream("loop forever", graph=graph, config={"recursion_limit": 4}))

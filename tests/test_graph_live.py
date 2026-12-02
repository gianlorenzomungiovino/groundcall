"""Real-runtime integration tests for src/graph.py (T05 / slice proof).

Unlike tests/test_graph_unit.py (scripted fake model + stub tools), these exercise
the *real* provider and the *real* gsd-qdrant MCP server:

- Provider: MODEL_PROFILE=prod -> Strata at http://localhost:8080/v1
  (tool-calling supported; the OpenRouter key is intentionally not used locally).
- Tools: real `langchain.mcp.MCPAdapter` stdio tools from config.json (auto_retrieve
  hitting Qdrant on localhost:6333).

Assertions per the slice plan:
1. at least one tool_call to `auto_retrieve` appears in the v3 trace
2. retrieved docs are non-empty when parsed via `parse_auto_retrieve`
3. LLM call count > 1 in graph message state (llm_call ran again after tool_node)
4. empty-result retry is model-decided: a stub tool returning an empty payload
   yields a second tool_call with different arguments (R009)

Tests are skipped when the local runtime (Strata + Qdrant) is unreachable, so CI
without the runtime does not report false failures; when reachable they assert real
behavior. Secrets are never read or asserted (keys come from env only).
"""

from __future__ import annotations

import os

import httpx
import pytest

from src.config import load_config, resolve_model
from src.graph import build_graph, run_stream, run_stream_async
from src.mcp_client import load_tools
from src.retrieval import RetrievalResult, parse_auto_retrieve

CFG = load_config()
PROD_BASE_URL = CFG.providers["prod"].base_url or "http://localhost:8080/v1"
QDRANT_URL = CFG.mcp.env.get("QDRANT_URL", "http://localhost:6333")
RECURSION_LIMIT = 12


def _reachable(url: str) -> bool:
    try:
        httpx.get(url, timeout=3.0)
        return True
    except Exception:
        return False


def _live_enabled() -> bool:
    """Opt-in switch: real-runtime tests run only when GSD_RUN_LIVE_TESTS=1.

    Kept opt-in so the canonical `pytest tests` verification stays green and fast
    without external services (the real Strata/Qdrant lane is slow by design).
    """
    return os.environ.get("GSD_RUN_LIVE_TESTS", "").strip() == "1"


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not _live_enabled(),
        reason="live-runtime tests are opt-in (set GSD_RUN_LIVE_TESTS=1)",
    ),
    pytest.mark.skipif(
        not (_reachable(PROD_BASE_URL.rsplit("/v1", 1)[0] + "/health") or _reachable(PROD_BASE_URL + "/models")),
        reason="Strata prod endpoint not reachable locally",
    ),
]


def _prod_model():
    """Explicit prod profile — no auto-switch (R010)."""
    return resolve_model("prod", config=CFG)


async def _real_tools():
    async with load_tools() as tools:
        return tools


async def test_real_mcp_tool_loop_retrieves_documents(tmp_path):
    """Real provider + real MCP: tool_call -> observation with parsed docs -> final answer."""
    tools = await _real_tools()
    assert any(t.name == "auto_retrieve" for t in tools), "auto_retrieve not exposed by MCP"
    graph = build_graph(_prod_model(), tools, str(tmp_path / "state.db"))

    # MCPAdapter tools are StructuredTool-backed and reject sync invocation, so the
    # real-MCP lane must use the async stream (the SSE endpoint uses it too).
    events = [ev async for ev in run_stream_async(
        "Query the project knowledge base about the LangGraph tool loop and "
        "FastAPI SSE endpoint, then answer from the retrieved documents.",
        graph=graph,
        config={"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": "t05-real-loop"}},
    )]

    tool_calls = [e for e in events if e["event"] == "tool_call"]
    observations = [e for e in events if e["event"] == "observation"]
    final = events[-1]

    assert tool_calls, "no tool_call event from the real model"
    assert any(e["tool_name"] == "auto_retrieve" for e in tool_calls), [e["tool_name"] for e in tool_calls]
    assert observations, "no observation event"
    assert final["event"] == "final_answer" and final["text"], "empty final_answer"

    # R008/R001: real retrieval payload parses into non-empty validated results.
    docs = [
        doc
        for obs in observations
        if obs["tool_name"] == "auto_retrieve" and not obs.get("error")
        for doc in parse_auto_retrieve(obs["output"])
    ]
    assert docs, "retrieved docs empty after parsing the real auto_retrieve observation"
    assert all(isinstance(d, RetrievalResult) for d in docs)
    assert any(d.source_path for d in docs)
    assert any(d.score > 0 for d in docs)

    # LLM call count > 1: one AIMessage with the tool call, another after the loop.
    state = graph.get_state({"configurable": {"thread_id": "t05-real-loop"}})
    ai_msgs = [m for m in state.values["messages"] if getattr(m, "type", "") == "ai"]
    assert len(ai_msgs) > 1, f"expected >1 LLM responses, got {len(ai_msgs)}"


async def test_retry_on_empty_results_is_model_decided(tmp_path):
    """R009 with the real model: empty retrieval -> model re-queries auto_retrieve itself."""
    from langchain_core.tools import tool

    seen: list[str] = []

    @tool
    def auto_retrieve(task: str) -> str:
        """Search the project knowledge base for documents matching the query."""
        seen.append(task)
        return '{"task":"no-such-topic","results":[],"totalResults":0}'

    graph = build_graph(_prod_model(), [auto_retrieve], str(tmp_path / "state.db"))

    events = list(
        run_stream(
            "Search the knowledge base for 'xyzzy-no-such-topic'. If the result is "
            "empty, retry auto_retrieve yourself with a broader rephrased query before "
            "answering.",
            graph=graph,
            config={"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": "t05-retry"}},
        )
    )

    tool_calls = [e for e in events if e["event"] == "tool_call"]
    assert len(tool_calls) >= 2, f"expected a model-decided retry, got {len(tool_calls)} tool call(s)"
    assert {e["tool_name"] for e in tool_calls} == {"auto_retrieve"}
    assert seen and len(seen) >= 2
    assert tool_calls[0]["input"] != tool_calls[1]["input"], "retry must use a different query"
    assert events[-1]["event"] == "final_answer"


async def test_tool_error_recovers_with_real_provider(tmp_path):
    """D006: a raising tool becomes an error observation; the real model still answers."""
    from langchain_core.tools import tool

    @tool
    def auto_retrieve(task: str) -> str:
        """Search the project knowledge base for documents matching the query."""
        raise RuntimeError("simulated connection loss")

    graph = build_graph(_prod_model(), [auto_retrieve], str(tmp_path / "state.db"))
    events = list(
        run_stream(
            "Query the knowledge base, then answer.",
            graph=graph,
            config={"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": "t05-err"}},
        )
    )

    assert any(e["event"] == "tool_call" and e["tool_name"] == "auto_retrieve" for e in events)
    obs = [e for e in events if e["event"] == "observation"]
    assert obs and any(e.get("error") for e in obs), "expected error observation"
    assert events[-1]["event"] == "final_answer"

    state = graph.get_state({"configurable": {"thread_id": "t05-err"}})
    tool_msgs = [m for m in state.values["messages"] if getattr(m, "type", "") == "tool"]
    assert tool_msgs and tool_msgs[0].status == "error"
    assert "RuntimeError" in tool_msgs[0].content  # type name only, no raw message (no secrets)

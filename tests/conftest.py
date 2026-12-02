"""Shared deterministic fixtures for T05 integration tests (no external services).

Per the replan contract: every assertion runs against fakes — a scripted fake
chat model that emits an `auto_retrieve` tool_call then a final answer, and a
stub `auto_retrieve` BaseTool whose payload parses via
`src.retrieval.parse_auto_retrieve`. No real MCPAdapter, no real provider, no
network, no gitignored paths, no secrets.

The real-runtime integration tests are kept separately in
tests/test_graph_live.py and tests/test_sse_live.py (skipif-gated on the
localhost Strata/Qdrant endpoints) so `pytest tests` stays green here.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, Iterator

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool


class ScriptedModel(BaseChatModel):
    """Fake chat model returning queued AIMessages; counts invocations (LLM call count).

    Deterministic: the queued responses encode the model-decided tool loop —
    a tool_call, an optional retry tool_call, then a final answer. `calls` is
    read by tests to assert LLM call count > 1 (R001: llm_call re-enters after
    tool_node).
    """

    responses: list[AIMessage]
    calls: int = 0

    def _llm_type(self) -> str:
        return "scripted-fake"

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


def tool_call_msg(name: str, task: str, call_id: str) -> AIMessage:
    """AIMessage carrying a single tool_call with the auto_retrieve `task` arg."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {"task": task}, "id": call_id}],
    )


# Sample auto_retrieve payloads: valid (parseable into RetrievalResult list),
# and empty (drives the model-decided retry path R009).
KB_PAYLOAD = json.dumps(
    {
        "task": "langgraph tool loop",
        "results": [
            {
                "relevance_score": 0.82,
                "source": "src/graph.py",
                "content": "StateGraph tool loop with conditional edges",
                "project_id": "LangFlow-LangGraph-Demo",
            },
            {
                "relevance_score": 0.61,
                "source": "docs/ARCHITecture.md",
                "content": "Agent architecture notes",
                "project_id": "LangFlow-LangGraph-Demo",
            },
        ],
        "totalResults": 2,
    }
)
EMPTY_PAYLOAD = json.dumps({"task": "missing topic", "results": [], "totalResults": 0})


def make_auto_retrieve_stub(payloads: list[str]) -> tuple[BaseTool, list[str]]:
    """Stub auto_retrieve BaseTool returning scripted payloads in call order.

    Returns (tool, seen_queries). The payload shape matches the real MCP
    auto_retrieve output so `parse_auto_retrieve` validates it (R008).
    """
    seen: list[str] = []

    @tool
    def auto_retrieve(task: str) -> str:
        """Search the project knowledge base for documents matching the query."""
        seen.append(task)
        return payloads[min(len(seen) - 1, len(payloads) - 1)]

    return auto_retrieve, seen


@pytest.fixture()
def scripted_model_factory():
    """Factory building a ScriptedModel from queued AIMessages."""
    return lambda responses: ScriptedModel(responses=responses)


@pytest.fixture()
def auto_retrieve_stub_factory():
    """Factory building a stub auto_retrieve tool over scripted payloads."""
    return make_auto_retrieve_stub


@pytest.fixture()
def kb_payload() -> str:
    return KB_PAYLOAD


@pytest.fixture()
def empty_payload() -> str:
    return EMPTY_PAYLOAD


def fake_server_app(monkeypatch: pytest.MonkeyPatch, tmp_path, model: BaseChatModel, tools: list[BaseTool]):
    """Patch src.server so its lifespan uses the fake model + stub tools.

    server.py resolves the provider via module-global `resolve_model` and loads
    tools via module-global `load_tools`; patching those globals redirects the
    lifespan to deterministic fakes — no network, no MCP subprocess. Fresh
    checkpoint per test (tmp_path), never the repo state.db.
    """
    import src.server as server
    from src.config import load_config

    cfg = load_config()
    cfg.checkpoint.path = str(tmp_path / "sse-state.db")

    monkeypatch.setattr(server, "resolve_model", lambda *a, **k: model)

    @asynccontextmanager
    async def fake_load_tools(*args, **kwargs) -> Iterator[list[BaseTool]]:
        yield tools

    monkeypatch.setattr(server, "load_tools", fake_load_tools)
    monkeypatch.setattr(server, "load_config", lambda *a, **k: cfg)
    return server.app

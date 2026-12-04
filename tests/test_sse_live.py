"""Live SSE tests against the real FastAPI app (T05 + T04 cache-prefix proof).

Module gating: the `live` marker plus GSD_RUN_LIVE_TESTS=1 opt-in, so the
canonical `pytest tests` stays green without external services. Runtime
reachability is checked INSIDE fixtures (Strata health for the prod lane,
OPENROUTER_API_KEY presence for the dev lane), so the OpenRouter :free
multi-turn test does not depend on Strata being reachable.

- Prod lane (T05): named SSE events, invalid body -> 422, Jinja UI.
- Dev lane (T04): multi-turn on one fixed config thread over OpenRouter
  `:free` + real gsd-qdrant MCP. Assembled model views are captured by
  wrapping `src.graph._model_view_messages` (the graph looks it up at call
  time), asserting turn 2's prompt prefix is byte-stable, turn 2 carries the
  compressed (never raw-JSON) persisted ToolMessage, and POST /reset clears
  the thread cleanly. Best-effort grounded citation: if the :free model does
  not cite a source path, the check soft-skips rather than false-fails.
"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

import httpx
import pytest
from langchain_core.messages import ToolMessage

import src.graph as graph_module
import src.server as server
from src.config import load_config
from src.graph import _message_text
from src.retrieval import parse_auto_retrieve

CFG = load_config()
PROD_BASE_URL = CFG.providers["prod"].base_url or "http://localhost:8080/v1"


def _reachable(url: str) -> bool:
    try:
        httpx.get(url, timeout=3.0)
        return True
    except Exception:
        return False


def _live_enabled() -> bool:
    """Opt-in switch: real-runtime tests run only when GSD_RUN_LIVE_TESTS=1."""
    return os.environ.get("GSD_RUN_LIVE_TESTS", "").strip() == "1"


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not _live_enabled(),
        reason="live-runtime tests are opt-in (set GSD_RUN_LIVE_TESTS=1)",
    ),
]


def _strata_reachable() -> bool:
    return _reachable(PROD_BASE_URL.rsplit("/v1", 1)[0] + "/health") or _reachable(
        PROD_BASE_URL + "/models"
    )


@pytest.fixture
def isolated_app(tmp_path, monkeypatch):
    """Prod-profile app with a fresh checkpoint; skips when Strata is unreachable."""
    if not _strata_reachable():
        pytest.skip("Strata prod endpoint not reachable locally")
    monkeypatch.setenv("MODEL_PROFILE", "prod")
    cfg = load_config()
    cfg.checkpoint.path = str(tmp_path / "sse-state.db")
    monkeypatch.setattr(server, "load_config", lambda path=None: cfg)
    yield server.app


@pytest.fixture
def isolated_dev_app(tmp_path, monkeypatch):
    """Dev-profile (:free OpenRouter) app + recorder of assembled model views.

    Skips when OPENROUTER_API_KEY is unset (remote provider, fail-loud rule R010).
    Fresh checkpoint per test; the repo state.db is never touched.
    """
    if not os.environ.get("OPENROUTER_API_KEY"):
        pytest.skip("OPENROUTER_API_KEY not set — dev :free provider unavailable")
    cfg = load_config()
    cfg.checkpoint.path = str(tmp_path / "dev-sse-state.db")
    monkeypatch.setattr(server, "load_config", lambda path=None: cfg)

    views: list[list[Any]] = []
    orig_view = graph_module._model_view_messages

    def recorder(state):
        view = orig_view(state)
        views.append(list(view))
        return view

    monkeypatch.setattr(graph_module, "_model_view_messages", recorder)
    yield server.app, views, cfg


def _serialize(msg: Any) -> tuple[Any, ...]:
    """Byte-identity signature of one assembled message (cache-prefix comparison)."""
    return (
        getattr(msg, "type", ""),
        _message_text(getattr(msg, "content", "")),
        getattr(msg, "tool_calls", None),
    )


async def _collect(client, text: str) -> dict[str, list[dict]]:
    """Drive POST /chat and collect {event: [payloads]} from SSE frames."""
    seen: dict[str, list[dict]] = {"tool_call": [], "observation": [], "final_answer": []}
    event = None
    async with client.stream("POST", "/chat", json={"text": text}) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                payload = json.loads(line.split(":", 1)[1].strip())
                if event in seen:
                    seen[event].append(payload)
    return seen


async def test_chat_streams_named_sse_events(isolated_app):
    """POST /chat streams tool_call / observation / final_answer for a synthetic query."""
    async with isolated_app.router.lifespan_context(isolated_app):
        transport = httpx.ASGITransport(app=isolated_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            seen = await _collect(client, "What does src/server.py expose?")
            assert seen["tool_call"], "no tool_call event"
            assert any(p.get("tool_name") == "auto_retrieve" for p in seen["tool_call"]), (
                [p.get("tool_name") for p in seen["tool_call"]]
            )
            assert seen["observation"], "no observation event"
            assert all(p.get("output") or p.get("error") for p in seen["observation"])
            assert seen["final_answer"], "no final_answer event"
            assert any(p.get("text") for p in seen["final_answer"])


async def test_chat_rejects_invalid_body_with_422(isolated_app):
    """Negative path: non-string body -> 422 JSON-safe, never echoed input value."""
    async with isolated_app.router.lifespan_context(isolated_app):
        transport = httpx.ASGITransport(app=isolated_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            bad = await client.post("/chat", json={"text": 123})
            assert bad.status_code == 422
            body = bad.json()
            assert body.get("error") == "invalid_request"
            assert body.get("fields") == [["body", "text"]]
            assert "123" not in bad.text  # offending value never echoed (R008/no secrets)

            missing = await client.post("/chat", json={})
            assert missing.status_code == 422


async def test_index_serves_jinja_ui(isolated_app):
    async with isolated_app.router.lifespan_context(isolated_app):
        transport = httpx.ASGITransport(app=isolated_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            page = await client.get("/")
            assert page.status_code == 200
            assert "/chat" in page.text


async def test_openrouter_free_multi_turn_cache_prefix_stable(isolated_dev_app):
    """T04 live proof: multi-turn :free over real MCP, stable prefix, compressed context, reset."""
    app, views, cfg = isolated_dev_app
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test", timeout=60.0
        ) as client:
            seen1 = await _collect(client, "What does src/server.py expose?")
            assert seen1["final_answer"] and seen1["final_answer"][-1]["text"]
            if not seen1["tool_call"]:
                pytest.skip(":free model answered turn 1 without calling auto_retrieve")
            sources = {
                d.source_path
                for obs in seen1["observation"]
                if not obs.get("error")
                for d in parse_auto_retrieve(obs["output"])
            }
            if not sources:
                pytest.skip("turn 1 retrieved no parseable source paths")
            assert views, "no assembled model views recorded"
            turn1_last_view = views[-1]

            n1 = len(views)
            seen2 = await _collect(
                client,
                "From the earlier retrieval, which source file is most relevant to the SSE endpoint?",
            )
            assert seen2["final_answer"] and seen2["final_answer"][-1]["text"]
            turn2_first_view = views[n1]

            # Cache-friendly prefix: turn 2 begins with turn 1's final view verbatim.
            assert len(turn2_first_view) > len(turn1_last_view)
            assert [_serialize(m) for m in turn2_first_view[: len(turn1_last_view)]] == [
                _serialize(m) for m in turn1_last_view
            ], "turn-2 prefix diverged — cache would be invalidated"

            # Turn 2 carries turn 1's persisted ToolMessage in compressed form.
            tool_msgs = [m for m in turn2_first_view if isinstance(m, ToolMessage)]
            assert tool_msgs, "turn 2 lost the persisted retrieval context"
            assert all(
                "relevance_score" not in _serialize(m)[1] for m in tool_msgs
            ), "raw JSON payload reached the model view"
            assert any(
                s in _serialize(m)[1] for m in tool_msgs for s in sources
            ), "compressed context missing a retrieved source path"

            answer2 = seen2["final_answer"][-1]["text"]
            if not any(s in answer2 for s in sources):
                pytest.skip(":free model did not cite a retrieved source path (phrasing varies)")

            # POST /reset clears the thread cleanly; turn 3 starts with fresh context only.
            r = await client.post("/reset")
            assert r.status_code == 200
            body = r.json()
            assert body["cleared"] is True
            assert body["thread_id"] == cfg.thread.thread_id
            assert body["checkpoints_removed"] > 0

            conn = sqlite3.connect(cfg.checkpoint.path)
            try:
                assert conn.execute(
                    "SELECT count(*) FROM checkpoints WHERE thread_id = ?",
                    (cfg.thread.thread_id,),
                ).fetchone()[0] == 0
                assert conn.execute(
                    "SELECT count(*) FROM writes WHERE thread_id = ?",
                    (cfg.thread.thread_id,),
                ).fetchone()[0] == 0
            finally:
                conn.close()

            n3 = len(views)
            await _collect(client, "What does src/cli.py do?")
            assert views[n3], "turn 3 recorded no assembled view"
            assert len(views[n3]) == 1, "turn 3 still carries persisted context after reset"
            assert getattr(views[n3][0], "type", "") == "human"
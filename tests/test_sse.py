"""Deterministic SSE smoke test for src/server.py (T05, no external services).

Uses fake_server_app from tests/conftest.py, which patches server.resolve_model
and server.load_tools to deterministic fakes, so the lifespan compiles a graph
over a scripted fake model + stub auto_retrieve — no MCP subprocess, no provider,
no network. httpx.ASGITransport + httpx.AsyncClient drive POST /chat. The lifespan
is entered manually because ASGITransport does not run it.

Assertions (R003 / R008):
- stream contains event names `tool_call`, `observation`, `final_answer`
- payloads are JSON-parseable
- invalid body -> 422 JSON-safe (offending value never echoed)
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import httpx
import pytest
from pydantic import Field

from conftest import ScriptedModel, fake_server_app, make_auto_retrieve_stub, tool_call_msg
from langchain_core.messages import AIMessage


def _sse_stream(client, body):
    """Drive POST /chat and collect {event: [payloads]} from SSE frames."""
    seen: dict[str, list[dict]] = {"tool_call": [], "observation": [], "final_answer": []}
    event = None
    with client.stream("POST", "/chat", json=body) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                payload = json.loads(line.split(":", 1)[1].strip())
                if event in seen:
                    seen[event].append(payload)
    return seen


async def test_chat_streams_named_sse_events(tmp_path, monkeypatch, scripted_model_factory, auto_retrieve_stub_factory, kb_payload):
    model = scripted_model_factory([
        tool_call_msg("auto_retrieve", "server.py", "call-1"),
        AIMessage(content="src/server.py exposes an SSE /chat endpoint."),
    ])
    stub, _seen = auto_retrieve_stub_factory([kb_payload])
    app = fake_server_app(monkeypatch, tmp_path, model, [stub])

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            seen = {}
            event = None
            async with client.stream("POST", "/chat", json={"text": "What does server expose?"}) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers.get("content-type", "")
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        payload = json.loads(line.split(":", 1)[1].strip())
                        seen.setdefault(event, []).append(payload)

    assert "tool_call" in seen and seen["tool_call"], "no tool_call event"
    assert any(p.get("tool_name") == "auto_retrieve" for p in seen["tool_call"])
    assert "observation" in seen and seen["observation"], "no observation event"
    assert all(p.get("output") or p.get("error") for p in seen["observation"])
    assert "final_answer" in seen and seen["final_answer"], "no final_answer event"
    assert any(p.get("text") for p in seen["final_answer"])


async def test_chat_rejects_invalid_body_with_422(tmp_path, monkeypatch, scripted_model_factory, auto_retrieve_stub_factory, kb_payload):
    """Negative path: non-string / missing body -> 422 JSON-safe, offending value never echoed."""
    model = scripted_model_factory([AIMessage(content="unused")])
    stub, _seen = auto_retrieve_stub_factory([kb_payload])
    app = fake_server_app(monkeypatch, tmp_path, model, [stub])

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            bad = await client.post("/chat", json={"text": 123})
            assert bad.status_code == 422
            assert bad.json().get("error") == "invalid_request"
            assert bad.json().get("fields") == [["body", "text"]]
            assert "123" not in bad.text  # offending value never echoed (R008/no secrets)

            missing = await client.post("/chat", json={})
            assert missing.status_code == 422


async def test_index_serves_built_spa(tmp_path, monkeypatch, scripted_model_factory, auto_retrieve_stub_factory, kb_payload):
    """M002-S02 T03 contract: GET / serves the built SPA when dist exists."""
    model = scripted_model_factory([AIMessage(content="unused")])
    stub, _seen = auto_retrieve_stub_factory([kb_payload])
    app = fake_server_app(monkeypatch, tmp_path, model, [stub])

    fake_dist = tmp_path / "dist"
    fake_dist.mkdir()
    (fake_dist / "index.html").write_text(
        '<!doctype html><html><body><div id="root"></div></body></html>',
        encoding="utf-8",
    )
    import src.server as server
    monkeypatch.setattr(server, "DIST_DIR", fake_dist)

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            page = await client.get("/")
            assert page.status_code == 200
            assert 'id="root"' in page.text
            assert "LangGraph RAG Demo" not in page.text  # SPA wins over Jinja


async def test_index_falls_back_to_jinja_ui_when_dist_missing(
    tmp_path, monkeypatch, scripted_model_factory, auto_retrieve_stub_factory, kb_payload
):
    """Negative path: unbuilt SPA -> GET / falls back to the Jinja UI, not 404."""
    model = scripted_model_factory([AIMessage(content="unused")])
    stub, _seen = auto_retrieve_stub_factory([kb_payload])
    app = fake_server_app(monkeypatch, tmp_path, model, [stub])

    import src.server as server
    monkeypatch.setattr(server, "DIST_DIR", tmp_path / "no-dist")

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            page = await client.get("/")
            assert page.status_code == 200
            assert "LangGraph RAG Demo" in page.text
            assert "/chat" in page.text  # Jinja fallback still POSTs to /chat


# --- M002-S01 T04: multi-turn persistence + POST /reset on the fixed thread ---


class RecordingScriptedModel(ScriptedModel):
    """ScriptedModel that also records every assembled model input."""

    recorded: list[Any] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.recorded.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


async def _collect(client, text: str) -> dict[str, list[dict]]:
    """Drive POST /chat and collect {event: [payloads]} from SSE frames (async)."""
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


async def test_multi_turn_accumulates_on_fixed_thread(
    tmp_path, monkeypatch, auto_retrieve_stub_factory, kb_payload
):
    """Two POSTs on one config thread: turn 2 answers grounded on turn 1's context."""
    model = RecordingScriptedModel(
        responses=[
            tool_call_msg("auto_retrieve", "server.py", "call-1"),
            AIMessage(content="Turn 1 cites src/graph.py."),
            AIMessage(content="Turn 2 grounded on src/graph.py from the persisted context."),
        ]
    )
    stub, seen = auto_retrieve_stub_factory([kb_payload])
    app = fake_server_app(monkeypatch, tmp_path, model, [stub])

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            s1 = await _collect(client, "What does server expose?")
            assert s1["tool_call"], "no tool_call on turn 1"
            assert s1["final_answer"][-1]["text"] == "Turn 1 cites src/graph.py."

            s2 = await _collect(client, "Which file implements the tool loop?")
            assert s2["final_answer"][-1]["text"] == (
                "Turn 2 grounded on src/graph.py from the persisted context."
            )
            assert seen == ["server.py"], "turn 2 must reuse persisted context, not re-retrieve"

            # Turn 2's assembled model input carries turn 1's compressed ToolMessage.
            turn2_input = model.recorded[-1]
            tool_msgs = [m for m in turn2_input if getattr(m, "type", "") == "tool"]
            assert tool_msgs, "turn 2 lost the persisted retrieval context"
            assert "src/graph.py" in tool_msgs[0].content
            assert "relevance_score" not in tool_msgs[0].content  # compressed, never raw JSON

    conn = sqlite3.connect(tmp_path / "sse-state.db")
    try:
        rows = conn.execute(
            "SELECT count(*) FROM checkpoints WHERE thread_id = 'groundcall-main'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert rows > 0, "multi-turn history must accumulate on the fixed thread"


async def test_reset_clears_thread_and_chat_starts_fresh(
    tmp_path, monkeypatch, auto_retrieve_stub_factory, kb_payload
):
    """POST /reset deletes the thread rows; the next chat sees no persisted context."""
    model = RecordingScriptedModel(
        responses=[
            tool_call_msg("auto_retrieve", "server.py", "call-1"),
            AIMessage(content="a1"),
            AIMessage(content="fresh answer"),
        ]
    )
    stub, _seen = auto_retrieve_stub_factory([kb_payload])
    app = fake_server_app(monkeypatch, tmp_path, model, [stub])

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await _collect(client, "q1")

            r = await client.post("/reset")
            assert r.status_code == 200
            body = r.json()
            assert body["cleared"] is True
            assert body["thread_id"] == "groundcall-main"
            assert body["checkpoints_removed"] > 0

            conn = sqlite3.connect(tmp_path / "sse-state.db")
            try:
                assert conn.execute(
                    "SELECT count(*) FROM checkpoints WHERE thread_id = 'groundcall-main'"
                ).fetchone()[0] == 0
                assert conn.execute(
                    "SELECT count(*) FROM writes WHERE thread_id = 'groundcall-main'"
                ).fetchone()[0] == 0
            finally:
                conn.close()

            await _collect(client, "q1 again")
            # Fresh thread: the assembled input carries no persisted tool messages.
            assert not any(
                getattr(m, "type", "") == "tool" for m in model.recorded[-1]
            ), "reset left persisted context in the model view"

            # Idempotent semantics: reset on the fresh turn clears it fully too.
            r2 = await client.post("/reset")
            assert r2.status_code == 200
            assert r2.json()["cleared"] is True
            conn = sqlite3.connect(tmp_path / "sse-state.db")
            try:
                assert conn.execute(
                    "SELECT count(*) FROM checkpoints WHERE thread_id = 'groundcall-main'"
                ).fetchone()[0] == 0
            finally:
                conn.close()


async def test_reset_refused_when_reset_mode_never(
    tmp_path, monkeypatch, scripted_model_factory, auto_retrieve_stub_factory, kb_payload
):
    """reset_mode 'never' refuses with a structured 409, thread stays intact."""
    model = scripted_model_factory([AIMessage(content="unused")])
    stub, _seen = auto_retrieve_stub_factory([kb_payload])
    app = fake_server_app(monkeypatch, tmp_path, model, [stub])

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        app.state.cfg.thread.reset_mode = "never"
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.post("/reset")
            assert r.status_code == 409
            assert r.json() == {"error": "reset_not_allowed", "reset_mode": "never"}


async def test_reset_surfaces_structured_error_on_corrupt_checkpoint(
    tmp_path, monkeypatch, scripted_model_factory, auto_retrieve_stub_factory, kb_payload
):
    """Corrupt DB -> structured 500; raw exception text never echoed, file untouched."""
    model = scripted_model_factory([AIMessage(content="unused")])
    stub, _seen = auto_retrieve_stub_factory([kb_payload])
    app = fake_server_app(monkeypatch, tmp_path, model, [stub])

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        broken = tmp_path / "broken.db"
        broken.write_bytes(b"not a sqlite database")
        app.state.cfg.checkpoint.path = str(broken)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.post("/reset")
            assert r.status_code == 500
            assert r.json() == {"error": "reset_failed", "exception": "DatabaseError"}
            assert "not a sqlite database" not in r.text  # raw message never echoed
        # Never half-cleared: the corrupt file is byte-identical.
        assert broken.read_bytes() == b"not a sqlite database"


async def test_reset_without_lifespan_is_structured_error(
    tmp_path, monkeypatch, scripted_model_factory, auto_retrieve_stub_factory, kb_payload
):
    """No lifespan (lifespan failed) -> structured 500, never an unhandled exception."""
    model = scripted_model_factory([AIMessage(content="unused")])
    stub, _seen = auto_retrieve_stub_factory([kb_payload])
    app = fake_server_app(monkeypatch, tmp_path, model, [stub])

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        r = await client.post("/reset")
        assert r.status_code == 500
        assert r.json() == {"error": "graph_not_available"}

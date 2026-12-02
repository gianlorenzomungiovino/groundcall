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

import httpx
import pytest

from conftest import fake_server_app, make_auto_retrieve_stub, tool_call_msg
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


async def test_index_serves_jinja_ui(tmp_path, monkeypatch, scripted_model_factory, auto_retrieve_stub_factory, kb_payload):
    model = scripted_model_factory([AIMessage(content="unused")])
    stub, _seen = auto_retrieve_stub_factory([kb_payload])
    app = fake_server_app(monkeypatch, tmp_path, model, [stub])

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            page = await client.get("/")
            assert page.status_code == 200
            assert "/chat" in page.text

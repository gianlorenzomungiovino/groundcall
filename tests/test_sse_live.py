"""SSE smoke test against the real FastAPI app (T05).

Uses httpx.ASGITransport + httpx.AsyncClient; the app lifespan is entered manually
because ASGITransport does not run it. The stream is asserted for the named events
`tool_call`, `observation`, `final_answer` produced by the real graph (prod Strata
provider + real gsd-qdrant MCP tools), plus negative paths (invalid body -> 422).
"""

from __future__ import annotations

import json
import os

import httpx
import pytest

import src.server as server
from src.config import load_config

CFG = load_config()
PROD_BASE_URL = CFG.providers["prod"].base_url or "http://localhost:8080/v1"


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


@pytest.fixture
def isolated_app(tmp_path, monkeypatch):
    """App with a fresh per-test checkpoint and explicit prod profile.

    SqliteSaver persists thread `"default"`; reusing the repo `state.db` lets a
    previously-answered conversation make the model reply without a fresh tool
    call, so each test gets its own checkpoint file.
    """
    monkeypatch.setenv("MODEL_PROFILE", "prod")
    cfg = load_config()
    cfg.checkpoint.path = str(tmp_path / "sse-state.db")
    monkeypatch.setattr(server, "load_config", lambda path=None: cfg)
    yield server.app


async def test_chat_streams_named_sse_events(isolated_app):
    """POST /chat streams tool_call / observation / final_answer for a synthetic query."""
    async with isolated_app.router.lifespan_context(isolated_app):
        transport = httpx.ASGITransport(app=isolated_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            seen: dict[str, list[dict]] = {"tool_call": [], "observation": [], "final_answer": []}
            async with client.stream(
                "POST", "/chat", json={"text": "What does src/server.py expose?"}
            ) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers.get("content-type", "")
                event = None
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        payload = json.loads(line.split(":", 1)[1].strip())
                        if event in seen:
                            seen[event].append(payload)

            assert seen["tool_call"], "no tool_call event"
            assert any(p.get("tool_name") == "auto_retrieve" for p in seen["tool_call"]), (
                [p.get("tool_name") for p in seen["tool_call"]]
            )
            assert seen["observation"], "no observation event"
            assert all(p.get("output") or p.get("error") for p in seen["observation"])
            assert seen["final_answer"], "no final_answer event"
            assert any(p.get("text") for p in seen["final_answer"])


async def test_chat_rejects_invalid_body_with_422(isolated_app):
    """Negative path: non-string body -> 422 JSON-safe error, never echoed input value."""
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

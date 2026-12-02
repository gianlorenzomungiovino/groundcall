"""Runtime smoke check for T04: POST /chat streams tool_call/observation/final_answer.

Run: MODEL_PROFILE=prod python scripts/verify_sse.py
Uses the app lifespan manually (httpx.ASGITransport does not run it), then asserts
the SSE wire contains the three named event kinds plus a 422 path for invalid body.
"""

from __future__ import annotations

import asyncio
import json
import sys

import httpx

from src.server import app


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1) invalid body -> 422, JSON-safe, no echoed input value
            bad = await client.post("/chat", json={"text": 123})
            assert bad.status_code == 422, f"expected 422, got {bad.status_code}"
            assert bad.json().get("error") == "invalid_request", bad.json()

            # 2) valid body -> SSE frames with the named events
            got_tool = got_obs = got_final = False
            async with client.stream("POST", "/chat", json={
                "text": "What does src/server.py expose?"
            }) as resp:
                assert resp.status_code == 200, resp.status_code
                assert "text/event-stream" in resp.headers.get("content-type", "")
                event = None
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        payload = json.loads(line.split(":", 1)[1].strip())
                        if event == "tool_call":
                            got_tool = payload.get("tool_name") == "auto_retrieve"
                        elif event == "observation":
                            got_obs = bool(payload.get("output") or payload.get("error"))
                        elif event == "final_answer":
                            got_final = bool(payload.get("text"))
            assert got_tool, "no tool_call event with auto_retrieve"
            assert got_obs, "no observation event"
            assert got_final, "no final_answer event"

            # 3) GET / renders the Jinja UI
            page = await client.get("/")
            assert page.status_code == 200
            assert "/chat" in page.text

    print("SSE smoke PASS: tool_call + observation + final_answer, 422 on invalid body, UI served")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

"""FastAPI SSE frontend (R003): POST /chat streams the graph trace as native SSE.

The app lifespan resolves the provider (MODEL_PROFILE, default "dev") and opens
the gsd-qdrant MCP tools once, compiling the tool-loop graph and holding it in
``app.state.graph``. ``POST /chat`` accepts a validated ``{"text": str}`` body
(422 on invalid input) and yields ``ServerSentEvent`` frames named
``tool_call`` / ``observation`` / ``final_answer`` derived from
``graph.run_stream_async`` (v3). Every payload is a JSON-serializable dict, so
the wire is never malformed (R008).

``GET /`` serves the built React Studio SPA (``frontend/dist/index.html``) when
the SPA has been built (``npm run build`` in ``frontend/``); the built assets
under ``frontend/dist/assets`` are mounted via ``StaticFiles`` so the bundle's
absolute ``/assets/...`` URLs resolve in prod without the Vite dev server. When
``dist`` is missing, ``GET /`` falls back to the Jinja UI (templates/index.html)
so the server still works end-to-end before the SPA is built.

Failure handling: provider resolution / MCP tool loading happen in lifespan; if
they fail the server refuses to start rather than serving a half-built graph. A
runtime error mid-stream is surfaced as an ``error`` SSE frame instead of a
raw 500, so the client sees a clean terminal event.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.config import context_budget, load_config, resolve_model
from src.graph import build_graph, clear_thread, run_stream_async
from src.mcp_client import load_tools

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "templates"
DIST_DIR = REPO_ROOT / "frontend" / "dist"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class ChatRequest(BaseModel):
    """Validated chat body. ``text`` must be a non-empty string."""

    text: str


def _sse_payload(trace_event: dict) -> ServerSentEvent:
    """Map a run_stream trace dict to a named, JSON-safe SSE frame."""
    name = trace_event.get("event", "message")
    payload = {k: v for k, v in trace_event.items() if k != "event"}
    return ServerSentEvent(event=name, data=payload)


async def _stream_chat(graph, text: str, thread_id: str) -> AsyncIterator[ServerSentEvent]:
    """Stream trace events; convert unexpected errors into a terminal error frame.

    Never emit malformed data (R008): the error frame is a JSON dict, never the
    raw exception string (which could carry connection details or secrets).
    """
    try:
        async for ev in run_stream_async(text, config={"configurable": {"thread_id": thread_id}}, graph=graph):
            yield _sse_payload(ev)
    except Exception as exc:  # noqa: BLE001 - surfaced as a clean SSE error frame
        yield ServerSentEvent(
            event="error",
            data={"error": type(exc).__name__, "message": "chat stream failed"},
        )


logger = logging.getLogger(__name__)

# Bump when server-side behavior changes in a way that matters for diagnosis:
# /healthz reports it so a stale server process can be ruled out instantly.
SERVER_BUILD = "2026-12-10.abort-fix"


def _file_stamp(path: Path) -> str:
    """Human-readable mtime for the healthz build stamp."""
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return "unknown"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Resolve provider + config once; the MCP session is opened per request.

    The MCP stdio session is anyio-scoped to the task that entered it. uvicorn runs
    the lifespan in its own task and request handlers in a separate task, so a
    session opened here would be used cross-task and fail closed ('Connection
    closed'). Provider resolution stays fail-loud at startup; the session is opened
    inside the request task in ``chat``.
    """
    cfg = load_config()
    app.state.cfg = cfg
    app.state.model = resolve_model(config=cfg)
    src = Path(__file__).parent
    logger.info(
        "server build %s | graph.py mtime %s | mcp_client.py mtime %s",
        SERVER_BUILD,
        _file_stamp(src / "graph.py"),
        _file_stamp(src / "mcp_client.py"),
    )
    yield
    app.state.model = None
    app.state.cfg = None


app = FastAPI(lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """Serve the built Studio SPA when present; Jinja UI as fallback reference.

    The dist check is per-request (not import-time) so a SPA built after the
    server starts is picked up without a restart, and a missing dist degrades to
    the Jinja template instead of 404-ing the root route.
    """
    dist_index = DIST_DIR / "index.html"
    if dist_index.is_file():
        # no-store: the browser must never serve a stale index.html from cache,
        # which is how an old bundle kept getting recalled after rebuilds.
        return FileResponse(dist_index, headers={"Cache-Control": "no-store"})
    return templates.TemplateResponse(request=request, name="index.html", headers={"Cache-Control": "no-store"})


@app.get("/healthz")
async def healthz() -> JSONResponse:
    """Build stamp + source mtimes + env-presence flags (names only, never
    values) so two hosts can be diffed for environment drift that breaks the
    MCP stdio child."""
    src = Path(__file__).parent
    env_flags = {
        name: name in os.environ
        for name in (
            "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "NODE_OPTIONS",
            "PYTHONIOENCODING", "PYTHONUTF8", "PYTHONHOME", "VIRTUAL_ENV",
            "UV_PROJECT_ENVIRONMENT", "LANG", "TERM", "QDRANT_URL",
        )
    }
    return JSONResponse(
        {
            "status": "ok",
            "build": SERVER_BUILD,
            "graph_mtime": _file_stamp(src / "graph.py"),
            "mcp_client_mtime": _file_stamp(src / "mcp_client.py"),
            "env_flags": env_flags,
        }
    )


@app.post("/chat", response_class=EventSourceResponse)
async def chat(request: Request, body: ChatRequest) -> AsyncIterator[ServerSentEvent]:
    """Stream the agent trace for ``body.text`` as named SSE events.

    With ``response_class=EventSourceResponse`` FastAPI treats this endpoint as a
    streaming generator: it yields ``ServerSentEvent`` frames directly (it must
    NOT return an ``EventSourceResponse``). Invalid body input is rejected by
    request validation (422) before this generator ever runs.
    """
    if app.state.model is None:
        # Lifespan failed (bad provider/config): clean terminal error frame.
        yield ServerSentEvent(event="error", data={"error": "graph_not_available"})
        return
    # Open the MCP session inside this request task (anyio-scoped here), closed
    # when the stream ends, so retrieval runs against a live session rather than a
    # cross-task one that fails closed.
    async with load_tools() as tools:
        graph = build_graph(
            app.state.model,
            tools,
            checkpoint_path=app.state.cfg.checkpoint.path,
            retrieval_rounds=app.state.cfg.retrieval.rounds,
            context_max_tokens=context_budget(app.state.cfg),
        )
        # Fixed config thread: multi-turn history accumulates in SqliteSaver
        # across requests (M002-S01), so turn 2 sees turn 1's compressed
        # ToolMessage context. Cleared only via POST /reset (reset_mode semantics).
        async for frame in _stream_chat(graph, body.text, thread_id=app.state.cfg.thread.thread_id):
            yield frame


@app.post("/reset")
async def reset() -> JSONResponse:
    """Clear the fixed conversation thread from SqliteSaver (reset_mode semantics).

    ``reset_mode == "manual"``: the two SQL DELETEs (checkpoints + writes for
    thread_id) commit in ONE transaction via ``src.graph.clear_thread``, so a
    mid-failure rollback leaves the thread fully intact — never half-cleared.
    ``reset_mode == "never"`` refuses with a structured 409. A sqlite failure
    surfaces as a structured 500 (exception type name only, never raw text, so
    connection details/secrets are never echoed — R008).
    """
    cfg = getattr(app.state, "cfg", None)
    if cfg is None:
        return JSONResponse({"error": "graph_not_available"}, status_code=500)
    if cfg.thread.reset_mode != "manual":
        return JSONResponse(
            {"error": "reset_not_allowed", "reset_mode": cfg.thread.reset_mode},
            status_code=409,
        )
    try:
        # sqlite work is sync; run it off the event loop so a slow DELETE can
        # never block other in-flight chat streams.
        removed = await asyncio.to_thread(
            clear_thread, cfg.checkpoint.path, cfg.thread.thread_id
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as a structured error
        return JSONResponse(
            {"error": "reset_failed", "exception": type(exc).__name__},
            status_code=500,
        )
    return JSONResponse(
        {
            "status": "reset",
            "thread_id": cfg.thread.thread_id,
            "cleared": True,
            **removed,
        }
    )


@app.exception_handler(RequestValidationError)
async def _validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Body validation -> 422 with JSON-safe detail (never echoes raw input values).

    FastAPI raises ``RequestValidationError`` (a ``pydantic`` ``ValidationError``
    subclass) *before* the endpoint runs; its built-in handler wins over a handler
    registered for the base ``ValidationError`` and echoes the offending input
    value, so we override the exact subclass to return field locations only.
    """
    return JSONResponse(
        {"error": "invalid_request", "fields": [e["loc"] for e in exc.errors()]},
        status_code=422,
    )


# Prod static SPA serving: mount the built bundle so absolute /assets/... URLs
# referenced by dist/index.html resolve without the Vite dev server. Mounted at
# "/" with html=True AFTER the API routes above, so POST /chat and POST /reset
# (registered earlier) still win route matching; unmatched GETs fall through to
# StaticFiles. Guarded: if dist is absent (SPA not built), no mount — the Jinja
# fallback above keeps the app functional.
if DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="spa")


__all__ = ["app", "ChatRequest"]

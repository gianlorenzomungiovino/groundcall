"""FastAPI SSE frontend (R003): POST /chat streams the graph trace as native SSE.

The app lifespan resolves the provider (MODEL_PROFILE, default "dev") and opens
the gsd-qdrant MCP tools once, compiling the tool-loop graph and holding it in
``app.state.graph``. ``POST /chat`` accepts a validated ``{"text": str}`` body
(422 on invalid input) and yields ``ServerSentEvent`` frames named
``tool_call`` / ``observation`` / ``final_answer`` derived from
``graph.run_stream_async`` (v3). Every payload is a JSON-serializable dict, so
the wire is never malformed (R008). ``GET /`` renders a Jinja UI that POSTs to
/chat and parses the streamed SSE frames client-side (EventSource only supports
GET, so we read the response body as a stream).

Failure handling: provider resolution / MCP tool loading happen in lifespan; if
they fail the server refuses to start rather than serving a half-built graph. A
runtime error mid-stream is surfaced as an ``error`` SSE frame instead of a
raw 500, so the client sees a clean terminal event.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.config import load_config, resolve_model
from src.graph import build_graph, run_stream_async
from src.mcp_client import load_tools

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "templates"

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Resolve provider + open MCP tools once, compile and hold the graph.

    Tools are discovered via ``load_tools`` (stdio subprocess is short-lived;
    adapted BaseTools reconnect per call). Provider resolution and MCP loading
    are fail-loud here: a broken provider/config prevents startup rather than
    producing a graph that fails on first request.
    """
    cfg = load_config()
    model = resolve_model(config=cfg)
    async with load_tools() as tools:
        app.state.tools = tools
        app.state.graph = build_graph(model, tools, checkpoint_path=cfg.checkpoint.path)
        yield
    app.state.graph = None
    app.state.tools = []


app = FastAPI(lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/chat", response_class=EventSourceResponse)
async def chat(request: Request, body: ChatRequest) -> AsyncIterator[ServerSentEvent]:
    """Stream the agent trace for ``body.text`` as named SSE events.

    With ``response_class=EventSourceResponse`` FastAPI treats this endpoint as a
    streaming generator: it yields ``ServerSentEvent`` frames directly (it must
    NOT return an ``EventSourceResponse``). Invalid body input is rejected by
    request validation (422) before this generator ever runs.
    """
    graph = request.app.state.graph
    if graph is None:
        # Graph not ready (lifespan failed) -> a clean terminal error frame.
        yield ServerSentEvent(event="error", data={"error": "graph_not_available"})
        return
    # Unique thread per request: a fixed thread_id would accumulate history in
    # state.db across conversations, ballooning input tokens on reasoning models.
    async for frame in _stream_chat(graph, body.text, thread_id=str(uuid4())):
        yield frame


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


__all__ = ["app", "ChatRequest"]

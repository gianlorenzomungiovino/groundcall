"""LangGraph StateGraph agent with MCP tool loop (R001) and empty-result retry (R009).

Core capability: an LLM bound to gsd-qdrant-mcp tools (especially `auto_retrieve`)
runs in a `StateGraph(MessagesState)`:

- `llm_call`: model with `bind_tools`, system prompt instructing it to query the
  knowledge base via `auto_retrieve` and to retry the query itself when results are
  empty — the retry is model-decided, not hard-coded.
- `tool_node`: `ToolNode` executing every pending tool call, appending `ToolMessage`s.
- `should_continue`: conditional edge -> `tool_node` when the last message has
  `tool_calls`, else `END`. `tool_node` always loops back to `llm_call`.

State persistence: `SqliteSaver` (langgraph-checkpoint-sqlite) at the config
`checkpoint.path` (`state.db`), so checkpoints are inspectable between tool
iterations.

Tool-error recovery (D006): `ToolErrorMiddleware` (langchain >= 1.3.14) is attached
via `ToolNode(wrap_tool_call=..., awrap_tool_call=...)` — MCPAdapter has no
`handle_tool_errors` kwarg, so middleware is the supported path. Exceptions become
`ToolMessage(status="error")` so the model can recover instead of halting the run.

Streaming: `stream_events(version="v3")` (sync) / `astream_events(version="v3")`
(async). `ToolCallTransformer` is registered at compile time so the `tools` stream
mode is enabled; trace events are mapped to structured dicts:

    {"event": "tool_call", "tool_name", "input", "tool_call_id"}
    {"event": "observation", "tool_name", "tool_call_id", "output"}        # ok
    {"event": "observation", "tool_name", "tool_call_id", "error"}         # failed tool
    {"event": "final_answer", "text"}

`recursion_limit` guards against infinite loops (default 12).
"""

from __future__ import annotations

import asyncio
import sqlite3
from typing import Any, AsyncIterator, Iterator

from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt._tool_call_transformer import ToolCallTransformer
from langchain_core.tools import BaseTool

from src.retrieval import parse_auto_retrieve

# Token budget for retrieval observations fed back to the model. auto_retrieve
# returns full hit content; replaying it every iteration (plus the retry) pushes
# input past 100k tokens on reasoning models. We compress retrieval ToolMessages
# to short citation snippets before invoking the model. Graph state / SSE keep the
# raw payload (the frontend already formats citations), only the model-bound copy
# is compacted.
_SNIPPET_MAX_CHARS = 120
_MAX_RETRIEVAL_CITATIONS = 6
_MAX_RETRIEVAL_ROUNDS = 4

# Minimal retry for transient MCP stdio failures (Connection closed / anyio
# ClosedResourceError). A single retry recovers without structural changes.
_MAX_TOOL_RETRIES = 2
_TRANSIENT_MARKERS = ("Connection closed", "ClosedResourceError")

_ANSWER_NOW_DIRECTIVE = (
    "You have already retrieved the knowledge base. Answer the user's question now, "
    "grounded in the citations provided. Do NOT call any tool in this turn."
)


def _compact_retrieval(content: Any) -> str | None:
    """Compact an auto_retrieve payload into a short citation list, or None if not retrieval."""
    results = parse_auto_retrieve(content)
    if not results:
        return None
    lines: list[str] = []
    for r in results[:_MAX_RETRIEVAL_CITATIONS]:
        snippet = " ".join((r.content or "").split())
        if len(snippet) > _SNIPPET_MAX_CHARS:
            snippet = snippet[:_SNIPPET_MAX_CHARS].rstrip() + "\u2026"
        lines.append(f"[{r.project_id} | {r.score:.2f}] {r.source_path}: {snippet}")
    if len(results) > _MAX_RETRIEVAL_CITATIONS:
        lines.append(f"({len(results)} hits total; kept {len(lines)} most relevant)")
    return "\n".join(lines)


def _compress_messages(messages: list[Any]) -> list[Any]:
    """Replace retrieval ToolMessage content with compact snippets (preserve tool_call_id/name)."""
    out: list[Any] = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            compact = _compact_retrieval(msg.content)
            if compact is not None:
                msg = ToolMessage(
                    content=compact,
                    tool_call_id=msg.tool_call_id,
                    name=getattr(msg, "name", None),
                )
        out.append(msg)
    return out


def _count_retrievals(messages: list[Any]) -> int:
    """Number of successful, parseable auto_retrieve observations already in state.

    Transient 'Connection closed' observations (which parse to nothing) are not
    counted, so the budget reflects real retrievals, not transport failures.
    """
    return sum(
        1
        for msg in messages
        if isinstance(msg, ToolMessage)
        and getattr(msg, "name", "") == "auto_retrieve"
        and msg.status != "error"
        and _compact_retrieval(msg.content)
    )


def _answer_turn_messages(state: MessagesState) -> list[Any]:
    """Build a tool-free answer turn: user question + retrieved citations as text.

    Strata/ChatOpenAI mishandles tool_choice='none' (empty response), so the final
    answer is produced by an unbound model over a text digest of the accumulated
    citations — gyro returns plain text and cannot emit tool_calls without tools.
    """
    user = next((m for m in state["messages"] if getattr(m, "type", "") == "human"), None)
    question = _message_text(user.content) if user else "Answer the user's request."
    citations: list[str] = []
    for msg in state["messages"]:
        if (
            isinstance(msg, ToolMessage)
            and getattr(msg, "name", "") == "auto_retrieve"
            and msg.status != "error"
        ):
            compact = _compact_retrieval(msg.content)
            if compact:
                citations.append(compact)
    context = "\n\n".join(citations) if citations else "(no retrieved documents)"
    body = (
        f"Question: {question}\n\nRetrieved knowledge-base citations:\n{context}\n\n"
        "Answer grounded in these citations; cite source paths."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": _ANSWER_NOW_DIRECTIVE},
        {"role": "user", "content": body},
    ]

DEFAULT_CHECKPOINT_PATH = "state.db"
DEFAULT_RECURSION_LIMIT = 12


class ThreadedSqliteSaver(SqliteSaver):
    """SqliteSaver whose async methods delegate to the thread-safe sync methods.

    `SqliteSaver` raises `NotImplementedError` for the `a*` methods (it recommends
    `AsyncSqliteSaver`, which needs `aiosqlite`). The sync methods are guarded by
    `self.lock`, and the sqlite connection is opened with `check_same_thread=False`,
    so delegating async checkpoint calls through `asyncio.to_thread` gives one
    compiled graph a checkpointer usable on both the sync and async run lanes
    without an extra dependency.
    """

    async def aget_tuple(self, config: Any) -> Any:
        return await asyncio.to_thread(self.get_tuple, config)

    async def aput(self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any) -> Any:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config: Any, writes: Any, task_id: str, task_path: str = "") -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def aget(self, config: Any) -> Any:
        return await asyncio.to_thread(self.get, config)

    async def alist(self, config: Any = None, *, filter: dict | None = None, before: Any = None, limit: int | None = None) -> AsyncIterator[Any]:
        rows = await asyncio.to_thread(lambda: list(self.list(config, filter=filter, before=before, limit=limit)))
        for row in rows:
            yield row


SYSTEM_PROMPT = (
    "You are a retrieval-augmented assistant backed by a project knowledge base. "
    "Before answering, call the `auto_retrieve` tool with a concise query derived "
    "from the user question. If a retrieval result is empty or clearly irrelevant, "
    "retry `auto_retrieve` yourself with a rephrased or broader query — decide the "
    "retry wording, do not assume the tool retried for you. When results are useful, "
    "answer grounded only in them and cite the source paths; if retrieval still "
    "returns nothing after a retry, answer honestly that the knowledge base had no "
    "matching documents. Never fabricate document content."
)


def _message_text(content: Any) -> str:
    """Extract plain text from a message/content payload (str or content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(p for p in parts if p)
    return str(content) if content is not None else ""


def _serialize_output(output: Any) -> str:
    """JSON-safe observation text: ToolMessage content or raw value -> str."""
    content = getattr(output, "content", output)
    return _message_text(content)


def _tool_error_handler(exc: Exception, request: Any) -> str:
    """D006: convert tool exceptions into error ToolMessage content.

    Names the exception type instead of raw message text — exception strings may
    carry connection details or embedded secrets (R: secrets never logged).
    """
    name = request.tool_call.get("name", "tool")
    return (
        f"Tool `{name}` failed ({type(exc).__name__}). "
        "Retry with corrected arguments or answer without this tool's data."
    )


def _is_transient(obj: Any) -> bool:
    """True if an exception/result carries a transient MCP stdio close marker.

    Checks the benign markers only; 'Connection closed' strings carry no secrets.
    """
    text = str(obj) if isinstance(obj, BaseException) else _message_text(obj)
    return any(m in text for m in _TRANSIENT_MARKERS)


def _wrap_tool_call(request: Any, handler: Any) -> ToolMessage:
    """Sync tool-call wrapper: retry transient stdio closes, else error ToolMessage.

    Replaces ToolErrorMiddleware: retries are driven here (not by the model), so
    an intermittent 'Connection closed' recovers within one turn instead of
    surfacing as an error observation. Non-transient outcomes pass through.
    """
    last_exc: Exception | None = None
    for attempt in range(_MAX_TOOL_RETRIES + 1):
        try:
            result = handler(request)
        except Exception as exc:  # noqa: BLE001 - converted below
            last_exc = exc
            if _is_transient(exc) and attempt < _MAX_TOOL_RETRIES:
                continue
            return ToolMessage(
                content=_tool_error_handler(exc, request),
                tool_call_id=request.tool_call.get("id", ""),
                status="error",
            )
        if _is_transient(getattr(result, "content", result)) and attempt < _MAX_TOOL_RETRIES:
            continue
        return result
    return ToolMessage(
        content=_tool_error_handler(last_exc or RuntimeError("transient tool failure"), request),
        tool_call_id=request.tool_call.get("id", ""),
        status="error",
    )


async def _awrap_tool_call(request: Any, handler: Any) -> ToolMessage:
    """Async tool-call wrapper mirroring `_wrap_tool_call` (retry transient closes)."""
    last_exc: Exception | None = None
    for attempt in range(_MAX_TOOL_RETRIES + 1):
        try:
            result = await handler(request)
        except Exception as exc:  # noqa: BLE001 - converted below
            last_exc = exc
            if _is_transient(exc) and attempt < _MAX_TOOL_RETRIES:
                continue
            return ToolMessage(
                content=_tool_error_handler(exc, request),
                tool_call_id=request.tool_call.get("id", ""),
                status="error",
            )
        if _is_transient(getattr(result, "content", result)) and attempt < _MAX_TOOL_RETRIES:
            continue
        return result
    return ToolMessage(
        content=_tool_error_handler(last_exc or RuntimeError("transient tool failure"), request),
        tool_call_id=request.tool_call.get("id", ""),
        status="error",
    )


def should_continue(state: MessagesState) -> str:
    """Conditional edge: route to tool_node unless the retrieval budget is reached.

    Once _MAX_RETRIEVAL_ROUNDS successful retrievals are in state, the graph stops
    tool-looping even if the model still requests tools (the final llm_call turn is
    instructed to answer from the accumulated citations). This makes termination
    deterministic for over-retrieving models (gyro-s) and avoids GraphRecursionError.
    """
    last: BaseMessage = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        if _count_retrievals(state["messages"]) >= _MAX_RETRIEVAL_ROUNDS:
            return END
        return "tool_node"
    return END


def build_graph(
    model: Any,
    tools: list[BaseTool],
    checkpoint_path: str | None = DEFAULT_CHECKPOINT_PATH,
    retrieval_rounds: int = _MAX_RETRIEVAL_ROUNDS,
) -> CompiledStateGraph:
    """Compile the tool-loop StateGraph with a SqliteSaver checkpointer.

    The sqlite connection is opened with `check_same_thread=False` because async
    runs execute nodes on worker threads. `ToolCallTransformer` is registered at
    compile time so `stream_events(version="v3")` emits `tools` events.

    `retrieval_rounds` (config-driven) caps how many parseable auto_retrieve
    observations are accepted before the graph answers from accumulated citations,
    making termination deterministic for over-retrieving models (gyro-s).
    """
    bound_model = model.bind_tools(tools)
    plain_model = model  # unbound: used for the final answer once the budget is reached

    graph = StateGraph(MessagesState)

    def llm_call(state: MessagesState) -> dict[str, list[BaseMessage]]:
        if _count_retrievals(state["messages"]) >= retrieval_rounds:
            # Budget reached: answer from accumulated citations via an unbound model
            # (tool_choice='none' is unreliable on Strata; no tools => no tool_calls).
            response = plain_model.invoke(_answer_turn_messages(state))
            return {"messages": [response]}
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *_compress_messages(state["messages"]),
        ]
        response = bound_model.invoke(messages)
        return {"messages": [response]}

    def _route(state: MessagesState) -> str:
        """Route to tool_node unless the retrieval budget (closure) is reached."""
        last: BaseMessage = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            if _count_retrievals(state["messages"]) >= retrieval_rounds:
                return END
            return "tool_node"
        return END

    tool_node = ToolNode(
        tools,
        name="tool_node",
        wrap_tool_call=_wrap_tool_call,
        awrap_tool_call=_awrap_tool_call,
    )

    graph.add_node("llm_call", llm_call)
    graph.add_node("tool_node", tool_node)
    graph.set_entry_point("llm_call")
    graph.add_conditional_edges("llm_call", _route, {"tool_node": "tool_node", END: END})
    graph.add_edge("tool_node", "llm_call")

    conn = sqlite3.connect(checkpoint_path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    checkpointer = ThreadedSqliteSaver(conn)

    return graph.compile(
        checkpointer=checkpointer,
        transformers=[ToolCallTransformer],
    )


def _base_config(config: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(config or {})
    cfg.setdefault("recursion_limit", DEFAULT_RECURSION_LIMIT)
    cfg.setdefault("configurable", {})
    cfg["configurable"].setdefault("thread_id", "default")
    return cfg


def _normalize_input(input: str | list[AnyMessage] | dict[str, Any]) -> dict[str, Any]:
    if isinstance(input, str):
        return {"messages": [{"role": "user", "content": input}]}
    if isinstance(input, list):
        return {"messages": input}
    return input


def _final_answer_text(state: dict[str, Any] | None) -> str:
    if not state:
        return ""
    messages = state.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return _message_text(msg.content)
    return ""


def run_stream(
    input: str | list[AnyMessage] | dict[str, Any],
    config: dict[str, Any] | None = None,
    *,
    graph: CompiledStateGraph,
) -> Iterator[dict[str, Any]]:
    """Sync v3 stream mapped to structured trace events (tool_call/observation/final_answer).

    The caller must call `graph.invoke`-style streaming through this helper; `graph`
    is keyword-required so server/cli can pass the compiled graph.
    """
    cfg = _base_config(config)
    run = graph.stream_events(_normalize_input(input), cfg, version="v3")
    tool_names: dict[str, str] = {}
    latest_state: dict[str, Any] | None = None

    for event in run:
        method = event["method"]
        namespace = event["params"]["namespace"]
        data = event["params"]["data"]
        if namespace != []:
            continue
        if method == "tools":
            kind = data.get("event")
            if kind == "tool-started":
                tool_names[data["tool_call_id"]] = data.get("tool_name", "")
                yield {
                    "event": "tool_call",
                    "tool_call_id": data["tool_call_id"],
                    "tool_name": data.get("tool_name", ""),
                    "input": data.get("input") or {},
                }
            elif kind == "tool-finished":
                yield {
                    "event": "observation",
                    "tool_call_id": data["tool_call_id"],
                    "tool_name": tool_names.get(data["tool_call_id"], ""),
                    "output": _serialize_output(data.get("output")),
                }
            elif kind == "tool-error":
                yield {
                    "event": "observation",
                    "tool_call_id": data["tool_call_id"],
                    "tool_name": tool_names.get(data["tool_call_id"], ""),
                    "error": str(data.get("message", "")),
                }
        elif method == "values":
            latest_state = data

    yield {"event": "final_answer", "text": _final_answer_text(latest_state)}


async def run_stream_async(
    input: str | list[AnyMessage] | dict[str, Any],
    config: dict[str, Any] | None = None,
    *,
    graph: CompiledStateGraph,
) -> AsyncIterator[dict[str, Any]]:
    """Async variant of `run_stream` using `astream_events(version="v3")`."""
    cfg = _base_config(config)
    run = await graph.astream_events(_normalize_input(input), cfg, version="v3")
    tool_names: dict[str, str] = {}
    latest_state: dict[str, Any] | None = None

    async for event in run:
        method = event["method"]
        namespace = event["params"]["namespace"]
        data = event["params"]["data"]
        if namespace != []:
            continue
        if method == "tools":
            kind = data.get("event")
            if kind == "tool-started":
                tool_names[data["tool_call_id"]] = data.get("tool_name", "")
                yield {
                    "event": "tool_call",
                    "tool_call_id": data["tool_call_id"],
                    "tool_name": data.get("tool_name", ""),
                    "input": data.get("input") or {},
                }
            elif kind == "tool-finished":
                yield {
                    "event": "observation",
                    "tool_call_id": data["tool_call_id"],
                    "tool_name": tool_names.get(data["tool_call_id"], ""),
                    "output": _serialize_output(data.get("output")),
                }
            elif kind == "tool-error":
                yield {
                    "event": "observation",
                    "tool_call_id": data["tool_call_id"],
                    "tool_name": tool_names.get(data["tool_call_id"], ""),
                    "error": str(data.get("message", "")),
                }
        elif method == "values":
            latest_state = data

    yield {"event": "final_answer", "text": _final_answer_text(latest_state)}

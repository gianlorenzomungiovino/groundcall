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
import json
import logging
import sqlite3
from typing import Any, AsyncIterator, Iterator

from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt._tool_call_transformer import ToolCallTransformer
from langchain_core.tools import BaseTool

from src.retrieval import compress_auto_retrieve, parse_auto_retrieve

# Deterministic retrieval budget (config-driven via build_graph). Retrieval content
# is fed to the model raw (gsd-qdrant-knowledge already caps chunk content), so the
# agent no longer truncates observations itself. Rounds cap termination for
# over-retrieving reasoning models (gyro-s).
_MAX_RETRIEVAL_ROUNDS = 4

# Retry transient MCP stdio failures (Connection closed / anyio ClosedResourceError).
# 4 retries recover most intermittent closes within one turn (no extra llm_call/pefill).
_MAX_TOOL_RETRIES = 4
_TRANSIENT_MARKERS = ("Connection closed", "ClosedResourceError")

_ANSWER_NOW_DIRECTIVE = (
    "You have already retrieved the knowledge base. Answer the user's question now, "
    "grounded in the citations provided. Do NOT call any tool in this turn."
)


def _count_retrievals(messages: list[Any]) -> int:
    """Number of successful, parseable auto_retrieve observations in the CURRENT turn.

    Counting restarts at the last HumanMessage: the retrieval budget bounds one
    turn's tool loop (termination safety for over-retrieving models) without
    exhausting across a multi-turn conversation — later turns can still run the
    targeted retrievals the user asks for. Cross-turn context growth stays capped
    by the context_max_tokens window drop, not by this counter.

    Transient 'Connection closed' observations (which parse to nothing) are not
    counted, so the budget reflects real retrievals, not transport failures.
    """
    start = 0
    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            start = i + 1
    return sum(
        1
        for msg in messages[start:]
        if isinstance(msg, ToolMessage)
        and getattr(msg, "name", "") == "auto_retrieve"
        and msg.status != "error"
        and parse_auto_retrieve(msg.content)
    )


def _model_view_messages(state: MessagesState) -> list[Any]:
    """Deterministic model-input assembly (M002-S01 T02: cache-friendly prefix).

    Every `auto_retrieve` ToolMessage in the assembled input is replaced with a
    compressed form (`snippet_truncated + source_path + minimal metadata`) built
    via `src.retrieval.compress_auto_retrieve`. Persisted state is NOT mutated:
    SqliteSaver keeps the full raw JSON; compression affects only the assembled
    model view. Error ToolMessages are left untouched (their text is not a
    retrieval payload).

    The transformation is a pure function of each message content, so the same
    message compresses to identical bytes every turn — the assembled prefix
    (system prompt + prior messages) stays byte-stable for provider cache reuse.
    """
    out: list[Any] = []
    for msg in state["messages"]:
        if (
            isinstance(msg, ToolMessage)
            and getattr(msg, "name", "") == "auto_retrieve"
            and msg.status != "error"
        ):
            out.append(
                ToolMessage(
                    content=compress_auto_retrieve(msg.content),
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                    id=msg.id,
                    status=msg.status,
                )
            )
        else:
            out.append(msg)
    return out


def _answer_turn_messages(
    state: MessagesState, *, context_max_tokens: int | None = None
) -> list[Any]:
    """Build a tool-free answer turn: user question + retrieved citations as text.

    Strata/ChatOpenAI mishandles tool_choice='none' (empty response), so the final
    answer is produced by an unbound model over a text digest of the accumulated
    citations — gyro returns plain text and cannot emit tool_calls without tools.

    `context_max_tokens` (T03): when the citation digest exceeds the budget, the
    OLDEST citations are dropped first until the body fits — a deterministic
    slice of the citation list, never a per-turn rewrite of retained text. The
    question itself is never dropped.
    """
    user = next((m for m in state["messages"] if getattr(m, "type", "") == "human"), None)
    question = _message_text(user.content) if user else "Answer the user's request."
    citations: list[str] = []
    for msg in state["messages"]:
        if (
            isinstance(msg, ToolMessage)
            and getattr(msg, "name", "") == "auto_retrieve"
            and msg.status != "error"
            and parse_auto_retrieve(msg.content)
        ):
            # Same deterministic compression as the bound path (T02): the plain
            # model sees the identical compressed prefix, never raw JSON.
            citations.append(compress_auto_retrieve(msg.content))
    if context_max_tokens is not None and citations:
        # Oldest-first drop (T03): keep newest citations; deterministic slice.
        budget = max(context_max_tokens - _estimate_tokens(question) - _CITATION_HEADER_TOKENS, 1)
        total = sum(_estimate_tokens(c) for c in citations)
        start = 0
        while start < len(citations) - 1 and total > budget:
            total -= _estimate_tokens(citations[start])
            start += 1
        citations = citations[start:]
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


def clear_thread(checkpoint_path: str, thread_id: str) -> dict[str, int]:
    """Delete every SqliteSaver row for ``thread_id`` in one transaction.

    SqliteSaver stores ``checkpoints`` and ``writes`` keyed by thread_id. Both
    DELETEs share a single transaction: the commit succeeds only if both
    statements succeed, so a mid-failure rollback leaves the thread fully
    intact — never half-cleared. Missing tables mean nothing was persisted,
    so reset is idempotent (zero rows cleared). Raises ``sqlite3.Error`` on a
    corrupt/unreadable database or a residual checkpoint row after commit.
    """
    conn = sqlite3.connect(checkpoint_path, timeout=10.0)
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "checkpoints" not in tables:
            return {"checkpoints_removed": 0, "writes_removed": 0}
        with conn:  # commits atomically; rolls back on any error inside
            cp_removed = conn.execute(
                "DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,)
            ).rowcount
            wr_removed = 0
            if "writes" in tables:
                wr_removed = conn.execute(
                    "DELETE FROM writes WHERE thread_id = ?", (thread_id,)
                ).rowcount
        remaining = conn.execute(
            "SELECT count(*) FROM checkpoints WHERE thread_id = ?", (thread_id,)
        ).fetchone()[0]
        if remaining:
            raise sqlite3.Error(
                f"thread {thread_id!r} not fully cleared: {remaining} checkpoint rows remain"
            )
        return {"checkpoints_removed": cp_removed, "writes_removed": wr_removed}
    finally:
        conn.close()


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


# --- M002-S01 T03: deterministic token budget + oldest-first window drop ---
#
# Token counting is a deterministic heuristic (chars/4 + fixed per-message
# framing overhead): no tokenizer dependency, and the same message estimates
# the same amount every turn, so the drop cutoff is a pure function of the
# assembled view + budget. When the context fits the budget the drop is a
# no-op (prefix byte-identical turn-to-turn); when it exceeds, the drop
# returns a contiguous suffix — retained messages are never rewritten, so
# each drop yields one new stable prefix until the budget is exceeded again.
_CHARS_PER_TOKEN = 4
_MSG_OVERHEAD_TOKENS = 4
_CITATION_HEADER_TOKENS = 24


def _estimate_tokens(text: Any) -> int:
    """Deterministic ceil(chars/4) token estimate; non-str coerced via _message_text."""
    if not isinstance(text, str):
        text = _message_text(text)
    return max(1, (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


def _message_estimate(msg: Any) -> int:
    """Deterministic estimate for one assembled message (dict or BaseMessage).

    Text content + tool_call args (sort_keys=True keeps the estimate stable
    across repeated assemblies) + fixed chat-template framing overhead.
    """
    if isinstance(msg, dict):
        content = msg.get("content", "")
        calls = msg.get("tool_calls") or []
    else:
        content = getattr(msg, "content", "")
        calls = getattr(msg, "tool_calls", None) or []
    tokens = _estimate_tokens(content) + _MSG_OVERHEAD_TOKENS
    for call in calls:
        args = call.get("args") if isinstance(call, dict) else None
        name = call.get("name", "") if isinstance(call, dict) else ""
        try:
            blob = json.dumps(args, sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            blob = str(args)
        tokens += _estimate_tokens(blob) + _estimate_tokens(str(name))
    return tokens


def _apply_window_drop(view: list[Any], max_tokens: int) -> list[Any]:
    """Oldest-first window drop; fires ONLY when the assembled view exceeds budget.

    Pure function of (view, max_tokens): under budget returns the view unchanged
    (zero drop -> prefix stays identical turn-to-turn); over budget drops whole
    contiguous groups from the oldest end and returns a suffix slice — retained
    messages are never rewritten, so each drop yields one new stable prefix that
    persists until the budget is exceeded again.

    Grouping: an AIMessage carrying `tool_calls` and the ToolMessages answering
    those call ids form ONE group, dropped together — dropping only one side
    would leave an orphan ToolMessage (provider rejects a tool result without
    its assistant tool_call) or an assistant tool_call without its results.

    The last group (which holds the current user question / newest turn) is
    never dropped, even when the budget is smaller than it alone: an empty
    model input is worse than an over-budget one. System prompt is excluded
    from `view` by the caller, so it can never be dropped.
    """
    estimates = [_message_estimate(m) for m in view]
    total = sum(estimates)
    if total <= max_tokens or not view:
        return view

    groups: list[tuple[int, int]] = []
    i = 0
    n = len(view)
    while i < n:
        msg = view[i]
        calls = getattr(msg, "tool_calls", None) or []
        if calls and not isinstance(msg, ToolMessage):
            ids = {c.get("id") for c in calls if isinstance(c, dict)}
            j = i + 1
            while (
                j < n
                and isinstance(view[j], ToolMessage)
                and getattr(view[j], "tool_call_id", None) in ids
            ):
                j += 1
            groups.append((i, j))
            i = j
        else:
            groups.append((i, i + 1))
            i += 1

    idx = 0
    dropped_tokens = 0
    while idx < len(groups) - 1 and total > max_tokens:
        lo, hi = groups[idx]
        removed = sum(estimates[lo:hi])
        dropped_tokens += removed
        total -= removed
        idx += 1
    if idx:
        # Drop events invalidate the provider-cached prefix from the drop point;
        # log them so context.max_tokens can be tuned against evidence.
        _TOOL_LOG.info(
            "window drop: removed %d group(s) (~%d tokens); retained %d messages "
            "as the new stable prefix",
            idx,
            dropped_tokens,
            len(view) - groups[idx][0],
        )
    return view[groups[idx][0]:]


def _serialize_output(output: Any) -> str:
    """JSON-safe observation text: ToolMessage content or raw value -> str."""
    content = getattr(output, "content", output)
    return _message_text(content)


_TOOL_LOG = logging.getLogger(__name__)


def _tool_error_handler(exc: Exception, request: Any) -> str:
    """D006: convert tool exceptions into error ToolMessage content.

    Names the exception type instead of raw message text — exception strings may
    carry connection details or embedded secrets (R: secrets never logged).
    The full type+message goes to the SERVER log only (observability): the
    model/client surface stays type-name-only.
    """
    name = request.tool_call.get("name", "tool")
    _TOOL_LOG.warning(
        "tool %s failed: %s: %s | args=%s",
        name,
        type(exc).__name__,
        exc,
        request.tool_call.get("args"),
    )
    return (
        f"Tool `{name}` failed ({type(exc).__name__}). "
        "Retry with corrected arguments or answer without this tool's data."
    )


def _is_transient(obj: Any) -> bool:
    """True only for exception-shaped transient MCP stdio close markers.

    Result text is never scanned: a successful retrieval legitimately embeds
    the marker strings once the knowledge base indexes files documenting
    these errors, and scanning result content misclassified healthy calls as
    dead sessions (2026-12-11 incident; same bad practice as mcp_client).
    """
    if not isinstance(obj, BaseException):
        return False
    return any(m in str(obj) for m in _TRANSIENT_MARKERS)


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
                _TOOL_LOG.warning(
                    "tool %s transient close, retry %d/%d: %s: %s",
                    request.tool_call.get("name", "tool"),
                    attempt + 1,
                    _MAX_TOOL_RETRIES,
                    type(exc).__name__,
                    exc,
                )
                continue
            return ToolMessage(
                content=_tool_error_handler(exc, request),
                tool_call_id=request.tool_call.get("id", ""),
                status="error",
            )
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
                _TOOL_LOG.warning(
                    "tool %s transient close, retry %d/%d: %s: %s",
                    request.tool_call.get("name", "tool"),
                    attempt + 1,
                    _MAX_TOOL_RETRIES,
                    type(exc).__name__,
                    exc,
                )
                continue
            return ToolMessage(
                content=_tool_error_handler(exc, request),
                tool_call_id=request.tool_call.get("id", ""),
                status="error",
            )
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
    context_max_tokens: int | None = None,
) -> CompiledStateGraph:
    """Compile the tool-loop StateGraph with a SqliteSaver checkpointer.

    The sqlite connection is opened with `check_same_thread=False` because async
    runs execute nodes on worker threads. `ToolCallTransformer` is registered at
    compile time so `stream_events(version="v3")` emits `tools` events.

    `retrieval_rounds` (config-driven) caps how many parseable auto_retrieve
    observations are accepted before the graph answers from accumulated citations,
    making termination deterministic for over-retrieving models (gyro-s).

    `context_max_tokens` (config-driven, M002-S01 T03): budget for the assembled
    model input. When exceeded, `_apply_window_drop` removes the oldest groups
    from the model view (never from persisted state). None = no budget, no drop.
    """
    # parallel_tool_calls=False: the MCP stdio session is not concurrency-safe;
    # parallel tool_calls from the model race it and surface as 'Connection
    # closed' (documented regression fix, re-applied after being lost).
    bound_model = model.bind_tools(tools, parallel_tool_calls=False)
    plain_model = model  # unbound: used for the final answer once the budget is reached

    # System prompt is always retained, so the drop budget covers only the view.
    window_budget = (
        None
        if context_max_tokens is None
        else max(context_max_tokens - _estimate_tokens(SYSTEM_PROMPT) - _MSG_OVERHEAD_TOKENS, 1)
    )

    graph = StateGraph(MessagesState)

    def llm_call(state: MessagesState) -> dict[str, list[BaseMessage]]:
        """llm_call node: system prompt + deterministic model view -> bound model.

        The input is `_model_view_messages(state)` — auto_retrieve ToolMessages
        compressed deterministically (T02), so the prefix stays byte-identical
        turn-to-turn for provider cache reuse. Persisted state (SqliteSaver)
        still carries the full raw JSON.
        """
        if _count_retrievals(state["messages"]) >= retrieval_rounds:
            # Budget reached: answer from accumulated citations via an unbound model
            # (tool_choice='none' is unreliable on Strata; no tools => no tool_calls).
            response = plain_model.invoke(
                _answer_turn_messages(state, context_max_tokens=context_max_tokens)
            )
            return {"messages": [response]}
        view = _model_view_messages(state)
        if window_budget is not None:
            view = _apply_window_drop(view, window_budget)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *view]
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

    try:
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
    finally:
        # Stop/abort closes this generator when the client disconnects: abort()
        # cancels the underlying graph run so its tool-retry loop cannot keep
        # firing against a dead SSE connection. Idempotent on normal completion.
        run.abort()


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

    try:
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
    finally:
        # Stop/abort closes this generator when the client disconnects: abort()
        # cancels the underlying graph run so its tool-retry loop cannot keep
        # firing against a dead SSE connection. Idempotent on normal completion.
        await run.abort()


async def get_graph() -> CompiledStateGraph:
    """Factory for the LangGraph Agent Server / Studio (`langgraph dev`).

    langgraph.json points `graphs` at `src/graph.py:get_graph`; Studio loads this
    callable with no arguments. It resolves the model + MCP tools from config (honouring
    MODEL_PROFILE) and returns a compiled graph, so Studio can run the same tool loop as
    the /chat endpoint. The MCP stdio session lives for the returned graph's lifetime.
    """
    from src.config import load_config, resolve_model
    from src.mcp_client import load_tools

    cfg = load_config()
    model = resolve_model(config=cfg)
    async with load_tools() as tools:
        return build_graph(
            model,
            tools,
            checkpoint_path=cfg.checkpoint.path,
            retrieval_rounds=cfg.retrieval.rounds,
            context_max_tokens=cfg.context.max_tokens,
        )

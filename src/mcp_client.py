"""MCP tools loader: gsd-qdrant-mcp over stdio via `langchain.mcp.MCPAdapter`.

Builds the adapter from the config.json `mcp` block ({command, args, env}) using
a FastMCP `MCPConfig`-shaped dict target {mcpServers: {...}} — stdio transport,
localhost-only (enforced by src.config.MCPConfig env validator).

`load_tools()` enters the adapter context and KEEPS the stdio session open for
the whole yielded lifetime: the adapted BaseTools hold the FastMCP client, and
each call does `async with client:` reentrantly. With no held connection every
call would reconnect on its own (fresh stdio subprocess, shared-client session
slot raced by parallel tool calls) — the intermittent 'Connection closed'
(MCPError CONNECTION_CLOSED) seen under prod-model runs. One persistent session
per request multiplexes all tool calls over a single transport instead.

Env handling (security/observability):
- QDRANT_URL and COLLECTION_NAME come only from config.json (or overrides).
- API keys are never forwarded here; secrets stay in the parent env.
- GSD_QDRANT_VERBOSE ("1") is passed through to the server so its stdio debug
  logs are gated by the parent setting; without it the server stays quiet.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from langchain.mcp import MCPAdapter
from langchain_core.tools import BaseTool, StructuredTool

from src.config import MCPConfig, load_config

SERVER_NAME = "gsd-qdrant"


def install_child_stderr_guard() -> None:
    """Route MCP stdio child stderr away from the parent console (win32).

    Measured on Windows/MINGW conpty: when the parent's stderr is a tty, the
    mcp SDK session dies on the first tool call (MCPError CONNECTION_CLOSED)
    and the child tree leaks alive; the same run succeeds when the child's
    stderr is a file (devnull-equivalent sink). The SDK binds
    ``create_windows_process`` in ``mcp.client.stdio`` and defaults its ``errlog``
    to the parent's sys.stderr, so the child inherits the console handle.
    Patching the module-level reference routes child stderr to DEVNULL instead.
    No-op on non-win32 and idempotent.
    """
    if sys.platform != "win32":
        return
    import subprocess

    import mcp.client.stdio as _stdio

    if getattr(_stdio, "_child_stderr_guard", False):
        return
    if not hasattr(_stdio, "create_windows_process"):
        # SDK drift: no spawn seam to patch. Degrade to no-op, never crash.
        logging.getLogger(__name__).warning(
            "child stderr guard skipped: mcp.client.stdio has no "
            "create_windows_process seam (SDK version drift?)"
        )
        return
    _original = _stdio.create_windows_process

    async def _devnull_wrapper(command, args, env=None, errlog=None, cwd=None):
        return await _original(command, args, env, subprocess.DEVNULL, cwd)

    _stdio.create_windows_process = _devnull_wrapper
    _stdio._child_stderr_guard = True


install_child_stderr_guard()

# gsd-qdrant-mcp writes unconditional debug lines (console.log) to stdout, which is
# its JSON-RPC stdio transport channel. The Python MCP client cannot parse those as
# JSON-RPC and logs "Failed to parse JSONRPC message from server" (benign: the real
# JSON-RPC response lines are delivered separately). Drop only that specific message;
# genuine transport errors (JSONRPCError payloads) remain visible.
_NOISE_PREFIX = "Failed to parse JSONRPC message from server"


def _benign_stdio_noise_filter(record: logging.LogRecord) -> bool:
    return not str(record.getMessage()).startswith(_NOISE_PREFIX)


logging.getLogger("mcp.client.stdio").addFilter(_benign_stdio_noise_filter)


def build_server_spec(cfg: MCPConfig) -> dict[str, object]:
    """Build the FastMCP stdio server spec from the validated config block."""
    env = dict(cfg.env)
    verbose = os.environ.get("GSD_QDRANT_VERBOSE")
    if verbose:
        env["GSD_QDRANT_VERBOSE"] = verbose
    return {"command": cfg.command, "args": list(cfg.args), "env": env}


def build_mcp_config(config_path: str | Path | None = None) -> dict[str, object]:
    """Return the MCPConfig-shaped {mcpServers: {...}} dict from config.json."""
    cfg = load_config(config_path)
    return {"mcpServers": {SERVER_NAME: build_server_spec(cfg.mcp)}}


def build_adapter(
    config_path: str | Path | None = None,
) -> MCPAdapter:
    """Construct an MCPAdapter over the stdio server from config.json."""
    return MCPAdapter(build_mcp_config(config_path))


# Transient stdio-session-close markers (MCPError CONNECTION_CLOSED / anyio).
_TRANSIENT_MARKERS = ("Connection closed", "ClosedResourceError")
# Bounded fresh-session rebuilds per tool call (each rebuild spawns a stdio
# subprocess; the bound keeps a doomed server from turning one call into a storm).
_MAX_SESSION_REBUILDS = 2
# Attempts against a freshly rebuilt session before abandoning it: the rebuilt
# child dies silently (stdin EOF) the moment its scope exits, so every chance
# it has to prove alive must be spent inside that scope.
_ATTEMPTS_PER_FRESH_SESSION = 3
# Process-wide circuit breaker: consecutive rebuild cycles that never produced a
# successful call. Once open, further calls fail fast instead of spawning more
# stdio children against a session that cannot stay alive in this process.
_MAX_CONSECUTIVE_REBUILD_FAILURES = 6
_REBUILD_FAILURES = 0
# Serialize MCP tool calls process-wide: parallel calls that each rebuild a
# stdio child on close would each kick off the child's in-process delta-sync
# (ONNX embeddings) at the same time — an amplification loop that turns one
# dead session into a retry storm. One call in flight keeps the held session
# and its single child process as the only work running.
_TOOL_CALL_LOCK = asyncio.Lock()

# Strong references to win32 stdio child processes. mcp's Windows stdio
# transport assigns each child to a Job Object kept in a weakref-keyed
# registry: when the Process object is garbage-collected the job handle closes
# and JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE silently reaps the whole child tree
# (no stderr, immediate 'Connection closed' on the next call). Keeping the
# references for the child's lifetime blocks that GC-driven kill; the cap
# bounds the list and reaps only children far older than any live session.
_WIN32_CHILD_KEEPALIVE: list[Any] = []
_WIN32_KEEPALIVE_CAP = 8


def _install_win32_process_keepalive() -> None:
    """Wrap mcp.client.stdio.create_windows_process to retain child refs."""
    if sys.platform != "win32":
        return
    try:
        import mcp.client.stdio as _stdio
    except ImportError:  # pragma: no cover - mcp always ships the win32 module
        return
    if getattr(_stdio, "_gsd_keepalive_installed", False):
        return
    orig = _stdio.create_windows_process

    async def _keepalive_create(*a: Any, **k: Any) -> Any:
        proc = await orig(*a, **k)
        _WIN32_CHILD_KEEPALIVE.append(proc)
        del _WIN32_CHILD_KEEPALIVE[:-_WIN32_KEEPALIVE_CAP]
        return proc

    _stdio.create_windows_process = _keepalive_create
    _stdio._gsd_keepalive_installed = True


_install_win32_process_keepalive()


def _note_rebuild_success() -> None:
    """Reset the breaker counter after any successful tool call."""
    global _REBUILD_FAILURES
    _REBUILD_FAILURES = 0


def _note_rebuild_failure() -> None:
    """Count one rebuild cycle that ended without a successful call."""
    global _REBUILD_FAILURES
    _REBUILD_FAILURES += 1


def _result_text(obj: Any) -> str:
    """Flatten a tool result (tuple(content, artifact) | list blocks | exc) to text."""
    if isinstance(obj, BaseException):
        return str(obj)
    if isinstance(obj, tuple):
        obj = obj[0]
    if isinstance(obj, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in obj)
    return str(obj)


def _is_transient(obj: Any) -> bool:
    """True only for exception-shaped transient failures.

    Never applied to tool results: a successful retrieval legitimately embeds
    retrieved source text, which can itself contain the marker strings (the
    indexed codebase documents these very errors), and scanning result text
    misclassified healthy calls as dead sessions (2026-12-11 incident).
    """
    text = _result_text(obj)
    return any(m in text for m in _TRANSIENT_MARKERS)


def _resilient_tool(tool: BaseTool, config_path: str | Path | None) -> BaseTool:
    """Wrap an MCP tool so a dead stdio session self-heals INSIDE the call.

    gsd-qdrant-mcp runs a lazy delta-sync in-process after the first retrieval
    (ONNX embeddings over changed files): it can block the event loop or OOM the
    process, killing the held stdio session mid-request. Retrying against that
    session can never succeed, so on a transient close this wrapper rebuilds a
    FRESH adapter (new subprocess + client) and retries there, bounded.
    """

    # The adapted tool's coroutine returns the raw (content, artifact) tuple;
    # calling it directly keeps that shape for this wrapper coroutine (arun /
    # ainvoke would re-format and drop the artifact).
    orig_call = tool.coroutine

    async def resilient_call(**arguments: Any) -> Any:
        async with _TOOL_CALL_LOCK:
            last: Any = None
            # First attempt against the held session; a live session returns here.
            try:
                result = await orig_call(**arguments)
                _note_rebuild_success()
                return result
            except Exception as exc:  # noqa: BLE001 - classified below
                if not _is_transient(exc):
                    raise
                last = exc
            for _ in range(_MAX_SESSION_REBUILDS):
                if _REBUILD_FAILURES >= _MAX_CONSECUTIVE_REBUILD_FAILURES:
                    raise RuntimeError(
                        "MCP stdio session unusable: circuit breaker open after "
                        "consecutive rebuild failures"
                    ) from last
                logging.getLogger(__name__).warning(
                    "MCP stdio session dead (%s); rebuilding fresh session for %s",
                    str(last)[:80],
                    tool.name,
                )
                async with build_adapter(config_path) as adapter:
                    fresh = {t.name: t for t in await adapter.list_tools()}
                    nxt = fresh.get(tool.name)
                    if nxt is None:
                        raise last
                    # Retry INSIDE the fresh scope: leaving the scope kills the
                    # rebuilt child (stdin EOF, no stderr), so a session that
                    # only ever gets one call can never prove itself alive.
                    for _attempt in range(_ATTEMPTS_PER_FRESH_SESSION):
                        # Backoff between attempts: a fresh child that is still
                        # starting (lazy delta-sync, cold module cache) needs
                        # wall-clock time before its first call can succeed.
                        if _attempt:
                            await asyncio.sleep(1.5 * _attempt)
                        try:
                            result = await nxt.coroutine(**arguments)
                        except Exception as exc:  # noqa: BLE001 - classified below
                            if not _is_transient(exc):
                                raise
                            last = exc
                        else:
                            _note_rebuild_success()
                            return result
                # Scope exited without a success: this rebuild cycle failed.
                _note_rebuild_failure()
            raise last if isinstance(last, BaseException) else RuntimeError(str(last))

    return StructuredTool(
        name=tool.name,
        description=tool.description or "",
        args_schema=tool.args_schema,
        coroutine=resilient_call,
        response_format="content_and_artifact",
        metadata=tool.metadata,
        handle_tool_error=tool.handle_tool_error,
    )


@asynccontextmanager
async def load_tools(
    config_path: str | Path | None = None,
) -> AsyncIterator[list[BaseTool]]:
    """Enter the MCP stdio session, list tools, and hold the session open.

    Yields resilient-wrapped LangChain BaseTools while the adapter context is
    held, so every tool call reenters the SAME live session (FastMCP reentrancy)
    instead of reconnecting per call. The session is released when the context
    exits (request end for the server path), which is also the task that entered
    it — the session must never outlive or cross that task.
    """
    adapter = build_adapter(config_path)
    async with adapter:
        tools = await adapter.list_tools()
        yield [_resilient_tool(t, config_path) for t in tools]


async def list_tool_names(config_path: str | Path | None = None) -> list[str]:
    """Convenience: discover tool names (integration probe)."""
    async with load_tools(config_path) as tools:
        return [tool.name for tool in tools]


__all__ = [
    "SERVER_NAME",
    "build_server_spec",
    "build_mcp_config",
    "build_adapter",
    "load_tools",
    "list_tool_names",
]

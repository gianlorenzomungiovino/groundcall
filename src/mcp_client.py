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

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from langchain.mcp import MCPAdapter
from langchain_core.tools import BaseTool, StructuredTool

from src.config import MCPConfig, load_config

SERVER_NAME = "gsd-qdrant"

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
        last: Any = None
        for _ in range(_MAX_SESSION_REBUILDS + 1):
            try:
                result = await orig_call(**arguments)
                if not _is_transient(result):
                    return result
                last = RuntimeError("transient MCP session close in result")
            except Exception as exc:  # noqa: BLE001 - classified below
                if not _is_transient(exc):
                    raise
                last = exc
            # Rebuild a fresh session and retry against it (the old one is dead).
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
                try:
                    result = await nxt.coroutine(**arguments)
                except Exception as exc:  # noqa: BLE001 - classified below
                    if _is_transient(exc):
                        last = exc
                        continue
                    raise
                if not _is_transient(result):
                    return result
                last = RuntimeError("transient MCP session close in result")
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

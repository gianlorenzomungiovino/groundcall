"""MCP tools loader: gsd-qdrant-mcp over stdio via `langchain.mcp.MCPAdapter`.

Builds the adapter from the config.json `mcp` block ({command, args, env}) using
a FastMCP `MCPConfig`-shaped dict target {mcpServers: {...}} — stdio transport,
localhost-only (enforced by src.config.MCPConfig env validator).

`load_tools()` enters the adapter, lists the tools, and exits the session. The
adapted BaseTools hold the FastMCP client and stay callable after the context
exits (FastMCP reconnects per call), so the graph/server can use them without
keeping the stdio subprocess open for the whole run.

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
from typing import AsyncIterator

from langchain.mcp import MCPAdapter
from langchain_core.tools import BaseTool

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


@asynccontextmanager
async def load_tools(
    config_path: str | Path | None = None,
) -> AsyncIterator[list[BaseTool]]:
    """Enter the MCP stdio session, list tools, then release the session.

    Yields the LangChain BaseTool list. `MCPAdapter.list_tools()` opens and
    closes the adapter context internally, so the stdio subprocess is not kept
    alive beyond the discovery call; yielded tools remain callable after this
    context exits.
    """
    adapter = build_adapter(config_path)
    tools = await adapter.list_tools()
    yield list(tools)


async def list_tool_names(config_path: str | Path | None = None) -> list[str]:
    """Convenience: discover tool names (integration probe)."""
    async with load_tools(config_path) as tools:
        return [tool.name for tool in tools]


__all__ = ["SERVER_NAME", "build_server_spec", "build_mcp_config", "build_adapter", "load_tools", "list_tool_names"]

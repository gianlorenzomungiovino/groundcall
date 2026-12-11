"""MCP loader: offline construction + live stdio integration against gsd-qdrant-mcp.

Live tests are skipped when Qdrant (localhost:6333) is unreachable so the suite
stays runnable in environments without the knowledge server.
"""

import asyncio
import json
import subprocess
import sys

import httpx
import pytest
import mcp.client.stdio as _stdio

from src.config import ConfigError, MCPConfig
from src.mcp_client import (
    build_adapter,
    build_mcp_config,
    build_server_spec,
    install_child_stderr_guard,
    list_tool_names,
)


def cfg_block(**overrides) -> MCPConfig:
    base = {
        "command": "gsd-qdrant-mcp",
        "args": ["--project", "."],
        "env": {"QDRANT_URL": "http://localhost:6333", "COLLECTION_NAME": "gsd_memory"},
    }
    base.update(overrides)
    return MCPConfig(**base)


def test_build_server_spec_shape():
    spec = build_server_spec(cfg_block())
    assert spec["command"] == "gsd-qdrant-mcp"
    assert spec["args"] == ["--project", "."]
    assert spec["env"]["QDRANT_URL"] == "http://localhost:6333"
    assert spec["env"]["COLLECTION_NAME"] == "gsd_memory"


def test_build_server_spec_verbose_passthrough(monkeypatch):
    monkeypatch.setenv("GSD_QDRANT_VERBOSE", "1")
    spec = build_server_spec(cfg_block())
    assert spec["env"]["GSD_QDRANT_VERBOSE"] == "1"


def test_build_server_spec_no_verbose_by_default(monkeypatch):
    monkeypatch.delenv("GSD_QDRANT_VERBOSE", raising=False)
    spec = build_server_spec(cfg_block())
    assert "GSD_QDRANT_VERBOSE" not in spec["env"]


def test_build_mcp_config_from_config_file(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "providers": {"dev": {"provider": "openrouter", "model": "x:free"}},
                "mcp": {"command": "gsd-qdrant-mcp", "args": ["--project", "."],
                        "env": {"QDRANT_URL": "http://127.0.0.1:6333", "COLLECTION_NAME": "gsd_memory"}},
                "checkpoint": {"path": "state.db"},
            }
        ),
        encoding="utf-8",
    )
    mcp_cfg = build_mcp_config(cfg_file)
    assert mcp_cfg == {
        "mcpServers": {
            "gsd-qdrant": {
                "command": "gsd-qdrant-mcp",
                "args": ["--project", "."],
                "env": {"QDRANT_URL": "http://127.0.0.1:6333", "COLLECTION_NAME": "gsd_memory"},
            }
        }
    }


def test_build_mcp_config_rejects_remote_qdrant_url(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "providers": {"dev": {"provider": "openrouter", "model": "x:free"}},
                "mcp": {"command": "gsd-qdrant-mcp", "args": [],
                        "env": {"QDRANT_URL": "http://evil.example:6333"}},
                "checkpoint": {"path": "state.db"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="localhost"):
        build_mcp_config(cfg_file)


def test_build_adapter_constructs_offline(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "providers": {"dev": {"provider": "openrouter", "model": "x:free"}},
                "mcp": {"command": "gsd-qdrant-mcp", "args": ["--project", "."],
                        "env": {"QDRANT_URL": "http://localhost:6333"}},
                "checkpoint": {"path": "state.db"},
            }
        ),
        encoding="utf-8",
    )
    adapter = build_adapter(cfg_file)  # construction only; no subprocess spawned
    assert adapter.client is not None


def _qdrant_reachable() -> bool:
    try:
        return httpx.get("http://localhost:6333/healthz", timeout=2.0).status_code == 200
    except Exception:
        return False


@pytest.mark.skipif(not _qdrant_reachable(), reason="Qdrant not running on localhost:6333")
async def test_live_stdio_load_tools_discovery():
    names = await list_tool_names()
    assert "auto_retrieve" in names
    assert "list_projects" in names


def test_resilient_call_recovers_inside_rebuilt_scope(monkeypatch):
    """A dead held session must self-heal: the rebuilt child gets its attempts
    inside its own scope and a success resets the breaker."""
    import asyncio

    import src.mcp_client as mc

    class FakeOk:
        name = "auto_retrieve"
        description = ""
        args_schema = None
        metadata = None
        handle_tool_error = False

        async def coroutine(self, **kw):
            return ("ok", None)

    class FakeDead:
        name = "auto_retrieve"
        description = ""
        args_schema = None
        metadata = None
        handle_tool_error = False

        async def coroutine(self, **kw):
            raise RuntimeError("Connection closed")

    spawns = 0

    class FakeAdapter:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def list_tools(self):
            nonlocal spawns
            spawns += 1
            return [FakeOk()]

    monkeypatch.setattr(mc, "build_adapter", lambda path=None: FakeAdapter())
    mc._REBUILD_FAILURES = 0
    try:
        wrapped = mc._resilient_tool(FakeDead(), None)
        result = asyncio.run(wrapped.coroutine(task="t"))
        assert result == ("ok", None)
        assert spawns >= 1
        assert mc._REBUILD_FAILURES == 0
    finally:
        mc._REBUILD_FAILURES = 0


def test_result_text_with_transient_marker_is_not_rebuilt(monkeypatch):
    """A healthy retrieval whose payload embeds marker strings (the indexed
    codebase documents these very errors) must NOT trigger session rebuilds.
    Transient detection is exception-only; result text is never scanned."""
    import asyncio

    import src.mcp_client as mc

    payload = "x" * 5000 + "Connection closed" + "y" * 5000

    class FakeOk:
        name = "auto_retrieve"
        description = ""
        args_schema = None
        metadata = None
        handle_tool_error = False

        async def coroutine(self, **kw):
            return ([{"type": "text", "text": payload}], None)

    spawns = 0

    class FakeAdapter:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def list_tools(self):
            nonlocal spawns
            spawns += 1
            return [FakeOk()]

    monkeypatch.setattr(mc, "build_adapter", lambda path=None: FakeAdapter())
    mc._REBUILD_FAILURES = 0
    wrapped = mc._resilient_tool(FakeOk(), None)
    result = asyncio.run(wrapped.coroutine(task="t"))
    assert spawns == 0
    assert result[0][0]["text"] == payload
    assert mc._REBUILD_FAILURES == 0


def test_resilient_call_breaker_opens_after_repeated_failure(monkeypatch):
    """With a session that can never stay alive, calls fail fast once the
    breaker opens instead of spawning children forever."""
    import asyncio

    import src.mcp_client as mc

    class FakeNever:
        name = "auto_retrieve"
        description = ""
        args_schema = None
        metadata = None
        handle_tool_error = False

        async def coroutine(self, **kw):
            raise RuntimeError("Connection closed")

    class FakeAdapter:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def list_tools(self):
            return [FakeNever()]

    monkeypatch.setattr(mc, "build_adapter", lambda path=None: FakeAdapter())
    mc._REBUILD_FAILURES = 0
    try:
        wrapped = mc._resilient_tool(FakeNever(), None)
        opened = False
        for _ in range(mc._MAX_CONSECUTIVE_REBUILD_FAILURES + 2):
            try:
                asyncio.run(wrapped.coroutine(task="t"))
            except RuntimeError as exc:
                if "circuit breaker" in str(exc):
                    opened = True
                    break
        assert opened
        assert mc._REBUILD_FAILURES >= mc._MAX_CONSECUTIVE_REBUILD_FAILURES
    finally:
        mc._REBUILD_FAILURES = 0


def test_win32_process_keepalive_installed():
    """The GC-driven Job-Object kill is blocked by retaining child refs."""
    import sys

    import src.mcp_client  # noqa: F401

    if sys.platform != "win32":
        pytest.skip("win32-only guard")
    import mcp.client.stdio as stdio

    assert getattr(stdio, "_gsd_keepalive_installed", False) is True


def test_child_stderr_guard_noop_off_win32(monkeypatch):
    if sys.platform == "win32":
        pytest.skip("win32 exercises the patch path")
    monkeypatch.delattr(_stdio, "_child_stderr_guard", raising=False)
    install_child_stderr_guard()
    assert not getattr(_stdio, "_child_stderr_guard", False)


def test_child_stderr_guard_routes_devnull_on_win32(monkeypatch):
    if sys.platform != "win32":
        pytest.skip("win32-only patch path")
    recorded: dict = {}

    async def fake_original(command, args, env=None, errlog=None, cwd=None):
        recorded["errlog"] = errlog
        return "process"

    monkeypatch.setattr(_stdio, "create_windows_process", fake_original)
    monkeypatch.setattr(_stdio, "_child_stderr_guard", False, raising=False)
    install_child_stderr_guard()
    assert getattr(_stdio, "_child_stderr_guard", False)
    asyncio.run(_stdio.create_windows_process("cmd", ["arg"], None, sys.stderr, None))
    assert recorded["errlog"] is subprocess.DEVNULL

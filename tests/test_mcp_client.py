"""MCP loader: offline construction + live stdio integration against gsd-qdrant-mcp.

Live tests are skipped when Qdrant (localhost:6333) is unreachable so the suite
stays runnable in environments without the knowledge server.
"""

import json

import httpx
import pytest

from src.config import ConfigError, MCPConfig
from src.mcp_client import build_adapter, build_mcp_config, build_server_spec, list_tool_names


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

"""Negative + positive coverage for config loading and provider resolution."""

import json
import sqlite3

import httpx
import pytest

from conftest import fake_server_app, tool_call_msg
from langchain_core.messages import AIMessage

from src.config import ConfigError, load_config, resolve_model


def write_cfg(tmp_path, raw: str):
    p = tmp_path / "config.json"
    p.write_text(raw, encoding="utf-8")
    return p


GOOD = {
    "providers": {
        "dev": {"provider": "openrouter", "model": "meta-llama/llama-3.2-3b-instruct:free"},
        "prod": {"provider": "openai", "model": "qwen3.8-flash", "base_url": "http://localhost:8080/v1"},
    },
    "mcp": {"command": "gsd-qdrant-mcp", "args": ["--project", "."],
            "env": {"QDRANT_URL": "http://localhost:6333", "COLLECTION_NAME": "gsd_memory"}},
    "checkpoint": {"path": "state.db"},
}


def test_load_config_positive(tmp_path):
    cfg = load_config(write_cfg(tmp_path, json.dumps(GOOD)))
    assert cfg.providers["dev"].provider == "openrouter"
    assert cfg.providers["dev"].model.endswith(":free")
    assert cfg.providers["prod"].base_url == "http://localhost:8080/v1"
    assert cfg.mcp.command == "gsd-qdrant-mcp"
    assert cfg.checkpoint.path == "state.db"


def test_load_config_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.json")


def test_load_config_malformed_json(tmp_path):
    with pytest.raises(ConfigError, match="malformed"):
        load_config(write_cfg(tmp_path, "{not json"))


def test_load_config_invalid_schema(tmp_path):
    bad = dict(GOOD)
    del bad["mcp"]
    with pytest.raises(ConfigError, match="invalid config schema"):
        load_config(write_cfg(tmp_path, json.dumps(bad)))


def test_mcp_rejects_non_localhost_url(tmp_path):
    bad = json.loads(json.dumps(GOOD))
    bad["mcp"]["env"]["QDRANT_URL"] = "http://evil.example:6333"
    with pytest.raises(ConfigError, match="localhost"):
        load_config(write_cfg(tmp_path, json.dumps(bad)))


def test_resolve_model_unknown_profile(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_PROFILE", raising=False)
    cfg = load_config(write_cfg(tmp_path, json.dumps(GOOD)))
    with pytest.raises(ConfigError, match="unknown model profile"):
        resolve_model("staging", config=cfg)


def test_resolve_model_dev_requires_openrouter_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg = load_config(write_cfg(tmp_path, json.dumps(GOOD)))
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        resolve_model("dev", config=cfg)


def test_resolve_model_prod_points_at_strata_localhost(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = load_config(write_cfg(tmp_path, json.dumps(GOOD)))
    model = resolve_model("prod", config=cfg)
    assert model.model_name == "qwen3.8-flash"
    # ChatOpenAI exposes openai client config; must be pointed at Strata localhost.
    assert model.openai_api_base == "http://localhost:8080/v1"


def test_resolve_model_profile_from_env_default(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_PROFILE", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-key")
    cfg = load_config(write_cfg(tmp_path, json.dumps(GOOD)))
    model = resolve_model(config=cfg)  # default profile 'dev' -> openrouter
    assert model.model_name == "meta-llama/llama-3.2-3b-instruct:free"


# --- thread block (M002-S01: fixed persistent thread, reset semantics) ---


def test_thread_block_defaults_when_absent(tmp_path):
    """Absent thread block -> defaults (groundcall-main / manual), no uuid4."""
    cfg = load_config(write_cfg(tmp_path, json.dumps(GOOD)))
    assert cfg.thread.thread_id == "groundcall-main"
    assert cfg.thread.reset_mode == "manual"


def test_thread_block_explicit(tmp_path):
    raw = json.loads(json.dumps(GOOD))
    raw["thread"] = {"thread_id": "my-thread", "reset_mode": "never"}
    cfg = load_config(write_cfg(tmp_path, json.dumps(raw)))
    assert cfg.thread.thread_id == "my-thread"
    assert cfg.thread.reset_mode == "never"


def test_thread_rejects_empty_thread_id(tmp_path):
    raw = json.loads(json.dumps(GOOD))
    raw["thread"] = {"thread_id": "   "}
    with pytest.raises(ConfigError, match="thread.thread_id must be a non-empty"):
        load_config(write_cfg(tmp_path, json.dumps(raw)))


def test_thread_rejects_unknown_reset_mode(tmp_path):
    raw = json.loads(json.dumps(GOOD))
    raw["thread"] = {"thread_id": "t", "reset_mode": "auto"}
    with pytest.raises(ConfigError, match="invalid config schema"):
        load_config(write_cfg(tmp_path, json.dumps(raw)))


async def test_chat_accumulates_history_on_config_thread(tmp_path, monkeypatch, scripted_model_factory, auto_retrieve_stub_factory, kb_payload):
    """/chat uses the config thread_id, not uuid4; history accumulates turn-to-turn.

    Two POST /chat requests on one app write checkpoints under cfg.thread.thread_id
    in SqliteSaver, and turn 2's state contains both user messages (multi-turn
    persistence), proving the thread is fixed rather than per-request.
    """
    model = scripted_model_factory([
        tool_call_msg("auto_retrieve", "server.py", "call-1"),
        AIMessage(content="src/server.py exposes an SSE /chat endpoint."),
        AIMessage(content="The earlier turn cited src/server.py; answer grounded."),
    ])
    stub, _seen = auto_retrieve_stub_factory([kb_payload])
    app = fake_server_app(monkeypatch, tmp_path, model, [stub])

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r1 = await client.post("/chat", json={"text": "What does server expose?"})
            assert r1.status_code == 200
            r2 = await client.post("/chat", json={"text": "And what was cited earlier?"})
            assert r2.status_code == 200

        thread_id = app.state.cfg.thread.thread_id
        conn = sqlite3.connect(str(tmp_path / "sse-state.db"))
        try:
            # Raw SQL confirms a single fixed thread (no uuid4 threads leaked).
            rows = conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
            assert rows == [(thread_id,)], (
                f"expected only the fixed config thread, got {rows}"
            )
            # Deserialized via the checkpointer API (msgpack), not raw SQL.
            from langgraph.checkpoint.sqlite import SqliteSaver

            tup = SqliteSaver(conn).get_tuple(
                {"configurable": {"thread_id": thread_id}}
            )
            assert tup is not None
            messages = tup.checkpoint["channel_values"]["messages"]
            human = [m for m in messages if getattr(m, "type", "") == "human"]
            assert len(human) == 2, "both user turns persisted on one thread"
            # Turn 2's assembled context carries turn 1's compressed ToolMessage.
            assert any(
                getattr(m, "type", "") == "tool" for m in messages
            ), "auto_retrieve observation persisted on the thread"
        finally:
            conn.close()

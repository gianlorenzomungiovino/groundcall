"""Negative + positive coverage for config loading and provider resolution."""

import json

import pytest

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

"""Provider-agnostic context-window reader and cost-cap resolution tests."""

import src.context_window as cw


def test_read_window_selects_configured_model_entry():
    body = {
        "data": [
            {"id": "other-model", "context_length": 8192},
            {"id": "m", "max_model_len": 262144},
        ]
    }
    assert cw.read_window(body, "m") == (262144, "max_model_len")


def test_read_window_falls_back_to_first_entry_without_match():
    body = {"data": [{"id": "only", "context_length": 16384}]}
    assert cw.read_window(body, "missing") == (16384, "context_length")


def test_read_window_reads_nested_limit_context():
    body = {"data": [{"id": "m", "limit": {"context": 128000, "output": 1000}}]}
    assert cw.read_window(body, "m") == (128000, "limit.context")


def test_read_window_scans_nested_props_bodies():
    assert cw.read_window({"a": {"b": {"n_ctx": 8192}}}, "m") == (8192, "n_ctx")


def test_read_window_rejects_implausible_values():
    assert cw.read_window({"data": [{"id": "m", "context_length": True}]}, "m") is None
    assert cw.read_window({"data": [{"id": "m", "context_length": 512}]}, "m") is None
    assert cw.read_window({"data": [{"id": "m", "context_length": "huge"}]}, "m") is None


def test_effective_cap_uses_window_minus_reserve(monkeypatch):
    monkeypatch.setattr(cw, "_budget_cache", {})
    monkeypatch.setattr(cw, "discover_context_window", lambda b, m: (262144, "context_length"))
    assert cw.effective_context_max_tokens("http://x/v1", "m", 32000) == 32000
    assert cw.effective_context_max_tokens("http://x/v1", "m", 12000) == 12000


def test_effective_cap_small_window_beats_ceiling(monkeypatch):
    monkeypatch.setattr(cw, "_budget_cache", {})
    monkeypatch.setattr(cw, "discover_context_window", lambda b, m: (8192, "n_ctx"))
    # window - reserve (4096) = 4096 < ceiling
    assert cw.effective_context_max_tokens("http://x/v1", "m", 32000) == 4096


def test_effective_cap_falls_back_to_ceiling_without_discovery(monkeypatch):
    monkeypatch.setattr(cw, "_budget_cache", {})
    monkeypatch.setattr(cw, "discover_context_window", lambda b, m: None)
    assert cw.effective_context_max_tokens("http://x/v1", "m", 32000) == 32000


def test_effective_cap_memoizes_one_probe_per_key(monkeypatch):
    calls = []

    def fake_discover(base_url, model):
        calls.append((base_url, model))
        return (262144, "context_length")

    monkeypatch.setattr(cw, "_budget_cache", {})
    monkeypatch.setattr(cw, "discover_context_window", fake_discover)
    cw.effective_context_max_tokens("http://x/v1", "m", 32000)
    cw.effective_context_max_tokens("http://x/v1", "m", 32000)
    assert calls == [("http://x/v1", "m")]
"""Provider-agnostic context-window discovery for the retrieval cost cap.

The inference server's context window is external information: read it
best-effort from the de-facto OpenAI-compatible surface (``/v1/models``) and
llama.cpp ``/props`` with a tolerant key reader instead of per-provider
branches. When discovery yields nothing, callers fall back to the configured
cost ceiling (Layer 1) — the cap then only bounds cost, never the window.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any

_LOG = logging.getLogger(__name__)

# Key order tried on every fetched body: de-facto names across vLLM,
# Strata/llama.cpp, OpenRouter, LM Studio, Ollama. First plausible value wins.
_CONTEXT_KEYS = ("context_length", "max_model_len", "max_context_length", "n_ctx", "num_ctx")
_MIN_WINDOW = 1024
_MAX_WINDOW = 4_194_304
_DEFAULT_RESERVE = 4096
_TIMEOUT_SECONDS = 2.5

_budget_cache: dict[tuple[str | None, str, int, int], int] = {}


def _plausible(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    window = int(value)
    if not _MIN_WINDOW <= window <= _MAX_WINDOW:
        return None
    return window


def _first_key(obj: Any, depth: int = 0) -> tuple[int, str] | None:
    """Depth-first scan for the first plausible context-window key."""
    if depth > 6:
        return None
    if isinstance(obj, dict):
        limit = obj.get("limit")
        if isinstance(limit, dict):
            found = _plausible(limit.get("context"))
            if found is not None:
                return found, "limit.context"
        for key in _CONTEXT_KEYS:
            if key in obj:
                found = _plausible(obj[key])
                if found is not None:
                    return found, key
        for value in obj.values():
            found = _first_key(value, depth + 1)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _first_key(value, depth + 1)
            if found is not None:
                return found
    return None


def _select_model_entry(body: Any, model: str) -> Any:
    """Pick the entry matching the configured model id, else the first one."""
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        return body
    for entry in data:
        if isinstance(entry, dict) and entry.get("id") == model:
            return entry
    return data[0] if data else body


def _fetch_json(url: str) -> Any | None:
    try:
        with urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - discovery is best-effort
        _LOG.info("context window probe %s failed: %s", url, exc)
        return None


def read_window(body: Any, model: str) -> tuple[int, str] | None:
    """Pure reader: a fetched body (+ model selection) -> (window, source_key)."""
    return _first_key(_select_model_entry(body, model))


def discover_context_window(base_url: str | None, model: str) -> tuple[int, str] | None:
    """Probe the de-facto surfaces; None when nothing plausible is exposed."""
    if not base_url:
        return None
    base = base_url.rstrip("/")
    # base_url may already carry the /v1 suffix (OpenAI-compatible clients);
    # probe both spellings plus the llama.cpp /props surface.
    for path in ("/v1/models", "/models", "/props"):
        body = _fetch_json(f"{base}{path}")
        if body is None:
            continue
        found = read_window(body, model)
        if found is not None:
            return found
    return None


def effective_context_max_tokens(
    base_url: str | None,
    model: str,
    ceiling: int,
    *,
    reserve: int = _DEFAULT_RESERVE,
) -> int:
    """Cost cap = min(discovered window - reserve, configured ceiling).

    Memoized per (base_url, model, ceiling, reserve): one probe per process.
    The reserve keeps headroom for the completion and tool schemas so the cap
    never cuts the model's output short.
    """
    key = (base_url, model, ceiling, reserve)
    cached = _budget_cache.get(key)
    if cached is not None:
        return cached
    found = discover_context_window(base_url, model)
    if found is None:
        _LOG.warning(
            "context window discovery failed for %s %s; falling back to "
            "configured ceiling %d",
            base_url or "<no base_url>",
            model,
            ceiling,
        )
        cap = ceiling
    else:
        window, source = found
        cap = max(min(window - reserve, ceiling), 1)
        _LOG.info(
            "context window %d (%s); reserve %d; effective cap %d (ceiling %d)",
            window,
            source,
            reserve,
            cap,
            ceiling,
        )
    _budget_cache[key] = cap
    return cap
"""Retrieval result normalization for gsd-qdrant-mcp `auto_retrieve` payloads (R008).

The MCP tool returns a JSON text blob: {"task", "results": [...], "totalResults", ...}.
`langchain.mcp.MCPAdapter` wraps that blob in MCP content blocks
([{"type": "text", "text": "<json>"}]), so this module accepts either shape.
Each hit carries `relevance_score`, `source`, `content` (may be null when the
server omits content), and `project_id`. This module parses the blob into
validated `RetrievalResult` objects and NEVER raises: malformed input yields [],
malformed hits are skipped, so no partial/malformed data is ever emitted.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field, ValidationError


class RetrievalResult(BaseModel):
    """Normalized one retrieval hit from the knowledge base."""

    project_id: str = ""
    score: float
    content: str = ""
    source_path: str = ""


def _coerce_hit(hit: Any) -> RetrievalResult | None:
    """Map one raw hit dict to a RetrievalResult; return None if malformed.

    Mapping per plan (R008): relevance_score -> score, source -> source_path,
    content -> content (null becomes ""), project_id -> project_id.
    An EXPLICIT null relevance_score is an adjacency chunk from the server and
    is KEPT with score 0.0; a MISSING relevance_score key, a non-numeric
    non-null score, or a non-string source is malformed -> skipped. The
    present-key check distinguishes adjacency (server ships the key with a
    null value) from a hit that simply lacks the field.
    """
    if not isinstance(hit, dict):
        return None
    if "relevance_score" not in hit:
        # A hit without the field at all is malformed, not adjacency.
        return None
    score = hit["relevance_score"]
    if score is None:
        # Adjacency chunks ship relevance_score=null and carry the surrounding
        # content the model needs; dropping them (2026-12-11) starved the
        # model view to the tiny 'found' chunks only.
        score = 0.0
    elif isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    source = hit.get("source")
    if not isinstance(source, str):
        return None
    # Server emits content: null when include_content=false; summary is the
    # fallback so the observation still carries useful text.
    content = hit.get("content")
    if content is None:
        content = hit.get("summary")
    if content is not None and not isinstance(content, str):
        return None
    project_id = hit.get("project_id")
    if project_id is not None and not isinstance(project_id, str):
        return None
    try:
        return RetrievalResult(
            project_id=project_id or "",
            score=float(score),
            content=content or "",
            source_path=source,
        )
    except ValidationError:
        return None


def _decode_text(text: str) -> Any | None:
    """json.loads a text blob; None when it is not JSON."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _unwrap(payload: Any) -> Any | None:
    """Normalize MCP content blocks / str / bytes into a decoded JSON object.

    MCPAdapter returns [{"type": "text", "text": "<json blob>"}]. When a list has
    no text blocks it is treated as a bare list of hits (pass-through).
    Returns None when nothing decodes (caller maps that to []).
    """
    if isinstance(payload, bytes):
        try:
            payload = payload.decode("utf-8")
        except (UnicodeDecodeError, ValueError):
            return None
    if isinstance(payload, str):
        return _decode_text(payload)
    if isinstance(payload, dict):
        # A single content block: {"type": "text", "text": "<json>"}.
        if payload.get("type") == "text" and isinstance(payload.get("text"), str):
            return _decode_text(payload["text"])
        return payload
    if isinstance(payload, list):
        texts = [
            item["text"]
            for item in payload
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        ]
        if not texts:
            return payload  # bare list of hits
        for text in texts:
            decoded = _decode_text(text)
            if decoded is not None:
                return decoded
        return None
    return payload


def parse_auto_retrieve(raw: Any) -> list[RetrievalResult]:
    """Parse an auto_retrieve payload into RetrievalResult list.

    Accepts str/bytes JSON text, an already-decoded dict, an MCP content-block
    list ([{"type": "text", "text": ...}]), or a bare list of hits.
    Never raises: malformed JSON, non-JSON, or a payload without a valid
    `results` list returns []. Empty results list returns []. Error payloads
    ({"error": ..., "results": []}) naturally return [] as well.
    """
    if raw is None:
        return []
    payload = _unwrap(raw)
    if payload is None:
        return []
    if isinstance(payload, dict):
        results = payload.get("results")
    elif isinstance(payload, list):
        results = payload
    else:
        return []
    if not isinstance(results, list):
        return []
    out: list[RetrievalResult] = []
    for hit in results:
        mapped = _coerce_hit(hit)
        if mapped is not None:
            out.append(mapped)
    return out


# Compressed model-view constants (M002-S01 T02). The assembled prompt prefix
# must stay byte-stable across turns for provider cache reuse, so the snippet
# cap is a fixed constant — never per-turn randomness. Set to the field maximum
# so full retrieved chunks reach the model (the server already token-caps the
# payload); cross-turn growth stays bounded by the context window drop.
DEFAULT_SNIPPET_CHARS = 4000
COMPRESSED_EMPTY_MARKER = "No retrieval results."
_TRUNCATION_MARKER = "\n…[truncated]"


class SnippetTruncation(BaseModel):
    """Pydantic-validated deterministic truncation parameters.

    ``truncate`` is a pure function of its input text: the same input always
    yields the same output, so a ToolMessage compressed once per assembly
    produces identical bytes every turn (cache-friendly prefix). Output is
    never malformed — non-string inputs coerce to "", truncation slices by
    characters and appends a fixed marker.
    """

    max_chars: int = Field(default=DEFAULT_SNIPPET_CHARS, ge=1, le=4000)

    def truncate(self, text: Any) -> str:
        """Return a deterministic truncated snippet; never raises."""
        if not isinstance(text, str):
            return ""
        if len(text) <= self.max_chars:
            return text
        return text[: self.max_chars] + _TRUNCATION_MARKER


def compress_auto_retrieve(payload: Any, *, truncation: SnippetTruncation | None = None) -> str:
    """Deterministic compressed view of an ``auto_retrieve`` payload.

    Builds from ``parse_auto_retrieve``/``RetrievalResult``: per hit
    ``source_path`` + minimal metadata (project id, score formatted to 3
    decimals) + truncated snippet. This is only the assembled model view — it
    never mutates persisted state (SqliteSaver keeps the full raw JSON).
    Malformed/empty payloads yield the stable empty marker, so the
    transformation can never raise or emit partial garbage.
    """
    t = truncation or SnippetTruncation()
    results = parse_auto_retrieve(payload)
    if not results:
        return COMPRESSED_EMPTY_MARKER
    lines: list[str] = []
    for i, r in enumerate(results, 1):
        # `_coerce_hit` already folds summary into content when content is null.
        snippet = t.truncate(r.content)
        project = r.project_id or "no project"
        lines.append(f"{i}. {r.source_path} (project={project}, score={r.score:.3f})\n{snippet}")
    return "\n".join(lines)


__all__ = [
    "RetrievalResult",
    "parse_auto_retrieve",
    "SnippetTruncation",
    "compress_auto_retrieve",
    "DEFAULT_SNIPPET_CHARS",
    "COMPRESSED_EMPTY_MARKER",
]

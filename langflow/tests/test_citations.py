"""Deterministic tests for CitationFormatter (R002/R008) — no MCP subprocess, no provider.

Covers: structured citation shape, snippet truncation, content→summary fallback (P001),
scope filtering, malformed/empty payload never raising (R008), and Core-components
discovery via lfx DirectoryReader under category 'data'.
"""

from __future__ import annotations

import json
import os

import pytest

from components.data.citation_formatter import SNIPPET_MAX_CHARS, CitationFormatter


def _make_formatter(payload, scope=""):
    """Instantiate the component and set its declared inputs directly (sync method path)."""
    formatter = CitationFormatter()
    formatter.input_value = payload
    formatter.scope = scope
    return formatter


# A representative auto_retrieve blob: one long-content hit (in scope), one
# content:null hit that must fall back to summary (P001), one out-of-scope hit.
BLOB = {
    "task": "q",
    "totalResults": 3,
    "results": [
        {
            "project_id": "Alpha",
            "relevance_score": 0.93,
            "source": "src/alpha.py",
            "content": "A" * (SNIPPET_MAX_CHARS + 50),
        },
        {
            "project_id": "Alpha",
            "relevance_score": 0.41,
            "source": "src/alpha_doc.md",
            "content": None,
            "summary": "documentation summary fallback",
        },
        {
            "project_id": "Beta",
            "relevance_score": 0.55,
            "source": "src/beta.py",
            "content": "beta content",
        },
    ],
}

CITATION_KEYS = {"project", "score", "snippet_truncated", "source_path"}


def test_content_block_list_payload_builds_structured_citations():
    """MCP content-block list [{"type":"text","text":"<json>"}] → structured citations."""
    payload = [{"type": "text", "text": json.dumps(BLOB)}]
    data = _make_formatter(payload, scope="Alpha").format_sources()

    citations = data.data["citations"]
    assert len(citations) == 2, "scope Alpha keeps the two Alpha hits"
    for citation in citations:
        assert CITATION_KEYS <= set(citation), "every citation exposes the four keys"
        assert citation["project"] == "Alpha"
        assert isinstance(citation["score"], float)
        assert isinstance(citation["source_path"], str) and citation["source_path"]
        assert isinstance(citation["snippet_truncated"], str) and citation["snippet_truncated"]


def test_bare_dict_payload_builds_citations():
    data = _make_formatter(BLOB, scope="").format_sources()
    assert len(data.data["citations"]) == 3


def test_snippet_truncated_to_configured_length():
    data = _make_formatter(BLOB, scope="Alpha").format_sources()
    long_hit = next(c for c in data.data["citations"] if c["source_path"] == "src/alpha.py")
    snippet = long_hit["snippet_truncated"]
    # Trimmed to SNIPPET_MAX_CHARS with a trailing ellipsis marker.
    assert len(snippet) <= SNIPPET_MAX_CHARS + 1
    assert snippet.startswith("A" * SNIPPET_MAX_CHARS)
    assert snippet.endswith("…")


def test_content_null_falls_back_to_summary():
    """content:null uses summary text (P001 fallback in src.retrieval)."""
    data = _make_formatter(BLOB, scope="Alpha").format_sources()
    fallback = next(c for c in data.data["citations"] if c["source_path"] == "src/alpha_doc.md")
    assert fallback["snippet_truncated"] == "documentation summary fallback"


def test_scope_filter_discards_out_of_scope_hits():
    data = _make_formatter(BLOB, scope="Alpha").format_sources()
    projects = {c["project"] for c in data.data["citations"]}
    assert "Beta" not in projects
    assert projects == {"Alpha"}


def test_scope_empty_keeps_all_hits():
    data = _make_formatter(BLOB, scope="").format_sources()
    assert {c["project"] for c in data.data["citations"]} == {"Alpha", "Beta"}


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "",
        "not json at all",
        {"results": []},
        json.dumps({"results": []}),
        [{"type": "text", "text": "broken {"}],
        [{"relevance_score": "not-a-number", "source": "x"}],
        [{"source": "x"}],  # missing score
        [{"relevance_score": 0.9}],  # missing source
    ],
)
def test_malformed_and_empty_payload_yields_empty_and_never_raises(payload):
    """R008: malformed/empty payloads produce [] and never raise."""
    data = _make_formatter(payload, scope="").format_sources()
    assert data.data["citations"] == []


def test_joined_text_present_for_citations():
    data = _make_formatter(BLOB, scope="Alpha").format_sources()
    assert isinstance(data.text, str)
    assert "src/alpha.py" in data.text


def test_discovery_registers_under_data_category():
    """lfx DirectoryReader registers CitationFormatter under category 'data' (Core menu)."""
    from lfx.custom.directory_reader.directory_reader import DirectoryReader

    components_path = os.path.abspath("components")
    os.environ["LANGFLOW_COMPONENTS_PATH"] = components_path

    reader = DirectoryReader(components_path)
    files = reader.get_files()
    assert any(
        f.endswith(os.path.join("data", "citation_formatter.py")) for f in files
    ), "component file discovered within MAX_DEPTH under 'data'"

    menu_response = reader.build_component_menu_list(files)
    data_menu = reader.find_menu(menu_response, "data")
    assert data_menu is not None, "category menu 'data' exists"

    names = {c["name"] for c in data_menu["components"]}
    assert "Citation Formatter" in names  # snake_case file → CamelCase UI name
    for comp in data_menu["components"]:
        assert comp["error"] == "", "component loaded without discovery errors"

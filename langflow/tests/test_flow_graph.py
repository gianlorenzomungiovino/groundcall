"""T03 — exported flow JSON (R004) must be schema-valid and loadable by the LangFlow
graph engine, with the custom CitationFormatter node wired and yielding citations (R002).

Everything is deterministic: no provider, no server, no MCP subprocess (L009 pattern).
The real LLM is never executed — we load the graph without instantiating components and
invoke the citation node's own format_sources through its component class.

conftest.py injects the repo root into sys.path (D008 contract), so src.retrieval and
components.data.citation_formatter import inside the isolated LangFlow env.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from components.data.citation_formatter import CitationFormatter

FLOW_PATH = Path(__file__).resolve().parents[1] / "flows" / "rag_citations.json"

# Deterministic node ids (LangFlow convention: {ClassName}-{5char}).
CHAT_INPUT_ID = "ChatInput-a1B2c"
CITATION_ID = "CitationFormatter-fOrM5"
LLM_ID = "LanguageModelComponent-LLM5x"
CHAT_OUTPUT_ID = "ChatOutput-cOOut"

# Stub auto_retrieve blob in the raw MCP shape: relevance_score / source / content.
IN_SCOPE_HIT = {
    "relevance_score": 0.83,
    "source": "src/retrieval.py",
    "content": "def parse_auto_retrieve(raw):\n    ...",
    "project_id": "langflow-rag-poc",
}
OUT_OF_SCOPE_HIT = {
    "relevance_score": 0.5,
    "source": "other/project/file.py",
    "content": "unrelated",
    "project_id": "some-other-project",
}
BLOB = {"task": "q", "results": [IN_SCOPE_HIT, OUT_OF_SCOPE_HIT]}


def _make_formatter(payload, scope=""):
    """Instantiate the node's component class and set declared inputs directly (sync path)."""
    formatter = CitationFormatter()
    formatter.input_value = payload
    formatter.scope = scope
    return formatter


def load_flow() -> dict:
    return json.loads(FLOW_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# (1) Schema / structure checks
# --------------------------------------------------------------------------- #

def test_flow_json_is_valid_json_and_loads():
    """The artifact is real JSON and parses to the expected top-level shape."""
    flow = load_flow()
    assert isinstance(flow, dict)
    assert flow["name"] == "rag_citations"
    assert "description" in flow
    data = flow["data"]
    assert set(["nodes", "edges", "viewport"]).issubset(data.keys())
    assert isinstance(data["nodes"], list)
    assert isinstance(data["edges"], list)


def test_flow_has_expected_nodes():
    flow = load_flow()
    node_ids = {n["id"] for n in flow["data"]["nodes"]}
    assert node_ids == {CHAT_INPUT_ID, CITATION_ID, LLM_ID, CHAT_OUTPUT_ID}

    citation_nodes = [n for n in flow["data"]["nodes"] if n["id"] == CITATION_ID]
    assert len(citation_nodes) == 1
    cdata = citation_nodes[0]["data"]
    # Custom nodes wear the canvas type CustomComponent; the registry key carries the class name.
    assert cdata["type"] == "CustomComponent"
    assert cdata.get("_flow_builder_registry_type") == "CitationFormatter"
    # Node id follows the {ClassName}-{5char} convention.
    assert CITATION_ID.startswith("CitationFormatter-")
    # The embedded component code is present (this is how LangFlow exports custom nodes),
    # so the flow is self-contained and loadable without a server catalog.
    template = cdata["node"]["template"]
    assert template.get("_type") == "Component"
    assert isinstance(template.get("code"), dict)
    assert "class CitationFormatter" in template["code"]["value"]


def test_flow_edges_connect_the_chain():
    flow = load_flow()
    edges = flow["data"]["edges"]
    pairs = {(e["source"], e["target"]) for e in edges}
    assert pairs == {
        (CHAT_INPUT_ID, CITATION_ID),
        (CITATION_ID, LLM_ID),
        (LLM_ID, CHAT_OUTPUT_ID),
    }
    # Handles carry the wired field names (LangFlow encodes handles as JSON strings).
    by_pair = {(e["source"], e["target"]): e for e in edges}
    assert "message" in str(by_pair[(CHAT_INPUT_ID, CITATION_ID)]["sourceHandle"])
    assert "input_value" in str(by_pair[(CHAT_INPUT_ID, CITATION_ID)]["targetHandle"])
    assert "sources" in str(by_pair[(CITATION_ID, LLM_ID)]["sourceHandle"])
    assert "input_value" in str(by_pair[(CITATION_ID, LLM_ID)]["targetHandle"])
    assert "text_output" in str(by_pair[(LLM_ID, CHAT_OUTPUT_ID)]["sourceHandle"])
    assert "input_value" in str(by_pair[(LLM_ID, CHAT_OUTPUT_ID)]["targetHandle"])


def test_malformed_json_raises_readable_error():
    broken = '{"name": "rag_citations", "data": {"nodes": ['
    with pytest.raises(json.JSONDecodeError):
        json.loads(broken)


# --------------------------------------------------------------------------- #
# (2) Graph-engine load
# --------------------------------------------------------------------------- #

def test_graph_engine_loads_flow_and_wires_citation_node():
    """LangFlow's graph engine builds the flow; the CitationFormatter vertex is wired."""
    from lfx.graph.graph.base import Graph

    # instantiate_components=False: vertices are built but components (incl. the LLM)
    # are NOT constructed, so no provider is required and nothing runs.
    graph = Graph.from_payload(load_flow(), instantiate_components=False)

    vertex_ids = {v.id for v in graph.vertices}
    assert vertex_ids == {CHAT_INPUT_ID, CITATION_ID, LLM_ID, CHAT_OUTPUT_ID}

    citation_vertex = graph.get_vertex(CITATION_ID)
    # Custom nodes wear the canvas type CustomComponent; the class name lives in the registry key.
    assert citation_vertex.data["type"] == "CustomComponent"

    # Edges wired exactly ChatInput -> CitationFormatter -> LLM -> ChatOutput.
    edge_pairs = {(e.source_id, e.target_id) for e in graph.edges}
    assert edge_pairs == {
        (CHAT_INPUT_ID, CITATION_ID),
        (CITATION_ID, LLM_ID),
        (LLM_ID, CHAT_OUTPUT_ID),
    }

    # The citation vertex resolves to the real custom component class from the embedded code.
    citation_vertex.instantiate_component()
    assert type(citation_vertex.custom_component).__name__ == "CitationFormatter"


# --------------------------------------------------------------------------- #
# (3) Citation node returns structured citations
# --------------------------------------------------------------------------- #

def test_citation_node_returns_structured_citations():
    data = _make_formatter({"task": "q", "results": [IN_SCOPE_HIT]}, scope="langflow-rag-poc").format_sources()
    citations = data.data["citations"]
    assert len(citations) == 1
    citation = citations[0]
    assert citation["project"] == "langflow-rag-poc"
    assert citation["score"] == pytest.approx(0.83)
    assert citation["source_path"] == "src/retrieval.py"
    assert citation["snippet_truncated"].startswith("def parse_auto_retrieve")


def test_citation_scope_filter_discards_out_of_scope():
    citations = _make_formatter(BLOB, scope="langflow-rag-poc").format_sources().data["citations"]
    assert [c["project"] for c in citations] == ["langflow-rag-poc"]


def test_citation_empty_payload_does_not_raise():
    citations = _make_formatter("not-json", scope="").format_sources().data["citations"]
    assert citations == []

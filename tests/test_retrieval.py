"""Negative + positive coverage for auto_retrieve payload normalization (R008)."""

import json

from src.retrieval import RetrievalResult, parse_auto_retrieve

SAMPLE = {
    "task": "build RAG agent",
    "totalResults": 2,
    "results": [
        {
            "type": "code",
            "project_id": "LangFlow-LangGraph-Demo",
            "source": "src/graph.py",
            "summary": "StateGraph tool loop",
            "content": "def build_graph(...): ...",
            "relevance_score": 0.87,
            "match_type": "semantic",
        },
        {
            "project_id": "Other-Project",
            "source": "docs/notes.md",
            "summary": "context doc summary",
            "content": None,  # include_content=false
            "relevance_score": 0.55,
            "match_type": "project-context",
        },
    ],
}


def test_parse_valid_payload_maps_fields():
    results = parse_auto_retrieve(json.dumps(SAMPLE))
    assert len(results) == 2
    r0, r1 = results
    assert isinstance(r0, RetrievalResult)
    assert r0.project_id == "LangFlow-LangGraph-Demo"
    assert r0.score == 0.87
    assert r0.source_path == "src/graph.py"
    assert r0.content == "def build_graph(...): ..."
    # null content falls back to summary, never None
    assert r1.content == "context doc summary"
    assert r1.source_path == "docs/notes.md"


def test_parse_dict_payload_already_decoded():
    results = parse_auto_retrieve(SAMPLE)
    assert len(results) == 2


def test_parse_bare_list_payload():
    results = parse_auto_retrieve(SAMPLE["results"])
    assert len(results) == 2


def test_parse_empty_results_returns_empty():
    assert parse_auto_retrieve(json.dumps({"task": "q", "results": []})) == []


def test_parse_malformed_json_returns_empty():
    assert parse_auto_retrieve("{not json") == []
    assert parse_auto_retrieve("") == []


def test_parse_error_payload_returns_empty():
    assert parse_auto_retrieve(json.dumps({"error": "qdrant down", "results": []})) == []


def test_parse_none_returns_empty():
    assert parse_auto_retrieve(None) == []


def test_parse_non_json_type_returns_empty():
    assert parse_auto_retrieve(123) == []
    assert parse_auto_retrieve({"no_results_key": True}) == []
    assert parse_auto_retrieve({"results": "not-a-list"}) == []


def test_parse_malformed_hits_are_skipped_not_emitted():
    payload = {
        "results": [
            {"source": "ok.py", "relevance_score": 0.9},          # ok (content "")
            {"relevance_score": 0.9},                             # missing source -> skip
            {"source": "x.py", "relevance_score": "high"},        # non-numeric score -> skip
            {"source": "x.py", "relevance_score": True},          # bool score -> skip
            {"source": 42, "relevance_score": 0.5},               # non-string source -> skip
            "not-a-dict",                                         # skip
            None,                                                # skip
        ]
    }
    results = parse_auto_retrieve(json.dumps(payload))
    assert len(results) == 1
    assert results[0].source_path == "ok.py"
    assert results[0].content == ""


def test_parse_keeps_adjacency_hits_with_null_score():
    """Server adjacency chunks ship relevance_score=null; they must survive
    the parser (score 0.0) so the model view keeps surrounding content."""
    payload = {
        "results": [
            {"source": "found.py", "relevance_score": 0.9, "content": "head"},
            {
                "source": "found.py",
                "relevance_score": None,
                "content": "surrounding context",
                "role": "adjacency",
            },
            {"source": "bad.py", "relevance_score": "high", "content": "x"},
        ]
    }
    results = parse_auto_retrieve(json.dumps(payload))
    assert len(results) == 2
    adj = [r for r in results if r.source_path == "found.py" and r.score == 0.0]
    assert adj and adj[0].content == "surrounding context"


def test_parse_bytes_input():
    raw = json.dumps(SAMPLE).encode("utf-8")
    assert len(parse_auto_retrieve(raw)) == 2


def test_parse_invalid_bytes_returns_empty():
    assert parse_auto_retrieve(b"\xff\xff\xff") == []


def test_parse_mcp_content_block_list():
    """MCPAdapter wraps the payload in [{'type': 'text', 'text': '<json>'}]."""
    blocks = [{"type": "text", "text": json.dumps(SAMPLE)}]
    results = parse_auto_retrieve(blocks)
    assert len(results) == 2
    assert results[0].score == 0.87
    assert results[0].source_path == "src/graph.py"


def test_parse_single_content_block_dict():
    results = parse_auto_retrieve({"type": "text", "text": json.dumps(SAMPLE)})
    assert len(results) == 2


def test_parse_content_blocks_picks_first_valid_blob():
    blocks = [
        {"type": "text", "text": "not json"},
        {"type": "text", "text": json.dumps(SAMPLE)},
    ]
    assert len(parse_auto_retrieve(blocks)) == 2


def test_parse_content_blocks_all_malformed_returns_empty():
    blocks = [
        {"type": "text", "text": "oops"},
        {"type": "text", "text": None},
        {"type": "image", "data": "..."},
    ]
    assert parse_auto_retrieve(blocks) == []


def test_parse_empty_block_list_returns_empty():
    assert parse_auto_retrieve([]) == []


def test_parse_never_raises_on_exotic_input():
    for raw in (object(), 0.0, [], {}, "", b"", "[1, 2", {"results": [None]}, ["x"]):
        assert parse_auto_retrieve(raw) == [] or all(
            isinstance(r, RetrievalResult) for r in parse_auto_retrieve(raw)
        )

"""CitationFormatter custom component (R002): converts gsd-qdrant MCP auto_retrieve
hits into structured citations, filtered by a project scope.

Discovery layout: this file lives exactly two levels under LANGFLOW_COMPONENTS_PATH
(`components/data/citation_formatter.py`), so lfx's DirectoryReader registers it under
the category folder `data` → LangFlow Core components menu (MAX_DEPTH=2).

Parsing is delegated to src.retrieval.parse_auto_retrieve (pydantic/json-only, D008),
imported via PYTHONPATH=<repo root>. Malformed/empty payloads yield [] and never raise
(R008)."""

from __future__ import annotations

from typing import Any

from langflow.custom import Component
from langflow.io import MessageTextInput, Output
from langflow.schema.data import Data

from src.retrieval import parse_auto_retrieve

# Max characters kept per citation snippet.
SNIPPET_MAX_CHARS = 200


class CitationFormatter(Component):
    display_name = "Citation Formatter"
    description = (
        "Turn gsd-qdrant MCP auto_retrieve results into structured citations "
        "(project, score, snippet_truncated, source_path), filtered by project scope."
    )
    icon = "FileText"

    inputs = [
        MessageTextInput(
            name="input_value",
            display_name="Input Value",
            info=(
                "MCP auto_retrieve payload blob: JSON text, an MCP content-block list "
                '[{"type": "text", "text": "<json>"}], or an already-decoded dict/list.'
            ),
            is_list=True,
            tool_mode=True,
        ),
        MessageTextInput(
            name="scope",
            display_name="Scope",
            info="Keep only hits whose project_id matches this project id. Empty keeps all.",
            value="",
        ),
    ]

    outputs = [
        Output(
            display_name="sources",
            name="sources",
            method="format_sources",
            type_=Data,
        ),
    ]

    def _truncate(self, text: str) -> str:
        """Trim content to a snippet, collapsing whitespace and adding an ellipsis."""
        snippet = text.strip()
        if len(snippet) > SNIPPET_MAX_CHARS:
            snippet = snippet[:SNIPPET_MAX_CHARS].rstrip() + "…"
        return snippet

    def format_sources(self) -> Data:
        """Parse the MCP payload into structured citations and wrap them in a Data.

        Never raises: a malformed or empty payload yields an empty citation list.
        """
        raw: Any = self.input_value
        results = parse_auto_retrieve(raw)

        scope = (self.scope or "").strip()
        if scope:
            results = [r for r in results if r.project_id == scope]

        citations = [
            {
                "project": r.project_id,
                "score": r.score,
                "snippet_truncated": self._truncate(r.content),
                "source_path": r.source_path,
            }
            for r in results
        ]

        joined = "\n".join(
            f"[{c['project']} | {c['score']:.2f}] {c['source_path']}: {c['snippet_truncated']}"
            for c in citations
        )

        # JSON/Data requires `data` as a dict; citations live under the "citations" key.
        return Data(text=joined, value=joined, data={"citations": citations})

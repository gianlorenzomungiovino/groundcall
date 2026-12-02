"""Make the repo source package importable inside the isolated LangFlow env.

Mirrors D008's runtime contract: `src.retrieval` is pydantic/json-only and lives at
the repo root, not inside this LangFlow env. Without a PYTHONPATH prefix here,
pytest would not find `src.retrieval`. We insert the repo root (and the LangFlow
project root, so `components.data.citation_formatter` resolves) into sys.path.

The LangFlow env intentionally does NOT depend on the agent env's
langchain>=1.4 MCPAdapter (D007), so parsing is exercised through the pure
retrieval module rather than an MCP subprocess.
"""

from __future__ import annotations

import sys
from pathlib import Path

# langflow/tests/conftest.py -> parents[0]=tests, parents[1]=langflow, parents[2]=repo root
LANGFLOW_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]

for _p in (str(REPO_ROOT), str(LANGFLOW_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

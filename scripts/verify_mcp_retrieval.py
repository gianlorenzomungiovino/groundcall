"""Integration probe for S01-T02: MCP stdio loader + retrieval normalization.

Run: uv run python scripts/verify_mcp_retrieval.py
Exits non-zero when the live MCP call yields no parsed RetrievalResult.
"""
import asyncio
import sys

from src.mcp_client import build_adapter, load_tools
from src.retrieval import RetrievalResult, parse_auto_retrieve


async def main() -> int:
    adapter = build_adapter()
    print("adapter:", type(adapter).__name__, "client:", type(adapter.client).__name__)
    async with load_tools() as tools:
        names = sorted(tool.name for tool in tools)
        print("tools:", names)
        auto = next(tool for tool in tools if tool.name == "auto_retrieve")
        print("auto_retrieve args:", sorted(auto.args))
        raw = await auto.ainvoke({"task": "LangGraph StateGraph tool loop SSE"})
        results = parse_auto_retrieve(raw)
        print("parsed:", len(results))
        if results:
            first = results[0]
            print("first:", first.project_id, first.score, first.source_path)
        print("garbage -> []:", parse_auto_retrieve("{oops"))
        if "auto_retrieve" not in names:
            return 1
        if not results:
            print("no parsed results from live call")
            return 1
        assert all(isinstance(r, RetrievalResult) for r in results)
        return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

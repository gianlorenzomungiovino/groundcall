"""CLI demo trace printer: `make demo "query"` runs the graph and prints the trace.

Resolves the provider via config + MODEL_PROFILE (default "dev"; local
verification sets MODEL_PROFILE=prod to point at Strata). Loads the MCP tools,
compiles the graph, streams the v3 trace, and prints it as
user message -> tool_call -> observation -> final_answer.

Usage: `python -m src.cli "your question"` or `make demo QUERY="..."`.
"""

from __future__ import annotations

import asyncio
import sys

from src.config import context_budget, load_config, resolve_model
from src.graph import build_graph, run_stream_async
from src.mcp_client import load_tools


async def demo(query: str) -> int:
    cfg = load_config()
    model = resolve_model(config=cfg)
    async with load_tools() as tools:
        graph = build_graph(
            model,
            tools,
            checkpoint_path=cfg.checkpoint.path,
            retrieval_rounds=cfg.retrieval.rounds,
            context_max_tokens=context_budget(cfg),
        )

        print(f"[user] {query}")
        got_final = False
        # Fixed config thread (M002-S01): history accumulates across CLI runs
        # on the same thread_id, matching the server's /chat behavior.
        async for ev in run_stream_async(query, config={"configurable": {"thread_id": cfg.thread.thread_id}, "recursion_limit": 4}, graph=graph):
            name = ev.get("event")
            if name == "tool_call":
                print(f"[tool_call] {ev.get('tool_name')} -> {_pretty(ev.get('input'))}")
            elif name == "observation":
                body = ev.get("error") or _pretty(ev.get("output"))
                print(f"[observation] {ev.get('tool_name')}: {body}")
            elif name == "final_answer":
                print(f"[final_answer] {ev.get('text', '')}")
                got_final = True
        return 0 if got_final else 1


def _pretty(value: object) -> str:
    """Compact single-line representation for trace payloads."""
    if isinstance(value, str):
        return value
    import json

    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def main(argv: list[str]) -> int:
    if len(argv) < 2 or not argv[1].strip():
        print("usage: python -m src.cli \"your question\"", file=sys.stderr)
        return 2
    # Windows consoles default to cp1252; retrieved content can contain Unicode
    # arrows, so force UTF-8 (errors="replace") to avoid UnicodeEncodeError.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    return asyncio.run(demo(argv[1]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

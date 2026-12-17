# Groundcall

A local RAG agent + trace console that complements [gsd-qdrant-knowledge](https://www.npmjs.com/package/gsd-qdrant-knowledge): a LangGraph tool loop grounded in the Qdrant-backed project index, a FastAPI SSE streaming API, a full React frontend that renders the run trace frame by frame, and a LangFlow custom component that turns raw MCP retrieval hits into structured citations.

**Scope: local-first, single-user.** No auth, no multi-tenancy — it runs on your machine against your local Qdrant instance and your API keys. That is a deliberate design choice, not an oversight: it keeps the security surface small and the setup to one `./setup.sh`.

## Overview

The project exercises four primitives together over a shared Qdrant-backed knowledge base:

- **LangGraph `StateGraph`** running a `llm_call ↔ tool_node ↔ END` loop with conditional edges and SqliteSaver checkpoint persistence.
- **MCP over stdio** via `langchain.mcp.MCPAdapter` pointing at the `gsd-qdrant-mcp` server (`auto_retrieve` / `list_projects`).
- **FastAPI** exposing `POST /chat` as native SSE plus `POST /reset` for thread wipe, streaming the graph trace frame-by-frame and serving the React SPA bundle at `/`.
- **LangFlow** loading a custom `CitationFormatter` component (discovered under the `data` category) and a self-contained flow JSON.

The model layer is profile-switchable (OpenRouter `:free` for development, a local OpenAI-compatible endpoint for production) with no automatic switching.

## Architecture

### LangGraph tool loop

![Groundcall architecture — React 18 + TypeScript over FastAPI + LangGraph, speaking MCP stdio to gsd-qdrant-knowledge, with LangFlow as an additional integration](docs/banner.png)

```
              ┌─────────────┐
   entry ───► │  llm_call   │  model bound with bind_tools + system prompt
              └──────┬──────┘
                     │ should_continue (conditional edge)
              ┌──────┴──────┐
              │ tool_calls? │
              └─┬─────────┬─┘
           yes──┘         └──no
                │         │
                ▼         ▼
          ┌───────────┐   END
          │ tool_node │   tool_calls executed, ToolMessage appended
          └───────────┘   always returns to llm_call (loop)
```

- `llm_call` invokes the bound model with a system prompt that instructs it to call `auto_retrieve` and, when results are empty or clearly irrelevant, **rephrase and retry itself** — the retry is model-decided, not hard-coded.
- `tool_node` (`ToolNode`) executes every pending `tool_calls`, appending `ToolMessage`s and always returning to `llm_call`.
- `should_continue` routes to `tool_node` while the last message carries tool calls, otherwise to `END`.
- `recursion_limit` (default 12) guards against runaway loops.
- `ToolErrorMiddleware` is attached via `wrap_tool_call` / `awrap_tool_call`: MCPAdapter has no `handle_tool_errors` hook, so exceptions become `ToolMessage(status="error")` content that names the exception type instead of the raw message, letting the model recover rather than halting the run.

### State persistence

`SqliteSaver` (`langgraph-checkpoint-sqlite`) at the configured `checkpoint.path` (`state.db`). The sync connection is opened with `check_same_thread=False` and WAL journaling; `ThreadedSqliteSaver` delegates the async `a*` checkpoint methods through `asyncio.to_thread`, giving one compiled graph a checkpointer usable on both the sync and async run lanes without adding `aiosqlite`.

### Streaming trace

`stream_events(version="v3")` (sync) / `astream_events(version="v3")` (async), with `ToolCallTransformer` registered at compile time so the `tools` stream mode is active. Events are mapped to structured dicts:

| Event          | Payload                                                                   |
| -------------- | ------------------------------------------------------------------------- |
| `tool_call`    | `{tool_name, input, tool_call_id}`                                        |
| `observation`  | `{tool_name, tool_call_id, output}` (ok) or `{... , error}` (failed tool) |
| `final_answer` | `{text}`                                                                  |

### FastAPI SSE frontend

`POST /chat` accepts a validated `{"text": str}` body and yields named `ServerSentEvent` frames (`tool_call`, `observation`, `final_answer`) derived from `run_stream_async`. Every payload is a JSON-serializable dict, so the wire is never malformed. A mid-stream runtime failure is surfaced as a terminal `error` frame rather than a raw 500. `POST /reset` deletes the checkpoint thread so the next run starts clean.

The UI is a React 18 + Vite SPA (package `groundcall-agent`): `npm run build` emits the bundle that FastAPI serves at `/` (per-request `dist` check, so a rebuild is picked up without restart); when `dist` is missing it degrades to the Jinja `templates/index.html` fallback. During development, `cd frontend && npm run dev` serves Vite on `:5173` with a proxy forwarding `/chat` and `/reset` to the FastAPI app on `:8000`.

Provider resolution happens in the app lifespan and fails loud: a broken provider or config refuses startup instead of serving a half-built graph. The MCP session is opened inside the request task (`load_tools` keeps the adapter context alive across the yielded tools) so every tool call reuses one persistent stdio session.

### LangFlow component

`CitationFormatter` lives exactly two levels under `LANGFLOW_COMPONENTS_PATH` (`components/data/citation_formatter.py`), so `lfx`'s `DirectoryReader` registers it under the category folder `data` → the LangFlow Core components menu. Parsing is delegated to `src.retrieval.parse_auto_retrieve` (imported via `PYTHONPATH=<repo root>`); malformed or empty payloads yield `[]` and never raise.

## Quick setup

From a clean clone:

```bash
./setup.sh
```

`setup.sh` is idempotent (`set -euo pipefail`) and provisions:

1. **Docker Qdrant** — stops any existing `groundcall-qdrant` container and runs a fresh one on `6333`.
2. **gsd-qdrant-knowledge** — `npm install -g gsd-qdrant-knowledge@latest`, providing the `gsd-qdrant-mcp` stdio binary referenced by `config.json`.
3. **Main Python env** — `uv sync` (LangGraph + FastAPI).
4. **LangFlow isolated env** — `cd langflow && uv sync` (`langflow-base==1.13.5`, `lfx`, deterministic test deps). For the UI add the extra: `cd langflow && uv sync --extra ui`.
5. **`.env`** — copied from `.env.example` if missing; no credential values are written by the script.

Manual equivalent:

```bash
docker run -d --rm --name groundcall-qdrant -p 6333:6333 qdrant/qdrant:latest
npm install -g gsd-qdrant-knowledge@latest
uv sync
cd langflow && uv sync
cd frontend && npm install
cp .env.example .env   # then set OPENROUTER_API_KEY
```

## Running

```bash
make ask "How does the graph tool loop work?"   # CLI trace printer (honors MODEL_PROFILE, default dev)
make serve-agent                                  # FastAPI SSE app on :8000 (serves frontend/dist if built)
cd frontend && npm run dev                        # Vite dev server on :5173 proxying to :8000
cd frontend && npm run build                      # SPA bundle served by FastAPI at /
make serve-langflow                               # LangFlow UI on :7860 (requires the langflow `ui` extra)
```

The LangFlow server discovers custom components via `LANGFLOW_COMPONENTS_PATH=components PYTHONPATH=..`, which lets `CitationFormatter` import the main `src` package.

## Provider switch

`config.json` defines two profiles; the selection is **explicit** (`MODEL_PROFILE` env var, default `dev`) — there is no auto-switch:

- **dev** — `provider: openrouter`, `nvidia/nemotron-3.5-lightning:free`, key `OPENROUTER_API_KEY`. Obtain a key from the OpenRouter dashboard (`https://openrouter.ai/settings/keys`). A remote provider fails loud when the key is unset; it never falls back to a fake key.
- **prod** — `provider: openai` pointing at `http://localhost:8080/v1` (Strata), key `OPENAI_API_KEY`. The local endpoint is unauthenticated, so a dummy value is accepted. A non-localhost base URL without a key fails loud.

## Primitives

| Primitive                      | Module                                           | Notes                                                                                                                                                                                                                          |
| ------------------------------ | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `StateGraph` / `MessagesState` | `src/graph.py`                                   | conditional edges, `recursion_limit`, `ToolCallTransformer` at compile                                                                                                                                                         |
| `MCPAdapter` stdio             | `src/mcp_client.py`                              | `{mcpServers: {gsd-qdrant}}`; persistent session held across tool lifetime; transient failures classified only on typed exceptions (never on result text); win32 child stderr routed to DEVNULL to avoid conpty session deaths |
| `SqliteSaver` wrapper          | `src/graph.py`                                   | `ThreadedSqliteSaver` bridges async checkpoint calls through the thread-safe sync methods                                                                                                                                      |
| Retrieval normalization        | `src/retrieval.py`                               | `parse_auto_retrieve` accepts str/bytes/dict/MCP content blocks; keeps adjacency hits with null scores; malformed → `[]`, never raises                                                                                         |
| Context budget                 | `src/context_window.py`                          | provider-agnostic window discovery (`/v1/models`, `/props`, tolerant key reader) minus a completion reserve, capped by `context.max_tokens` (cost ceiling, default 32000)                                                      |
| SSE endpoint                   | `src/server.py`                                  | `POST /chat` named frames; validation → 422 with field locations only, never echoing the input value                                                                                                                           |
| `CitationFormatter`            | `langflow/components/data/citation_formatter.py` | `format_sources` → structured `Data` (`project`, `score`, `snippet_truncated`, `source_path`), filtered by `scope`                                                                                                             |

`format_sources` truncates each snippet to 200 characters (whitespace collapsed, ellipsis appended) and wraps citations in a `Data` whose `data` field holds `{citations: [...]}`.

## Testing

- `make test` — canonical deterministic pytest suite: fake models + stubbed `auto_retrieve`, asserting `tool_call`, retrieved-docs, LLM call count, and model-decided retry-on-empty. **105 passed, 8 skipped** (live-gated), including context-window discovery, MCP child stderr guard, and adjacency null-score coverage.
- `make test-langflow` — LangFlow deterministic suite: citation parsing, scope filtering, and graph-engine flow build. **25 passed**.
- Frontend: `cd frontend && npm test` (vitest, jsdom wiring/render tests) and `npm run test:e2e` (Playwright specs against a running dev server + backend).
- Live tests (`test_*_live.py`) are opt-in via `GSD_RUN_LIVE_TESTS=1`; they skip by default so `pytest tests` stays green without external services.

## CI

GitHub Actions runs two jobs:

- **`ci`** (always on push/PR, no secrets, no Docker, no provider calls): an OpenRouter `:free` catalog availability check as a health signal (fails explicitly if the model becomes paid), `uv sync` for both environments, the canonical pytest suite, and the LangFlow deterministic suite.
- **`live-smoke`** (`workflow_dispatch` only): Docker Qdrant service container, `npm install -g gsd-qdrant-knowledge@2.4.0`, `uv sync`, then `scripts/verify_sse.py` against the OpenRouter `:free` provider using `OPENROUTER_API_KEY` from a GitHub repository secret. It proves the end-to-end MCP retrieval + SSE trace (`tool_call` + `observation` + `final_answer`) plus the 422 invalid-body path.

## Security

- Credentials live only in `.env` (gitignored); `.env.example` documents empty values and never carries real secrets. `setup.sh` never writes credential values.
- GitHub Actions consumes secrets solely as environment variables and masks them automatically; they are never echoed or logged.
- The MCP transport is localhost-only, enforced by `MCPConfig._localhost_only` (any `*_URL` not pointing at `localhost`/`127.0.0.1` is rejected).
- Input validation is Pydantic-based: malformed retrieval payloads return `[]` and never raise; malformed chat bodies return a JSON-safe 422 with field locations only, never echoing the offending value. Exception strings are never surfaced verbatim (they could carry connection details or embedded secrets).
- No confidential data is forwarded to external providers; API keys stay in the parent environment and are not passed through the MCP subprocess env.

## Flow JSON

`langflow/flows/rag_citations.json` is an exported LangFlow flow loadable by the graph engine. The wired graph is:

```
ChatInput → CitationFormatter → LanguageModelComponent → ChatOutput
```

The custom component's source is embedded in the flow, so the file is self-contained.

## License

Apache License 2.0 — see [LICENSE](LICENSE). Same license as the `gsd-qdrant-knowledge` MCP server this tool complements.

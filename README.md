# LangGraph + LangFlow RAG PoC

A portfolio-grade proof-of-concept demonstrating a multi-step retrieval-augmented agent: a LangGraph tool loop driven by an MCP stdio knowledge base, a FastAPI SSE streaming frontend, and a LangFlow custom component that turns raw MCP retrieval hits into structured citations. It is a compact reference implementation — intended to be read by engineers who already know LangGraph and LangFlow.

## Overview

The project exercises four primitives together over a shared Qdrant-backed knowledge base:

- **LangGraph `StateGraph`** running a `llm_call ↔ tool_node ↔ END` loop with conditional edges and SqliteSaver checkpoint persistence.
- **MCP over stdio** via `langchain.mcp.MCPAdapter` pointing at the `gsd-qdrant-mcp` server (`auto_retrieve` / `list_projects`).
- **FastAPI** exposing `POST /chat` as native SSE, streaming the graph trace frame-by-frame.
- **LangFlow** loading a custom `CitationFormatter` component (discovered under the `data` category) and a self-contained flow JSON.

The model layer is profile-switchable (OpenRouter `:free` for development, a local OpenAI-compatible endpoint for production) with no automatic switching.

## Architecture

### LangGraph tool loop

```
              ┌─────────────┐
   entry ───► │  llm_call   │  model bound with bind_tools + system prompt
              └──────┬──────┘
                     │ should_continue (conditional edge)
            ┌────────┴────────┐
            │ tool_calls?     │
            ├─ yes ► tool_node ──► (loops back to llm_call)
            └─ no  ► END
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

| Event | Payload |
| --- | --- |
| `tool_call` | `{tool_name, input, tool_call_id}` |
| `observation` | `{tool_name, tool_call_id, output}` (ok) or `{... , error}` (failed tool) |
| `final_answer` | `{text}` |

### FastAPI SSE frontend

`POST /chat` accepts a validated `{"text": str}` body and yields named `ServerSentEvent` frames (`tool_call`, `observation`, `final_answer`) derived from `run_stream_async`. Every payload is a JSON-serializable dict, so the wire is never malformed. A mid-stream runtime failure is surfaced as a terminal `error` frame rather than a raw 500. `GET /` renders a Jinja UI that POSTs to `/chat` and parses the streamed frames client-side (the response body as a stream — `EventSource` only supports GET).

Provider resolution and MCP tool loading happen in the app lifespan and fail loud: a broken provider or config refuses startup instead of serving a half-built graph.

### LangFlow component

`CitationFormatter` lives exactly two levels under `LANGFLOW_COMPONENTS_PATH` (`components/data/citation_formatter.py`), so `lfx`'s `DirectoryReader` registers it under the category folder `data` → the LangFlow Core components menu. Parsing is delegated to `src.retrieval.parse_auto_retrieve` (imported via `PYTHONPATH=<repo root>`); malformed or empty payloads yield `[]` and never raise.

## Quick setup

From a clean clone:

```bash
./setup.sh
```

`setup.sh` is idempotent (`set -euo pipefail`) and provisions:

1. **Docker Qdrant** — stops any existing `qdrant-rag-poc` container and runs a fresh one on `6333`.
2. **gsd-qdrant-knowledge** — `npm install -g gsd-qdrant-knowledge@2.4.0`, providing the `gsd-qdrant-mcp` stdio binary referenced by `config.json`.
3. **Main Python env** — `uv sync` (LangGraph + FastAPI).
4. **LangFlow isolated env** — `cd langflow && uv sync` (`langflow-base==1.13.5`, `lfx`, deterministic test deps). For the UI add the extra: `cd langflow && uv sync --extra ui`.
5. **`.env`** — copied from `.env.example` if missing; no credential values are written by the script.

Manual equivalent:

```bash
docker run -d --rm --name qdrant-rag-poc -p 6333:6333 qdrant/qdrant:latest
npm install -g gsd-qdrant-knowledge@2.4.0
uv sync
cd langflow && uv sync
cp .env.example .env   # then set OPENROUTER_API_KEY
```

## Running

```bash
make demo "How does the graph tool loop work?"   # CLI trace printer (honors MODEL_PROFILE, default dev)
make serve-agent                                  # FastAPI SSE app on :8000
make serve-langflow                               # LangFlow UI on :7860 (requires the langflow `ui` extra)
```

The LangFlow server discovers custom components via `LANGFLOW_COMPONENTS_PATH=components PYTHONPATH=..`, which lets `CitationFormatter` import the main `src` package.

## Provider switch

`config.json` defines two profiles; the selection is **explicit** (`MODEL_PROFILE` env var, default `dev`) — there is no auto-switch:

- **dev** — `provider: openrouter`, `meta-llama/llama-3.2-3b-instruct:free`, key `OPENROUTER_API_KEY`. Obtain a key from the OpenRouter dashboard (`https://openrouter.ai/settings/keys`). A remote provider fails loud when the key is unset; it never falls back to a fake key.
- **prod** — `provider: openai` pointing at `http://localhost:8080/v1` (Strata), key `OPENAI_API_KEY`. The local endpoint is unauthenticated, so a dummy value is accepted. A non-localhost base URL without a key fails loud.

## Primitives

| Primitive | Module | Notes |
| --- | --- | --- |
| `StateGraph` / `MessagesState` | `src/graph.py` | conditional edges, `recursion_limit`, `ToolCallTransformer` at compile |
| `MCPAdapter` stdio | `src/mcp_client.py` | `{mcpServers: {gsd-qdrant}}`; short-lived discovery, adapted tools reconnect per call (`auto_retrieve`, `list_projects`) |
| `SqliteSaver` wrapper | `src/graph.py` | `ThreadedSqliteSaver` bridges async checkpoint calls through the thread-safe sync methods |
| Retrieval normalization | `src/retrieval.py` | `parse_auto_retrieve` accepts str/bytes/dict/MCP content blocks; malformed → `[]`, never raises |
| SSE endpoint | `src/server.py` | `POST /chat` named frames; validation → 422 with field locations only, never echoing the input value |
| `CitationFormatter` | `langflow/components/data/citation_formatter.py` | `format_sources` → structured `Data` (`project`, `score`, `snippet_truncated`, `source_path`), filtered by `scope` |

`format_sources` truncates each snippet to 200 characters (whitespace collapsed, ellipsis appended) and wraps citations in a `Data` whose `data` field holds `{citations: [...]}`.

## Testing

- `make test` — canonical deterministic pytest suite: fake models + stubbed `auto_retrieve`, asserting `tool_call`, retrieved-docs, LLM call count, and model-decided retry-on-empty. **45 passed, 6 skipped** (live-gated).
- `make test-langflow` — LangFlow deterministic suite: citation parsing, scope filtering, and graph-engine flow build. **25 passed**.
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

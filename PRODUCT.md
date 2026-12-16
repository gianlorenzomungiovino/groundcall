# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary user: an engineer running a local-first agent tool on their own machine — someone who already indexes their GSD projects with gsd-qdrant-knowledge and wants a grounded Q&A agent plus a faithful trace console on top of that index. They submit a query and read the streamed trace to confirm the agent retrieves grounded citations and answers correctly.

Secondary audience: the engineer/author who maintains the tool and inspects the persisted trace for debugging.

Scope label: **local-first, single-user** — no auth, no multi-tenancy. This is a deliberate constraint, stated explicitly in the README.

## Product Purpose

A publishable local agent tool with a complete complementary frontend: a LangGraph tool loop driven by the gsd-qdrant-knowledge MCP stdio knowledge base (Qdrant), streamed over FastAPI SSE, plus a LangFlow citation component. Success means the user can ask a question and, seconds later, see the tool calls, the retrieved grounding, and a correct final answer — proving the mechanism works, not just that the UI is pretty.

## Positioning

The differentiator is transparent trace + grounding: every `tool_call`, `observation`, and `final_answer` is streamed frame-by-frame and persisted, so the user sees exactly how the agent retrieved and grounded its answer. A neighboring product could copy the chat box but could not truthfully copy this visible, persisted, grounded run. The UI is a faithful window onto the mechanism, not a generic chat.

## Operating Context

- The user runs the app locally (FastAPI on :8000 serving the built SPA; dev via Vite :5173 proxying `/chat` and `/reset`).
- Queries go to `POST /chat`; the response is a named-SSE stream the client parses as it arrives (`EventSource` cannot POST).
- The trace is persisted to a SqliteSaver thread; "New chat" resets the thread (`POST /reset`).
- Retrieval comes from the `gsd-qdrant-mcp` stdio server (`auto_retrieve`, `list_projects`).

## Capabilities and Constraints

- Surface name is **Groundcall** (App header + package name), renamed from the earlier "LangFlow Studio" as part of the publish-as-agent-tool repositioning (user decision, 2026-12-16).
- The SSE wire (`tool_call`, `observation`, `final_answer`, terminal `error`) is product truth; the frontend must never silently drop information (R008). Unknown/error frames always surface.
- Chat accumulates multi-turn history on one fixed thread (`groundcall-main`), reset is manual.
- Provider is profile-switchable and explicit (`MODEL_PROFILE`): dev = OpenRouter `:free`, prod = local OpenAI-compatible endpoint. No auto-switch.
- Malformed retrieval payloads return empty and never raise; malformed chat bodies return a JSON-safe 422 with field locations only, never echoing the input value.

## Brand Commitments

- Name: **Groundcall**.
- The faithful-render constraint: the UI must render the real trace faithfully and never fabricate or hide run data.
- No binding visual reference was committed by the user (LangSmith Studio similarity is not a locked constraint). No logos, testimonials, pricing, or benchmarks exist — do not fabricate them.

## Evidence on Hand

- Real running tool: deterministic pytest suite (105 passed, 8 skipped) and LangFlow suite (25 passed); CI `ci` + opt-in `live-smoke` workflows proving end-to-end MCP retrieval + SSE trace.
- Real content: the demo returns actual citations from indexed projects (project, score, source path, snippet).
- Absences future work must not fabricate: no customers, testimonials, benchmarks, case studies, or deploy claims.

## Product Principles

- Show the mechanism, not a generic chat: transparency and grounding are the point.
- Never drop or fabricate run data — the wire and the trace are trustworthy.
- Ambition is restraint on this console: clarity and scanability beat decoration (Operate surface).
- Publishable credibility: the tool must read as real, working, engineer-legible.

## Accessibility & Inclusion

No product-specific standard was established beyond baseline web accessibility: keyboard-operable controls, real focus states, and contrast ≥4.5:1 for body/placeholder text.

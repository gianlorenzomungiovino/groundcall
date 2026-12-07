<!-- gsd-qdrant-knowledge:start -->
# GSD-QDRANT-TEMPLATE-VERSION: 2.4.0
GSD-Qdrant indexes code **and documentation** from every GSD project into Qdrant. The MCP server `gsd-qdrant` exposes `auto_retrieve`, which returns reusable existing code plus its related docs from other projects.

### When to use

- **Before implementing anything new** — look first for an existing implementation or doc you can reuse/adapt instead of writing it from scratch
- Library, API, component, or design-pattern questions
- When local search finds nothing and the topic may exist in another GSD project
- Not for files of the current project — use local search

### How to call

```
auto_retrieve(task: "2-4 keywords", limit: 3)
```

`includeContent` defaults to `true` (source text included); `false` = summaries only. `limit` only WIDENS the search to more related files (default 3, effective max 6); it never reduces below 3.

### Query rules

- Distill the request into **2-4 keywords**: concrete nouns/verbs + exact identifiers (function/class/library names, file paths), never questions or filler words.
- Retrieval scores on exact tokens, so keep names and paths. bge-m3 is multilingual, but a purely conversational query risks zero hits in any language.

### Example

| Intent | Keywords |
|---|---|
| "can I reuse existing code for this?" | `<feature> implementation <file paths>` |
| "how does an existing solution handle this?" | `<component> <behavior>` |
| "docs or conventions about this" | `<topic> conventions docs` |

### Notes

- Results ranked by semantic relevance + cross-project boost; code hits and project-context docs come back as separate sections
- MCP server configured in `.mcp.json` as `gsd-qdrant`

<!-- gsd-qdrant-knowledge:end -->

<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **LangFlow-LangGraph-Demo** (706 symbols, 1540 relationships, 59 execution flows).

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only` from the project root — it auto-selects an available runner. No `.gitnexus/run.cjs` yet? Bootstrap with `npx`, `bunx`, or `pnpm dlx` — e.g. `bunx gitnexus@latest analyze` (npm 11 npx crash; #1939).

## Always Do

- **MUST run impact before editing.** Use `impact({target: "symbolName", direction: "upstream"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers, processes, and risk. Never substitute grep for graph analysis.
- **MUST analyze graph changes before committing.** Use `detect_changes({scope: "all"})` (MCP) or `node .gitnexus/run.cjs detect-changes --scope all --repo .` (CLI fallback). `partial: true` or `truncated: true` is not a clean check — a zero means unseen, not unaffected; re-run it. For regression review: `detect_changes({scope: "compare", base_ref: "main"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "main" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. Compare File/symbol: MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** An empty caller set is not evidence the symbol is unused — it can also mean the callers are not resolvable by the index (plain-object property access, dynamic dispatch, cross-language calls). `impact` pairs `UNKNOWN` with a `riskNote` saying so. Confirm with a text search before treating the symbol as safe to change or delete; do not proceed on the strength of a zero.
- **MUST use `query({search_query: "concept"})` for concepts/flows, `context({name: "symbolName"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- For security review, `explain({target: "fileOrSymbol"})` lists taint findings (source→sink flows; needs `analyze --pdg`).

## Never Do

- NEVER edit a function, class, or method before MCP/CLI impact analysis.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear — it means the walk could not answer, which is the one verdict that requires confirming by other means.
- NEVER rename symbols with find-and-replace — use `rename` which understands the call graph.
- NEVER commit before MCP/CLI graph change analysis.

## Resources

| Resource | Use for |
| --- | --- |
| `gitnexus://repo/LangFlow-LangGraph-Demo/context` | Codebase overview, check index freshness |
| `gitnexus://repo/LangFlow-LangGraph-Demo/clusters` | All functional areas |
| `gitnexus://repo/LangFlow-LangGraph-Demo/processes` | All execution flows |
| `gitnexus://repo/LangFlow-LangGraph-Demo/process/{name}` | Step-by-step execution trace |

## CLI

| Task | Read this skill file |
| --- | --- |
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->

#!/usr/bin/env bash
#
# Reproducible setup for Groundcall (local RAG agent + trace console).
# Idempotent: safe to re-run. No credential values are written here;
# only the .env template is created. Fill it yourself.
set -euo pipefail

# ── 1. Docker Qdrant (idempotent) ────────────────────────────────────────────
# Stop any existing container, then run a fresh one on port 6333.
docker rm -f groundcall-qdrant 2>/dev/null || true
docker run -d --rm --name groundcall-qdrant -p 6333:6333 qdrant/qdrant:latest

# ── 2. gsd-qdrant-knowledge (MCP stdio server on PATH) ───────────────────────
# Provides the `gsd-qdrant-mcp` binary referenced by config.json mcp.command.
npm install -g gsd-qdrant-knowledge@2.4.0

# ── 3. Main Python env (LangGraph + FastAPI) ─────────────────────────────────
uv sync

# ── 4. LangFlow isolated env (langflow-base==1.13.5, lfx, test deps) ─────────
# Deterministic deps only. For the UI add: cd langflow && uv sync --extra ui
cd langflow && uv sync
cd ..

# ── 5. .env from template if missing ─────────────────────────────────────────
if [ -f .env ]; then
  echo ".env already exists — leaving it untouched."
else
  cp .env.example .env
  echo "Created .env from .env.example — edit it and set OPENROUTER_API_KEY."
fi

# ── Done ──────────────────────────────────────────────────────────────────────
echo "Setup complete."
echo "  Run tests:   make test"
echo "  Start agent: make serve-agent"

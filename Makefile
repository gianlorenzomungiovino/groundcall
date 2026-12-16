# Groundcall — local RAG agent + trace console entry points.
#
# demo:  run the CLI trace printer for a query (honors MODEL_PROFILE, default dev).
# serve: start the FastAPI SSE app on :8000.
# test:  run the pytest suite.

MODEL_PROFILE ?= dev
QUERY ?= How does the graph tool loop work?

.PHONY: demo serve-agent test serve-langflow test-langflow

demo:
	MODEL_PROFILE=$(MODEL_PROFILE) uv run python -m src.cli "$(QUERY)"

# uv run does NOT load .env automatically; pass --env-file so API keys resolve.
serve-agent:
	MODEL_PROFILE=$(MODEL_PROFILE) uv run --env-file .env uvicorn src.server:app --host 0.0.0.0 --port 8000

test:
	uv run pytest

# LangFlow isolated env (D007/D008): custom components discovered via LANGFLOW_COMPONENTS_PATH.
# serve-langflow needs the langflow `ui` extra installed (cd langflow && uv sync --extra ui).
serve-langflow:
	cd langflow && LANGFLOW_COMPONENTS_PATH=components PYTHONPATH=.. uv run langflow run --host 127.0.0.1 --port 7860

test-langflow:
	cd langflow && PYTHONPATH=.. uv run pytest

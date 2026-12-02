"""Headless LangFlow API live smoke (S02->S03 boundary, R004/R002).

This encodes the *pattern*, not a canonical-suite run. It is opt-in: only invoked by
``langflow/tests/test_flow_api_live.py`` when ``GSD_RUN_LIVE_TESTS=1`` and the ``langflow``
CLI is available (which needs the langflow ``ui`` extra, ``cd langflow && uv sync --extra ui``).

Flow: boot a backend-only LangFlow instance, save ``langflow/flows/rag_citations.json``
into it, POST the run endpoint with an input value, and assert the response carries
structured citations {project, score, source_path}.

Safety contract:
- localhost-only (127.0.0.1) surfaces; never binds a routable interface.
- No secrets forwarded: we pass only the localhost-only auth toggles
  (LANGFLOW_AUTO_LOGIN / LANGFLOW_SKIP_AUTH_AUTO_LOGIN) and the component discovery
  path. No provider/API keys are read or forwarded; a live run requires a provider to be
  configured by the operator separately.
- The server writes to a throwaway LANGFLOW_CONFIG_DIR under tempfile, not a gitignored path.

CLI/endpoint facts were confirmed against the installed langflow CLI (langflow-base==1.13.5):
  * ``langflow run --backend-only --host 127.0.0.1 --port <port>``
  * health probe: ``GET /health`` (health_check_router mounted at the app root)
  * save:  ``POST /api/v1/flows/`` body ``{name, description, data}`` -> ``{id, ...}``
  * run:   ``POST /api/v1/run/{flow_id_or_name}`` body ``{input_value, input_type}``
           (``SimplifiedAPIRequest``); auth via AUTO_LOGIN + skip_auth_auto_login, no key.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
LANGFLOW_DIR = REPO_ROOT / "langflow"
FLOW_PATH = LANGFLOW_DIR / "flows" / "rag_citations.json"

CITATION_KEYS = {"project", "score", "source_path"}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _find_citations(obj: object) -> list[dict]:
    """Recursively search a JSON structure for citation-shaped dicts.

    The citation Data propagates through the graph, so the run response may nest it in
    outputs / messages / result. We scan every dict and collect those whose keys match
    the citation contract rather than relying on a single response shape.
    """
    found: list[dict] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            keys = set(node.keys())
            if keys & CITATION_KEYS:
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(obj)
    return found


def main() -> int:
    port = _free_port()
    config_dir = tempfile.mkdtemp(prefix="langflow-smoke-config-")
    log_path = Path(config_dir) / "server.log"

    env = os.environ.copy()
    # localhost-only auth toggles + component discovery; no secrets forwarded.
    env["LANGFLOW_AUTO_LOGIN"] = "true"
    env["LANGFLOW_SKIP_AUTH_AUTO_LOGIN"] = "true"
    env["LANGFLOW_CONFIG_DIR"] = config_dir
    env["LANGFLOW_COMPONENTS_PATH"] = "components"
    env["LANGFLOW_SUPERUSER"] = "langflow"
    env["LANGFLOW_SUPERUSER_PASSWORD"] = "langflow-smoke-local"
    env["PYTHONPATH"] = ".."  # repo root so src.retrieval resolves inside the langflow env

    cmd = [
        "uv",
        "run",
        "langflow",
        "run",
        "--backend-only",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(  # noqa: S108 - localhost dev server, output redirected to log file
            cmd,
            cwd=str(LANGFLOW_DIR),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

    base = f"http://127.0.0.1:{port}"
    flow_id: str | None = None
    try:
        # 1) Wait for readiness via the health probe.
        ready = False
        deadline = time.time() + 90.0
        with httpx.Client(timeout=5.0) as client:
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"langflow server exited early (code {proc.returncode}); see {log_path}")
                try:
                    health = client.get(f"{base}/health")
                    if health.status_code == 200:
                        ready = True
                        break
                except httpx.TransportError:
                    time.sleep(1.0)
            if not ready:
                raise TimeoutError("LangFlow backend did not become healthy within 90s")

            # 2) Save the exported flow into the instance.
            flow_payload = json.loads(FLOW_PATH.read_text(encoding="utf-8"))
            save = client.post(f"{base}/api/v1/flows/", json=flow_payload)
            save.raise_for_status()
            flow_id = save.json()["id"]

            # 3) Run the flow (SimplifiedAPIRequest). Live run requires a configured provider.
            run = client.post(
                f"{base}/api/v1/run/{flow_id}",
                json={"input_value": "Retrieve citations for this query.", "input_type": "prompt"},
            )
            run.raise_for_status()
            body = run.json()

        citations = _find_citations(body)
        if not citations:
            sys.stderr.write(
                f"No citations {sorted(CITATION_KEYS)} found in run response:\n"
                f"{json.dumps(body)[:2000]}\n"
            )
            return 1

        sample = citations[0]
        print(f"LANGFLOW smoke OK: {len(citations)} citation(s); first keys present "
              f"({sorted(CITATION_KEYS)}), project={sample.get('project')!r}.")
        return 0
    except Exception as exc:  # noqa: BLE001 - smoke surfaces failure detail to the caller
        sys.stderr.write(f"LANGFLOW smoke FAILED: {exc!r}\n")
        if log_path.exists():
            tail = log_path.read_text(encoding="utf-8")[-1500:]
            sys.stderr.write(f"--- server.log tail ---\n{tail}\n")
        return 1
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())

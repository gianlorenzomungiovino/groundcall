"""Live headless-API smoke test for LangFlow (S02->S03 boundary).

Opt-in ONLY: skipped unless ``GSD_RUN_LIVE_TESTS=1`` and the ``langflow`` package (the
langflow ``ui`` extra) is importable. The canonical suite must stay green (L009), so this
never runs unconditionally.

No top-level ``langflow`` import — availability is probed with ``importlib.util.find_spec``
so ``--collect-only`` never errors even when the package is absent. The live ``langflow``
import (if any) is guarded inside the test body.
"""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFY_SCRIPT = REPO_ROOT / "scripts" / "verify_langflow.py"

_live_enabled = os.environ.get("GSD_RUN_LIVE_TESTS") == "1"
_langflow_available = find_spec("langflow") is not None

pytestmark = pytest.mark.skipif(
    not _live_enabled,
    reason="Live LangFlow smoke is opt-in: set GSD_RUN_LIVE_TESTS=1 to run.",
)


@pytest.mark.skipif(
    not _langflow_available,
    reason="langflow package (ui extra) not installed; live smoke cannot run.",
)
def test_live_cited_response() -> None:
    """Drive scripts/verify_langflow.py against a localhost backend and assert citations."""
    # Guarded live import so collection never depends on langflow.
    assert VERIFY_SCRIPT.exists(), f"smoke script missing: {VERIFY_SCRIPT}"

    env = os.environ.copy()
    env["GSD_RUN_LIVE_TESTS"] = "1"
    result = subprocess.run(  # noqa: S108 - localhost smoke, output captured (not redirected to file)
        [sys.executable, str(VERIFY_SCRIPT)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"verify_langflow.py failed (code {result.returncode}).\n"
        f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-2000:]}"
    )
    assert "LANGFLOW smoke OK" in result.stdout

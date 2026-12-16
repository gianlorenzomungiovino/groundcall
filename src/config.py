"""Configuration loading and provider resolution (no auto-switch — R010).

The profile is selected explicitly: `resolve_model(profile)` or env MODEL_PROFILE
(default "dev"). API keys are read from the environment only and never logged.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# openrouter SDK emits large "Pydantic serializer warnings" when serializing
# reasoning_details (type mismatch on reasoning models). Benign noise; suppress
# only that message so stderr stays readable. Other warnings remain visible.
warnings.filterwarnings(
    "ignore", message=r".*Pydantic serializer warnings.*", category=UserWarning
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.json"


class ConfigError(ValueError):
    """Raised when config.json is missing or malformed."""


class ProviderConfig(BaseModel):
    provider: str
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    # Thinking/reasoning effort for providers that support it (Strata openai
    # supportsReasoningEffort). Accepts either a raw effort value
    # (none/low/medium/high/xhigh) or an agent thinking level
    # (off/minimal/low/medium/high/xhigh/max), mapped via _THINKING_LEVEL_MAP.
    reasoning_effort: str | None = None


# Mirrors ~/.gsd/agent/models.json thinkingLevelMap for the Strata models.
_THINKING_LEVEL_MAP = {
    "off": "none",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "xhigh",
    "xhigh": "xhigh",
    "max": "xhigh",
}
_RAW_EFFORTS = {"none", "low", "medium", "high", "xhigh"}


def normalize_reasoning_effort(value: str) -> str:
    """Map an agent thinking level to a Strata/OpenAI effort value.

    Raw effort values (none/low/medium/high/xhigh) pass through unchanged; other
    tokens are treated as agent thinking levels and mapped (unknown -> raise).
    """
    if value in _RAW_EFFORTS:
        return value
    mapped = _THINKING_LEVEL_MAP.get(value)
    if mapped is None:
        raise ConfigError(
            f"invalid reasoning_effort {value!r}; expected raw efforts "
            f"{sorted(_RAW_EFFORTS)} or thinking levels {sorted(_THINKING_LEVEL_MAP)}"
        )
    return mapped


class MCPConfig(BaseModel):
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("env")
    @classmethod
    def _localhost_only(cls, env: dict[str, str]) -> dict[str, str]:
        """MCP transport must stay localhost-only (security constraint)."""
        for key, value in env.items():
            if key.endswith("_URL"):
                if not value.startswith(("http://localhost", "http://127.0.0.1", "https://localhost", "https://127.0.0.1")):
                    raise ConfigError(f"{key} must point at localhost, got {value!r}")
        return env


class CheckpointConfig(BaseModel):
    path: str


class RetrievalConfig(BaseModel):
    """Agent retrieval budget: rounds of auto_retrieve and citations per round.

    Configurable so over-retrieving reasoning models (gyro-s) can be tuned per
    profile without code edits. Defaults balance accuracy vs token cost.
    """
    rounds: int = 4
    citations: int = 6


class ContextConfig(BaseModel):
    """Token budget for the assembled model input (M002-S01 T03).

    When the assembled prompt (system + compressed history) exceeds
    `max_tokens`, the oldest history messages are dropped ONCE (oldest-first
    window drop). The drop is a deterministic pure function of the assembled
    messages, so once the cutoff moves it never rewrites retained bytes: each
    drop yields a new stable prefix that persists until the budget is exceeded
    again. Under-budget contexts produce zero drops, keeping the prefix
    byte-identical turn-to-turn for provider cache reuse.
    """

    max_tokens: int = Field(default=12_000, ge=1, le=1_000_000)


class ThreadConfig(BaseModel):
    """Conversation-thread persistence semantics (M002-S01).

    The chat accumulates history on ONE fixed thread_id instead of a per-request
    uuid4, so SqliteSaver keeps multi-turn context across requests and the
    assembled prompt prefix stays stable for provider cache reuse.

    `reset_mode` describes how the thread is cleared:
      - "manual": cleared only via an explicit POST /reset (T04).
      - "never":  the thread is permanent; /reset must refuse.
    """

    thread_id: str = "groundcall-main"
    reset_mode: Literal["manual", "never"] = "manual"

    @field_validator("thread_id")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("thread.thread_id must be a non-empty string")
        return value


class AppConfig(BaseModel):
    providers: dict[str, ProviderConfig]
    mcp: MCPConfig
    checkpoint: CheckpointConfig
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    thread: ThreadConfig = Field(default_factory=ThreadConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Read and validate config.json. Raises ConfigError on missing/malformed."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise ConfigError(f"config file not found: {cfg_path}")
    try:
        raw: Any = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"malformed config file {cfg_path}: {exc}") from exc
    try:
        return AppConfig.model_validate(raw)
    except Exception as exc:  # pydantic.ValidationError
        raise ConfigError(f"invalid config schema in {cfg_path}: {exc}") from exc


def default_profile() -> str:
    """Profile selection is explicit: env MODEL_PROFILE, default 'dev'. No auto-switch."""
    return os.environ.get("MODEL_PROFILE", "dev")


def resolve_model(profile: str | None = None, *, config: AppConfig | None = None):
    """Return a LangChain ChatModel via init_chat_model for the given profile.

    dev  -> openrouter :free model  (env OPENROUTER_API_KEY required)
    prod -> openai-compatible Strata at base_url (env OPENAI_API_KEY; a dummy
            value is used for localhost endpoints that don't authenticate).
    """
    cfg = config or load_config()
    profile = profile or default_profile()
    if profile not in cfg.providers:
        raise ConfigError(
            f"unknown model profile {profile!r}; configured: {sorted(cfg.providers)}"
        )

    prov = cfg.providers[profile]
    api_key_env = prov.api_key_env or (
        "OPENROUTER_API_KEY" if prov.provider == "openrouter" else "OPENAI_API_KEY"
    )
    api_key = os.environ.get(api_key_env)
    if not api_key:
        if prov.provider == "openrouter":
            # Remote provider: fail loudly, never fall back to a fake key.
            raise ConfigError(f"{api_key_env} is not set (required for provider {prov.provider!r})")
        if prov.base_url and not prov.base_url.startswith(("http://localhost", "http://127.0.0.1")):
            raise ConfigError(f"{api_key_env} is not set and {prov.base_url!r} is not localhost")
        # Local Strata: dummy key is acceptable for an unauthenticated dev endpoint.
        api_key = "strata-local"

    from langchain.chat_models import init_chat_model

    kwargs: dict[str, Any] = {"api_key": api_key}
    if prov.base_url:
        kwargs["base_url"] = prov.base_url
    if prov.reasoning_effort:
        kwargs["reasoning_effort"] = normalize_reasoning_effort(prov.reasoning_effort)
    return init_chat_model(prov.model, model_provider=prov.provider, **kwargs)


def context_budget(cfg: AppConfig, *, reserve: int = 4096) -> int:
    """Effective retrieval cost cap for the default profile.

    Layer 2: best-effort provider-agnostic window discovery (see
    src.context_window), minus a reserve for completion + tool schemas.
    Layer 1: the configured ceiling bounds cost when discovery fails or the
    window is larger than the ceiling.
    """
    from src.context_window import effective_context_max_tokens

    prov = cfg.providers[default_profile()]
    return effective_context_max_tokens(
        prov.base_url, prov.model, cfg.context.max_tokens, reserve=reserve
    )

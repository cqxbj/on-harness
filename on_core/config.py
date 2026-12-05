"""Runtime configuration, defaults, and user-level paths.

This is the public config contract for hosts: they load and save ``CoreConfig``
and pass it to ``SessionRuntime``. The module imports only the standard library,
so ``on_core._internal`` can import it without creating a cycle.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

__all__ = [
    "COMPACT_AT_PERCENT",
    "CoreConfig",
    "REASONING_EFFORT_CHOICES",
    "REASONING_EFFORT_DEFAULT",
    "SHELL_BACKEND_MODE_CHOICES",
    "SHELL_BACKEND_MODE_DEFAULT",
    "WINDOW_DEFAULT",
    "load_core_config",
    "save_core_config",
    "user_dir",
    "user_config_path",
    "user_skills_dir",
]

APP_DIR = "on-harness"
CONFIG_NAME = "config.json"

# ---------------------------------------------------------------------------
# Context window
# ---------------------------------------------------------------------------

WINDOW_DEFAULT = 300_000  # config.json can override context_window

# ---------------------------------------------------------------------------
# Compaction policy
# ---------------------------------------------------------------------------

# Soft trigger: compact before a request once occupancy reaches this percent.
# It is also the maximum allowed value: the compaction call resends the
# transcript and asks for a 10-20% summary, so keep >=20% of the window free
# for that output.
COMPACT_AT_PERCENT = 80
# Hard stop: refuse the next request at or above this share of context_window.
CONTEXT_STOP_PERCENT = 90

# ---------------------------------------------------------------------------
# Agent defaults
# ---------------------------------------------------------------------------

DEFAULT_MAX_STEPS = 100
SUBAGENT_MAX_PARALLEL = 3
# Cap for ToolSchedule.PARALLEL (read-only) calls run concurrently in one reply.
# Web requests are lighter than subagent sessions, but search backends rate-limit,
# so bound the batch instead of fanning out without limit.
PARALLEL_TOOL_MAX = 4
# Wall-clock cap for one subagent run; a hung provider or runaway child fails
# with a timeout report instead of blocking the parent turn indefinitely.
SUBAGENT_TIMEOUT_S = 600
# Web search is opt-in per session: new sessions start with web_search/web_fetch
# hidden and the model sees `web_search: off` in <agent status>.
WEB_SEARCH_DEFAULT_ENABLED = False

# Shell backend selection. "require" (default) fails closed when no sandbox is
# available; "auto" falls back to local execution with an explicit status;
# "off" forces local execution.
SHELL_BACKEND_MODE_CHOICES = ("auto", "off", "require")
SHELL_BACKEND_MODE_DEFAULT = "require"

# ---------------------------------------------------------------------------
# Tool output and paging defaults
# ---------------------------------------------------------------------------

# Shared model-facing output cap (head 70% + tail 30% plus a marker).
# Defined here so both tools and skills can reference the cap without coupling.
MAX_OUTPUT_CHARS = 60_000
READ_DEFAULT_LIMIT = 5_000

# ---------------------------------------------------------------------------
# Model request defaults
# ---------------------------------------------------------------------------

REASONING_EFFORT_DEFAULT = "medium"
REASONING_EFFORT_CHOICES = ("none", "low", "medium", "high", "xhigh", "max")


class _CoreConfigValues(TypedDict, total=False):
    """Validated fields lifted from a raw JSON mapping."""

    api_key: str
    base_url: str
    model: str
    context_window: int
    compact_at_percent: int
    shell_backend_mode: str


@dataclass(frozen=True)
class CoreConfig:
    """Runtime config values shared by the app config loader and SessionRuntime."""

    # LLMClient connection
    api_key: str = ""
    base_url: str | None = None

    # Model selection
    model: str = ""
    context_window: int = WINDOW_DEFAULT

    # SessionRuntime / Context runtime policy
    compact_at_percent: int = COMPACT_AT_PERCENT

    # Shell backend selection. "require" fails closed when no platform sandbox
    # is available; "auto" falls back to local with an explicit status; "off"
    # forces local. See _internal/tools/_shell/executor.py for the selection
    # logic.
    shell_backend_mode: str = SHELL_BACKEND_MODE_DEFAULT

    def __post_init__(self) -> None:
        if self.shell_backend_mode not in SHELL_BACKEND_MODE_CHOICES:
            choices = ", ".join(SHELL_BACKEND_MODE_CHOICES)
            raise ValueError(
                f"unknown shell backend mode '{self.shell_backend_mode}'; "
                f"expected: {choices}"
            )

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> "CoreConfig":
        """Build core config from a raw JSON mapping, keeping valid values."""
        values: _CoreConfigValues = {}

        api_key = data.get("api_key")
        if isinstance(api_key, str):
            values["api_key"] = api_key.strip()

        base_url = data.get("base_url")
        if isinstance(base_url, str) and base_url.strip():
            values["base_url"] = base_url.strip()

        model = data.get("model")
        if isinstance(model, str):
            values["model"] = model.strip()

        context_window = _positive_int(data.get("context_window"))
        if context_window is not None:
            values["context_window"] = context_window

        compact_at_percent = _positive_int(data.get("compact_at_percent"))
        if (
            compact_at_percent is not None
            and compact_at_percent <= COMPACT_AT_PERCENT
        ):
            values["compact_at_percent"] = compact_at_percent

        backend_mode = data.get("shell_backend_mode")
        if not (
            isinstance(backend_mode, str)
            and backend_mode in SHELL_BACKEND_MODE_CHOICES
        ):
            # Compatibility with configs written before the field was renamed.
            backend_mode = data.get("shell_sandbox")
        if (
            isinstance(backend_mode, str)
            and backend_mode in SHELL_BACKEND_MODE_CHOICES
        ):
            values["shell_backend_mode"] = backend_mode

        return cls(**values)

    def to_mapping(self) -> dict[str, str | int]:
        """Serialize the core fields for the app-level JSON file."""
        return {
            "api_key": self.api_key,
            "base_url": self.base_url or "",
            "model": self.model,
            "context_window": self.context_window,
            "compact_at_percent": self.compact_at_percent,
            "shell_backend_mode": self.shell_backend_mode,
        }


def _positive_int(value: object) -> int | None:
    """Accept real positive ints only; JSON true/false must not pass as 1/0."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def load_core_config(path: Path) -> CoreConfig:
    """Load core config from the user JSON file, falling back to defaults."""
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return CoreConfig()
    if not isinstance(data, dict):
        return CoreConfig()
    return CoreConfig.from_mapping(data)


def save_core_config(path: Path, config: CoreConfig) -> None:
    """Write core fields to the user JSON file, preserving unrelated keys."""
    payload: dict[str, object] = {}
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict):
        payload.update(data)
    # reasoning_effort moved to SessionRuntime; drop the legacy key on rewrite.
    payload.pop("reasoning_effort", None)
    # shell_sandbox was renamed to shell_backend_mode; migrate on rewrite.
    payload.pop("shell_sandbox", None)
    payload.update(config.to_mapping())

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    # The file holds the API key; keep it private when this call creates it.
    try:
        path.chmod(0o600)
    except OSError:
        pass


def _is_windows() -> bool:
    """Whether the current platform uses the Windows config location."""
    return os.name == "nt"


def user_dir() -> Path:
    """Return the user-level application directory.

    Config (``config.json``), frontend preferences, and user-level skills all
    live under this root, so it is not exclusively config storage. The path
    still sits under the platform config base (XDG config home / APPDATA).
    """
    if _is_windows():
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg else Path.home() / ".config"
    return base / APP_DIR


def user_skills_dir() -> Path:
    """Return the user-level skills directory."""
    return user_dir() / "skills"


def user_config_path() -> Path:
    """Return the user-level core config path (the only config location in V1)."""
    return user_dir() / CONFIG_NAME

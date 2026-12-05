"""The chrome's view-state snapshot, derived from the live session."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from on_core.session import SkillInfo, UsageSnapshot

Page = Literal["chat", "settings"]


@dataclass(frozen=True)
class ActivitySnapshot:
    """Run-level status: duration and aggregate work, never tool details."""

    active: bool = False
    elapsed_seconds: int | None = None
    phase: str = ""
    waiting: bool = False
    agents_running: int = 0
    tool_calls: int = 0
    agent_calls: int = 0
    model_calls: int = 0


@dataclass(frozen=True)
class SessionTab:
    """One open conversation in the sidebar."""

    id: str
    title: str
    workspace_name: str
    workspace_path: str = ""
    active: bool = False
    busy: bool = False
    unseen: bool = False  # finished while in the background
    last_active_at: float = 0.0  # wall-clock seconds since epoch


@dataclass(frozen=True)
class UiState:
    """Everything the chrome displays, derived from the live session."""

    busy: bool = False
    page: Page = "chat"
    configured: bool = False
    viewport_width: float = 0.0
    viewport_height: float = 0.0
    workspace_name: str = ""
    workspace_path: str = ""
    model_name: str = ""
    agent_names: tuple[str, ...] = ()
    agent_name: str = ""
    effort: str = ""
    web_search_enabled: bool = False
    usage: UsageSnapshot | None = None
    activity: ActivitySnapshot = ActivitySnapshot()
    title: str = "New conversation"
    sessions: tuple[SessionTab, ...] = ()
    shell_backend: str = ""
    skills: tuple[SkillInfo, ...] = ()
    user_skills_path: str = ""
    config_dir: str = ""


@dataclass(frozen=True)
class Suggestion:
    """One autocomplete item; non-executable commands open their children."""

    label: str
    value: str
    executable: bool = True


@dataclass(frozen=True)
class Suggestions:
    """Active composer autocomplete for the trailing /command or @file token."""

    mode: str  # "command" | "file"
    token: str  # the trailing token being completed
    items: tuple[Suggestion, ...]

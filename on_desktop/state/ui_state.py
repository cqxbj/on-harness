"""The chrome's view-state snapshot, derived from the live session."""

from __future__ import annotations

from dataclasses import dataclass

from on_core.session import UsageSnapshot


@dataclass(frozen=True)
class UiState:
    """Everything the chrome displays, derived from the live session."""

    busy: bool = False
    settings_open: bool = False
    configured: bool = False
    workspace_name: str = ""
    workspace_path: str = ""
    model_name: str = ""
    agent_names: tuple[str, ...] = ()
    agent_name: str = ""
    effort: str = ""
    usage: UsageSnapshot | None = None
    title: str = "New conversation"
    shell_backend: str = ""

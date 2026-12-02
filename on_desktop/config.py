"""Desktop-only preferences stored in ``desktop.json``.

Core settings (connection, model, context policy) stay in the core config file.
Appearance, window, and transcript preferences live here so the desktop shell
never rewrites runtime settings.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from on_core.config import user_dir

DESKTOP_CONFIG_NAME = "desktop.json"
TOOL_RESULT_PREVIEW_CHARS_DEFAULT = 500
MIN_WINDOW_SIZE = 640

# Defaults mirror on_desktop.ui.theme; duplicated so config (data layer) stays
# independent of the UI layer.
DEFAULT_APPEARANCE = "system"
DEFAULT_ACCENT = "violet"

# Older desktop builds stored a palette name in "theme". Migrate those values
# so an existing desktop.json does not reset to the default by surprise.
_LEGACY_ACCENT = {
    "tokyo-night": "blue",
    "catppuccin-mocha": "violet",
    "graphite": "blue",
    "nord": "teal",
    "gruvbox-dark": "orange",
    "one-dark": "blue",
    "dracula": "violet",
    "solarized-dark": "teal",
    "rose-pine": "rose",
    "kanagawa": "blue",
    "everforest": "green",
    "github-dark": "blue",
}


@dataclass(frozen=True, slots=True)
class DesktopConfig:
    """Preferences owned by the desktop shell."""

    appearance: str = DEFAULT_APPEARANCE
    accent: str = DEFAULT_ACCENT
    markdown: bool = True
    show_thinking: bool = True
    tool_result_preview_chars: int = TOOL_RESULT_PREVIEW_CHARS_DEFAULT
    window_width: int = 1180
    window_height: int = 840
    workspace: str | None = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "DesktopConfig":
        """Build desktop preferences from a raw JSON mapping."""
        values: dict[str, Any] = {}

        appearance = data.get("appearance")
        if isinstance(appearance, str) and appearance.strip():
            values["appearance"] = appearance.strip()

        accent = data.get("accent")
        if isinstance(accent, str) and accent.strip():
            values["accent"] = accent.strip()

        legacy_theme = data.get("theme")
        if isinstance(legacy_theme, str) and legacy_theme.strip():
            if "appearance" not in values:
                values["appearance"] = "dark"
            if "accent" not in values:
                values["accent"] = _LEGACY_ACCENT.get(legacy_theme, DEFAULT_ACCENT)

        for key in ("markdown", "show_thinking"):
            value = data.get(key)
            if isinstance(value, bool):
                values[key] = value

        preview_chars = _positive_int(data.get("tool_result_preview_chars"))
        if preview_chars is not None:
            values["tool_result_preview_chars"] = preview_chars

        width = _positive_int(data.get("window_width"))
        if width is not None and width >= MIN_WINDOW_SIZE:
            values["window_width"] = width

        height = _positive_int(data.get("window_height"))
        if height is not None and height >= MIN_WINDOW_SIZE:
            values["window_height"] = height

        workspace = data.get("workspace")
        if isinstance(workspace, str) and workspace.strip():
            values["workspace"] = workspace.strip()

        return cls(**values)

    def to_mapping(self) -> dict[str, Any]:
        """Serialize desktop preferences for ``desktop.json``."""
        return {
            "appearance": self.appearance,
            "accent": self.accent,
            "markdown": self.markdown,
            "show_thinking": self.show_thinking,
            "tool_result_preview_chars": self.tool_result_preview_chars,
            "window_width": self.window_width,
            "window_height": self.window_height,
            "workspace": self.workspace,
        }


def _positive_int(value: Any) -> int | None:
    """Accept real positive ints only; JSON true/false must not pass as 1/0."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def user_desktop_config_path() -> Path:
    """Return the user-level desktop preferences path."""
    return user_dir() / DESKTOP_CONFIG_NAME


def load_desktop_config(path: Path) -> DesktopConfig:
    """Load desktop preferences, falling back to defaults on bad input."""
    data = _read_mapping(path)
    return DesktopConfig.from_mapping(data or {})


def save_desktop_config(path: Path, config: DesktopConfig) -> None:
    """Write desktop preferences to their own JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(config.to_mapping(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _read_mapping(path: Path) -> Mapping[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None

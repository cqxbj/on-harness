"""Pure formatting helpers shared by desktop widgets and tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def preview(text: str, limit: int) -> str:
    """Trim a tool result for the collapsed card."""
    text = text.rstrip()
    if limit <= 0 or len(text) <= limit:
        return text
    hidden = len(text) - limit
    return f"{text[:limit]} … ({len(text)} chars total, {hidden} hidden)"


def format_args(args: dict[str, Any]) -> str:
    """One-line argument summary for a tool card header."""
    parts = []
    for key, value in args.items():
        text = str(value).replace("\n", "\\n")
        if len(text) > 60:
            text = text[:57] + "..."
        parts.append(f'{key}="{text}"')
    return " ".join(parts)


def format_tool_args(args: dict[str, Any]) -> str:
    """Readable full arguments for the approval dialog."""
    try:
        return json.dumps(args, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        return repr(args)


def format_workspace(workspace: Path) -> str:
    """Workspace path with the home directory shortened to ``~``."""
    try:
        return str(workspace).replace(str(Path.home()), "~")
    except (OSError, ValueError):
        return str(workspace)

"""Pure formatting helpers shared by desktop widgets and tests."""

from __future__ import annotations

import json
import time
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


def _short_path(path: str, limit: int = 54) -> str:
    """Keep only the tail of a long path so a header stays one line."""
    if len(path) <= limit:
        return path
    parts = Path(path).parts
    if len(parts) <= 2:
        return f"…{path[-(limit - 1):]}"
    return f"…/{Path(*parts[-3:])}"


def _truncate(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def _line_count(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def tool_summary(name: str, args: dict[str, Any]) -> str:
    """Tool-aware one-line summary for a tool card header."""
    path = args.get("path")
    path_text = _short_path(str(path)) if path else ""
    if name in ("read", "list"):
        offset = args.get("offset")
        if isinstance(offset, int) and offset > 1:
            return f"{path_text} · from line {offset}"
        return path_text or "."
    if name == "write":
        lines = _line_count(str(args.get("content") or ""))
        return f"{path_text} · {lines} line{'s' if lines != 1 else ''}"
    if name == "edit":
        removed = _line_count(str(args.get("oldString") or ""))
        added = _line_count(str(args.get("newString") or ""))
        return f"{path_text} · −{removed} +{added}"
    if name in ("glob", "grep"):
        pattern = _truncate(str(args.get("pattern") or ""), 42)
        return f'"{pattern}" · {path_text}'
    if name == "shell":
        return _truncate(str(args.get("command") or ""), 72)
    if name == "skill":
        bundled = args.get("file")
        skill_name = str(args.get("name") or "")
        return f"{skill_name} · {bundled}" if bundled else skill_name
    if name == "subagent":
        return _truncate(str(args.get("description") or "Delegated task"), 60)
    return format_args(args)


def format_elapsed(seconds: int | float | None) -> str:
    """MM:SS clock for a running activity."""
    total = max(0, int(seconds or 0))
    minutes, rest = divmod(total, 60)
    return f"{minutes:02d}:{rest:02d}"


def format_age(timestamp: float, now: float | None = None) -> str:
    """Relative last-activity label for a conversation row."""
    if not timestamp:
        return ""
    delta = max(0, int((time.time() if now is None else now) - timestamp))
    if delta < 45:
        return "now"
    if delta < 3600:
        return f"{delta // 60}m ago"
    if delta < 86_400:
        return f"{delta // 3600}h ago"
    return f"{delta // 86_400}d ago"


def compact_tokens(value: int) -> str:
    """Keep status counts short: 1,938 -> 1.9K, 1,000,000 -> 1M."""
    for threshold, suffix in (
        (1_000_000_000, "B"),
        (1_000_000, "M"),
        (1_000, "K"),
    ):
        if value >= threshold:
            scaled = f"{value / threshold:.1f}".rstrip("0").rstrip(".")
            return f"{scaled}{suffix}"
    return f"{value:,}"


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

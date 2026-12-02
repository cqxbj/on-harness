"""Shared tool-layer primitives: the Tool definition and the absolute-path guard."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from ..agent import ToolRisk

# Model-facing cap applied to every tool result (head 70% + tail 30% plus a
# marker). 60k fits build/test logs; per-tool overrides remain possible via
# Tool.max_output_chars, but every built-in tool now shares this budget.
MAX_OUTPUT_CHARS = 60_000


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, object]  # hand-written JSON Schema
    func: Callable[..., str | Awaitable[str]]
    # Risk only gates plan mode (LOW allowed, else denied). build mode runs every
    # non-shell tool regardless of risk; shell is gated by the permission engine.
    risk: ToolRisk = ToolRisk.HIGH
    # Model-facing output cap applied by ToolManager.execute. Shell raises it;
    # every other tool keeps the generic bound.
    max_output_chars: int = MAX_OUTPUT_CHARS


def absolute_path(path: str) -> Path:
    """Return an absolute path; tools never join paths against a root.

    The session's pre_tool_use path policy normalizes arguments before the tool
    runs. A relative value here means that step did not run, so fail loudly
    instead of resolving against the process working directory.
    """
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    target = Path(path)
    if not target.is_absolute():
        raise ValueError(
            "tool path must be absolute; pre_tool_use must normalize it"
        )
    return target

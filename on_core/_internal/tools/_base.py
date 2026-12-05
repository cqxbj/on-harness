"""Shared tool-layer primitives: Tool metadata, path rules, and path guard."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from ...config import MAX_OUTPUT_CHARS
from ..agent import ToolPermission, ToolRisk

# Path components mutating tools may never target (shared with input.py @file
# mention validation so the policy has a single source of truth).
PROTECTED_PATH_PARTS = frozenset({".git"})


class ToolSchedule(str, Enum):
    """Scheduling policy for calls in one assistant reply."""

    SERIAL = "serial"
    DEFERRED_BATCH = "deferred"
    # Read-only calls that may run concurrently with each other. They execute
    # in place (not deferred after serial tools) and their results are recorded
    # in the model's emitted order. Only side-effect-free tools should use it.
    PARALLEL = "parallel"


@dataclass(frozen=True)
class PathRule:
    """Declared path arguments and restrictions for one tool.

    ``args`` are absolute path arguments. ``optional`` args may be omitted; the
    tool function supplies its own default at execution time. ``protected_parts``
    are path components a mutating tool may not target. ``outside_action`` decides
    what happens when the target leaves the workspace, in build and plan alike:
    ALLOW, CONFIRM (ask), or DENY. The check hook validates the model's arguments
    as-is; it does not rewrite or fill them.
    """

    args: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    protected_parts: tuple[str, ...] = ()
    outside_action: ToolPermission = ToolPermission.ALLOW


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, object]  # hand-written JSON Schema
    func: Callable[..., str | Awaitable[str]]
    # Risk only gates plan mode (LOW allowed, else denied). build mode runs every
    # non-shell tool regardless of risk; shell is gated by the permission engine.
    risk: ToolRisk = ToolRisk.HIGH
    # Model-facing output cap applied by ToolManager.execute.
    max_output_chars: int = MAX_OUTPUT_CHARS
    # Path validation and outside-workspace policy read by pre_tool_use hooks.
    path_rule: PathRule | None = None
    # Runtime dependency parameter names injected by ToolManager.execute.
    inject: tuple[str, ...] = ()
    # Turn-loop scheduling policy for one assistant reply's tool calls.
    schedule: ToolSchedule = ToolSchedule.SERIAL


def absolute_path(path: str) -> Path:
    """Return an absolute path; tools never join paths against a root.

    The session's pre_tool_use path policy validates declared path arguments
    as-is before the tool runs. A relative value here means that step did not
    run, so fail loudly instead of resolving against the process working
    directory.
    """
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    target = Path(path)
    if not target.is_absolute():
        raise ValueError("tool path must be absolute")
    return target

"""Tool permission decisions and shell confirmation policy.

The policy is intentionally small. Plan mode allows read-only tools only; build
mode runs every non-shell tool and every shell command, except commands that
match the destructive or sensitive patterns in ``permission_tables.py``.

This module does not parse shell syntax and does not inspect paths. The pattern
match is a convenience rail, not a security boundary; a sandboxed shell executor
handles confinement when one is configured.
"""

from __future__ import annotations

import re
from typing import Mapping, Protocol

from .agent import ApprovalMode, ToolPermission, ToolRisk
from .permission_tables import DANGEROUS_SHELL_PATTERNS, SENSITIVE_SHELL_PATTERNS
from .tools import SHELL_TOOL_NAME


class ToolLike(Protocol):
    """The part of a Tool the permission engine needs."""

    name: str
    risk: ToolRisk


_DANGEROUS_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in DANGEROUS_SHELL_PATTERNS
)
_SENSITIVE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in SENSITIVE_SHELL_PATTERNS
)


def _matches(patterns: tuple[re.Pattern[str], ...], text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def decide(
    tool: ToolLike | None,
    args: Mapping[str, object],
    mode: ApprovalMode,
) -> tuple[ToolPermission, str]:
    """Return the decision and a short reason for one tool call."""
    if tool is None:
        return ToolPermission.DENY, "unknown tool"

    # plan is a hard read-only cap; it never prompts.
    if mode is ApprovalMode.PLAN:
        if tool.risk is ToolRisk.LOW:
            return ToolPermission.ALLOW, "read-only tool in plan mode"
        return ToolPermission.DENY, "plan mode is read-only"

    # build mode: every non-shell tool runs without confirmation. File tools
    # enforce the workspace boundary themselves; shell confinement depends on
    # the configured executor, not on this policy.
    if tool.name != SHELL_TOOL_NAME:
        return ToolPermission.ALLOW, "non-shell tool in build mode"

    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        return ToolPermission.CONFIRM, "shell command is missing"
    if _matches(_DANGEROUS_PATTERNS, command):
        return ToolPermission.CONFIRM, "destructive shell command"
    if _matches(_SENSITIVE_PATTERNS, command):
        return ToolPermission.CONFIRM, "sensitive path in shell command"
    return ToolPermission.ALLOW, "shell command"

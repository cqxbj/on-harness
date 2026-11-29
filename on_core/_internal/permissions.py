"""Tool permission decisions, path confinement, and shell confirmation policy.

The approval policy is intentionally small. Plan mode allows read-only tools
only; build mode runs every non-shell tool and every shell command, except
commands that match the destructive or sensitive patterns in
``permission_tables.py``.

Path checking is separate from approval: the session registers
``check_tool_paths`` as its own hard-deny pre_tool_use step, so no approval or
confirmation rule can override it. The step reads ``TOOL_PATH_RULES`` and
validates the model's arguments as-is; it never rewrites them. Paths are not
confined to the workspace. It never parses a shell command; shell confinement
still depends on the configured executor.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping, Protocol

from .agent import ApprovalMode, ToolPermission, ToolRisk
from .permission_tables import (
    DANGEROUS_SHELL_PATTERNS,
    SENSITIVE_SHELL_PATTERNS,
    TOOL_PATH_RULES,
)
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


def check_tool_paths(
    name: str,
    args: Mapping[str, object],
    *,
    workspace: Path,
) -> str | None:
    """Validate declared path args as-is; never rewrite them.

    The model's arguments pass through unchanged. This hook only checks that
    required path arguments are absolute strings and do not contain protected
    components. It returns a model-facing error string to deny the call, or
    ``None`` to let the original args continue to the tool.
    """
    rule = TOOL_PATH_RULES.get(name)
    if rule is None or not rule.args:
        return None

    protected = {part.casefold() for part in rule.protected_parts}

    for arg_name in rule.args:
        raw = args.get(arg_name)
        if raw is None:
            if arg_name in rule.optional:
                continue
            return f"Error: {name}.{arg_name} is required"
        if not isinstance(raw, str):
            return f"Error: {name}.{arg_name} must be a string"

        candidate = Path(raw)
        if not candidate.is_absolute():
            return (
                f"Error: {name}.{arg_name} must be an absolute path "
                f"(cwd: {workspace})"
            )

        if protected and any(part.casefold() in protected for part in candidate.parts):
            return f"Error: refusing to modify protected path: {raw}"

    return None


def outside_path_decision(
    name: str,
    args: Mapping[str, object],
    workspace: Path,
) -> ToolPermission:
    """Return the outside-workspace action for a tool target.

    ``PathRule.outside_action`` is applied only when the absolute target is
    outside the workspace. Invalid or relative values are left to the path
    check hook, so this returns ALLOW instead of double-reporting them.
    """
    rule = TOOL_PATH_RULES.get(name)
    if rule is None or rule.outside_action is ToolPermission.ALLOW:
        return ToolPermission.ALLOW

    raw = args.get("path")
    if not isinstance(raw, str):
        return ToolPermission.ALLOW
    candidate = Path(raw)
    if not candidate.is_absolute():
        return ToolPermission.ALLOW
    if candidate.is_relative_to(workspace.resolve()):
        return ToolPermission.ALLOW
    return rule.outside_action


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

    # build mode: every non-shell tool runs without confirmation. Path
    # confinement is a separate hard-deny step; shell confinement depends on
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

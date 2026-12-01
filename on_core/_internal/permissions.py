"""Tool permission decisions, path confinement, and shell confirmation policy.

The approval policy is intentionally small. Plan mode allows read-only tools
only; build mode runs every non-shell tool and every shell command, except
commands that match the destructive or sensitive patterns in
``permission_tables.py``.

Path checking is separate from approval: the session registers
``check_tool_paths`` as its own hard-deny pre_tool_use step, so no approval or
confirmation rule can override it. The step reads ``TOOL_PATH_RULES`` and
validates the model's arguments as-is; it never rewrites them. Paths are not
confined to the workspace. The path step never parses shell syntax;
``_shell_outside`` only scans the command text for absolute paths, and shell
confinement still depends on the configured executor.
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


# Absolute roots exempt from the outside-workspace confirmation, shared by the
# declared-path check and the shell command-text rail: device nodes and the
# system temp directories. The sandbox stays the real write boundary; this only
# suppresses the convenience ask. Roots are resolved so macOS symlinks
# (/tmp -> /private/tmp, /var/tmp -> /private/var/tmp) are covered.
_OUTSIDE_EXEMPT_ROOTS = tuple(
    Path(p).resolve() for p in ("/dev", "/tmp", "/var/tmp")
)


def _is_exempt_target(candidate: Path) -> bool:
    """Whether an absolute path falls under an exempt root (no outside confirm)."""
    resolved = candidate.expanduser().resolve()
    return any(resolved.is_relative_to(root) for root in _OUTSIDE_EXEMPT_ROOTS)


def _outside_path_decision(
    name: str,
    args: Mapping[str, object],
    workspace: Path,
) -> ToolPermission:
    """Return the outside-workspace action for a tool's declared path args.

    ``PathRule.outside_action`` is applied when any declared absolute target is
    outside the workspace. Exempt roots (temp dirs, /dev) never ask. Invalid or
    relative values are left to the path check hook, so this returns ALLOW
    instead of double-reporting them.
    """
    rule = TOOL_PATH_RULES.get(name)
    if rule is None or rule.outside_action is ToolPermission.ALLOW:
        return ToolPermission.ALLOW

    root = workspace.resolve()
    for arg_name in rule.args:
        raw = args.get(arg_name)
        if not isinstance(raw, str):
            continue
        candidate = Path(raw)
        if not candidate.is_absolute():
            continue
        if _is_exempt_target(candidate):
            continue
        if not candidate.is_relative_to(root):
            return rule.outside_action
    return ToolPermission.ALLOW


# Command-path rail: scan the command text for absolute (/) and home (~) paths
# and ask when any leaves the workspace. Relative ./ ../ forms, variables, and
# writes inside other interpreters are skipped; the shell sandbox stays the
# boundary. ~ is expanded so home-relative targets are judged correctly.
_ABS_PATH = re.compile(r"""(?<![\w:/.~])(?:~[^\s'"|;&<>]*|/[^\s'"|;&<>]+)""")


def _shell_outside(command: str, workspace: Path) -> bool:
    """Whether the command mentions an absolute or ~ path outside the workspace.

    Uses the same exempt roots as the declared-path check (_is_exempt_target).
    """
    root = workspace.resolve()
    for raw in _ABS_PATH.findall(command):
        candidate = Path(raw)
        if _is_exempt_target(candidate):
            continue
        if not candidate.expanduser().resolve().is_relative_to(root):
            return True
    return False


def evaluate_permission(
    tool: ToolLike | None,
    args: Mapping[str, object],
    mode: ApprovalMode,
    workspace: Path | None = None,
) -> tuple[ToolPermission, str]:
    """Return the single decision and reason for one tool call.

    Split by mode: plan is a read-only cap, build runs tools subject to
    outside-workspace confirmation and the shell command rails. ``workspace``
    enables the outside checks; without it, only mode and pattern decisions
    apply. The first matching branch wins.
    """
    if tool is None:
        return ToolPermission.DENY, "unknown tool"

    # --- PLAN: read-only -------------------------------------------------
    if mode is ApprovalMode.PLAN:
        # Read-only cap first: mutating tools are denied outright, never
        # prompted, even when their target is outside the workspace.
        if tool.risk is not ToolRisk.LOW:
            return ToolPermission.DENY, "plan mode is read-only"
        # Read-only tools still ask before leaving the workspace.
        if workspace is not None:
            outside = _outside_path_decision(tool.name, args, workspace)
            if outside is ToolPermission.DENY:
                return ToolPermission.DENY, "target outside the workspace"
            if outside is ToolPermission.CONFIRM:
                return ToolPermission.CONFIRM, "target outside the workspace"
        return ToolPermission.ALLOW, "read-only tool in plan mode"

    # --- BUILD: outside-workspace check on declared paths ----------------
    if workspace is not None:
        outside = _outside_path_decision(tool.name, args, workspace)
        if outside is ToolPermission.DENY:
            return ToolPermission.DENY, "target outside the workspace"
        if outside is ToolPermission.CONFIRM:
            return ToolPermission.CONFIRM, "target outside the workspace"

    # Non-shell tools run; only shell needs the command rails below.
    if tool.name != SHELL_TOOL_NAME:
        return ToolPermission.ALLOW, "non-shell tool in build mode"

    # --- BUILD: shell command rails (heuristic; sandbox is the boundary) -
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        return ToolPermission.CONFIRM, "shell command is missing"
    if _matches(_DANGEROUS_PATTERNS, command):
        return ToolPermission.CONFIRM, "destructive shell command"
    if _matches(_SENSITIVE_PATTERNS, command):
        return ToolPermission.CONFIRM, "sensitive path in shell command"
    if workspace is not None and _shell_outside(command, workspace):
        return ToolPermission.CONFIRM, "shell target outside the workspace"
    return ToolPermission.ALLOW, "shell command"

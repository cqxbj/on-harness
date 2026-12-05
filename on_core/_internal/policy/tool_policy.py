"""Tool permission decisions, path confinement, and shell confirmation policy.

The approval policy is intentionally small. Plan mode allows read-only tools
only; build mode runs every non-shell tool and every shell command, except
commands that match the destructive or sensitive patterns in
``tool_policy_tables.py``.

Path checking is separate from approval: the session registers
``check_tool_paths`` as a hard-deny pre_tool_use step before approval, so no
confirmation or later allow rule can override it. The step reads each tool's
``Tool.path_rule`` and
validates the model's arguments as-is; it never rewrites them. Paths are not
confined to the workspace. The path step never parses shell syntax;
``_shell_outside`` only scans the command text for absolute paths, and shell
confinement still depends on the configured executor.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from ..agent import ApprovalMode, ToolPermission, ToolRisk
from ..tools import SHELL_TOOL_NAME, WEB_TOOL_NAMES, Tool
from .hook import PreToolUseEvent
from .tool_policy_tables import (
    DANGEROUS_SHELL_PATTERNS,
    SENSITIVE_SHELL_PATTERNS,
)

_DANGEROUS_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in DANGEROUS_SHELL_PATTERNS
)
_SENSITIVE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in SENSITIVE_SHELL_PATTERNS
)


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
    tool: Tool,
    args: Mapping[str, object],
    workspace: Path,
) -> ToolPermission:
    """Return the outside-workspace action for a tool's declared path args.

    ``PathRule.outside_action`` is applied when any declared absolute target is
    outside the workspace. Exempt roots (temp dirs, /dev) never ask. Invalid or
    relative values are left to the path check hook, so this returns ALLOW
    instead of double-reporting them.
    """
    rule = tool.path_rule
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


# ===========================================================================
# Registered PreToolUse hooks
# ===========================================================================


def check_tool_exists(event: PreToolUseEvent) -> str | None:
    if event.tool_context.tool_manager.get(event.name) is None:
        return f"Error: unknown tool {event.name}"
    return None


def check_web_enabled(event: PreToolUseEvent) -> str | None:
    """Reject web tools when the session's web opt-in is off.

    The tools stay in the model's schema (keeps the request prefix stable);
    this execution-time gate is the actual capability boundary.
    """
    if (
        not event.tool_context.web_search_enabled
        and event.name in WEB_TOOL_NAMES
    ):
        return f"Error: tool '{event.name}' is disabled for this session"
    return None


def check_tool_paths(event: PreToolUseEvent) -> str | None:
    """Validate declared path args as-is; never rewrite them.

    The model's arguments pass through unchanged. This hook only checks that
    required path arguments are absolute strings and do not contain protected
    components. It returns a model-facing error string to deny the call, or
    ``None`` to let the original args continue to the tool.
    """
    name = event.name
    args = event.args
    tool_manager = event.tool_context.tool_manager
    workspace = tool_manager.workspace
    tool = tool_manager.get(name)
    rule = tool.path_rule if tool is not None else None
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


async def check_tool_permission(event: PreToolUseEvent) -> str | None:
    tool_context = event.tool_context
    tool = tool_context.tool_manager.get(event.name)
    if tool is None:
        return None  # check_tool_exists already rejected it

    mode = tool_context.approval
    workspace = tool_context.tool_manager.workspace
    args = event.args

    if mode is ApprovalMode.PLAN and tool.risk is not ToolRisk.LOW:
        decision, reason = ToolPermission.DENY, "plan mode is read-only"
    else:
        outside = _outside_path_decision(tool, args, workspace)
        if outside is ToolPermission.DENY:
            decision, reason = (
                ToolPermission.DENY,
                "target outside the workspace",
            )
        elif outside is ToolPermission.CONFIRM:
            decision, reason = (
                ToolPermission.CONFIRM,
                "target outside the workspace",
            )
        elif mode is ApprovalMode.PLAN:
            decision, reason = (
                ToolPermission.ALLOW,
                "read-only tool in plan mode",
            )
        elif tool.name != SHELL_TOOL_NAME:
            decision, reason = (
                ToolPermission.ALLOW,
                "non-shell tool in build mode",
            )
        else:
            command = args.get("command")
            if not isinstance(command, str) or not command.strip():
                decision, reason = (
                    ToolPermission.CONFIRM,
                    "shell command is missing",
                )
            elif any(
                pattern.search(command) for pattern in _DANGEROUS_PATTERNS
            ):
                decision, reason = (
                    ToolPermission.CONFIRM,
                    "destructive shell command",
                )
            elif any(
                pattern.search(command) for pattern in _SENSITIVE_PATTERNS
            ):
                decision, reason = (
                    ToolPermission.CONFIRM,
                    "sensitive path in shell command",
                )
            elif _shell_outside(command, workspace):
                decision, reason = (
                    ToolPermission.CONFIRM,
                    "shell target outside the workspace",
                )
            else:
                decision, reason = (
                    ToolPermission.ALLOW,
                    "shell command",
                )

    if decision is ToolPermission.DENY:
        if mode is ApprovalMode.PLAN:
            return (
                f"Error: tool '{event.name}' is not available in plan "
                "mode. Switch to build to make changes."
            )
        return f"Error: tool '{event.name}' denied: {reason}"
    if decision is ToolPermission.CONFIRM:
        if await tool_context.confirm(event.name, event.args):
            return None
        return (
            "The user declined this tool call. "
            "Consider another approach or ask the user."
        )
    return None

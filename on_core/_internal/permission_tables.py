"""Policy data for tool paths and shell confirmation.

``TOOL_PATH_RULES`` declares which tool arguments are paths. The
``pre_tool_use`` path policy in ``permissions.py`` reads this table, normalizes
the values to absolute paths, rejects protected components, and writes the
canonical path back before the tool runs. Paths are not confined to the
workspace. Tools contain no path policy.

The shell pattern tables below are a convenience rail, not a security boundary:
the harness does not parse shell syntax, and a sandbox executor is the intended
place for a real shell boundary. Matching is case-insensitive.
"""

from __future__ import annotations

from dataclasses import dataclass

from .agent import ToolPermission


@dataclass(frozen=True)
class PathRule:
    """Path arguments and restrictions for one tool.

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


# Tools absent here are not inspected by the path policy. ``skill`` is absent
# because its ``file`` argument is relative to a skill directory, which may live
# outside the workspace by design.
TOOL_PATH_RULES: dict[str, PathRule] = {
    "read": PathRule(("path",), outside_action=ToolPermission.CONFIRM),
    "glob": PathRule(("path",), outside_action=ToolPermission.CONFIRM),
    "grep": PathRule(("path",), outside_action=ToolPermission.CONFIRM),
    "edit": PathRule(
        ("path",),
        protected_parts=(".git",),
        outside_action=ToolPermission.CONFIRM,
    ),
    "write": PathRule(
        ("path",),
        protected_parts=(".git",),
        outside_action=ToolPermission.CONFIRM,
    ),
    "shell": PathRule(("workdir",), outside_action=ToolPermission.CONFIRM),
}

# Commands that are obviously destructive. A match asks the user for
# confirmation instead of running silently. Keep this list short: every entry
# is a heuristic, and a long list recreates the maintenance burden this module
# replaced.
DANGEROUS_SHELL_PATTERNS: tuple[str, ...] = (
    # Any rm invocation: deleting files is never silent in build mode.
    r"\brm\b",
    # Privilege escalation.
    r"\b(?:sudo|doas)\b",
    # Filesystem formatting and raw device writes.
    r"\bmkfs(?:\.\w+)?\b",
    r"\bdd\b[^\n]*\bof\s*=\s*/dev/",
    # Recursive permission changes on an absolute path.
    r"\bchmod\s+(?:-[A-Za-z]*R|--recursive)[^\n]*\s/\S*",
    r"\bchown\s+(?:-[A-Za-z]*R|--recursive)[^\n]*\s/\S*",
    # Fork bomb.
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",
)

# Intentionally empty for now. Add project-specific patterns here when a
# confirmation rail is wanted; this matches command text, not paths, and is not
# a security boundary.
SENSITIVE_SHELL_PATTERNS: tuple[str, ...] = ()

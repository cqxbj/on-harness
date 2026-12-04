"""Policy pattern tables for shell command confirmation.

Per-tool path rules live directly on each ``Tool.path_rule`` in
``on_core._internal.tools``. The shell pattern tables below are a convenience
rail, not a security boundary: the harness does not parse shell syntax, and a
sandbox executor is the intended place for a real shell boundary. Matching is
case-insensitive.
"""

from __future__ import annotations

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

"""Pattern data for shell confirmation decisions.

These are raw regular expressions matched against the command string. They are a
convenience rail, not a security boundary: the harness does not parse shell
syntax, does not inspect paths, and does not claim that shell is confined to the
workspace. A sandbox executor is the intended place for a real boundary.

Add or remove patterns here; ``permissions.py`` only compiles and applies them.
Matching is case-insensitive.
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

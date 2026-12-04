"""edit and write tools, sharing the line-ending preservation helpers."""

from __future__ import annotations

import os

from ..agent import ToolPermission, ToolRisk
from ._base import PROTECTED_PATH_PARTS, PathRule, Tool, absolute_path

# ---- line endings ---------------------------------------------------------


def _detect_newline(data: bytes) -> str:
    """Return the file's dominant line ending.

    CRLF is checked before lone CR because it contains LF; a lone CR is the
    classic Mac style. A file with no line break gets LF as the safe default.
    """
    if b"\r\n" in data:
        return "\r\n"
    if b"\r" in data:
        return "\r"
    return "\n"


def _normalize_newlines(text: str) -> str:
    """Normalize CRLF and lone CR to LF for matching."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _restore_newlines(text: str, eol: str) -> str:
    """Convert LF back to the file's original line ending before writing."""
    return text if eol == "\n" else text.replace("\n", eol)


# ---- edit -----------------------------------------------------------------


def edit_file(
    path: str,
    oldString: str,
    newString: str,
    replaceAll: bool = False,
) -> str:
    """Exact string replacement; oldString must be unique unless replaceAll=True."""
    if not isinstance(replaceAll, bool):
        raise ValueError("replaceAll must be a boolean")
    if not isinstance(oldString, str):
        raise ValueError("oldString must be a string")
    if not isinstance(newString, str):
        raise ValueError("newString must be a string")

    # Match on LF regardless of the file's line endings or what the model sent;
    # untouched lines are restored to the file's original ending before writing.
    old = _normalize_newlines(oldString)
    new = _normalize_newlines(newString)
    if old == new:
        raise ValueError("No changes to apply: oldString and newString are identical.")
    if old == "":
        raise ValueError(
            "oldString must not be empty. Use write to create or overwrite a file."
        )

    target = absolute_path(path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found: {target}")
    raw = target.read_bytes()
    eol = _detect_newline(raw)
    text = _normalize_newlines(raw.decode("utf-8"))
    count = text.count(old)
    if count == 0:
        raise ValueError(
            f"Could not find oldString in {target}. "
            "It must match exactly, including whitespace and indentation."
        )
    if count > 1 and not replaceAll:
        raise ValueError(
            f"Found {count} matches for oldString, but expected exactly one. "
            "Add more surrounding context to make oldString unique, "
            "or set replaceAll=true to replace every occurrence."
        )

    replacements = count if replaceAll else 1
    updated = (
        text.replace(old, new)
        if replaceAll
        else text.replace(old, new, 1)
    )
    target.write_bytes(_restore_newlines(updated, eol).encode("utf-8"))
    suffix = "" if replacements == 1 else "s"
    return f"Edited {target} ({replacements} replacement{suffix})"


EDIT_TOOL = Tool(
    name="edit",
    description=(
        "Exact string replacement in a file. oldString must be unique unless "
        "replaceAll=true; do not include line-number prefixes from read output. "
        "Prefer this over shell sed / awk."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute file path to edit",
            },
            "oldString": {
                "type": "string",
                "description": "Exact text to find and replace",
            },
            "newString": {
                "type": "string",
                "description": "Replacement text (must differ from oldString)",
            },
            "replaceAll": {
                "type": "boolean",
                "description": (
                    "Replace every match "
                    "(default false, requires a unique match)"
                ),
            },
        },
        "required": ["path", "oldString", "newString"],
    },
    func=edit_file,
    risk=ToolRisk.MEDIUM,
    path_rule=PathRule(
        ("path",),
        protected_parts=tuple(PROTECTED_PATH_PARTS),
        outside_action=ToolPermission.CONFIRM,
    ),
)


# ---- write ----------------------------------------------------------------


def write_file(path: str, content: str) -> str:
    """Write a file (overwrite existing content, create parent directories)."""
    if not isinstance(content, str):
        raise ValueError("content must be a string")
    target = absolute_path(path)
    if target.is_dir():
        raise IsADirectoryError(f"{target} is a directory")
    existed = target.exists()
    if existed and target.is_file():
        # Read both ends: a prefix catches normal text files, and a suffix
        # catches long single-line files that only break near the end.
        try:
            with target.open("rb") as handle:
                head = handle.read(64 * 1024)
                size = handle.seek(0, os.SEEK_END)
                if size > 64 * 1024:
                    handle.seek(size - 64 * 1024)
                    tail = handle.read()
                else:
                    tail = b""
        except OSError:
            # Unreadable (for example, write-only): keep the model's content
            # as-is instead of failing a write that does not need old bytes.
            pass
        else:
            eol = _detect_newline(head + tail)
            content = _restore_newlines(_normalize_newlines(content), eol)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content.encode("utf-8"))
    action = "Wrote" if existed else "Created"
    return f"{action} file successfully: {target}"


WRITE_TOOL = Tool(
    name="write",
    description=(
        "Write a file (overwrite existing content, create parent directories). "
        "Prefer this over shell echo > / cat <<EOF / heredoc."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute file path",
            },
            "content": {"type": "string", "description": "Full content to write"},
        },
        "required": ["path", "content"],
    },
    func=write_file,
    risk=ToolRisk.MEDIUM,
    path_rule=PathRule(
        ("path",),
        protected_parts=tuple(PROTECTED_PATH_PARTS),
        outside_action=ToolPermission.CONFIRM,
    ),
)

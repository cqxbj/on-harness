"""grep tool: streamed content search with honest skip/partial reporting."""

from __future__ import annotations

import fnmatch
import os
import re
import threading
from collections.abc import Iterator
from pathlib import Path

from ..agent import ToolPermission, ToolRisk
from ._base import PathRule, Tool, absolute_path
from ._lines import BinaryFile, ScanCancelled, iter_file_lines

GREP_DEFAULT_LIMIT = 100  # default max matching lines returned by grep
GREP_MAX_LINE_CHARS = 300  # truncate long grep previews
# Search budget per line. Lines longer than this are matched only up to the
# cap and the file is reported as "partially searched": silently missing the
# tail of a giant line would make "No matches found" a lie, while reading it
# whole would blow memory. 1M characters costs at most ~4 MB (4 bytes/char) -
# a constant, independent of file size.
GREP_MAX_SEARCH_LINE_CHARS = 1_048_576
# Paths listed in a skip/partial note before it summarizes with "…".
_NOTE_PATH_LIMIT = 5


def _iter_files(base: Path, include_hidden: bool = False) -> Iterator[Path]:
    """Yield files under base (or base itself).

    Hidden files/dirs are skipped by default (matching ripgrep); an explicitly
    named hidden path is still yielded.
    """
    if base.is_file():
        yield base
        return
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if include_hidden or not d.startswith(".")
        )
        for name in sorted(filenames):
            if not include_hidden and name.startswith("."):
                continue
            yield Path(dirpath) / name


def _files_label(count: int) -> str:
    """Singular/plural noun for result notes."""
    return "file" if count == 1 else "files"


def _note_paths(paths: list[str]) -> str:
    """Format a bounded path list for skip/partial notes."""
    shown = ", ".join(paths[:_NOTE_PATH_LIMIT])
    return shown + (" …" if len(paths) > _NOTE_PATH_LIMIT else "")


def _expand_braces(pattern: str) -> list[str]:
    """Expand simple brace patterns such as `*.{ts,tsx}`."""
    patterns = [pattern]
    for _ in range(10):
        expanded: list[str] = []
        changed = False
        for current in patterns:
            match = re.search(r"\{([^{}]+)\}", current)
            if match is None:
                expanded.append(current)
                continue
            changed = True
            for part in match.group(1).split(","):
                expanded.append(current[: match.start()] + part + current[match.end() :])
        patterns = expanded
        if not changed:
            break
    return patterns


def grep_files(
    pattern: str,
    path: str,
    include: str | None = None,
    literal: bool = False,
    caseSensitive: bool = True,
    limit: int = GREP_DEFAULT_LIMIT,
    *,
    scan_cancel: threading.Event | None = None,
) -> str:
    """Search file contents and return `Line N: text` grouped by file.

    Files are scanned as a stream: memory is bounded by the per-line search
    cap and never by file size, so large files are searched rather than
    skipped. Everything that could not be searched completely (binary files,
    unreadable files, lines over the search cap) is reported in the result -
    a silent skip would turn "No matches found" into a half-truth.
    """
    if not isinstance(pattern, str):
        raise ValueError("pattern must be a string")
    if not pattern:
        raise ValueError("pattern must not be empty")
    if include is not None and not isinstance(include, str):
        raise ValueError("include must be a string")
    if not isinstance(literal, bool):
        raise ValueError("literal must be a boolean")
    if not isinstance(caseSensitive, bool):
        raise ValueError("caseSensitive must be a boolean")
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("limit must be an integer")
    if limit < 1:
        raise ValueError("limit must be >= 1")

    flags = 0 if caseSensitive else re.IGNORECASE
    try:
        regex = re.compile(re.escape(pattern) if literal else pattern, flags)
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern: {exc}") from exc

    base = absolute_path(path)
    if not base.exists():
        raise FileNotFoundError(f"Search path does not exist: {base}")

    include_patterns = _expand_braces(include) if include else []
    matches: list[tuple[str, int, str]] = []
    truncated = False
    cancelled = False
    binary_skipped = 0
    unreadable: list[str] = []
    partial: list[str] = []
    partial_seen: set[str] = set()

    for target in _iter_files(base):
        if include_patterns:
            relative_to_base = (
                target.relative_to(base) if base.is_dir() else Path(target.name)
            )
            if not any(
                fnmatch.fnmatch(str(relative_to_base), pattern)
                or fnmatch.fnmatch(target.name, pattern)
                for pattern in include_patterns
            ):
                continue
        target_path = str(target)
        # Buffer this file's matches until the scan finishes: a file that
        # turns out binary must contribute none (same as the old whole-file
        # NUL check), and an unreadable tail discards nothing already shown.
        file_matches: list[tuple[int, str]] = []
        try:
            with target.open("rb") as handle:
                for lineno, (line, oversized) in enumerate(
                    iter_file_lines(
                        handle,
                        scan_cancel,
                        max_chars=GREP_MAX_SEARCH_LINE_CHARS,
                    ),
                    start=1,
                ):
                    if oversized and target_path not in partial_seen:
                        # The line was cut at the search cap; a match past
                        # the cap is invisible, so the file is partial.
                        partial_seen.add(target_path)
                        partial.append(target_path)
                    if not regex.search(line):
                        continue
                    shown = line.rstrip()
                    if len(shown) > GREP_MAX_LINE_CHARS:
                        shown = shown[:GREP_MAX_LINE_CHARS] + "…"
                    file_matches.append((lineno, shown))
                    if len(matches) + len(file_matches) >= limit:
                        truncated = True
                        break
        except BinaryFile:
            # Binary files contribute no matches; the count tells the model
            # they were not searched (paths would be noise: images, archives).
            binary_skipped += 1
            continue
        except OSError:
            unreadable.append(target_path)
            continue
        except ScanCancelled:
            matches.extend(
                (target_path, lineno, shown) for lineno, shown in file_matches
            )
            cancelled = True
            break
        matches.extend(
            (target_path, lineno, shown) for lineno, shown in file_matches
        )
        if truncated:
            break

    notes: list[str] = []
    if binary_skipped:
        notes.append(
            f"(Skipped {binary_skipped} binary "
            f"{_files_label(binary_skipped)}.)"
        )
    if unreadable:
        notes.append(
            f"(Skipped {len(unreadable)} unreadable "
            f"{_files_label(len(unreadable))}: {_note_paths(unreadable)})"
        )
    if partial:
        notes.append(
            f"(Partially searched {len(partial)} "
            f"{_files_label(len(partial))} with a line over "
            f"{GREP_MAX_SEARCH_LINE_CHARS:,} chars: {_note_paths(partial)})"
        )
    if cancelled:
        notes.append("[Search stopped: cancellation requested]")

    if not matches:
        if cancelled:
            # "No matches found" would claim a complete search that did not
            # happen; the stop notice is the truthful summary.
            return "[Search stopped: cancellation requested]"
        if notes:
            return "\n".join(["No matches found", *notes])
        return "No matches found"

    lines = [f"Found {len(matches)} matches"]
    current = ""
    for target, lineno, shown in matches:
        if target != current:
            if current:
                lines.append("")
            current = target
            lines.append(f"{target}:")
        lines.append(f"  Line {lineno}: {shown}")
    if truncated:
        lines.append("")
        lines.append(
            f"(Results are truncated: showing first {limit} results. "
            "Consider using a more specific path or pattern.)"
        )
    if notes:
        lines.append("")
        lines.extend(notes)
    return "\n".join(lines)


GREP_TOOL = Tool(
    name="grep",
    description=(
        "Search file contents and return `Line N: text` grouped by file. "
        "pattern is a regex by default; set literal=true for plain text. "
        "include filters file names, caseSensitive controls case, and limit "
        "caps matches. Files are streamed; binary/unreadable files and lines "
        "over the search cap are reported in the result. "
        "Prefer this over shell grep / rg."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "minLength": 1,
                "description": "Regular expression or literal text",
            },
            "path": {
                "type": "string",
                "description": "Absolute file or directory to search",
            },
            "include": {
                "type": "string",
                "description": (
                    "Only search files whose name matches this glob "
                    "(e.g. *.py, *.{ts,tsx})"
                ),
            },
            "literal": {
                "type": "boolean",
                "description": (
                    "Treat pattern as plain text instead of a regex "
                    "(default false)"
                ),
            },
            "caseSensitive": {
                "type": "boolean",
                "description": "Use case-sensitive matching (default true)",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "Maximum matching lines to return "
                    f"(default {GREP_DEFAULT_LIMIT})"
                ),
            },
        },
        "required": ["pattern", "path"],
    },
    func=grep_files,
    risk=ToolRisk.LOW,
    path_rule=PathRule(("path",), outside_action=ToolPermission.CONFIRM),
    inject=("scan_cancel",),
)

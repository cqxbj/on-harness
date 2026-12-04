"""glob tool: find files by glob pattern with streaming traversal."""

from __future__ import annotations

import fnmatch
import os
import threading
from pathlib import Path

from ..agent import ToolPermission, ToolRisk
from ._base import PathRule, Tool, absolute_path

GLOB_DEFAULT_LIMIT = 100  # default max files returned by glob
# A result page never needs more than this; larger requests are clamped so a
# huge tree cannot fill memory with matching paths (same policy as read).
GLOB_MAX_LIMIT = 10_000


def _validate_glob_pattern(pattern: str) -> None:
    """Reject patterns that can point outside the search base.

    pathlib silently drops matches outside the base, which would make an
    escaping pattern look like an empty result. Fail loudly instead so callers
    can tell a rejected pattern from a directory with no matches.
    """
    candidate = Path(pattern)
    if candidate.is_absolute():
        raise ValueError(
            f"Invalid glob pattern: {pattern} (must be relative to the search path)"
        )
    if ".." in candidate.parts:
        raise ValueError(
            f"Invalid glob pattern: {pattern} (must not contain '..')"
        )


def _glob_match(
    path_parts: tuple[str, ...],
    pattern_parts: tuple[str, ...],
) -> bool:
    """Match path segments against glob pattern segments.

    ``**`` matches zero or more whole segments; every other segment uses
    fnmatchcase. Segment-by-segment matching matters: fnmatch on a whole
    path would let ``*`` cross "/" boundaries and silently change the
    pattern's meaning. Memoized because several ``**`` in one pattern would
    otherwise backtrack exponentially on deep trees.
    """
    memo: dict[tuple[int, int], bool] = {}

    def match(i: int, j: int) -> bool:
        key = (i, j)
        if key in memo:
            return memo[key]
        if j == len(pattern_parts):
            result = i == len(path_parts)
        elif pattern_parts[j] == "**":
            # Zero segments: "**/*.py" matches a top-level "main.py".
            # One or more: consume a segment and stay on "**".
            result = match(i, j + 1) or (
                i < len(path_parts) and match(i + 1, j)
            )
        elif i == len(path_parts):
            result = False
        else:
            result = fnmatch.fnmatchcase(
                path_parts[i], pattern_parts[j]
            ) and match(i + 1, j + 1)
        memo[key] = result
        return result

    return match(0, 0)


def _glob_walk(
    base: Path,
    pattern_parts: tuple[str, ...],
    hidden: bool,
    limit: int,
    scan_cancel: threading.Event | None,
) -> tuple[list[str], bool, bool]:
    """Walk once, matching files as they are found; stop at the limit.

    The old implementation materialized and globally sorted every match
    before applying ``limit``, so the limit never reduced the work. Here
    traversal prunes hidden directories before descending and stops as soon
    as the page is full; memory is bounded by ``limit`` and the tree depth.

    Symlinked directories are followed to preserve the contract that an
    explicitly linked directory is searchable. An (st_dev, st_ino) visited
    set breaks cycles; two links to the same directory are searched once,
    the price of cycle safety.
    """
    results: list[str] = []
    visited: set[tuple[int, int]] = set()
    truncated = False
    cancelled = False

    for dirpath, dirnames, filenames in os.walk(
        base, topdown=True, followlinks=True
    ):
        if scan_cancel is not None and scan_cancel.is_set():
            cancelled = True
            break
        root = Path(dirpath)
        try:
            stat = root.stat()
        except OSError:
            # Unreadable directory: do not descend, keep searching the rest.
            dirnames[:] = []
            continue
        key = (stat.st_dev, stat.st_ino)
        if key in visited:
            # A symlink led back to a directory already being searched.
            dirnames[:] = []
            continue
        visited.add(key)

        # Prune before descending: hidden directories are never walked at
        # all, unlike the old glob-then-filter order.
        dirnames[:] = sorted(
            name for name in dirnames if hidden or not name.startswith(".")
        )
        relative = root.relative_to(base).parts
        for name in sorted(filenames):
            if not hidden and name.startswith("."):
                continue
            if not _glob_match(relative + (name,), pattern_parts):
                continue
            # os.walk puts non-directory entries in filenames, including
            # broken symlinks and FIFOs; the old tool returned regular files
            # only, so keep that contract.
            if not (root / name).is_file():
                continue
            results.append(str(root / name))
            if len(results) >= limit:
                truncated = True
                return results, truncated, cancelled
    return results, truncated, cancelled


def find_files(
    pattern: str,
    path: str,
    hidden: bool = False,
    limit: int = GLOB_DEFAULT_LIMIT,
    *,
    scan_cancel: threading.Event | None = None,
) -> str:
    """Find files by glob pattern and return absolute paths.

    Traversal streams: matches are emitted while walking and the search
    stops at ``limit``, so cost scales with what is returned, not with the
    size of the tree.
    """
    if not isinstance(pattern, str):
        raise ValueError("pattern must be a string")
    if not pattern:
        raise ValueError("pattern must not be empty")
    if not isinstance(hidden, bool):
        raise ValueError("hidden must be a boolean")
    _validate_glob_pattern(pattern)
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("limit must be an integer")
    if limit < 1:
        raise ValueError("limit must be >= 1")
    # Clamp instead of failing (same policy as read's limit).
    limit = min(limit, GLOB_MAX_LIMIT)

    base = absolute_path(path)
    if not base.is_dir():
        raise NotADirectoryError(f"{base} is not a directory")

    pattern_parts = tuple(part for part in pattern.split("/") if part)
    results, truncated, cancelled = _glob_walk(
        base, pattern_parts, hidden, limit, scan_cancel
    )

    if cancelled:
        if not results:
            return "[Search stopped: cancellation requested]"
        return "\n".join(
            [*results, "[Search stopped: cancellation requested]"]
        )
    if not results:
        return "No files found"
    output = "\n".join(results)
    if truncated:
        output += (
            f"\n\n(Results are truncated: showing first {limit} results. "
            "Consider using a more specific path or pattern.)"
        )
    return output


GLOB_TOOL = Tool(
    name="glob",
    description=(
        "Find file paths using a glob pattern (e.g. **/*.py, src/**/*.ts); "
        "returns files only. hidden includes hidden entries; limit caps "
        "results. Prefer this over shell find / ls."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern (e.g. **/*.py, src/**/*.md)",
            },
            "path": {
                "type": "string",
                "description": "Absolute directory to start from",
            },
            "hidden": {
                "type": "boolean",
                "description": "Include hidden files and directories (default false)",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": GLOB_MAX_LIMIT,
                "description": (
                    "Maximum number of files to return "
                    f"(default {GLOB_DEFAULT_LIMIT}, max {GLOB_MAX_LIMIT})"
                ),
            },
        },
        "required": ["pattern", "path"],
    },
    func=find_files,
    risk=ToolRisk.LOW,
    path_rule=PathRule(("path",), outside_action=ToolPermission.CONFIRM),
    inject=("scan_cancel",),
)

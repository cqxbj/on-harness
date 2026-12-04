"""read tool: paged file reads and non-recursive directory listings."""

from __future__ import annotations

import threading
from pathlib import Path

from ...config import READ_DEFAULT_LIMIT
from ..agent import ToolPermission, ToolRisk
from ._base import MAX_OUTPUT_CHARS, PathRule, Tool, absolute_path
from ._lines import READ_MAX_LINE_CHARS, BinaryFile, ScanCancelled, iter_file_lines

# Shared by `read` and the skill tool's file mode: one page of lines/entries.
# One page is bounded by BOTH a line count and a character budget:
# - the line count lets short-line files (logs, lists) page further per call;
# - the character budget keeps memory and the model-facing size constant when
#   lines are long, so a big limit cannot blow up memory before the
#   dispatcher cap applies. The budget leaves room for the header and the
#   continuation hint, so a read result is always under MAX_OUTPUT_CHARS and
#   the dispatcher's generic truncation never cuts it.
READ_MAX_LIMIT = 10_000
READ_PAGE_CHARS = MAX_OUTPUT_CHARS - 2_000


def _read_file_page(
    target: Path,
    offset: int,
    limit: int,
    scan_cancel: threading.Event | None,
) -> str:
    """Stream one page of a file.

    Reads only up to ``offset + limit`` lines plus one look-ahead line: the
    look-ahead proves whether the file continues, so the "continue with
    offset" hint stays exact without counting the whole file. Offsets are
    skipped without storing skipped lines (time, not memory).

    The offset-out-of-range error is the one path that reads to EOF: its
    message reports the total line count, which the old whole-file
    implementation could know for free.
    """
    selected: list[tuple[int, str, bool]] = []
    lines_seen = 0
    has_more = False
    cancelled = False
    # Characters already reserved for rendered lines. Bounding this (not just
    # the line count) keeps memory and the model-facing size constant even
    # when a page would hold many long lines.
    used = 0

    try:
        with target.open("rb") as handle:
            for number, (line, oversized) in enumerate(
                iter_file_lines(handle, scan_cancel), start=1
            ):
                lines_seen = number
                if number < offset:
                    continue
                # Rendered cost of this line: "N: " prefix, the text, the
                # ellipsis the display layer may add, and the newline.
                cost = len(str(number)) + 2 + len(line) + 1 + 1
                if len(selected) >= limit or used + cost > READ_PAGE_CHARS:
                    # This line exists but does not fit: the file continues.
                    has_more = True
                    break
                selected.append((number, line, oversized))
                used += cost
    except ScanCancelled:
        cancelled = True
    except BinaryFile:
        # read treats binary input as an error; grep skips and counts it.
        raise ValueError(f"Cannot read binary file: {target}") from None

    if not cancelled:
        if lines_seen == 0:
            if offset > 1:
                raise ValueError(f"Offset out of range: {target} has 0 lines")
            return f"Read file {target}, 0 lines"
        if not has_more and offset > lines_seen:
            # The read reached EOF, so lines_seen is the true total.
            raise ValueError(
                f"Offset out of range: {target} has {lines_seen} lines"
            )

    body: list[str] = []
    if selected:
        end = offset + len(selected) - 1
        body.append(f"Read file {target}, lines {offset}-{end}")
        for number, line, oversized in selected:
            if oversized:
                # The reader capped this line; the ellipsis tells the model
                # the visible text is a prefix, not the whole line.
                line = line[:READ_MAX_LINE_CHARS] + "…"
            body.append(f"{number}: {line}")
    if has_more:
        body.append(
            f"[Output truncated. Continue reading with offset: "
            f"{offset + len(selected)}]"
        )
    if cancelled:
        body.append("[Read stopped: cancellation requested]")
    return "\n".join(body)


def read_file(
    path: str,
    offset: int = 1,
    limit: int = READ_DEFAULT_LIMIT,
    *,
    scan_cancel: threading.Event | None = None,
) -> str:
    """Read a file or directory.

    Files return `line: content`; directories return a paged entry list.
    File reads stream: memory is bounded by the page size and the per-line
    cap, not by the file size. ``limit`` is clamped to ``READ_MAX_LIMIT``.
    """
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise ValueError("offset must be an integer")
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("limit must be an integer")
    if offset < 1:
        raise ValueError("offset must be >= 1")
    if limit < 1:
        raise ValueError("limit must be >= 1")
    # Clamp instead of failing, matching the shell timeout policy: the model
    # may ask for more than the output cap can ever show.
    limit = min(limit, READ_MAX_LIMIT)

    target = absolute_path(path)
    if target.is_dir():
        return _read_directory(target, offset, limit)
    if not target.is_file():
        raise FileNotFoundError(f"File not found: {target}")
    return _read_file_page(target, offset, limit, scan_cancel)


def _read_directory(target: Path, offset: int, limit: int) -> str:
    entries = [entry for entry in sorted(target.iterdir(), key=lambda p: p.name)]
    if not entries:
        if offset > 1:
            raise ValueError(f"Offset out of range: {target} has 0 entries")
        return f"Read directory {target}, 0 entries"
    if offset > len(entries):
        raise ValueError(f"Offset out of range: {target} has {len(entries)} entries")

    page: list[str] = []
    used = 0
    for entry in entries[offset - 1 : offset - 1 + limit]:
        line = f"{entry}/" if entry.is_dir() else str(entry)
        # Same character budget as file pages: a directory of long paths must
        # not build an unbounded result before the dispatcher cap applies.
        # The first entry is always kept so a page can never come back empty
        # while entries remain.
        if page and used + len(line) + 1 > READ_PAGE_CHARS:
            break
        page.append(line)
        used += len(line) + 1
    end = offset + len(page) - 1
    body = [f"Read directory {target}, entries {offset}-{end}"]
    body.extend(page)
    if end < len(entries):
        body.append(f"[Output truncated. Continue reading with offset: {end + 1}]")
    return "\n".join(body)


READ_TOOL = Tool(
    name="read",
    description=(
        "Read a file or directory. Files return `line: content`; "
        "directories return a non-recursive entry list; use offset/limit for "
        f"large files or directories (default: start at 1, at most "
        f"{READ_DEFAULT_LIMIT} lines/entries). "
        "Prefer this over shell cat / head / tail / ls."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute file or directory path to read",
            },
            "offset": {
                "type": "integer",
                "minimum": 1,
                "description": "Starting line or directory entry (1-based; default 1)",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": READ_MAX_LIMIT,
                "description": (
                    "Maximum lines/entries to return "
                    f"(default {READ_DEFAULT_LIMIT}, max {READ_MAX_LIMIT})"
                ),
            },
        },
        "required": ["path"],
    },
    func=read_file,
    risk=ToolRisk.LOW,
    path_rule=PathRule(("path",), outside_action=ToolPermission.CONFIRM),
    inject=("scan_cancel",),
)

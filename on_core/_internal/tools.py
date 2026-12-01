"""Tool layer: Tool definitions, toolbox, built-in workspace tools, and skill tool.

Each tool lives in one place: the implementation function is followed directly by
the module-level `Tool` constant that names it, describes it to the model, and
points at the function. `default_tools()` is only the ordered collection of those
constants.

read / write / edit / shell / glob / grep. ``read`` handles both files and
non-recursive directory listings.
Names, parameters, and output style follow OpenCode's core tool set.
"""

from __future__ import annotations

import asyncio
import codecs
import fnmatch
import inspect
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, BinaryIO, Callable, Iterator, Protocol

from .agent import ToolRisk
from .shell.executor import LocalShellExecutor, ShellBackend, ShellExecutor
from .skills import (
    SKILL_FILENAME,
    skill_body_from_markdown,
    skill_roots,
    skill_structure,
)

# Model-facing cap applied to every tool result (head 70% + tail 30% plus a
# marker). 60k fits build/test logs; per-tool overrides remain possible via
# Tool.max_output_chars, but every built-in tool now shares this budget.
MAX_OUTPUT_CHARS = 60_000
SKILL_FILE_MAX_BYTES = 1_000_000  # bound a single bundled-file read
# Leave room for headers and continuation notices so the dispatcher's
# MAX_OUTPUT_CHARS truncation never cuts a skill page.
SKILL_FILE_MAX_PAGE_CHARS = MAX_OUTPUT_CHARS - 6_000
SHELL_TIMEOUT_MS = 120_000
SHELL_TIMEOUT_MAX_MS = 600_000
# Shell pages its own result so its single truncation marker fits under the
# shared model-facing budget (MAX_OUTPUT_CHARS = 60k): 40k + 18k + marker <
# 60k, so the dispatcher's generic truncation never cuts a shell result again.
SHELL_HEAD_CHARS = 40_000
SHELL_TAIL_CHARS = 18_000
# Shared by `read` and the skill tool's file mode: one page of lines/entries.
READ_DEFAULT_LIMIT = 5_000
READ_MAX_LINE_CHARS = 2_000  # truncate long lines in read to protect context
# One page is bounded by BOTH a line count and a character budget:
# - the line count lets short-line files (logs, lists) page further per call;
# - the character budget keeps memory and the model-facing size constant when
#   lines are long, so a big limit cannot blow up memory before the
#   dispatcher cap applies. The budget leaves room for the header and the
#   continuation hint, so a read result is always under MAX_OUTPUT_CHARS and
#   the dispatcher's generic truncation never cuts it.
READ_MAX_LIMIT = 10_000
READ_PAGE_CHARS = MAX_OUTPUT_CHARS - 2_000
# Streaming read chunk. Large enough to keep syscall overhead low, small
# enough that a cancelled scan notices quickly.
_READ_CHUNK = 64 * 1024
# Lines are split on CRLF, lone CR, or LF - the separators str.splitlines()
# recognizes for real-world text files. Exotic Unicode separators (U+2028,
# U+0085, ...) are not recognized by the byte-streaming reader.
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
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
GLOB_DEFAULT_LIMIT = 100  # default max files returned by glob
# A result page never needs more than this; larger requests are clamped so a
# huge tree cannot fill memory with matching paths (same policy as read).
GLOB_MAX_LIMIT = 10_000


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, object]  # hand-written JSON Schema
    func: Callable[..., str | Awaitable[str]]
    # Risk only gates plan mode (LOW allowed, else denied). build mode runs every
    # non-shell tool regardless of risk; shell is gated by the permission engine.
    risk: ToolRisk = ToolRisk.HIGH
    # Model-facing output cap applied by ToolManager.execute. Shell raises it;
    # every other tool keeps the generic bound.
    max_output_chars: int = MAX_OUTPUT_CHARS


class SubagentRunner(Protocol):
    """Starts one isolated child session for the chosen profile name.

    The session layer supplies this callback, so tools.py never imports
    SessionRuntime, sees the parent runtime values, or resolves a profile.
    """

    def __call__(
        self,
        *,
        agent: str | None,
        prompt: str,
    ) -> Awaitable[str]: ...


def _absolute(path: str) -> Path:
    """Return an absolute path; tools never join paths against a root.

    The session's pre_tool_use path policy normalizes arguments before the tool
    runs. A relative value here means that step did not run, so fail loudly
    instead of resolving against the process working directory.
    """
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    target = Path(path)
    if not target.is_absolute():
        raise ValueError(
            "tool path must be absolute; pre_tool_use must normalize it"
        )
    return target


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = text[: int(limit * 0.7)]
    tail = text[-int(limit * 0.3) :]
    removed = len(text) - limit
    return f"{head}\n... (output too long, {removed} chars omitted) ...\n{tail}"


# ---- read -----------------------------------------------------------------


class _ScanCancelled(Exception):
    """Internal signal: the turn was cancelled; stop the streaming scan.

    Raised inside streaming generators and swallowed by the tool function,
    which then returns whatever it selected so far with an explicit notice.
    A public exception would turn a cancelled turn into an ``Error:`` tool
    result, which is not what a user-initiated Stop means.
    """


class _BinaryFile(Exception):
    """Internal signal: a consumed chunk contained NUL, so the file is binary.

    Readers decide what that means: ``read`` turns it into the public
    "Cannot read binary file" error, while ``grep`` skips the file and counts
    it in the result instead of aborting the whole search.
    """


def _iter_file_lines(
    handle: BinaryIO,
    scan_cancel: threading.Event | None = None,
    *,
    max_chars: int = READ_MAX_LINE_CHARS,
) -> Iterator[tuple[str, bool]]:
    """Yield ``(text, oversized)`` per line without loading the whole file.

    Memory stays constant regardless of file size:

    - bytes are read in ``_READ_CHUNK`` pieces and decoded incrementally, so
      a multi-GB file never exists as one byte string;
    - at most ``max_chars`` characters of the current line are retained; the
      rest is counted and dropped (``oversized`` says so). A single line of
      1 GB therefore costs one chunk plus one capped line, not 1 GB;
    - only the current line is buffered, never the whole file.

    ``max_chars`` is the retention budget: ``read`` uses the display cap
    (2000), ``grep`` uses a much larger search cap so matching still sees
    most of a long line. Either way the budget is a constant.

    Line separators: CRLF, lone CR, and LF (the common subset of
    ``str.splitlines()``). A trailing ``"\\r"`` is held back until the next
    chunk (or EOF), because it may be the first half of a CRLF split across a
    chunk boundary.

    Binary detection covers the bytes actually read: a NUL in any consumed
    chunk raises ``_BinaryFile``. Bytes after the caller stops reading are not
    inspected, which is the price of not reading the whole file.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    # A "\r" seen at the end of a decoded chunk. It may pair with the next
    # chunk's leading "\n" (CRLF) or stand alone (lone CR); only the next
    # chunk can tell.
    pending_cr = ""
    line: list[str] = []  # retained characters of the current line
    line_chars = 0  # characters seen in this line (retained + dropped)
    oversized = False  # this line had more than READ_MAX_LINE_CHARS chars
    started = False  # any character since the last terminator

    def take(text: str) -> None:
        """Append text to the current line, honoring the retention cap."""
        nonlocal line_chars, oversized, started
        if not text:
            return
        started = True
        if line_chars >= max_chars:
            # Cap already reached: keep scanning for the terminator but never
            # grow the line again.
            oversized = True
            return
        keep = max_chars - line_chars
        if len(text) > keep:
            oversized = True
            text = text[:keep]
        line.append(text)
        line_chars += len(text)

    while True:
        chunk = handle.read(_READ_CHUNK)
        if not chunk:
            break
        if scan_cancel is not None and scan_cancel.is_set():
            raise _ScanCancelled
        if b"\x00" in chunk:
            raise _BinaryFile
        text = pending_cr + decoder.decode(chunk)
        pending_cr = ""
        if text.endswith("\r"):
            # Hold the CR until the next chunk proves CRLF vs lone CR.
            pending_cr, text = "\r", text[:-1]
        position = 0
        for match in _NEWLINE_RE.finditer(text):
            take(text[position : match.start()])
            yield "".join(line), oversized
            line, line_chars, oversized, started = [], 0, False, False
            position = match.end()
        take(text[position:])

    # EOF. A held CR is a lone trailing CR: it terminates the last line, the
    # same way str.splitlines() treats "a\r".
    if pending_cr:
        yield "".join(line), oversized
        line, line_chars, oversized, started = [], 0, False, False
    # Flush the incremental decoder: it may still hold an incomplete UTF-8
    # sequence, which decodes to a replacement character.
    take(decoder.decode(b"", final=True))
    if started:
        # A file that does not end in a separator has a final unsaved line;
        # a file ending in a separator has nothing after it (splitlines()
        # semantics: "a\n" is one line, not two).
        yield "".join(line), oversized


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
                _iter_file_lines(handle, scan_cancel), start=1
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
    except _ScanCancelled:
        cancelled = True
    except _BinaryFile:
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

    target = _absolute(path)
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
)


# ---- glob -----------------------------------------------------------------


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

    base = _absolute(path)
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
)


# ---- grep -----------------------------------------------------------------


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

    base = _absolute(path)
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
                    _iter_file_lines(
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
        except _BinaryFile:
            # Binary files contribute no matches; the count tells the model
            # they were not searched (paths would be noise: images, archives).
            binary_skipped += 1
            continue
        except OSError:
            unreadable.append(target_path)
            continue
        except _ScanCancelled:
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
)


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

    target = _absolute(path)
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
)


# ---- write ----------------------------------------------------------------


def write_file(path: str, content: str) -> str:
    """Write a file (overwrite existing content, create parent directories)."""
    if not isinstance(content, str):
        raise ValueError("content must be a string")
    target = _absolute(path)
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
)


# ---- shell ----------------------------------------------------------------


def _shell_timeout_seconds(timeout: object) -> float:
    """Normalize a model-supplied timeout (ms) to bounded seconds.

    The JSON schema is advisory only, so clamp at runtime: missing, zero,
    negative, boolean, or non-integer values fall back to the default; anything
    above the cap is bounded. There is no unlimited option.
    """
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        timeout = SHELL_TIMEOUT_MS
    return min(timeout, SHELL_TIMEOUT_MAX_MS) / 1000


async def run_shell(
    command: str,
    workdir: str,
    timeout: int = SHELL_TIMEOUT_MS,
    shell_executor: ShellExecutor | None = None,
) -> str:
    """Run a shell command; timeout is in milliseconds (bounded).

    Argument validation and result formatting stay here; the actual process is
    owned by the injected executor, so a sandbox backend can replace the local
    one without changing the tool contract.
    """
    # The model supplies an absolute workdir. The seatbelt profile remains the
    # shell boundary and limits writes to the workspace/temp roots.
    if not isinstance(command, str):
        raise ValueError("command must be a string")
    cwd = _absolute(workdir)
    if not cwd.is_dir():
        raise NotADirectoryError(f"Working directory does not exist: {cwd}")
    timeout_seconds = _shell_timeout_seconds(timeout)
    # The session injects its selected backend through ToolManager. Direct
    # callers (tests, hosts) default to the local backend.
    executor = (
        shell_executor if shell_executor is not None else LocalShellExecutor()
    )

    # Backends return an unformatted ShellResult. Keep timeout/exit-code/output
    # formatting here so local, seatbelt, and future backends share one
    # model-facing contract.
    result = await executor.run(command, cwd, timeout_seconds)
    if result.timed_out:
        message = f"Error: command timed out after {int(timeout_seconds * 1000)} ms"
        partial = result.output.rstrip()
        return f"{message}\n{partial}" if partial else message
    output = result.output.rstrip()
    if result.truncated:
        # One honest marker: the executor counted the bytes it had to drop,
        # and head+tail+marker stays under MAX_OUTPUT_CHARS so the dispatcher
        # cap never truncates this a second time.
        marker = (
            f"... (output truncated: {result.omitted_bytes} bytes omitted; "
            f"head and tail kept) ..."
        )
        # rstrip() can shrink a whitespace-heavy tail below head+tail; slicing
        # then would overlap and duplicate text. Keep it whole in that case.
        if len(output) > SHELL_HEAD_CHARS + SHELL_TAIL_CHARS:
            output = (
                f"{output[:SHELL_HEAD_CHARS]}\n{marker}\n"
                f"{output[-SHELL_TAIL_CHARS:]}"
            )
        else:
            output = f"{output}\n{marker}"
    if result.exit_code not in (None, 0):
        output += f"\n(exit code {result.exit_code})"
    return output or "(no output)"


SHELL_TOOL_NAME = "shell"

SHELL_TOOL = Tool(
    name=SHELL_TOOL_NAME,
    description=(
        "Run a shell command and return its output. It runs through the configured "
        "shell backend; see `shell_backend` in `<agent status>`. Use absolute "
        "paths; the sandbox backend governs what the command can access. Prefer "
        "dedicated tools; use shell only for operations that truly need it, "
        "such as tests, builds, git, or package managers. "
        "workdir sets the working directory (do not use cd); "
        f"timeout is in milliseconds (default {SHELL_TIMEOUT_MS}, max {SHELL_TIMEOUT_MAX_MS})."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": (
                    "Command to execute. Use absolute paths for files you "
                    "create, modify, or delete."
                ),
            },
            "workdir": {
                "type": "string",
                "description": "Absolute working directory",
            },
            "timeout": {
                "type": "integer",
                "minimum": 1,
                "maximum": SHELL_TIMEOUT_MAX_MS,
                "description": (
                    "Timeout in milliseconds "
                    f"(default {SHELL_TIMEOUT_MS}, max {SHELL_TIMEOUT_MAX_MS})"
                ),
            },
        },
        "required": ["command", "workdir"],
    },
    func=run_shell,
    risk=ToolRisk.HIGH,
)


# ---- skill ----------------------------------------------------------------

# Owned by the tool layer; other modules import this instead of defining a copy.
SKILL_TOOL_NAME = "skill"


def _skill_page(
    lines: list[str],
    offset: int,
    limit: int,
    max_chars: int = SKILL_FILE_MAX_PAGE_CHARS,
) -> tuple[str, int, int, bool]:
    """Select a line page that fits ``max_chars``.

    Returns ``(text, start_line, end_line, truncated)``. A line that alone
    exceeds the page budget raises ValueError: line offsets cannot continue
    inside a line, so returning a clipped line would silently lose data.
    """
    if not lines:
        if offset > 1:
            raise ValueError("Offset out of range: the file has 0 lines")
        return "", 1, 0, False
    if offset > len(lines):
        raise ValueError(f"Offset out of range: the file has {len(lines)} lines")

    page: list[str] = []
    used = 0
    for line in lines[offset - 1 : offset - 1 + limit]:
        cost = len(line) + (1 if page else 0)
        if page and used + cost > max_chars:
            break
        if not page and cost > max_chars:
            raise ValueError(
                f"Line {offset} is too long to display "
                f"({len(line)} chars; page budget {max_chars}); "
                "use the shell tool in build mode"
            )
        page.append(line)
        used += cost

    end = offset + len(page) - 1
    return "\n".join(page), offset, end, end < len(lines)


def load_skill(
    name: str,
    workspace: Path,
    user_skills_dir: Path,
    file: str | None = None,
    offset: int = 1,
    limit: int = READ_DEFAULT_LIMIT,
) -> str:
    """Load one skill by name; project-level skills shadow user-level ones.

    Without ``file`` the result includes the bundled-file structure and the
    first page of the SKILL.md body. With ``file`` it includes only that
    bundled file; the body and structure are not repeated. Long text is paged
    by line, and a truncated page ends with the next ``offset``.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"unknown skill '{name}'")
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"unknown skill '{name}'")
    if file is not None and not isinstance(file, str):
        raise ValueError("file must be a string")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 1:
        raise ValueError("offset must be an integer >= 1")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be an integer >= 1")

    # Highest priority first: project-level wins; user-level is the fallback.
    errors: list[Exception] = []
    for root, scope in reversed(skill_roots(workspace, user_skills_dir)):
        try:
            root = root.resolve()
        except OSError:
            continue
        skill_directory = root / name
        if skill_directory.is_symlink() or not skill_directory.is_dir():
            continue
        try:
            skill_file = (skill_directory / SKILL_FILENAME).resolve()
        except OSError:
            continue
        if not skill_file.is_relative_to(root) or not skill_file.is_file():
            continue
        try:
            text = skill_file.read_text(encoding="utf-8")
            body, body_line = skill_body_from_markdown(text, skill_directory)
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(exc)
            continue

        if file is not None:
            # `file` is model-supplied and untrusted: keep it relative to the
            # validated skill directory. Directory skills can bundle files
            # outside the workspace, which the read tool cannot reach. Hidden
            # and ignored entries are only hidden from the structure listing;
            # a known path stays readable here.
            if not file or Path(file).is_absolute():
                raise ValueError(
                    "file must be a relative path inside the skill directory"
                )
            base = skill_directory.resolve()
            target = (base / file).resolve()
            if not target.is_relative_to(base):
                raise ValueError("file escapes the skill directory")
            if target.is_dir():
                raise IsADirectoryError(f"File is a directory: {file}")
            if not target.is_file():
                raise FileNotFoundError(f"File not found in skill '{name}': {file}")
            if target.stat().st_size > SKILL_FILE_MAX_BYTES:
                raise ValueError(
                    f"File is too large to read "
                    f"(max {SKILL_FILE_MAX_BYTES} bytes): {file}"
                )
            data = target.read_bytes()
            if b"\x00" in data:
                raise ValueError(f"Cannot read binary file: {file}")
            content = data.decode("utf-8", errors="replace")
            lines = content.splitlines()
            page, start, end, truncated = _skill_page(lines, offset, limit)
            header = (
                f"File: {file} (lines {start}-{end} of {len(lines)})"
                if lines
                else f"File: {file} (0 lines)"
            )
            parts = [
                f"Skill: {name}",
                f"Scope: {scope}",
                f"Base directory: {base}",
                header,
            ]
            if page:
                parts.extend(["", page])
            if truncated:
                parts.extend(
                    [
                        "",
                        (
                            "[Output truncated. Continue reading with "
                            f"offset: {end + 1}]"
                        ),
                    ]
                )
            return "\n".join(parts)

        # Structure is metadata, not content: list paths only, and keep the
        # listing bounded so a large skill cannot flood the context. Hidden
        # entries and ignored directories are skipped for display; file mode
        # can still read a known path.
        structure = skill_structure(skill_directory)
        parts = [
            f"Skill: {name}",
            f"Scope: {scope}",
            f"Base directory: {skill_directory}",
        ]
        if structure.entries:
            lines = ["Structure:", *(f"  {entry}" for entry in structure.entries)]
            if structure.truncated:
                lines.append(
                    f"  ... (structure limited to {len(structure.entries)} entries)"
                )
            if structure.depth_truncated:
                lines.append("  ... (deeper entries not listed)")
            parts.extend(["", "\n".join(lines)])

        # Page the body with the same line offsets as `file=SKILL.md`, so the
        # continuation notice indexes the raw SKILL.md file.
        header = "\n".join(parts)
        body_budget = max(MAX_OUTPUT_CHARS - len(header) - 500, 1_000)
        body_lines = body.splitlines()
        page, _start, end, truncated = _skill_page(
            body_lines, 1, len(body_lines), body_budget
        )
        parts.extend(["", page])
        if truncated:
            parts.extend(
                [
                    "",
                    (
                        '[Output truncated. Continue with file="SKILL.md" '
                        f"offset={body_line + end}]"
                    ),
                ]
            )
        return "\n".join(parts)

    if errors:
        raise errors[-1]
    raise ValueError(f"unknown skill '{name}'")


SKILL_TOOL = Tool(
    name=SKILL_TOOL_NAME,
    description=(
        "Load a skill's instructions and bundled-file structure, or read "
        "one bundled file. Omit `file` to load the skill: returns its "
        "scope, base directory, a bounded structure listing of bundled "
        "files, and the first page of the SKILL.md instructions. Set "
        "`file` to a path relative to the skill's base directory to read "
        "that one file instead; the instructions and structure are not "
        "returned again. Long content is returned in pages; a truncated "
        "result ends with the offset to use next, and `offset`/`limit` "
        "control paging. `file` only reads text; to execute a bundled "
        "script, use the shell tool with an absolute path under the base "
        "directory."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": (
                    "Exact skill name from the available skills list"
                ),
            },
            "file": {
                "type": "string",
                "description": (
                    "Optional. Omit to load the skill itself (structure + "
                    "instructions). Set to a path relative to the skill base "
                    "directory, e.g. 'references/spec.md', to read that one "
                    "bundled file instead. The body and structure are not "
                    "repeated in file mode. Must not be absolute or leave the "
                    "skill directory. Reading does not execute scripts. Use "
                    "`offset` and `limit` to page through a long file."
                ),
            },
            "offset": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "With `file`: 1-based line to start from (default 1). "
                    "Use the value from a truncated result's continuation "
                    "notice. Ignored when `file` is omitted."
                ),
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "With `file`: maximum lines per page "
                    f"(default {READ_DEFAULT_LIMIT}). Ignored when "
                    "`file` is omitted."
                ),
            },
        },
        "required": ["name"],
    },
    func=load_skill,
    risk=ToolRisk.LOW,
)


# ---- subagent -------------------------------------------------------------

# Owned by the tool layer; other modules import this instead of defining a copy.
SUBAGENT_TOOL_NAME = "subagent"


async def run_subagent(
    description: str,
    prompt: str,
    subagent_runner: SubagentRunner | None = None,
    agent: str | None = None,
) -> str:
    """Validate the request and hand the chosen agent name to the runner."""
    if not isinstance(description, str):
        raise ValueError("description must be a string")
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    if agent is not None and not isinstance(agent, str):
        raise ValueError("agent must be a string")
    if not description.strip():
        raise ValueError("description must not be empty")
    if not prompt.strip():
        raise ValueError("prompt must not be empty")
    if subagent_runner is None:
        raise ValueError("subagent runner is not available; cannot delegate")

    return await subagent_runner(
        agent=agent or None,
        prompt=f"Delegated task: {description}\n\n{prompt}",
    )


def make_subagent_tool(
    choices: Mapping[str, str],
    *,
    max_parallel: int,
) -> Tool:
    """Build the delegation tool from the session's agent choices.

    ``choices`` maps profile names to one-line descriptions. The tool only
    forwards the chosen name; the parent session resolves it to a profile.
    ``max_parallel`` is scheduling policy supplied by the caller.
    """
    if not choices:
        raise ValueError("subagent choices must not be empty")

    names = list(choices)
    available = "; ".join(
        f"{name}: {description.rstrip('.')}"
        for name, description in choices.items()
    )
    return Tool(
        name=SUBAGENT_TOOL_NAME,
        description=(
            "Delegate a focused, self-contained task to an independent subagent. "
            "For independent tasks, emit multiple subagent calls in one response; "
            f"up to {max_parallel} can run concurrently. "
            "Do not mix subagent calls with ordinary tool calls in one response. "
            f"Available agents: {available}. "
            "The final report is returned as the tool result."
        ),
        parameters={
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Short task label (3-5 words)",
                },
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "Complete task context and expected report; the subagent "
                        "cannot see the parent conversation"
                    ),
                },
                "agent": {
                    "type": "string",
                    "enum": names,
                    "default": names[0],
                    "description": "Subagent profile to use",
                },
            },
            "required": ["description", "prompt"],
        },
        func=run_subagent,
        risk=ToolRisk.LOW,
    )


# ---- Toolbox --------------------------------------------------------------


def default_tools() -> list[Tool]:
    """Built-in tool set in prompt order, including the skill loader."""
    return [
        READ_TOOL,
        GLOB_TOOL,
        GREP_TOOL,
        EDIT_TOOL,
        WRITE_TOOL,
        SHELL_TOOL,
        SKILL_TOOL,
    ]


# Keys the manager injects itself. Model-supplied values are dropped so a
# hallucinated or injected argument cannot replace the session's backends.
_INJECTED_TOOL_KEYS = frozenset(
    {
        "workspace",
        "subagent_runner",
        "user_skills_dir",
        "shell_executor",
    }
)

# Only skill discovery still needs the project root; paths are absolute.
_WORKSPACE_TOOL_NAMES = frozenset({SKILL_TOOL_NAME})


class ToolManager:
    """Holds the tool set and the session's shell backend.

    Build schemas, execute by name, normalize errors, and inject the per-session
    runtime dependencies (workspace for skill discovery, subagent runner,
    skills root, shell backend) into otherwise stateless tools.
    """

    def __init__(
        self,
        workspace: Path,
        tools: list[Tool] | None = None,
        *,
        subagent_runner: SubagentRunner | None = None,
        user_skills_dir: Path | None = None,
        shell_backend: ShellBackend | None = None,
    ):
        self.workspace = workspace.resolve()
        # Bound to the owning session; it reads live config/effort when called.
        self._subagent_runner = subagent_runner
        # Supplied by the owning session; the tool layer never reads config.
        self._user_skills_dir = user_skills_dir
        # The session supplies the selected backend; None uses run_shell's
        # local fallback for standalone ToolManager tests.
        self._shell_backend = shell_backend
        selected = tools or default_tools()
        self._tools = {tool.name: tool for tool in selected}

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def shell_backend(self) -> ShellBackend | None:
        """The selected shell backend, if the owning session supplied one."""
        return self._shell_backend

    @property
    def shell_backend_status(self) -> str:
        """Model-facing shell backend status.

        The fallback matches run_shell's local executor when no backend was
        injected (standalone ToolManager use).
        """
        if self._shell_backend is None:
            return "local (unsandboxed)"
        return self._shell_backend.status

    def set_shell_backend(self, backend: ShellBackend) -> None:
        """Replace the shell backend used by subsequent calls.

        The session calls this when the sandbox mode changes. ToolManager owns
        the binding while Tool definitions stay stateless, so tools.py never
        imports SessionRuntime or reads config.
        """
        self._shell_backend = backend

    def schemas(self) -> list[dict[str, object]]:
        """Return the tools parameter for the LLM.

        Read-only tools (risk LOW) get a "Read-only." description prefix so
        the model can tell which tools plan mode allows from the schemas
        alone; risk stays the single source of truth.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": (
                        f"Read-only. {tool.description}"
                        if tool.risk is ToolRisk.LOW
                        else tool.description
                    ),
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    async def execute(
        self,
        name: str,
        args: dict[str, object],
    ) -> str:
        """Execute a tool; any exception becomes Error text so the model can recover.

        The session's pre_tool_use path policy normalizes declared path
        arguments to absolute paths before this method runs. Standalone callers
        must pass absolute paths themselves.
        """
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool {name}"
        kwargs = {
            key: value
            for key, value in args.items()
            if key not in _INJECTED_TOOL_KEYS
        }
        if name == SUBAGENT_TOOL_NAME:
            # The subagent tool delegates through the parent-bound runner and
            # never operates on the workspace itself.
            if self._subagent_runner is not None:
                kwargs["subagent_runner"] = self._subagent_runner
        if name in _WORKSPACE_TOOL_NAMES:
            kwargs["workspace"] = self.workspace
        if name == SKILL_TOOL_NAME and self._user_skills_dir is not None:
            kwargs["user_skills_dir"] = self._user_skills_dir
        if name == SHELL_TOOL_NAME and self._shell_backend is not None:
            kwargs["shell_executor"] = self._shell_backend.executor
        try:
            if inspect.iscoroutinefunction(tool.func):
                result = await tool.func(**kwargs)
            else:
                # Blocking file/subprocess tools must not block the event loop.
                result = await asyncio.to_thread(tool.func, **kwargs)
        except Exception as exc:
            # Do not raise: that would abort the turn. Feed the error back as text.
            return f"Error: {type(exc).__name__}: {exc}"
        # Bound output so it cannot flood the following context. Tools may
        # declare a larger cap; shell already truncated itself against it.
        return _truncate(str(result), tool.max_output_chars)

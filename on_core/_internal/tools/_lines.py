"""Streaming line reader shared by read and grep."""

from __future__ import annotations

import codecs
import re
import threading
from collections.abc import Iterator
from typing import BinaryIO

# Streaming read chunk. Large enough to keep syscall overhead low, small
# enough that a cancelled scan notices quickly.
_READ_CHUNK = 64 * 1024
# Lines are split on CRLF, lone CR, or LF - the separators str.splitlines()
# recognizes for real-world text files. Exotic Unicode separators (U+2028,
# U+0085, ...) are not recognized by the byte-streaming reader.
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
READ_MAX_LINE_CHARS = 2_000  # truncate long lines in read to protect context


class ScanCancelled(Exception):
    """Internal signal: the turn was cancelled; stop the streaming scan.

    Raised inside streaming generators and swallowed by the tool function,
    which then returns whatever it selected so far with an explicit notice.
    A public exception would turn a cancelled turn into an ``Error:`` tool
    result, which is not what a user-initiated Stop means.
    """


class BinaryFile(Exception):
    """Internal signal: a consumed chunk contained NUL, so the file is binary.

    Readers decide what that means: ``read`` turns it into the public
    "Cannot read binary file" error, while ``grep`` skips the file and counts
    it in the result instead of aborting the whole search.
    """


def iter_file_lines(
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
    chunk raises ``BinaryFile``. Bytes after the caller stops reading are not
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
            raise ScanCancelled
        if b"\x00" in chunk:
            raise BinaryFile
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

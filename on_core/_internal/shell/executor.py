"""Shell execution backends.

Call flow
---------
::

    SessionRuntime
      -> make_shell_backend(workspace, CoreConfig.shell_backend_mode)
      -> ToolManager(shell_backend=backend)
      -> run_shell(command, ..., shell_executor=backend.executor)
      -> backend.executor.run(command, cwd, timeout_s)
      -> ShellResult -> run_shell formats output / exit code / timeout

``permissions.py`` decides *whether* a tool may run. This module decides *where*
and *how* a shell command runs. A sandbox backend therefore replaces only the
second half; the permission layer never needs platform sandbox details.

Backends:

- ``LocalShellExecutor``: non-interactive ``bash -c`` (COMSPEC on Windows),
  no isolation.
- ``SeatbeltShellExecutor`` (macOS, in ``seatbelt.py``): OS-level SBPL profile.
- Future bwrap/container backends implement the same ``ShellExecutor`` protocol.

The command environment comes from ``environment.shell_environment()``: a
one-time login-shell snapshot on POSIX, or the inherited environment on Windows
and when the probe is disabled. ``bash -c`` itself never reads rc files.
"""

from __future__ import annotations

import asyncio
import locale
import os
import shutil
import signal
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ...config import SHELL_BACKEND_MODE_CHOICES
from .environment import shell_environment

# Bound taskkill cleanup so a wedged process tree cannot stall the turn.
_TASKKILL_TIMEOUT_S = 5.0

# Shell output retention budgets, bytes per stream. The read loop keeps the
# first _HEAD_BYTES plus a rolling window of the last _TAIL_BYTES and discards
# the middle, so memory stays constant regardless of how much a command
# prints. Sized to cover the model-facing character slice even in the worst
# case of 4 bytes per UTF-8 char (40k chars -> 160KB, 18k -> 72KB).
_HEAD_BYTES = 192 * 1024
_TAIL_BYTES = 96 * 1024
# Smaller than _TAIL_BYTES so no single chunk can exceed the tail budget.
_READ_CHUNK = 16 * 1024
# Output written after the command exits (by processes it left running) is not
# part of its result; bound the wait for pipe EOF so a background process
# holding the pipe cannot stall the turn.
_EXIT_DRAIN_GRACE_S = 2.0


# ===========================================================================
# Public data types
# ===========================================================================


@dataclass(frozen=True)
class ShellResult:
    """Outcome of one shell command.

    ``output`` is combined stdout+stderr, already decoded and bounded: when a
    stream exceeds the retention budget its middle bytes are read (to keep the
    pipe flowing) and discarded. ``truncated`` says that happened and
    ``omitted_bytes`` counts the discarded bytes. ``exit_code`` is the shell's
    status, or None when the command was killed by timeout. Backends do not
    format this for the model; ``run_shell()`` does that so every backend
    returns the same shape.
    """

    output: str
    exit_code: int | None
    timed_out: bool = False
    truncated: bool = False
    omitted_bytes: int = 0


class ShellExecutor(Protocol):
    """Run one shell command in an already-resolved working directory.

    The caller guarantees ``cwd`` exists and is inside the workspace. The
    executor owns spawning, timeout/cancellation cleanup, and decoding; it must
    not apply approval policy.
    """

    async def run(
        self,
        command: str,
        cwd: Path,
        timeout_s: float,
    ) -> ShellResult: ...


@dataclass(frozen=True)
class ShellBackend:
    """One selected executor plus the status the model is allowed to see.

    ``status`` is inserted into ``<agent status>`` as ``shell_backend``. It must
    be honest: "seatbelt (...)" means writes are confined, "local (unsandboxed)"
    means no OS-level confinement, and "unavailable (sandbox required)" means
    shell calls fail closed.
    """

    name: str
    executor: ShellExecutor
    sandboxed: bool
    status: str


# ===========================================================================
# Output decoding and process lifecycle
# ===========================================================================


def _decode_output(data: bytes) -> str:
    """Decode command output as UTF-8, falling back to the locale encoding.

    Many tools emit UTF-8 regardless of locale, while native Windows commands
    emit the ANSI code page (for example GBK on Chinese Windows). Trying
    strict UTF-8 first keeps both readable; the fallback replaces any bytes
    the locale encoding cannot map.
    """
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode(
            locale.getpreferredencoding(False) or "utf-8",
            errors="replace",
        )


async def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    """Kill the command's whole process group, including grandchildren.

    A shell command such as ``pytest`` or ``npm`` runs as a child/grandchild of
    the process started here. Killing only the direct child orphans the real
    command. On POSIX the child leads a new session, so ``killpg`` reaps the
    tree. On Windows, ``taskkill /T`` walks the process tree and is bounded so
    cleanup cannot stall the turn.

    No early return on ``proc.returncode``: the leader may have exited while
    grandchildren still hold the pipes (post-exit drain). The group id stays
    valid until every member dies, so killpg must still run; an empty group
    raises ProcessLookupError, which is swallowed below.
    """
    try:
        if sys.platform == "win32":
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(killer.wait(), _TASKKILL_TIMEOUT_S)
            except asyncio.TimeoutError:
                killer.kill()
                await killer.wait()
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


@dataclass
class _StreamCapture:
    """Bounded collector for one pipe: the first head bytes plus a rolling tail."""

    head: bytearray = field(default_factory=bytearray)
    tail: deque[bytes] = field(default_factory=deque)
    tail_bytes: int = 0
    total: int = 0

    def feed(self, chunk: bytes) -> None:
        self.total += len(chunk)
        if len(self.head) < _HEAD_BYTES:
            self.head += chunk[: _HEAD_BYTES - len(self.head)]
        self.tail.append(chunk)
        self.tail_bytes += len(chunk)
        while self.tail_bytes > _TAIL_BYTES and len(self.tail) > 1:
            self.tail_bytes -= len(self.tail.popleft())

    def snapshot(self) -> tuple[bytes, bytes, int]:
        return bytes(self.head), b"".join(self.tail), self.total


async def _drain_stream(
    stream: asyncio.StreamReader,
    capture: _StreamCapture,
) -> None:
    """Read one pipe to EOF, keeping only the bounded windows.

    Every byte must be read: a full pipe blocks the child on write. Reading
    and retaining are separate concerns here - the middle bytes are consumed
    and dropped immediately.
    """
    while chunk := await stream.read(_READ_CHUNK):
        capture.feed(chunk)


async def _drain_after_exit(readers: list[asyncio.Task[None]]) -> None:
    """Reap the pipe readers once the command has exited.

    Pipes close when the process group is gone, so this is normally instant.
    A background process the command left behind may still hold a pipe; the
    bounded grace turns that into "report what the command itself produced"
    instead of waiting forever for EOF.
    """
    try:
        await asyncio.wait_for(asyncio.gather(*readers), _EXIT_DRAIN_GRACE_S)
    except asyncio.TimeoutError:
        # wait_for cancelled the gather, which cancelled the readers.
        await asyncio.gather(*readers, return_exceptions=True)


def _compose_result(
    out: _StreamCapture,
    err: _StreamCapture,
    *,
    exit_code: int | None,
    timed_out: bool = False,
) -> ShellResult:
    """Rebuild the retained output from the head/tail views of each stream.

    The views overlap when a stream is shorter than their combined budget.
    Both describe known offsets of the same byte stream, so the duplicated
    prefix is removed by length arithmetic - never by comparing content, since
    legitimate repeated output must survive.
    """
    parts: list[str] = []
    omitted = 0
    truncated = False
    for capture in (out, err):
        head, tail, total = capture.snapshot()
        overlap = max(0, len(head) + len(tail) - total)
        kept = head + tail[overlap:]
        truncated = truncated or total > _HEAD_BYTES + _TAIL_BYTES
        omitted += total - len(kept)
        # Decode after the byte-level splice: a character cut by the head/tail
        # junction is whole again; only real truncation splits one in half.
        parts.append(_decode_output(kept))
    return ShellResult(
        output=parts[0] + parts[1],
        exit_code=exit_code,
        timed_out=timed_out,
        truncated=truncated,
        omitted_bytes=omitted,
    )


async def _wait_for_process(
    proc: asyncio.subprocess.Process,
    timeout_s: float,
) -> ShellResult:
    """Wait for a spawned command and normalize timeout/cancellation.

    This is the single place where local and sandboxed backends share process
    lifecycle behavior:

    - normal exit -> bounded combined output plus exit code;
    - timeout -> kill the process group, reap it, and return the output
      captured so far with ``timed_out`` set;
    - cancellation (desktop Stop) -> kill/reap and re-raise ``CancelledError``
      so the turn loop can propagate the stop.

    Pipes are drained concurrently while the command runs. The timeout wraps
    only ``proc.wait()``: cancelling it must not cancel the readers, or the
    output captured so far would be lost with the timeout.
    """
    if proc.stdout is None or proc.stderr is None:
        raise RuntimeError("shell process was started without pipes")
    out = _StreamCapture()
    err = _StreamCapture()
    readers = [
        asyncio.create_task(_drain_stream(proc.stdout, out)),
        asyncio.create_task(_drain_stream(proc.stderr, err)),
    ]
    try:
        await asyncio.wait_for(proc.wait(), timeout_s)
        # Inside the try on purpose: a Stop arriving during this post-exit
        # drain must still kill the leftover process group, exactly as it did
        # when communicate() (which also waits for EOF) sat inside the try.
        # _drain_after_exit swallows its own grace timeout, so only the
        # proc.wait() timeout reaches the TimeoutError branch below.
        await _drain_after_exit(readers)
    except asyncio.TimeoutError:
        # The child is still alive. Kill the whole group before reaping so
        # grandchildren are not orphaned.
        await _kill_process_group(proc)
        await proc.wait()
        await _drain_after_exit(readers)
        return _compose_result(out, err, exit_code=None, timed_out=True)
    except asyncio.CancelledError:
        # Stop must actually stop the command, not just abandon the await.
        await _kill_process_group(proc)
        await proc.wait()
        for reader in readers:
            reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)
        raise
    # stdout and stderr are concatenated in exit order; decoding tolerates
    # UTF-8 tools and native Windows code pages.
    return _compose_result(out, err, exit_code=proc.returncode)


# ===========================================================================
# Command shell: non-interactive bash
# ===========================================================================

# The project deliberately executes commands with bash only. There is no
# /bin/sh or zsh fallback: if bash is missing, failing loudly is safer than
# silently changing shell semantics.
#
# bash is resolved lazily on the first command, not at import: the login-shell
# environment snapshot (which may add the directory holding bash to PATH) is
# only ready once a session starts. The result is cached for the process
# because the snapshot PATH is fixed (BUG-009).
_FIXED_BASH = Path("/bin/bash")
_resolved_bash: str | None = None


def _resolve_bash(env: dict[str, str]) -> str:
    """Return the bash executable, resolving once from the snapshot PATH.

    ``/bin/bash`` wins when present (macOS and most Linux), so those systems
    never depend on PATH. Otherwise bash is searched in the snapshot's PATH,
    which covers setups where bash lives only in a login-profile directory
    (NixOS, FreeBSD). The first successful resolution is cached; a failure
    raises and is not cached, so a later call can retry.
    """
    global _resolved_bash
    if _resolved_bash is not None:
        return _resolved_bash
    if _FIXED_BASH.is_file():
        _resolved_bash = str(_FIXED_BASH)
        return _resolved_bash
    found = shutil.which("bash", path=env.get("PATH"))
    if found is None:
        raise RuntimeError(
            "bash is required for shell commands but was not found; "
            "install bash or add it to PATH"
        )
    _resolved_bash = found
    return found


def _shell_argv(command: str, env: dict[str, str]) -> tuple[str, ...]:
    """Argv for one command in a non-interactive bash process.

    ``-c`` runs one command and exits. We intentionally do not use ``-i`` or
    ``-l``: loading the user's interactive rc files would execute aliases,
    functions, plugins, and other personal setup for every command. Commands
    stay predictable and the app stays simple.

    ``env`` is the cached login-shell snapshot from ``shell_environment()``;
    its PATH is used to locate bash. ``bash`` itself still does not read rc
    files or expand aliases.
    """
    return (_resolve_bash(env), "-c", command)


# ===========================================================================
# Local backend
# ===========================================================================


class LocalShellExecutor:
    """Run commands with no OS-level confinement.

    On POSIX this uses non-interactive ``bash -c`` via ``_shell_argv()`` (the
    same shell as the seatbelt backend). On Windows it uses COMSPEC. This class
    is used for ``shell_backend_mode="off"`` and for platforms without a sandbox
    backend.
    """

    async def run(
        self,
        command: str,
        cwd: Path,
        timeout_s: float,
    ) -> ShellResult:
        # start_new_session makes the shell a session leader, so timeout/Stop
        # can kill the whole process group; on Windows, _kill_process_group
        # uses taskkill /T instead. The environment is the cached login-shell
        # snapshot (or the inherited environment on Windows / when disabled).
        env = await shell_environment()
        kwargs = {
            "cwd": cwd,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": env,
            "start_new_session": (sys.platform != "win32"),
        }
        if sys.platform == "win32":
            proc = await asyncio.create_subprocess_shell(command, **kwargs)
        else:
            proc = await asyncio.create_subprocess_exec(
                *_shell_argv(command, env), **kwargs
            )
        return await _wait_for_process(proc, timeout_s)


class UnavailableShellExecutor:
    """Fail closed when ``require`` is selected but no sandbox exists.

    Shell calls raise; ``ToolManager.execute`` converts the exception into an
    ``Error: ...`` tool result, so the model can fall back to file tools while
    the session stays alive. The status line says the shell is unavailable.
    """

    def __init__(self, reason: str) -> None:
        self._reason = reason

    async def run(
        self,
        command: str,
        cwd: Path,
        timeout_s: float,
    ) -> ShellResult:
        raise RuntimeError(
            f"shell sandbox required but unavailable: {self._reason}"
        )


# ===========================================================================
# Backend selection
# ===========================================================================


def _seatbelt_available() -> bool:
    """Check for the macOS ``sandbox-exec`` binary.

    The binary is deprecated but still shipped. Checking for the executable
    rather than an OS version keeps the backend usable until Apple removes it,
    and lets tests force availability deterministically.
    """
    if sys.platform != "darwin":
        return False
    path = Path("/usr/bin/sandbox-exec")
    return path.is_file() and os.access(path, os.X_OK)


def make_shell_backend(workspace: Path, mode: str) -> ShellBackend:
    """Select the executor and model-facing status for one session.

    Selection order:

    - ``off`` always uses the local shell, without probing the platform;
    - macOS with ``sandbox-exec`` uses seatbelt (for both ``auto`` and
      ``require``);
    - otherwise ``auto`` falls back to local with an explicit unsandboxed
      status, while ``require`` returns a fail-closed executor.

    The status strings are the only shell-backend signal the model receives, so
    they must stay accurate about isolation.
    """
    # CoreConfig validates this too; keep the factory safe for direct callers.
    if mode not in SHELL_BACKEND_MODE_CHOICES:
        choices = ", ".join(SHELL_BACKEND_MODE_CHOICES)
        raise ValueError(
            f"unknown shell sandbox mode '{mode}'; expected: {choices}"
        )

    # Resolve once: sandbox profiles and run_shell both operate on resolved
    # paths, and macOS resolves /tmp to /private/tmp.
    workspace = Path(workspace).expanduser().resolve()

    # Explicit opt-out: do not even probe for a sandbox binary.
    if mode == "off":
        return ShellBackend(
            name="local",
            executor=LocalShellExecutor(),
            sandboxed=False,
            status="local (unsandboxed)",
        )

    if _seatbelt_available():
        # Import lazily so non-macOS platforms never load the seatbelt module.
        from .seatbelt import SeatbeltShellExecutor

        return ShellBackend(
            name="seatbelt",
            executor=SeatbeltShellExecutor(workspace),
            sandboxed=True,
            status=(
                "seatbelt (writes: workspace, temp; sensitive reads/writes denied)"
            ),
        )

    reason = f"no shell sandbox backend is available on {sys.platform}"
    if mode == "require":
        # require means no silent downgrade: every shell call fails closed.
        return ShellBackend(
            name="unavailable",
            executor=UnavailableShellExecutor(reason),
            sandboxed=False,
            status="unavailable (sandbox required)",
        )

    # auto is best-effort: run locally, but make the lack of isolation explicit
    # in the status line the model sees.
    return ShellBackend(
        name="local",
        executor=LocalShellExecutor(),
        sandboxed=False,
        status="local (unsandboxed; sandbox unavailable)",
    )

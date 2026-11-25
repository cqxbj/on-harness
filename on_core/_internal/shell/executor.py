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
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ...config import SHELL_BACKEND_MODE_CHOICES
from .environment import shell_environment

# Bound taskkill cleanup so a wedged process tree cannot stall the turn.
_TASKKILL_TIMEOUT_S = 5.0


# ===========================================================================
# Public data types
# ===========================================================================


@dataclass(frozen=True)
class ShellResult:
    """Outcome of one shell command.

    ``output`` is combined stdout+stderr, already decoded. ``exit_code`` is the
    shell's status, or None when the command was killed by timeout. Backends do
    not format this for the model; ``run_shell()`` does that so every backend
    returns the same shape.
    """

    output: str
    exit_code: int | None
    timed_out: bool = False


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
    """
    if proc.returncode is not None:
        return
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


async def _wait_for_process(
    proc: asyncio.subprocess.Process,
    timeout_s: float,
) -> ShellResult:
    """Wait for a spawned command and normalize timeout/cancellation.

    This is the single place where local and sandboxed backends share process
    lifecycle behavior:

    - normal exit -> decoded combined output plus exit code;
    - timeout -> kill the process group, reap it, and set ``timed_out``;
    - cancellation (desktop Stop) -> kill/reap and re-raise ``CancelledError``
      so the turn loop can propagate the stop.
    """
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout_s)
    except asyncio.TimeoutError:
        # wait_for cancelled communicate(), but the child is still alive.
        # Kill the whole group before reaping so grandchildren are not orphaned.
        await _kill_process_group(proc)
        await proc.wait()
        return ShellResult(output="", exit_code=None, timed_out=True)
    except asyncio.CancelledError:
        # Stop must actually stop the command, not just abandon the await.
        await _kill_process_group(proc)
        await proc.wait()
        raise
    # stdout and stderr are concatenated in process order; decoding tolerates
    # UTF-8 tools and native Windows code pages.
    output = _decode_output(out or b"") + _decode_output(err or b"")
    return ShellResult(output=output, exit_code=proc.returncode)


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

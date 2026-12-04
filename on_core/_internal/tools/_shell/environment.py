"""Login-shell environment snapshot for model shell calls.

Why this module exists
----------------------
A desktop app launched from Finder receives launchd's minimal environment:

    PATH=/usr/bin:/bin:/usr/sbin:/sbin

Model shell commands run as non-interactive ``bash -c`` (no rc files, no
aliases), so bash alone cannot recover the user's Homebrew / pyenv / venv PATH.
The result is that ``python3`` inside the packaged app is the system interpreter
while the same command in Terminal uses another Python.

This module reads the user's login shell environment **once per app process**,
merges it over the inherited environment, and caches the result. Every shell
command then runs in that snapshot, which matches how dsh desktop handles the
same problem.

What is read
------------
Candidates are tried in order:

1. the account's login shell from passwd (not ``$SHELL``),
2. ``/bin/zsh``,
3. ``/bin/bash``,
4. ``/bin/sh``.

Each candidate runs::

    <shell> -ilc "printf '\\0MARKER\\0'; command env -0 || exit 1; printf '\\0MARKER\\0'"

``-i`` loads interactive rc files, ``-l`` loads login files, and ``-c`` runs the
dump. Output outside the two markers (prompts, rc banners) is ignored. A
candidate fails when the probe times out, when ``env -0`` fails (for example an
``env`` without NUL support), or when the dump between the markers is empty.
Each candidate has a 10-second timeout; a timeout kills the whole process group
and moves on to the next candidate. If every candidate fails, the inherited
environment is used unchanged.

What is merged
--------------
The login shell's variables overwrite the inherited ones, except:

- ``PWD`` / ``OLDPWD`` / ``SHLVL`` / ``_``: describe the probe shell, not the
  user's configuration;
- the probe-only variables below;
- ``FLET_*``: owned by the launcher / Flet runtime.

``os.environ`` itself is never modified. ``shell_environment()`` returns a copy
so an executor can add its own variables (for example cache directories) without
corrupting the cached snapshot.

Windows
-------
Windows GUI launches already inherit the registry environment, so the probe is
skipped and ``os.environ`` is returned.

Testing / debugging
-------------------
Set ``ON_HARNESS_SHELL_ENV=off`` to skip the probe and use the inherited
environment. The test suite sets this by default so tests never execute the
developer's personal shell configuration.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# A unique marker makes rc output (prompts, banners, warnings) distinguishable
# from the environment dump. The dump is NUL-separated, so the marker is printed
# as `\0MARKER\0` and can be found as a standalone split element.
_MARKER = "__ON_HARNESS_LOGIN_ENV__"
_MARKER_BYTES = _MARKER.encode("utf-8")

# One candidate must not block the app for long; the probe is best-effort.
_TIMEOUT_S = 10.0

# Prevent common interactive rc hooks from blocking a non-terminal read.
_PROBE_ENV = {
    "DISABLE_AUTO_UPDATE": "true",
    "ZSH_TMUX_AUTOSTARTED": "true",
    "ZSH_TMUX_AUTOSTART": "false",
}

# Variables produced by the probe shell itself, not by the user's configuration.
_EXCLUDED_KEYS = frozenset(
    {"PWD", "OLDPWD", "SHLVL", "_", *_PROBE_ENV}
)

# The launcher owns these names; a login shell must not replace them.
_LAUNCHER_PREFIXES = ("FLET_",)

# Escape hatch for tests and for diagnosing a slow/broken rc file.
_DISABLE_ENV = "ON_HARNESS_SHELL_ENV"

_FALLBACK_SHELLS = ("/bin/zsh", "/bin/bash", "/bin/sh")

# The probe runs once per process. The task is created on the running event
# loop and shared by every session and subagent.
_environment_task: asyncio.Task[dict[str, str]] | None = None


def _login_shell_candidates() -> tuple[Path, ...]:
    """Return existing login-shell candidates in priority order.

    The account entry comes from passwd, not ``$SHELL``: a Finder-launched app
    may have no ``SHELL``, and the account record is the stable source. Fixed
    fallbacks keep the probe useful when passwd is unavailable or the recorded
    shell does not exist.
    """
    if sys.platform == "win32":
        return ()

    candidates: list[Path] = []
    try:
        import pwd

        account_shell = pwd.getpwuid(os.getuid()).pw_shell
        if account_shell:
            candidates.append(Path(account_shell).expanduser())
    except (ImportError, KeyError, OSError):
        # No passwd entry: fixed fallbacks below are still useful.
        pass

    candidates.extend(Path(path) for path in _FALLBACK_SHELLS)

    result: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        result.append(resolved)
    return tuple(result)


def _parse_env_dump(stdout: bytes) -> dict[str, str] | None:
    """Extract variables printed between the two markers.

    NUL-separated output is split first; the marker appears as its own element.
    Anything before the first marker or after the last is rc noise and ignored.
    Returns ``None`` when both markers are not present.
    """
    parts = stdout.split(b"\0")
    marker_indexes = [
        index for index, part in enumerate(parts) if part == _MARKER_BYTES
    ]
    if len(marker_indexes) < 2:
        return None

    first, last = marker_indexes[0], marker_indexes[-1]
    values: dict[str, str] = {}
    for entry in parts[first + 1 : last]:
        key, separator, value = entry.partition(b"=")
        if not separator or not key:
            continue
        values[key.decode("utf-8", errors="replace")] = value.decode(
            "utf-8", errors="replace"
        )
    return values


def _merge_environment(
    base: dict[str, str],
    shell: dict[str, str],
) -> dict[str, str]:
    """Overlay login-shell variables on the inherited environment.

    Shell values win, except for probe-session keys and launcher-owned names.
    The inputs are not modified.
    """
    merged = dict(base)
    for key, value in shell.items():
        if not key or key in _EXCLUDED_KEYS:
            continue
        if key.startswith(_LAUNCHER_PREFIXES):
            continue
        merged[key] = value
    return merged


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Kill a probe shell and its descendants after a timeout.

    The probe shell starts a new session, so ``killpg`` reaches any helper the
    user's rc files started. Windows never reaches this path (the probe is
    skipped there), but the fallback keeps the helper total.
    """
    if proc.returncode is not None:
        return
    try:
        if sys.platform == "win32":
            proc.kill()
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _read_shell_environment(
    shell: Path,
    base: dict[str, str],
) -> dict[str, str] | str:
    """Run one login shell and return its environment, or a failure reason.

    A string return value means this candidate failed and the caller should try
    the next one. The shell's stderr is discarded because interactive rc files
    often print prompts/warnings there; only the marked stdout region is parsed.
    An empty dump is rejected even with a zero exit code: a successful login
    shell always exports at least ``PATH``/``HOME``, so an empty result means
    ``env -0`` did not actually run (older ``env`` builds lack ``-0``).
    """
    script = (
        f"printf '\\0{_MARKER}\\0'; "
        "command env -0 || exit 1; "
        f"printf '\\0{_MARKER}\\0'"
    )
    env = dict(base)
    env.update(_PROBE_ENV)

    try:
        proc = subprocess.Popen(
            [str(shell), "-ilc", script],
            cwd=Path.home(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            start_new_session=(sys.platform != "win32"),
        )
    except OSError as exc:
        return str(exc)

    try:
        stdout, _ = proc.communicate(timeout=_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        try:
            proc.communicate(timeout=2)
        except (subprocess.TimeoutExpired, OSError):
            pass
        return "timeout"

    if proc.returncode != 0:
        return f"exit {proc.returncode}"

    parsed = _parse_env_dump(stdout or b"")
    if parsed is None:
        return "unparsed"
    if not parsed:
        # A successful login shell cannot have an empty environment; an empty
        # marked region means `env -0` produced nothing (e.g. unsupported flag).
        return "empty dump"
    return parsed


def _read_login_environment(base: dict[str, str]) -> dict[str, str]:
    """Try each login-shell candidate and return the first merged environment.

    Never raises: all failures fall back to ``base`` so a broken shell profile
    cannot prevent the app from starting.
    """
    if sys.platform == "win32":
        return base

    candidates = _login_shell_candidates()
    if not candidates:
        logger.warning("shell env: no login shell candidates; using inherited env")
        return base

    for shell in candidates:
        result = _read_shell_environment(shell, base)
        if isinstance(result, dict):
            return _merge_environment(base, result)
        logger.debug("shell env: %s failed: %s", shell, result)

    logger.warning("shell env: all candidates failed; using inherited env")
    return base


def _is_disabled() -> bool:
    """Whether the probe is disabled for this process."""
    value = os.environ.get(_DISABLE_ENV, "").strip().lower()
    return value in {"0", "off", "false", "no"}


async def shell_environment() -> dict[str, str]:
    """Return the cached login-shell environment for model shell commands.

    The first call creates a background thread for the probe; later calls await
    the same task. A copy is returned so callers can add their own variables
    without mutating the cache. Read-only callers should treat the result as a
    normal environment mapping.

    The snapshot is process-wide and intentionally not refreshed: changing
    ``.zshrc`` or the account's login shell takes effect after the app restarts.
    """
    global _environment_task

    base = dict(os.environ)
    if sys.platform == "win32" or _is_disabled():
        return base

    if _environment_task is None:
        _environment_task = asyncio.create_task(
            asyncio.to_thread(_read_login_environment, base)
        )

    try:
        resolved = await _environment_task
    except asyncio.CancelledError:
        # The app is shutting down; do not leave a cancelled task cached.
        _environment_task = None
        raise
    except Exception:  # defensive: the probe must not break the session
        logger.exception("shell env: probe failed; using inherited env")
        _environment_task = None
        return dict(os.environ)

    return dict(resolved)

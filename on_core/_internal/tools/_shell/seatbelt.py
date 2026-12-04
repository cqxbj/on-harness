"""macOS seatbelt shell backend.

Implementation flow
-------------------
1. ``executor.make_shell_backend()`` selects this class on macOS when
   ``/usr/bin/sandbox-exec`` exists and the mode is ``auto`` or ``require``.
2. Construction resolves the workspace, temp root, and sensitive paths, then
   builds one SBPL profile. The values are passed to ``sandbox-exec`` as ``-D``
   parameters; they are never interpolated into the profile text.
3. Each ``run()`` builds a child environment (redirecting tool caches into the
   writable temp root), builds the sandbox argv, spawns::

       sandbox-exec -D ... -p <profile> bash -c <command>

   and hands the process to ``executor._wait_for_process()``. That helper owns
   timeout, cancellation, process-group cleanup, and output decoding.
4. ``run_shell()`` formats the returned ``ShellResult`` (timeout / exit code),
   and ``ToolManager`` truncates it before it becomes the tool result.

What the profile enforces
-------------------------
- Writes are allowed only under the workspace, the temp root,
  ``/private/tmp``, ``/dev/null``, and the ``/dev/fd`` entries, and never to
  sensitive paths; everything else is denied at the syscall level.
- Reads and writes are denied for the credential paths returned by
  ``default_sensitive_paths()``. The denies come last, so they hold even when
  a sensitive path sits inside the workspace.
- Network access is allowed unless ``allow_network=False``.

This is a convenience boundary for a local coding agent, not a full sandbox:
reads outside the denied paths remain allowed, and it depends on the deprecated
but still available ``sandbox-exec`` binary.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Sequence

from .... import config as core_config
from .environment import shell_environment
from .executor import ShellResult, _shell_argv, _wait_for_process

SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")
CACHE_DIR_NAME = "on-harness-shell-cache"
_MACOS_TMP = Path("/private/tmp")


# ===========================================================================
# Default sensitive paths
# ===========================================================================


def default_sensitive_paths() -> tuple[Path, ...]:
    """Credential locations the sandbox refuses to read or write.

    Only ``config.json`` itself is denied, not the whole config directory:
    user-level skills live under ``<config dir>/skills`` and their bundled
    scripts must stay readable so ``shell`` can run them. These are only
    defaults; callers (or tests) can pass a different list, and every path is
    resolved before it reaches the profile.
    """
    home = Path.home()
    return (
        home / ".ssh",
        home / ".aws",
        home / ".gnupg",
        home / ".netrc",
        home / ".git-credentials",
        Path(core_config.user_config_path()),
    )


# ===========================================================================
# SBPL profile
# ===========================================================================


def _build_profile(sensitive_count: int, allow_network: bool) -> str:
    """Build the SBPL profile applied to every command.

    SBPL applies matching rules in order and the **last match wins**. The order
    below is therefore the security model:

    1. start from normal macOS defaults so Python, git, compilers, etc. can run;
    2. deny every filesystem write;
    3. re-allow writes under the workspace and temp roots, plus the
       character devices shells and git open for writing;
    4. deny reads and writes of sensitive paths *after* the broad allow, so
       they stay protected even when they sit inside the workspace;
    5. optionally deny network last.

    Only the *number* of sensitive paths is baked into the text; the actual
    values arrive at spawn time as ``SENSITIVE_0``... parameters.
    """
    lines = [
        "(version 1)",
        # Normal process execution, reads, mach lookups, etc.
        "(allow default)",
        # Deny writes everywhere first, then carve out the writable roots.
        # The later allow wins because sandbox-exec uses the last matching rule.
        "(deny file-write*)",
        "(allow file-write*",
        '  (subpath (param "WORKSPACE"))',
        '  (subpath (param "TEMP"))',
        # /tmp is a symlink to /private/tmp on macOS, so match the resolved path.
        f'  (subpath "{_MACOS_TMP}"))',
        # Character devices sit outside the writable roots, but shells and
        # tools depend on them: redirects to /dev/null, git opening
        # /dev/null read/write, and scripts writing to /dev/stdout,
        # /dev/stderr, or /dev/fd/N. Writing through /dev/fd only duplicates
        # an fd the process already holds, so it grants no new reach.
        "(allow file-write-data",
        '  (literal "/dev/null")',
        '  (subpath "/dev/fd"))',
    ]
    if sensitive_count:
        # No later allow follows, so this deny wins over ``allow default`` and
        # over the workspace write allowance above: a sensitive path inside
        # the workspace (workspace=home) stays read- and write-denied.
        lines.append("(deny file-read* file-write*")
        for index in range(sensitive_count):
            lines.append(f'  (subpath (param "SENSITIVE_{index}"))')
        lines.append(")")
    if not allow_network:
        # Keep this last so it overrides the network access from allow default.
        lines.append("(deny network*)")
    return "\n".join(lines)


# ===========================================================================
# Executor
# ===========================================================================


class SeatbeltShellExecutor:
    """Run shell commands inside a macOS seatbelt profile."""

    def __init__(
        self,
        workspace: Path,
        *,
        temp_root: Path | None = None,
        sensitive_paths: Sequence[Path] | None = None,
        allow_network: bool = True,
    ) -> None:
        # ---- 1. Resolve every path once ----
        # sandbox-exec matches resolved paths, and macOS resolves /tmp to
        # /private/tmp. Resolving here keeps the profile and the command's
        # paths in agreement.
        self._workspace = Path(workspace).expanduser().resolve()
        self._temp_root = Path(
            temp_root if temp_root is not None else tempfile.gettempdir()
        ).expanduser().resolve()

        paths = (
            default_sensitive_paths()
            if sensitive_paths is None
            else tuple(sensitive_paths)
        )
        # Deduplicate after resolution: a repeated path would add a redundant
        # -D argument and an unused profile rule.
        self._sensitive_paths = tuple(
            dict.fromkeys(
                Path(path).expanduser().resolve() for path in paths
            )
        )
        self._allow_network = allow_network

        # ---- 2. Prepare the writable cache root ----
        # Tool caches must live under the writable temp root, otherwise pip,
        # npm, ruff, go, and uv fail with "Operation not permitted".
        self._cache_root = self._temp_root / CACHE_DIR_NAME

        # ---- 3. Build the profile once ----
        # The profile is fixed for this executor's lifetime. Only the -D values
        # are supplied per command, so building it once keeps run() cheap.
        self._profile = _build_profile(
            len(self._sensitive_paths), allow_network
        )

    @property
    def profile(self) -> str:
        """The generated SBPL text (diagnostics and tests)."""
        return self._profile

    async def run(
        self,
        command: str,
        cwd: Path,
        timeout_s: float,
    ) -> ShellResult:
        # ---- 1. Child environment ----
        # Start from the cached login-shell snapshot (the same environment the
        # local executor uses), then point common tool caches into the writable
        # temp root. HOME is left alone so tools can still read their normal
        # config (reads are broadly allowed).
        self._cache_root.mkdir(parents=True, exist_ok=True)
        cache = str(self._cache_root)
        env = await shell_environment()
        env.update(
            {
                # Pin the child's temp dir to the writable TEMP root. A login
                # shell may export TMPDIR elsewhere (e.g. $HOME/mytmp), which
                # the profile denies, so mktemp/tempfile would hit EPERM
                # (BUG-010). TMP/TEMP cover tools that read those instead.
                "TMPDIR": str(self._temp_root),
                "TMP": str(self._temp_root),
                "TEMP": str(self._temp_root),
                # XDG_CACHE_HOME covers many Unix tools.
                "XDG_CACHE_HOME": cache,
                "PIP_CACHE_DIR": f"{cache}/pip",
                "npm_config_cache": f"{cache}/npm",
                "GOCACHE": f"{cache}/go-build",
                "RUFF_CACHE_DIR": f"{cache}/ruff",
                "UV_CACHE_DIR": f"{cache}/uv",
            }
        )

        # ---- 2. Sandbox argv ----
        # Paths travel as -D key=value parameters, so they never need escaping
        # inside SBPL and a workspace name with spaces or quotes cannot change
        # the profile structure. The final argv is non-interactive bash -c;
        # the command stays one argv item.
        argv = [
            str(SANDBOX_EXEC),
            "-D",
            f"WORKSPACE={self._workspace}",
            "-D",
            f"TEMP={self._temp_root}",
        ]
        # These indices line up with the SENSITIVE_N rules in _build_profile().
        for index, path in enumerate(self._sensitive_paths):
            argv.extend(["-D", f"SENSITIVE_{index}={path}"])
        argv.extend(["-p", self._profile, *_shell_argv(command, env)])

        # ---- 3. Spawn ----
        # create_subprocess_exec (not create_subprocess_shell) keeps
        # sandbox-exec as the parent; start_new_session makes it a session
        # leader, so _kill_process_group() can reap the shell and all
        # grandchildren on timeout or Stop.
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            start_new_session=True,
        )

        # ---- 4. Wait, decode, and normalize timeout/cancellation ----
        return await _wait_for_process(proc, timeout_s)

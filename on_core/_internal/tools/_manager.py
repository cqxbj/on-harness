"""ToolManager: the tool layer's dispatcher, owned by one SessionRuntime."""

from __future__ import annotations

import asyncio
import inspect
import threading
from pathlib import Path

from ..agent import ToolRisk
from ._base import MAX_OUTPUT_CHARS, Tool
from ._shell.environment import shell_environment
from ._shell.executor import ShellBackend, make_shell_backend
from .edit import EDIT_TOOL, WRITE_TOOL
from .glob import GLOB_TOOL
from .grep import GREP_TOOL
from .read import READ_TOOL
from .shell import SHELL_TOOL
from .skill import SKILL_TOOL
from .subagent import SubagentRunner
from .web_fetch import WEB_FETCH_TOOL
from .web_search import WEB_SEARCH_TOOL


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = text[: int(limit * 0.7)]
    tail = text[-int(limit * 0.3) :]
    removed = len(text) - limit
    return f"{head}\n... (output too long, {removed} chars omitted) ...\n{tail}"


def default_tools() -> list[Tool]:
    """Built-in tool set in prompt order, including the skill loader."""
    return [
        READ_TOOL,
        GLOB_TOOL,
        GREP_TOOL,
        WEB_SEARCH_TOOL,
        WEB_FETCH_TOOL,
        EDIT_TOOL,
        WRITE_TOOL,
        SHELL_TOOL,
        SKILL_TOOL,
    ]


# Tools that a session can hide at runtime (web search is opt-in per session).
# Kept as names so the runtime can disable them without importing tool modules.
WEB_TOOL_NAMES = frozenset({WEB_SEARCH_TOOL.name, WEB_FETCH_TOOL.name})


# Keys the manager injects according to each Tool's ``inject`` declaration.
# Model-supplied values are dropped so a hallucinated or injected argument
# cannot replace the session's backends.
_INJECTED_TOOL_KEYS = frozenset(
    {
        "workspace",
        "subagent_runner",
        "user_skills_dir",
        "shell_executor",
        "scan_cancel",
    }
)


def _validate_tool_injections(tool: Tool) -> None:
    """Verify declared injection keys exist and match ``tool.func``'s signature."""
    unknown = set(tool.inject) - _INJECTED_TOOL_KEYS
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(
            f"tool '{tool.name}' declares unknown inject keys: {names}"
        )
    if "scan_cancel" in tool.inject and inspect.iscoroutinefunction(tool.func):
        raise ValueError(
            f"async tool '{tool.name}' cannot declare 'scan_cancel'"
        )
    params = inspect.signature(tool.func).parameters
    accepts_kwargs = any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    if accepts_kwargs:
        return
    missing = [key for key in tool.inject if key not in params]
    if missing:
        names = ", ".join(missing)
        raise ValueError(
            f"tool '{tool.name}' func does not accept injected parameters: {names}"
        )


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
        shell_backend_mode: str | None = None,
        shell_backend: ShellBackend | None = None,
    ):
        self.workspace = workspace.resolve()
        # Bound to the owning session; it reads live config/effort when called.
        self._subagent_runner = subagent_runner
        # Supplied by the owning session; the tool layer never reads config.
        self._user_skills_dir = user_skills_dir
        # The session passes the configured mode; backend selection and the
        # platform sandbox stay inside this package, so nothing above the tool
        # layer imports the shell machinery. An explicit backend overrides the
        # mode for tests/embedders; neither leaves run_shell's local fallback.
        if shell_backend is not None:
            self._shell_backend: ShellBackend | None = shell_backend
        elif shell_backend_mode is not None:
            self._shell_backend = make_shell_backend(
                self.workspace, shell_backend_mode
            )
        else:
            self._shell_backend = None
        selected = tools or default_tools()
        self._tools = {tool.name: tool for tool in selected}
        for tool in self._tools.values():
            _validate_tool_injections(tool)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def shell_backend(self) -> ShellBackend | None:
        """The selected shell backend, if a mode or backend was supplied."""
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

    def set_shell_backend_mode(self, mode: str) -> None:
        """Rebuild the shell backend after the configured sandbox mode changes.

        The session only forwards the new CoreConfig value; selection and
        platform probing stay in ``_shell.executor`` so no code above the tool
        layer needs to know about backends.
        """
        self._shell_backend = make_shell_backend(self.workspace, mode)

    async def warm_shell_environment(self) -> None:
        """Read the login-shell environment once, before the first command.

        Packaged apps inherit launchd's minimal environment, so this is where
        the user's PATH is recovered. The snapshot is process-wide and cached,
        and a failed probe falls back to the inherited environment. The session
        calls this at start so the first shell command does not pay the cost;
        later sessions and subagents reuse the snapshot.
        """
        await shell_environment()

    def set_subagent_runner(self, runner: SubagentRunner) -> None:
        """Bind the parent session's delegation callback after construction.

        The runner is a runtime method, so it cannot be supplied before the
        runtime exists; the factory wires it once the runtime is built.
        """
        self._subagent_runner = runner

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

        The session's pre_tool_use path policy validates declared path
        arguments as absolute before this method runs. Standalone callers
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
        dependencies: dict[str, object] = {
            "workspace": self.workspace,
            "user_skills_dir": self._user_skills_dir,
            "shell_executor": (
                self._shell_backend.executor
                if self._shell_backend is not None
                else None
            ),
            "subagent_runner": self._subagent_runner,
        }
        for key in tool.inject:
            if key == "scan_cancel":
                continue
            value = dependencies.get(key)
            if value is not None:
                kwargs[key] = value
        try:
            if inspect.iscoroutinefunction(tool.func):
                result = await tool.func(**kwargs)
            else:
                # Blocking file tools must not block the event loop. A Stop
                # cancels this await but cannot interrupt the running worker;
                # scan_cancel is the cooperative flag the scan loops poll, so
                # set it on cancellation to release the thread within a chunk.
                cancel = (
                    threading.Event()
                    if "scan_cancel" in tool.inject
                    else None
                )
                if cancel is not None:
                    kwargs["scan_cancel"] = cancel
                try:
                    result = await asyncio.to_thread(tool.func, **kwargs)
                except asyncio.CancelledError:
                    if cancel is not None:
                        cancel.set()
                    raise
        except Exception as exc:
            # Do not raise: that would abort the turn. Feed the error back as text.
            return f"Error: {type(exc).__name__}: {exc}"
        # Bound output so it cannot flood the following context. Tools may
        # declare a larger cap; shell already truncated itself against it.
        return _truncate(str(result), tool.max_output_chars)

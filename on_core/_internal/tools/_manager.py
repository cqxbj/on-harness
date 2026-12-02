"""ToolManager: the tool layer's dispatcher, owned by one SessionRuntime."""

from __future__ import annotations

import asyncio
import inspect
import threading
from pathlib import Path

from ..agent import ToolRisk
from ..shell.executor import ShellBackend
from ._base import MAX_OUTPUT_CHARS, Tool
from .edit import EDIT_TOOL, WRITE_TOOL
from .glob import GLOB_TOOL
from .grep import GREP_TOOL
from .read import READ_TOOL
from .shell import SHELL_TOOL, SHELL_TOOL_NAME
from .skill import SKILL_TOOL, SKILL_TOOL_NAME
from .subagent import SUBAGENT_TOOL_NAME, SubagentRunner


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
        "scan_cancel",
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
        # Tools whose func polls scan_cancel: on Stop the manager sets the
        # Event so the worker's scan stops within a chunk instead of running
        # to completion (a cancelled await cannot interrupt a running thread).
        self._cancellable = {
            tool.name
            for tool in self._tools.values()
            if "scan_cancel" in inspect.signature(tool.func).parameters
        }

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
        the binding while Tool definitions stay stateless, so the tool layer
        never imports SessionRuntime or reads config.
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
                # Blocking file tools must not block the event loop. A Stop
                # cancels this await but cannot interrupt the running worker;
                # scan_cancel is the cooperative flag the scan loops poll, so
                # set it on cancellation to release the thread within a chunk.
                cancel = threading.Event() if name in self._cancellable else None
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

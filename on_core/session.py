"""Public session API: a thin host-facing facade over the private runtime.

A Session is one conversation, not an application. Hosts normally create it
through ``create_session()``; direct construction around a private runtime is
for advanced integration and isolated tests. This module is the caller-facing
contract. Everything prefixed with an underscore is private and may change
without notice.

    Host / Desktop / TUI
       |                  ^
       | commands         | UIBridge events
       | snapshot()       |
       v                  |
    +--------------------------+
    |          Session         |   public API only
    +------------+-------------+
                 |
                 | delegates
                 v
    +--------------------------+
    |      SessionRuntime      |   on_core._internal.session.runtime
    | context | tools | config |
    | prompts | input | agents |
    +------------+-------------+
                 |
                 v
              run_turn

Public contract
---------------

Identity and read-only state
    session_id, parent_id
        parent_id is None for a primary session. A subagent child points at its
        parent's session_id and never exposes the subagent tool itself.
    snapshot() -> SessionSnapshot
        Fresh immutable snapshot of the current host-visible state.
    context_usage() -> UsageSnapshot
        Latest measured usage, or an estimated fallback when unavailable.
        Includes session-cumulative prompt-cache token counts and hit ratio
        when the provider reports them.
    commands() / suggest_files(partial) / skills()
        Read-only command, file, and skill metadata for the UI.

Lifecycle
    bind_ui_bridge(ui: UIBridge) -> None
        Bind exactly once, before the first run_prompt().
    start() -> None
    stop() -> None
    close() -> None
        Async and idempotent. close() also releases the provider connection;
        the host owns when each is called.

Commands
    submit(text: str) -> str | None
        Async; interpret composer text, execute a command, or run a prompt.
        Returns None for a command that does not start a turn.
    run_prompt(text: str) -> str
        Async; run one task directly and may raise ContextLimitReached.
    compact() -> CompactionResult
        Async; force-compact the conversation history.
    switch_agent(name: str) -> None
        Change the active AgentProfile; unknown names raise ValueError.
    set_reasoning_effort(effort: str) -> None
        Change the dynamic session option; CoreConfig is not replaced or saved.
    set_web_search_enabled(enabled: bool) -> None
        Opt in/out of the web tools for this session; they are hidden from the
        model's tool schemas while disabled. Takes effect on the next turn.
    apply_config(core_config: CoreConfig) -> None
        Apply one core config snapshot.

Events and extension
    During a command, the runtime pushes transient output through the bound
    UIBridge. Snapshot and query methods are the pull API. hooks is an advanced
    extension point, not part of the ordinary frontend contract. Register a
    hard-deny PreToolUseEvent handler with prepend=True so it runs before the
    built-in permission check and confirmation.

Concurrency
    Session is not thread-safe. Hosts must serialize submit(), run_prompt(),
    and compact() per session.

Public companion types
    SessionSnapshot, CoreConfig, UIBridge, AgentProfile, ApprovalMode,
    ToolPermission, CommandInfo, SkillInfo, CompactionResult, and
    ContextLimitReached. Raw history, Context, ToolManager, LLMClient,
    discovered skills, model objects, agents, and the turn loop are private.
"""

from __future__ import annotations

from pathlib import Path

from ._internal.agent import AgentProfile, ApprovalMode, ToolPermission
from ._internal.context import (
    CompactionResult,
    ContextLimitReached,
    UsageSnapshot,
    format_compaction_result,
)
from ._internal.factory import assemble_session as _assemble_session
from ._internal.input import CommandInfo
from ._internal.policy.hook import HookDispatcher as _HookDispatcher
from ._internal.session import SessionRuntime as _SessionRuntime
from ._internal.session import SessionSnapshot
from ._internal.skills import SkillInfo
from .callbacks import UIBridge
from .config import (
    REASONING_EFFORT_DEFAULT,
    WEB_SEARCH_DEFAULT_ENABLED,
    CoreConfig,
)

__all__ = [
    "AgentProfile",
    "ApprovalMode",
    "CommandInfo",
    "CompactionResult",
    "ContextLimitReached",
    "Session",
    "SessionSnapshot",
    "SkillInfo",
    "ToolPermission",
    "UsageSnapshot",
    "create_session",
    "format_compaction_result",
]


class Session:
    """Host-facing session API; implementation lives in the private runtime."""

    def __init__(self, runtime: _SessionRuntime) -> None:
        self._runtime = runtime

    @property
    def session_id(self) -> str:
        return self._runtime.session_id

    @property
    def parent_id(self) -> str | None:
        return self._runtime.parent_id

    @property
    def hooks(self) -> _HookDispatcher:
        """Advanced hook access; ordinary frontends should not need this."""
        return self._runtime.hooks

    def bind_ui_bridge(self, ui: UIBridge) -> None:
        self._runtime.bind_ui_bridge(ui)

    async def start(self) -> None:
        await self._runtime.start()

    async def stop(self) -> None:
        await self._runtime.stop()

    async def close(self) -> None:
        await self._runtime.close()

    async def submit(self, text: str) -> str | None:
        return await self._runtime.submit(text)

    async def run_prompt(self, text: str) -> str:
        return await self._runtime.run_prompt(text)

    async def compact(self) -> CompactionResult:
        return await self._runtime.compact()

    def switch_agent(self, name: str) -> None:
        self._runtime.switch_agent(name)

    def set_reasoning_effort(self, effort: str) -> None:
        self._runtime.set_reasoning_effort(effort)

    def set_web_search_enabled(self, enabled: bool) -> None:
        self._runtime.set_web_search_enabled(enabled)

    def apply_config(self, core_config: CoreConfig) -> None:
        self._runtime.apply_config(core_config)

    def snapshot(self) -> SessionSnapshot:
        return self._runtime.snapshot()

    def context_usage(self) -> UsageSnapshot:
        return self._runtime.context_usage()

    def commands(self) -> tuple[CommandInfo, ...]:
        return self._runtime.commands()

    def suggest_files(self, partial: str) -> tuple[str, ...]:
        return self._runtime.suggest_files(partial)

    def skills(self) -> tuple[SkillInfo, ...]:
        return self._runtime.skills()


def create_session(
    core_config: CoreConfig,
    workspace: Path,
    agents: dict[str, AgentProfile] | None = None,
    reasoning_effort: str = REASONING_EFFORT_DEFAULT,
    web_search_enabled: bool = WEB_SEARCH_DEFAULT_ENABLED,
) -> Session:
    """Assemble the core parts, inject them, and expose the public Session."""
    runtime = _assemble_session(
        core_config,
        workspace,
        parent_id=None,
        agents=agents,
        reasoning_effort=reasoning_effort,
        web_search_enabled=web_search_enabled,
    )
    return Session(runtime)

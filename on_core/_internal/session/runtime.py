"""Private session implementation behind :class:`on_core.session.Session`."""

from __future__ import annotations

import asyncio
import platform
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from ...callbacks import UIBridge, silent_ui
from ...config import (
    CONTEXT_STOP_PERCENT,
    REASONING_EFFORT_CHOICES,
    REASONING_EFFORT_DEFAULT,
    SUBAGENT_TIMEOUT_S,
    WEB_SEARCH_DEFAULT_ENABLED,
    CoreConfig,
)
from ..agent import AgentProfile, ApprovalMode, copy_agent_profiles
from ..context import (
    CompactionResult,
    UsageSnapshot,
    clear_context,
    clear_usage,
    format_compaction_result,
    get_context_system_prompt,
    new_context,
    set_context_system_prompt,
    summarize_context,
    update_limits,
    usage,
)
from ..input import CommandInfo, CommandSpec, InputInterpreter, InputOutcome
from ..llm import LLMClient, build_llm_client
from ..policy.context import ToolCallContext
from ..policy.hook import (
    HookDispatcher,
    PreToolUseEvent,
    SessionStartEvent,
    SessionStopEvent,
)
from ..policy.tool_policy import (
    check_tool_exists,
    check_tool_paths,
    check_tool_permission,
    check_web_enabled,
)
from ..prompts import COMPACTION_PROMPT, INIT_PROMPT, render_system_prompt
from ..skills import SkillInfo, SkillMeta
from ..tools import ToolManager
from .turn import run_turn

__all__ = [
    "SessionRuntime",
    "SessionSnapshot",
]


class ChildSessionFactory(Protocol):
    """Factory callback for spawning an isolated child SessionRuntime."""

    def __call__(
        self,
        core_config: CoreConfig,
        workspace: Path,
        *,
        parent_id: str | None = None,
        agents: dict[str, AgentProfile] | None = None,
        reasoning_effort: str = REASONING_EFFORT_DEFAULT,
        web_search_enabled: bool = WEB_SEARCH_DEFAULT_ENABLED,
        session_id: str | None = None,
    ) -> SessionRuntime: ...


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    """A point-in-time session state snapshot, never a live reference."""

    agent_names: tuple[str, ...]
    agent_name: str
    approval: ApprovalMode
    model_name: str
    reasoning_effort: str
    workspace: Path
    # Active shell backend and its confinement, e.g.
    # "seatbelt (writes: workspace, temp; sensitive reads/writes denied)".
    shell_backend: str
    # Per-session opt-in; when false the web tools are hidden from model schemas.
    web_search_enabled: bool = False


class SessionRuntime:
    """Private implementation coordinated by the public Session facade."""

    def __init__(
        self,
        *,
        core_config: CoreConfig,
        workspace: Path,
        llm_client: LLMClient,
        tool_manager: ToolManager,
        input_interpreter: InputInterpreter,
        skills: list[SkillMeta],
        project_instructions: str,
        agents: dict[str, AgentProfile],
        reasoning_effort: str = REASONING_EFFORT_DEFAULT,
        web_search_enabled: bool = WEB_SEARCH_DEFAULT_ENABLED,
        session_id: str | None = None,
        parent_id: str | None = None,
        subagent_profiles: dict[str, AgentProfile] | None = None,
        child_factory: ChildSessionFactory | None = None,
    ):
        if workspace is None:
            raise TypeError("workspace is required")
        self.session_id = session_id or uuid4().hex
        self.parent_id = parent_id

        # Independent roster; profiles are frozen, so only the mapping is copied.
        self._agents = copy_agent_profiles(agents)
        self._agent_name = next(iter(self._agents))
        self._core_config = core_config
        self.set_reasoning_effort(reasoning_effort)

        # Injected collaborators, assembled by the internal factory.
        self._llm_client = llm_client
        self._tool_manager = tool_manager
        # Web search is opt-in per session; the pre_tool_use hook gates calls.
        self._web_search_enabled = bool(web_search_enabled)
        self._input = input_interpreter
        self._skills = skills
        self._project_instructions = project_instructions
        self._child_factory = child_factory
        self._subagent_profiles = (
            copy_agent_profiles(subagent_profiles) if subagent_profiles else {}
        )
        if parent_id is None and child_factory is not None:
            self._tool_manager.set_subagent_runner(self._run_subagent)

        # The context owns the final prompt text; switching agents re-renders it
        # from the same skills/instructions, so the provider prefix stays stable.
        self._context = new_context(
            self._render_system_prompt(),
            core_config.context_window,
            core_config.compact_at_percent,
            CONTEXT_STOP_PERCENT,
        )

        self._ui_bridge = silent_ui()
        self._ui_bound = False
        self.hooks = HookDispatcher()
        self._register_hooks()
        self._session_started = False
        self._register_commands()

    # ------------------------------------------------------------------
    # Runtime: lifecycle
    # ------------------------------------------------------------------

    def bind_ui_bridge(self, ui: UIBridge) -> None:
        """Bind the UI bridge exactly once, before the first run_prompt()."""
        if self._ui_bound:
            raise RuntimeError("SessionRuntime UI bridge is already bound")
        self._ui_bridge = ui
        self._ui_bound = True

    async def start(self) -> None:
        """Warm the shell environment, then emit session_start once.

        The tool layer owns the login-shell snapshot; warming it here keeps the
        first shell command fast. A failed read falls back to the inherited
        environment and does not prevent the session from starting.
        """
        if self._session_started:
            return
        await self._tool_manager.warm_shell_environment()
        self._session_started = True
        await self.hooks.emit(
            SessionStartEvent(str(self._tool_manager.workspace)),
        )

    async def stop(self) -> None:
        """Emit session_stop once, when the session closes."""
        if not self._session_started:
            return
        self._session_started = False
        await self.hooks.emit(SessionStopEvent("shutdown"))

    async def close(self) -> None:
        """Stop the session and release its provider connection."""
        await self.stop()
        close = getattr(self._llm_client, "close", None)
        if close is not None:
            await close()

    # ------------------------------------------------------------------
    # Runtime: commands
    # ------------------------------------------------------------------

    async def run_prompt(self, text: str) -> str:
        """Run one task in this session and return the final answer."""
        if not self._ui_bound:
            raise RuntimeError(
                "SessionRuntime UI bridge is not bound; "
                "call bind_ui_bridge() first"
            )
        tool_context = ToolCallContext(
            tool_manager=self._tool_manager,
            approval=self._agent.approval,
            confirm=self._ui_bridge.on_confirm,
            web_search_enabled=self._web_search_enabled,
        )
        return await run_turn(
            text,
            context=self._context,
            llm_client=self._llm_client,
            tool_context=tool_context,
            hooks=self.hooks,
            ui_bridge=self._ui_bridge,
            agent=self._agent,
            model=self._core_config.model,
            reasoning_effort=self._reasoning_effort,
            agent_status=self._render_agent_status(),
        )

    async def compact(self) -> CompactionResult:
        """Manual compaction, regardless of threshold.

        Emits the result note via on_note (same channel as automatic compaction),
        so the host displays a string and never formats the result itself.
        """
        result = await summarize_context(
            self._context,
            self._llm_client,
            self._core_config.model,
            COMPACTION_PROMPT,
        )
        note = format_compaction_result(result) or "Nothing to compact"
        if self._ui_bridge.on_note is not None:
            self._ui_bridge.on_note(note)
        return result

    def switch_agent(self, name: str) -> None:
        """Switch the active profile; every built-in agent shares one template."""
        if name not in self._agents:
            available = ", ".join(self._agents)
            raise ValueError(f"unknown agent '{name}'; available: {available}")
        self._agent_name = name
        self._refresh_system_prompt()

    def set_reasoning_effort(self, effort: str) -> None:
        """Change the dynamic reasoning effort for this session."""
        if effort not in REASONING_EFFORT_CHOICES:
            choices = ", ".join(REASONING_EFFORT_CHOICES)
            raise ValueError(
                f"unknown reasoning effort '{effort}'; expected: {choices}"
            )
        self._reasoning_effort = effort

    def set_web_search_enabled(self, enabled: bool) -> None:
        """Enable/disable web tool calls for this session (opt-in).

        The tools stay in the model schema; a pre_tool_use hook rejects calls
        while disabled. Takes effect on the next tool call. Hosts should call
        this only when idle.
        """
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean")
        self._web_search_enabled = enabled

    def apply_config(self, core_config: CoreConfig) -> None:
        """Apply one core config snapshot; an identical config is a no-op."""
        if core_config == self._core_config:
            return

        old = self._core_config
        self._core_config = core_config
        if (
            old.api_key != core_config.api_key
            or old.base_url != core_config.base_url
        ):
            self._llm_client = build_llm_client(core_config)
            clear_usage(self._context)
        update_limits(
            self._context,
            core_config.context_window,
            core_config.compact_at_percent,
        )
        # A sandbox-mode change is live: the ToolManager rebuilds its backend.
        # Context/history are untouched, so the next shell call uses the new
        # backend without losing the conversation. If "require" cannot be
        # satisfied, the new executor fails closed.
        if old.shell_backend_mode != core_config.shell_backend_mode:
            self._tool_manager.set_shell_backend_mode(
                core_config.shell_backend_mode
            )

    # ------------------------------------------------------------------
    # Runtime: queries
    # ------------------------------------------------------------------

    def snapshot(self) -> SessionSnapshot:
        """Return a fresh read-only snapshot for UI rendering."""
        return SessionSnapshot(
            agent_names=tuple(self._agents),
            agent_name=self._agent_name,
            approval=self._agent.approval,
            model_name=self._core_config.model,
            reasoning_effort=self._reasoning_effort,
            workspace=self._tool_manager.workspace,
            shell_backend=self._tool_manager.shell_backend_status,
            web_search_enabled=self._web_search_enabled,
        )

    def context_usage(self) -> UsageSnapshot:
        """Return the latest context usage (measured, or estimated fallback)."""
        return usage(self._context)

    # ------------------------------------------------------------------
    # Runtime: input interpretation
    # ------------------------------------------------------------------

    async def submit(self, text: str) -> str | None:
        """Unified composer entry: route /commands and @file, then run a turn.

        A command is handled internally (its note emitted) and returns None;
        ordinary text (with @file expanded) runs as a prompt and returns the
        final answer. The UI calls only this, never individual command methods.
        """
        outcome = await self._input.handle(text)
        if outcome.note and self._ui_bridge.on_note is not None:
            self._ui_bridge.on_note(outcome.note)
        if outcome.prompt is None:
            return None
        try:
            return await self.run_prompt(outcome.prompt)
        finally:
            # The turn's tools may have created/moved/deleted files; refresh
            # the @ completion index for the next composition.
            self._input.invalidate_files()

    def commands(self) -> tuple[CommandInfo, ...]:
        """Available command tree for the UI's hierarchical / menu and /help."""
        return self._input.command_infos()

    def suggest_files(self, partial: str) -> tuple[str, ...]:
        """Project-level file candidates for @ completion."""
        return self._input.suggest_files(partial)

    def skills(self) -> tuple[SkillInfo, ...]:
        """Discovered skill metadata, with project entries shadowing user ones."""
        return tuple(
            SkillInfo(skill.name, skill.description, skill.scope)
            for skill in self._skills
        )

    # ------------------------------------------------------------------
    # Internal: accessors
    # ------------------------------------------------------------------

    @property
    def _agent(self) -> AgentProfile:
        return self._agents[self._agent_name]

    def _render_system_prompt(self) -> str:
        """Compose the active profile with the discovered project context."""
        return render_system_prompt(
            self._agent.prompt_template,
            self._skills,
            self._project_instructions,
        )

    def _refresh_system_prompt(self) -> None:
        """Store the composed prompt while preserving conversation history."""
        composed = self._render_system_prompt()
        if composed != get_context_system_prompt(self._context):
            set_context_system_prompt(self._context, composed)

    def _render_agent_status(self) -> str:
        """Environment and policy metadata injected before each request."""
        # shell_backend is the model's only signal about shell confinement, so
        # it is emitted every turn (including after a settings change) and the
        # static prompt tells the model to read it.
        lines = [
            f"cwd: {self._tool_manager.workspace}",
            f"os: {platform.system()}",
            f"approval_mode: {self._agent.approval.value}",
            f"web_search: {'on' if self._web_search_enabled else 'off'}",
            f"shell_backend: {self._tool_manager.shell_backend_status}",
        ]
        if self._agent.description:
            lines.append(f"description: {self._agent.description}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal: input interpretation
    # ------------------------------------------------------------------

    def _register_commands(self) -> None:
        """Register the built-in command tree with concrete no-arg handlers."""
        register = self._input.register
        register(CommandSpec(
            "compact", "Summarize earlier history to free context",
            self._cmd_compact,
        ))
        register(CommandSpec(
            "init", "Create or update project instructions",
            self._cmd_init,
        ))
        register(CommandSpec(
            "skill",
            "Load a skill's instructions",
            children=tuple(
                CommandSpec(
                    skill.name,
                    skill.description,
                    partial(self._cmd_skill, skill.name),
                )
                for skill in self._skills
            ),
        ))
        register(CommandSpec(
            "agent",
            "Switch the active agent profile",
            children=tuple(
                CommandSpec(
                    name,
                    profile.description,
                    partial(self._cmd_agent, name),
                )
                for name, profile in self._agents.items()
            ),
        ))
        register(CommandSpec(
            "effort",
            "Set the reasoning effort",
            children=tuple(
                CommandSpec(
                    level,
                    f"Set reasoning effort to {level}",
                    partial(self._cmd_effort, level),
                )
                for level in REASONING_EFFORT_CHOICES
            ),
        ))
        register(CommandSpec(
            "clear", "Clear conversation history", self._cmd_clear,
        ))
        register(CommandSpec(
            "help", "List available commands", self._cmd_help,
        ))

    async def _cmd_compact(self) -> InputOutcome:
        await self.compact()
        return InputOutcome()

    async def _cmd_init(self) -> InputOutcome:
        return InputOutcome(prompt=INIT_PROMPT)

    async def _cmd_skill(self, name: str) -> InputOutcome:
        # Reminder, not content: the model loads the skill through its tool.
        return InputOutcome(
            prompt=(
                f"The user activated skill '{name}'. Load it with the skill "
                "tool and follow its instructions."
            )
        )

    async def _cmd_agent(self, name: str) -> InputOutcome:
        self.switch_agent(name)
        return InputOutcome(note=f"Switched to agent '{name}'")

    async def _cmd_effort(self, level: str) -> InputOutcome:
        self.set_reasoning_effort(level)
        return InputOutcome(note=f"Reasoning effort set to '{level}'")

    async def _cmd_clear(self) -> InputOutcome:
        clear_context(self._context)
        return InputOutcome(note="Conversation cleared")

    async def _cmd_help(self) -> InputOutcome:
        lines: list[str] = []

        def append_lines(infos: tuple[CommandInfo, ...]) -> None:
            for info in infos:
                if info.executable:
                    lines.append(f"/{info.path} — {info.summary}")
                append_lines(info.children)

        append_lines(self._input.command_infos())
        return InputOutcome(note="\n".join(lines))

    # ------------------------------------------------------------------
    # Internal: policy registration and subagent sessions
    # ------------------------------------------------------------------

    def _register_hooks(self) -> None:
        """Register the built-in tool policy handlers."""
        self.hooks.on(PreToolUseEvent, check_tool_exists)
        self.hooks.on(PreToolUseEvent, check_web_enabled)
        self.hooks.on(PreToolUseEvent, check_tool_paths)
        self.hooks.on(PreToolUseEvent, check_tool_permission)

    async def _run_subagent(
        self,
        *,
        agent: str | None,
        prompt: str,
    ) -> str:
        """Run one isolated child session for a delegated subagent call."""
        if self._child_factory is None or not self._subagent_profiles:
            raise ValueError("subagent runner is not available; cannot delegate")
        name = agent or next(iter(self._subagent_profiles))
        profile = self._subagent_profiles.get(name)
        if profile is None:
            available = ", ".join(self._subagent_profiles)
            raise ValueError(
                f"unknown subagent '{name}'; available: {available}"
            )
        child = self._child_factory(
            self._core_config,
            self._tool_manager.workspace,
            parent_id=self.session_id,
            agents={name: profile},
            reasoning_effort=self._reasoning_effort,
            web_search_enabled=self._web_search_enabled,
        )
        child.bind_ui_bridge(silent_ui())
        await child.start()
        try:
            # Wall-clock cap: a hung child must not block the parent turn.
            return await asyncio.wait_for(
                child.run_prompt(prompt), timeout=SUBAGENT_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            return (
                f"Error: subagent '{name}' timed out after "
                f"{SUBAGENT_TIMEOUT_S}s and was cancelled. "
                "Try a narrower task or split it up."
            )
        finally:
            await child.stop()

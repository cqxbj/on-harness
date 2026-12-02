"""Session runtime: one conversation, its tools, hooks, and agent loop.

A SessionRuntime is one conversation, not an application. Hosts normally create it
through ``create_on_session()``; direct construction is for advanced
integration and isolated tests. This module docstring is the caller-facing
contract. Everything prefixed with an underscore is private and may change
without notice.

    Host / Desktop / Web
       |                  ^
       | commands         | UIBridge events
       | view() / queries |
       v                  |
    +--------------------------+
    |      SessionRuntime      |
    | lifecycle | commands     |
    |           | reads        |
    +------------+-------------+
                 |
                 | owns private runtime
                 v
    turn loop + core
    (_context, _tool_manager, _llm_client, _agents, _core_config)
                 |
                 | primary only (parent_id is None)
                 +--> subagent tool -> child SessionRuntime
                 |       own Context, LLM loop, hooks
                 |       no subagent tool (no recursion)
                 |       final report only
                 |
                 `--> subagent calls run after ordinary tools (max 3 concurrent)

Public contract
---------------

Identity and read-only state
    session_id, parent_id
        parent_id is None for a primary runtime. A subagent child points at its
        parent's session_id and never exposes the subagent tool itself.
    view() -> SessionView
        Fresh immutable snapshot: agent_names, agent_name, approval,
        model_name, reasoning_effort, workspace. Never cache a view.
    context_usage() -> dict | None
        Latest measured usage snapshot, or None when the provider omits it.

Lifecycle
    bind_ui_bridge_callbacks(ui: UIBridge) -> None
        Bind exactly once, before the first prompt().
    start() -> None
    stop() -> None
        Async and idempotent. The host owns when they are called.

Commands
    prompt(text: str) -> str
        Async; runs one task and may raise ContextLimitReached.
    compact_now() -> CompactionResult
        Async; force-compacts the conversation history.
    switch_agent(name: str) -> None
        Change the active AgentProfile; unknown names raise ValueError.
    set_reasoning_effort(effort: str) -> None
        Change the dynamic session option; CoreConfig is not replaced or saved.
    apply_config(core_config: CoreConfig) -> None
        Apply one core config snapshot.

Events
    During a command, SessionRuntime pushes transient output through the bound
    UIBridge: on_content, on_thinking, on_tool, on_tool_result, on_confirm,
    and on_note. SessionView and the query methods are pull APIs; UIBridge is
    the push API.

Concurrency and extension
    A SessionRuntime is not thread-safe. Hosts must serialize prompt() and
    compact_now() per session. hooks is an advanced extension point, not part
    of the ordinary frontend contract. Register a hard-deny PRE_TOOL_USE
    handler with prepend=True so it runs before the built-in permission check
    and confirmation.

Public companion types
    SessionView, CoreConfig, UIBridge, AgentProfile, ApprovalMode,
    ToolPermission, CompactionResult, and ContextLimitReached. Raw history,
    Context, ToolManager, LLMClient, discovered skills, model objects, agents,
    and the turn loop are implementation details. The full application config belongs to the host,
    not to SessionRuntime. The runtime discovers user-level skills from
    ``user_skills_dir()`` and project-level skills from
    ``<workspace>/.on-harness/skills``; project skills win on name conflicts.
"""

from __future__ import annotations

import asyncio
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from . import config as core_config_module
from ._internal.agent import (
    AgentProfile,
    ApprovalMode,
    ToolPermission,
    copy_agent_profiles,
    default_agent_profiles,
    default_subagent_profiles,
)
from ._internal.context import (
    ChatMessage,
    CompactionResult,
    ContextLimitReached,
    ToolCall,
    UsageSnapshot,
    agent_status_message,
    clear_usage,
    ensure_context_limit,
    format_compaction_result,
    get_context_system_prompt,
    has_agent_status,
    needs_compaction,
    new_context,
    record_usage,
    set_context_system_prompt,
    summarize_context,
    tool_result_message,
    update_limits,
    usage,
    user_message,
)
from ._internal.hook import HookDispatcher, HookEvent
from ._internal.llm import LLMClient
from ._internal.permissions import (
    check_tool_paths,
    evaluate_permission,
)
from ._internal.prompts import (
    COMPACTION_PROMPT,
    EXPLORE_SUBAGENT_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    render_system_prompt,
)
from ._internal.shell.environment import shell_environment
from ._internal.shell.executor import make_shell_backend
from ._internal.skills import discover_prompt_skills
from ._internal.tools import (
    SUBAGENT_TOOL_NAME,
    ToolManager,
    default_tools,
    make_subagent_tool,
)
from .callbacks import UIBridge, silent_ui
from .config import (
    CONTEXT_STOP_PERCENT,
    DEFAULT_MAX_STEPS,
    REASONING_EFFORT_CHOICES,
    REASONING_EFFORT_DEFAULT,
    SUBAGENT_MAX_PARALLEL,
    SUBAGENT_TIMEOUT_S,
    CoreConfig,
)
from .version import DISPLAY_VERSION

# Built-in roster: agent.py only provides the factory; prompt text and step
# limit are injected here. Insertion order sets the default agent (build).
DEFAULT_AGENT_PROFILES = default_agent_profiles(SYSTEM_PROMPT, DEFAULT_MAX_STEPS)

# Built-in subagent roster: the session owns profile resolution, so the tool
# layer only needs the names and descriptions that shape its schema.
DEFAULT_SUBAGENT_PROFILES = default_subagent_profiles(
    EXPLORE_SUBAGENT_SYSTEM_PROMPT, DEFAULT_MAX_STEPS
)
DEFAULT_SUBAGENT_CHOICES = {
    name: profile.description
    for name, profile in DEFAULT_SUBAGENT_PROFILES.items()
}

# Versioned User-Agent for provider requests; llm.py stays version-agnostic.
USER_AGENT = f"on-harness/{DISPLAY_VERSION}"

__all__ = [
    "AgentProfile",
    "ApprovalMode",
    "CompactionResult",
    "ContextLimitReached",
    "SessionRuntime",
    "SessionView",
    "ToolPermission",
    "create_on_session",
    "format_compaction_result",
]


@dataclass(frozen=True, slots=True)
class SessionView:
    """Immutable, point-in-time session state for callers to render.

    Returned fresh by ``SessionRuntime.view()``; it is not a live reference and never
    exposes SessionRuntime's collaboration objects.
    """

    agent_names: tuple[str, ...]
    agent_name: str
    approval: ApprovalMode
    model_name: str
    reasoning_effort: str
    workspace: Path
    # Active shell backend and its confinement, e.g.
    # "seatbelt (writes: workspace, temp; sensitive reads/writes denied)".
    shell_backend: str


def _tool_call_name(call: ToolCall) -> str:
    function = call.get("function")
    return function.get("name") if function else ""


# Written for tool calls interrupted by cancellation so every assistant
# tool call keeps a matching tool message in the history.
_CANCELLED_TOOL_RESULT = "Error: tool call cancelled before it finished."


class SessionRuntime:
    """One conversation runtime; see the module docstring for the contract."""

    def __init__(
        self,
        *,
        core_config: CoreConfig,
        workspace: Path,
        agents: dict[str, AgentProfile] = DEFAULT_AGENT_PROFILES,
        reasoning_effort: str = REASONING_EFFORT_DEFAULT,
        session_id: str | None = None,
        parent_id: str | None = None,
    ):
        # 1. Validate host input and establish identity before building collaborators.
        if workspace is None:
            raise TypeError("workspace is required")
        self.session_id = session_id or uuid4().hex
        self.parent_id = parent_id

        # 2. Take an independent roster and select the initial profile.
        #    Profiles are frozen, so the session cannot edit shared state; the
        #    copy only keeps its mapping its own. A subagent passes the profile
        #    it runs.
        self._agents = copy_agent_profiles(agents)
        self._agent_name = next(iter(self._agents))
        self._core_config = core_config
        self.set_reasoning_effort(reasoning_effort)

        # 3. Build the three core collaborators that do the actual work.
        #    The model client owns the provider connection and streams replies.
        self._llm_client = LLMClient(
            core_config.api_key,
            core_config.base_url,
            user_agent=USER_AGENT,
        )
        #    The tool manager owns the tool set. Only the primary session gets
        #    subagent delegation, so a child session cannot nest further.
        tools = default_tools()
        if self.parent_id is None:
            tools.append(
                make_subagent_tool(
                    DEFAULT_SUBAGENT_CHOICES,
                    max_parallel=SUBAGENT_MAX_PARALLEL,
                )
            )
        user_root = core_config_module.user_skills_dir()
        #    Select the shell execution backend once per session and hand
        #    ownership to ToolManager. The backend captures the workspace and
        #    sandbox mode; Session only queries its status. Approval policy is
        #    independent: permissions.py still decides whether a shell call may
        #    run.
        self._tool_manager = ToolManager(
            workspace,
            tools,
            subagent_runner=(
                self._run_child_session if self.parent_id is None else None
            ),
            user_skills_dir=user_root,
            shell_backend=make_shell_backend(
                workspace, core_config.shell_backend_mode
            ),
        )

        #    A profile only supplies the initial prompt template. The session
        #    enriches it with this workspace's skills and stores the result in
        #    the context, which is the single owner of the final prompt text.
        #    Every profile enriches to the same text, so switching agents cannot
        #    rewrite the prefix and provider prefix caching survives.
        self._skills = discover_prompt_skills(
            self._tool_manager.workspace,
            user_root,
        )
        self._context = new_context(
            render_system_prompt(
                self._agent.prompt_template, self._skills
            ),
            core_config.context_window,
            core_config.compact_at_percent,
            CONTEXT_STOP_PERCENT,
        )

        # 4. UI binds separately; install policy hooks and initialize lifecycle state.
        self._ui_bridge: UIBridge | None = None
        self.hooks = HookDispatcher()
        self._register_hooks()
        self._session_started = False

    # ------------------------------------------------------------------
    # Public API: lifecycle
    # ------------------------------------------------------------------

    def bind_ui_bridge_callbacks(self, ui: UIBridge) -> None:
        """Bind the UI bridge exactly once, before the first prompt()."""
        if self._ui_bridge is not None:
            raise RuntimeError("SessionRuntime UI bridge is already bound")
        self._ui_bridge = ui

    async def start(self) -> None:
        """Warm the shell environment, then emit session_start once.

        The login-shell snapshot is read here rather than on every command:
        packaged apps receive launchd's minimal environment, so this is where
        the user's PATH and other shell variables are recovered. The snapshot
        is process-wide and cached, so later sessions and subagents reuse it.
        A failed read falls back to the inherited environment and does not
        prevent the session from starting.
        """
        if self._session_started:
            return
        await shell_environment()
        self._session_started = True
        await self.hooks.emit(
            HookEvent.SESSION_START,
            str(self._tool_manager.workspace),
        )

    async def stop(self) -> None:
        """Emit session_stop once, when the session closes."""
        if not self._session_started:
            return
        self._session_started = False
        await self.hooks.emit(HookEvent.SESSION_STOP, "shutdown")

    # ------------------------------------------------------------------
    # Public API: commands
    # ------------------------------------------------------------------

    async def prompt(self, user_input: str) -> str:
        """Run one task in this session and return the final answer."""
        return await self._run_turn(user_input)

    async def compact_now(self) -> CompactionResult:
        """Manual compaction, regardless of threshold.

        Emits the result note via on_note (same channel as automatic compaction),
        so the host displays a string and never formats the result itself.
        """
        result = await summarize_context(
            self._context,
            self._request_summary,
            COMPACTION_PROMPT,
        )
        if self._ui_bridge is not None and self._ui_bridge.on_note is not None:
            self._ui_bridge.on_note(
                format_compaction_result(result) or "Nothing to compact"
            )
        return result

    def switch_agent(self, name: str) -> None:
        """Switch the active profile; every built-in agent shares one template."""
        if name not in self._agents:
            available = ", ".join(self._agents)
            raise ValueError(f"unknown agent '{name}'; available: {available}")
        self._agent_name = name
        self._refresh_context_prompt()

    def set_reasoning_effort(self, effort: str) -> None:
        """Change the dynamic reasoning effort for this session."""
        if effort not in REASONING_EFFORT_CHOICES:
            choices = ", ".join(REASONING_EFFORT_CHOICES)
            raise ValueError(
                f"unknown reasoning effort '{effort}'; expected: {choices}"
            )
        self._reasoning_effort = effort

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
            self._llm_client = LLMClient(
                core_config.api_key,
                core_config.base_url,
                user_agent=USER_AGENT,
            )
            clear_usage(self._context)
        update_limits(
            self._context,
            core_config.context_window,
            core_config.compact_at_percent,
        )
        # A sandbox-mode change is live: rebuild the backend and hand it to the
        # same ToolManager. Context/history are untouched, so the next shell
        # call uses the new backend without losing the conversation. If
        # "require" cannot be satisfied, the new executor fails closed.
        if old.shell_backend_mode != core_config.shell_backend_mode:
            self._tool_manager.set_shell_backend(
                make_shell_backend(
                    self._tool_manager.workspace,
                    core_config.shell_backend_mode,
                )
            )

    # ------------------------------------------------------------------
    # Public API: queries
    # ------------------------------------------------------------------

    def view(self) -> SessionView:
        """Return a fresh read-only snapshot for UI rendering."""
        return SessionView(
            agent_names=tuple(self._agents),
            agent_name=self._agent_name,
            approval=self._agent.approval,
            model_name=self._core_config.model,
            reasoning_effort=self._reasoning_effort,
            workspace=self._tool_manager.workspace,
            shell_backend=self._tool_manager.shell_backend_status,
        )

    def context_usage(self) -> UsageSnapshot:
        """Return the latest context usage (measured, or estimated fallback)."""
        return usage(self._context)

    # ------------------------------------------------------------------
    # Internal: accessors
    # ------------------------------------------------------------------

    @property
    def _agent(self) -> AgentProfile:
        return self._agents[self._agent_name]

    def _refresh_context_prompt(self) -> None:
        """Compose the active profile's template and store it in the context.

        The profile only supplies the template; the context owns the final
        prompt, so there is never a second copy to keep in sync.
        """
        composed = render_system_prompt(
            self._agent.prompt_template,
            self._skills,
        )
        if composed != get_context_system_prompt(self._context):
            set_context_system_prompt(self._context, composed)

    def _agent_status_body(self) -> str:
        """Environment and policy metadata injected before each request."""
        # shell_backend is the model's only signal about shell confinement, so
        # it is emitted every turn (including after a settings change) and the
        # static prompt tells the model to read it.
        lines = [
            f"cwd: {self._tool_manager.workspace}",
            f"os: {platform.system()}",
            f"approval_mode: {self._agent.approval.value}",
            f"shell_backend: {self._tool_manager.shell_backend_status}",
        ]
        if self._agent.description:
            lines.append(f"description: {self._agent.description}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal: policy registration and execution helpers
    # ------------------------------------------------------------------

    def _register_hooks(self) -> None:
        """Register the built-in pre_tool_use policy steps.

        Path confinement is a hard-deny step ordered before approval, so a
        confirmation or future allow rule cannot bypass it. It is registered
        on every session, including subagent children.
        """
        self.hooks.on(HookEvent.PRE_TOOL_USE, self._check_tool_exists)
        self.hooks.on(HookEvent.PRE_TOOL_USE, self._check_tool_paths)
        self.hooks.on(HookEvent.PRE_TOOL_USE, self._check_permissions)

    def _check_tool_exists(self, name: str, *_args: object) -> str | None:
        if self._tool_manager.get(name) is None:
            return f"Error: unknown tool {name}"
        return None

    def _check_tool_paths(
        self,
        name: str,
        tool_args: dict[str, object],
        *_args: object,
    ) -> str | None:
        return check_tool_paths(
            name,
            tool_args,
            workspace=self._tool_manager.workspace,
        )

    async def _check_permissions(
        self,
        name: str,
        tool_args: dict[str, object],
        *_args: object,
    ) -> str | None:
        tool = self._tool_manager.get(name)
        if tool is None:
            return None  # _check_tool_exists already rejected it

        decision, reason = evaluate_permission(
            tool,
            tool_args,
            self._agent.approval,
            self._tool_manager.workspace,
        )
        if decision is ToolPermission.DENY:
            if self._agent.approval is ApprovalMode.PLAN:
                return (
                    f"Error: tool '{name}' is not available in plan mode. "
                    "Switch to build to make changes."
                )
            return f"Error: tool '{name}' denied: {reason}"
        if decision is ToolPermission.CONFIRM:
            if self._ui_bridge is None:
                return "Error: session UI bridge is not bound."
            if await self._ui_bridge.on_confirm(name, tool_args):
                return None
            return (
                "The user declined this tool call. "
                "Consider another approach or ask the user."
            )
        return None

    async def _run_child_session(
        self,
        *,
        agent: str | None,
        prompt: str,
    ) -> str:
        """Run one isolated child session and return only its final report.

        This callback is bound to the parent, so the tool layer only forwards
        the chosen name; profile resolution stays here.
        """
        name = agent or next(iter(DEFAULT_SUBAGENT_PROFILES))
        profile = DEFAULT_SUBAGENT_PROFILES.get(name)
        if profile is None:
            available = ", ".join(DEFAULT_SUBAGENT_PROFILES)
            raise ValueError(f"unknown subagent '{name}'; available: {available}")

        child = SessionRuntime(
            agents={name: profile},
            core_config=self._core_config,
            workspace=self._tool_manager.workspace,
            reasoning_effort=self._reasoning_effort,
            parent_id=self.session_id,
        )
        child.bind_ui_bridge_callbacks(silent_ui())
        await child.start()
        try:
            # Wall-clock cap: a hung provider or runaway child must not block
            # the parent turn forever. On timeout, wait_for cancels the child
            # prompt and we return a report instead of hanging.
            return await asyncio.wait_for(
                child.prompt(prompt), timeout=SUBAGENT_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            return (
                f"Error: subagent '{name}' timed out after {SUBAGENT_TIMEOUT_S}s "
                "and was cancelled. Try a narrower task or split it up."
            )
        finally:
            await child.stop()

    async def _run_turn(self, user_input: str) -> str:
        """Run one user turn until the model answers or the step budget ends.

        Each loop iteration is one model request. A reply with no tool calls
        ends the turn. Otherwise every tool call runs, its result joins the
        history, and the loop asks the model again.
        """

        # Helpers used only by the main flow below; nesting keeps them from
        # leaking out of this method. They must be defined before it runs.
        async def __execute_tool_call(
            call: ToolCall,
        ) -> tuple[str | None, str]:
            """Parse, authorize, run one tool call, and report it to the UI.

            Returns the call id and the result text that goes back to the model
            as the tool message. Malformed arguments skip the tool but still
            produce a result, so the model can retry with valid JSON.
            """
            # The turn flow guarantees binding; repeat the guard so this helper
            # is safe on its own and type checkers see a non-optional bridge.
            if self._ui_bridge is None:
                raise RuntimeError(
                    "SessionRuntime UI bridge is not bound; "
                    "call bind_ui_bridge_callbacks() first"
                )

            function = call.get("function")
            name = function.get("name") if function else ""
            raw_args = function.get("arguments") if function else ""
            tool_call_id = call.get("id")

            try:
                parsed: object = json.loads(raw_args) if raw_args.strip() else {}
                if not isinstance(parsed, dict):
                    raise ValueError("Arguments must be a JSON object")
                tool_args: dict[str, object] = parsed
            except ValueError as exc:
                result = f"Error: failed to parse tool arguments: {exc}"
                self._ui_bridge.on_tool_result(name, result, tool_call_id)
                return tool_call_id, result
            else:
                await self._ui_bridge.on_tool(name, tool_args, tool_call_id)
                # Once on_tool fired, a matching on_tool_result must always
                # follow — success, tool error, policy denial, or cancellation.
                # Default to the cancellation text so a Stop mid-execute still
                # reports a result to the UI; the caller's cancellation salvage
                # pairs the same text into history.
                result = _CANCELLED_TOOL_RESULT
                executed = False
                try:
                    # pre_tool_use hooks run tool existence, deny list, plan
                    # mode, and confirmation; the first truthy reason blocks.
                    reason = await self.hooks.emit(
                        HookEvent.PRE_TOOL_USE,
                        name,
                        tool_args,
                        tool_call_id,
                    )
                    if reason:
                        result = str(reason)
                    else:
                        result = await self._tool_manager.execute(name, tool_args)
                        executed = True
                    await self.hooks.emit(
                        HookEvent.POST_TOOL_USE,
                        name,
                        tool_args,
                        tool_call_id,
                        result,
                        executed,
                    )
                finally:
                    self._ui_bridge.on_tool_result(name, result, tool_call_id)
                return tool_call_id, result

        async def __run_tool_calls(
            tool_calls: list[ToolCall],
        ) -> None:
            """Run one assistant reply's tool calls and append their results.

            Ordinary tools run one at a time, in reply order. Subagent calls are
            collected and only launched after every ordinary tool has finished,
            up to SUBAGENT_MAX_PARALLEL at a time. Results join the history as
            they complete: ordinary tools first, then each subagent batch. On
            cancellation every unanswered call still gets a result, so the
            history never leaves a tool call without its tool message.
            """
            subagent_calls: list[ToolCall] = []
            answered: set[str | None] = set()
            tasks: list[asyncio.Task[tuple[str | None, str]]] = []

            def record(tool_call_id: str | None, result: str) -> None:
                answered.add(tool_call_id)
                self._context.messages.append(
                    tool_result_message(tool_call_id, result)
                )

            try:
                # One pass: run ordinary tools now, defer subagents to the end.
                for call in tool_calls:
                    if _tool_call_name(call) == SUBAGENT_TOOL_NAME:
                        subagent_calls.append(call)
                    else:
                        tool_call_id, result = await __execute_tool_call(call)
                        record(tool_call_id, result)

                # Launch the deferred subagents concurrently, capped per batch.
                # A failing task becomes Error text instead of aborting the
                # batch; each batch is recorded before the next one starts.
                for start in range(0, len(subagent_calls), SUBAGENT_MAX_PARALLEL):
                    batch = subagent_calls[start : start + SUBAGENT_MAX_PARALLEL]
                    tasks = [
                        asyncio.create_task(__execute_tool_call(call))
                        for call in batch
                    ]
                    outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                    for call, outcome in zip(batch, outcomes):
                        if isinstance(outcome, BaseException):
                            record(
                                call.get("id"),
                                f"Error: {type(outcome).__name__}: {outcome}",
                            )
                        else:
                            record(*outcome)
            except asyncio.CancelledError:
                # The turn was cancelled. gather settles every task before
                # propagating it, so finished results are salvaged here and
                # every remaining call gets a cancellation result.
                for task in tasks:
                    if (
                        task.done()
                        and not task.cancelled()
                        and task.exception() is None
                    ):
                        tool_call_id, result = task.result()
                        if tool_call_id not in answered:
                            record(tool_call_id, result)
                for call in tool_calls:
                    if call.get("id") not in answered:
                        record(call.get("id"), _CANCELLED_TOOL_RESULT)
                raise

        if self._ui_bridge is None:
            raise RuntimeError(
                "SessionRuntime UI bridge is not bound; "
                "call bind_ui_bridge_callbacks() first"
            )

        context = self._context
        # Start the turn with the user message and the current environment
        # status. Appending the status here (not after the request) means the
        # model always sees it, even when compaction runs first.
        context.messages.append(user_message(user_input))
        context.messages.append(agent_status_message(self._agent_status_body()))

        # steps is reported to the stop hook, including when the turn fails.
        steps = 0
        answer: str | None = None
        failure: str | None = None
        try:
            for _ in range(self._agent.max_steps):
                steps += 1

                # Make room before the request: over the compaction threshold,
                # a pre_compact hook may veto; otherwise summarize earlier
                # history. Then enforce the hard stop once, unconditionally, so
                # an over-budget request is never sent.
                if needs_compaction(context):
                    reason = await self.hooks.emit(
                        HookEvent.PRE_COMPACT,
                        context,
                    )
                    if reason:
                        if self._ui_bridge.on_note is not None:
                            self._ui_bridge.on_note(
                                f"Context compaction skipped: {reason}"
                            )
                    else:
                        result = await summarize_context(
                            context,
                            self._request_summary,
                            COMPACTION_PROMPT,
                        )
                        if self._ui_bridge.on_note is not None:
                            note = format_compaction_result(result)
                            if note:
                                self._ui_bridge.on_note(note)
                ensure_context_limit(context)

                # Compaction keeps only the newest tool round, so mid-turn it
                # summarizes the status away. Re-inject it when that happened
                # so the next request still sees the current policy.
                if not has_agent_status(context):
                    context.messages.append(
                        agent_status_message(self._agent_status_body())
                    )

                # Ask the model; streaming output goes straight to the UI.
                # Provider errors propagate as-is, including "request too
                # long": no automatic compaction/retry here. The user can
                # Compact manually and send again.
                assistant_message, usage, finish_reason = (
                    await self._llm_client.chat(
                        self._core_config.model,
                        self._reasoning_effort,
                        context.messages,
                        self._tool_manager.schemas(),
                        on_content=self._ui_bridge.on_content,
                        on_thinking=self._ui_bridge.on_thinking,
                    )
                )
                record_usage(context, usage)
                # Signal the UI after every request so it can pull fresh usage
                # and track each step live, not only at the turn boundary.
                if self._ui_bridge.on_usage is not None:
                    self._ui_bridge.on_usage()

                # ----------------------------------------------------------
                # finish_reason: why the model stopped generating tokens.
                # OpenAI Chat Completions, choices[].finish_reason — official
                # enum and descriptions (openai/openai-openapi):
                #   stop           hit a natural stop point or a provided
                #                  stop sequence
                #   length         the maximum number of tokens specified in
                #                  the request was reached (output limit)
                #   tool_calls     the model called a tool
                #   content_filter content was omitted due to a flag from
                #                  the content filters
                #   function_call  (deprecated) the model called a function
                # Only length / content_filter mean "cut short": repair the
                # message and add an honest notice. stop / tool_calls are
                # complete replies and fall through to the normal flow.
                # ----------------------------------------------------------
                tool_calls = assistant_message.get("tool_calls") or []
                if finish_reason in ("length", "content_filter"):
                    # Shared repair (both reasons cut the reply short): drop
                    # half-emitted tool calls — their arguments may be invalid
                    # JSON, and orphan tool_calls without tool results would
                    # poison the next request — and ensure a string content.
                    # The model's text is preserved and stored in history.
                    assistant_message.pop("tool_calls", None)
                    if assistant_message.get("content") is None:
                        assistant_message["content"] = ""
                    context.messages.append(assistant_message)
                    text = assistant_message.get("content") or ""

                    # Reason-specific notice, appended to the returned answer
                    # only (never stored in history).
                    if finish_reason == "length":
                        detail = (
                            "Response was cut off by the provider's output "
                            "limit; the tool calls it was emitting were "
                            "discarded, retry the request."
                            if tool_calls
                            else "Response was cut off by the provider's "
                            "output limit; the answer may be incomplete, ask "
                            "to continue."
                        )
                    else:  # content_filter
                        detail = (
                            "The provider's content filter stopped this "
                            "response; it may be incomplete."
                        )
                    return f"{text}\n\n({detail})".strip()

                # stop / tool_calls (or None): a complete reply, normal flow.
                context.messages.append(assistant_message)

                if not tool_calls:
                    content = assistant_message.get("content")
                    answer = (
                        content
                        if isinstance(content, str) and content
                        else "(the model returned no content)"
                    )
                    return answer

                # Run this reply's tool calls, then loop for the next request.
                await __run_tool_calls(tool_calls)

            answer = (
                f"(Reached max steps ({self._agent.max_steps}); "
                "the task may be incomplete. Ask a follow-up to continue.)"
            )
            return answer
        except BaseException as exc:
            failure = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            await self.hooks.emit(
                HookEvent.STOP,
                steps,
                answer,
                failure,
            )

    async def _request_summary(self, messages: list[ChatMessage]) -> str:
        """Run one summary-only request for compaction and return its text.

        Uses no tools and no reasoning stream: the compaction prompt controls
        the output, and the summary is plain text, not a model turn.
        """
        assistant_message, _, _ = await self._llm_client.chat(
            self._core_config.model,
            "none",
            messages,
            tools=None,
        )
        return (assistant_message.get("content") or "").strip()


def create_on_session(
    core_config: CoreConfig,
    workspace: Path,
    agents: dict[str, AgentProfile] = DEFAULT_AGENT_PROFILES,
    reasoning_effort: str = REASONING_EFFORT_DEFAULT,
) -> SessionRuntime:
    """Assemble one SessionRuntime for a host; this is not a frontend operation.

    The factory only supplies stable inputs. SessionRuntime copies the roster,
    builds its own Context, ToolManager, and LLMClient, and discovers user and
    project-level skills. Omit ``agents`` for the built-in build/plan roster;
    omit ``reasoning_effort`` for the default (medium).
    """
    if workspace is None:
        raise TypeError("workspace is required")
    return SessionRuntime(
        agents=agents,
        core_config=core_config,
        workspace=workspace,
        reasoning_effort=reasoning_effort,
    )

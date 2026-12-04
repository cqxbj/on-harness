"""Lifecycle hooks for the agent core: per-agent registry and dispatch.

Handlers are registered by payload class on one HookDispatcher per SessionRuntime:

- SessionStartEvent(workspace)
- SessionStopEvent(reason)
- PreToolUseEvent(name, args, tool_call_id, tool_context)
- PostToolUseEvent(name, args, tool_call_id, result, executed)
- PreCompactEvent(context)
- StopEvent(steps, answer, error)

PreToolUseEvent and PreCompactEvent are veto events: handlers run in
registration order, the first truthy return stops the chain and becomes the
result, and falsy values pass to the next handler. All other events are
notifications: every handler runs and return values are ignored.
``prepend=True`` inserts a handler before the existing ones (most recent
prepend runs first).

A handler exception is recorded in ``errors``. For a veto event it stops the
chain and becomes an Error string; for a notification it is recorded and the
remaining handlers still run. Hooks must never break the agent.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Awaitable, Callable

from ..context import Context
from .context import ToolCallContext

Handler = Callable[..., Awaitable[object] | object]


@dataclass(frozen=True, slots=True)
class SessionStartEvent:
    workspace: str


@dataclass(frozen=True, slots=True)
class SessionStopEvent:
    reason: str


@dataclass(frozen=True, slots=True)
class PreToolUseEvent:
    name: str
    args: dict[str, object]
    tool_call_id: str | None
    tool_context: ToolCallContext


@dataclass(frozen=True, slots=True)
class PostToolUseEvent:
    name: str
    args: dict[str, object]
    tool_call_id: str | None
    result: str
    executed: bool


@dataclass(frozen=True, slots=True)
class PreCompactEvent:
    context: Context


@dataclass(frozen=True, slots=True)
class StopEvent:
    steps: int
    answer: str | None
    error: str | None


HookPayload = (
    SessionStartEvent
    | SessionStopEvent
    | PreToolUseEvent
    | PostToolUseEvent
    | PreCompactEvent
    | StopEvent
)

# Only these events stop at the first truthy handler result. Notification
# events always run every handler; their return values are ignored.
_VETO_EVENT_TYPES = frozenset({PreToolUseEvent, PreCompactEvent})


class HookDispatcher:
    """Payload-class registry and dispatcher owned by one SessionRuntime."""

    def __init__(self):
        self._handlers: dict[type[HookPayload], list[Handler]] = {}
        # Human-readable handler failures; hooks must never break the agent.
        self._errors: list[str] = []

    @property
    def errors(self) -> list[str]:
        """Recorded handler failures, as a read-only copy."""
        return list(self._errors)

    def on(
        self,
        event_type: type[HookPayload],
        handler: Handler | None = None,
        *,
        prepend: bool = False,
    ) -> Handler | Callable[[Handler], Handler]:
        """Register a handler, or return a decorator when called with one arg."""
        if handler is None:

            def decorator(func: Handler) -> Handler:
                self.register(event_type, func, prepend=prepend)
                return func

            return decorator

        self.register(event_type, handler, prepend=prepend)
        return handler

    def register(
        self,
        event_type: type[HookPayload],
        handler: Handler,
        *,
        prepend: bool = False,
    ) -> Handler:
        """Register a handler; prepend puts it before existing handlers."""
        handlers = self._handlers.setdefault(event_type, [])
        if prepend:
            handlers.insert(0, handler)
        else:
            handlers.append(handler)
        return handler

    def off(
        self,
        event_type: type[HookPayload],
        handler: Handler | None = None,
    ) -> None:
        """Remove one handler, or every handler for the event when omitted."""
        if handler is None:
            self._handlers.pop(event_type, None)
            return
        handlers = self._handlers.get(event_type)
        if not handlers:
            return
        try:
            handlers.remove(handler)
        except ValueError:
            return
        if not handlers:
            self._handlers.pop(event_type, None)

    def clear(self) -> None:
        """Remove every registered handler and the recorded errors."""
        self._handlers.clear()
        self._errors.clear()

    async def emit(self, payload: HookPayload) -> object | None:
        """Dispatch one event payload to its registered handlers.

        Veto events return the first truthy handler result. Notification events
        run every handler and return None.
        """
        event_type = type(payload)
        veto = event_type in _VETO_EVENT_TYPES
        for handler in tuple(self._handlers.get(event_type, ())):
            try:
                result = handler(payload)
                if inspect.isawaitable(result):
                    result = await result
            except Exception as exc:
                error = (
                    f"{event_type.__name__}: {type(exc).__name__}: {exc}"
                )
                self._errors.append(error)
                if veto:
                    return f"Error: {error}"
                continue
            if veto and result:
                return result
        return None

"""Lifecycle hooks for the agent core: per-agent registry and dispatch.

Handlers are registered on one ``HookDispatcher`` instance per SessionRuntime. They run in
registration order; ``prepend=True`` inserts a handler before the existing
ones (most recent prepend runs first). The first truthy return value stops the
chain and becomes the result. Falsy values (None, False, 0, "") mean "no error"
and pass to the next handler. A handler exception is recorded in ``errors`` and
returned as an error string, which also stops the chain; callers decide what
that error means.

Handler signatures are event-specific:
- session_start(workspace: str)
- session_stop(reason: str)
- pre_tool_use(name: str, args: dict, tool_call_id: str | None) -> str | None
  A truthy return denies execution. The built-in path check validates args
  as-is and does not rewrite them.
- post_tool_use(name, args, tool_call_id, result, executed) -> None
- pre_compact(context) -> str | None
- stop(steps: int, answer: str | None, error: str | None) -> None
"""

from __future__ import annotations

import inspect
from enum import Enum
from typing import Awaitable, Callable

Handler = Callable[..., Awaitable[object] | object]


class HookEvent(str, Enum):
    """SessionRuntime lifecycle events; values are the names used in logs and config."""

    SESSION_START = "session_start"
    SESSION_STOP = "session_stop"
    PRE_TOOL_USE = "pre_tool_use"
    POST_TOOL_USE = "post_tool_use"
    PRE_COMPACT = "pre_compact"
    STOP = "stop"


class HookDispatcher:
    """Event registry and dispatcher owned by one SessionRuntime."""

    def __init__(self):
        self._handlers: dict[HookEvent, list[Handler]] = {}
        # Human-readable handler failures; hooks must never break the agent.
        self._errors: list[str] = []

    @property
    def errors(self) -> list[str]:
        """Recorded handler failures, as a read-only copy."""
        return list(self._errors)

    def on(
        self,
        event: HookEvent | str,
        handler: Handler | None = None,
        *,
        prepend: bool = False,
    ) -> Handler | Callable[[Handler], Handler]:
        """Register a handler, or return a decorator when called with one arg."""
        name = HookEvent(event)
        if handler is None:

            def decorator(func: Handler) -> Handler:
                self.register(name, func, prepend=prepend)
                return func

            return decorator

        self.register(name, handler, prepend=prepend)
        return handler

    def register(
        self,
        event: HookEvent | str,
        handler: Handler,
        *,
        prepend: bool = False,
    ) -> Handler:
        """Register a handler; prepend puts it before existing handlers."""
        name = HookEvent(event)
        handlers = self._handlers.setdefault(name, [])
        if prepend:
            handlers.insert(0, handler)
        else:
            handlers.append(handler)
        return handler

    def off(self, event: HookEvent | str, handler: Handler | None = None) -> None:
        """Remove one handler, or every handler for the event when omitted."""
        name = HookEvent(event)
        if handler is None:
            self._handlers.pop(name, None)
            return
        handlers = self._handlers.get(name)
        if not handlers:
            return
        try:
            handlers.remove(handler)
        except ValueError:
            return
        if not handlers:
            self._handlers.pop(name, None)

    def clear(self) -> None:
        """Remove every registered handler and the recorded errors."""
        self._handlers.clear()
        self._errors.clear()

    async def emit(self, event: HookEvent | str, *args: object) -> object | None:
        """Run handlers in order; return the first truthy result.

        Falsy results (None, False, 0, "") continue to the next handler.
        A handler exception is recorded in ``errors`` and returned as an error
        string, which stops the chain; it never propagates.
        """
        name = HookEvent(event)
        for handler in tuple(self._handlers.get(name, ())):
            try:
                result = handler(*args)
                if inspect.isawaitable(result):
                    result = await result
            except Exception as exc:
                error = f"{name.value}: {type(exc).__name__}: {exc}"
                self._errors.append(error)
                return f"Error: {error}"
            if result:
                return result
        return None

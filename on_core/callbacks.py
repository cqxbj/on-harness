"""UI callbacks injected into the SessionRuntime once at app startup.

Each callback is declared as a Protocol with named parameters instead of a bare
``Callable`` alias. A ``Callable[[str, str, str | None], None]`` tells a host
only the parameter *types* — the two adjacent ``str`` values are anonymous — so
parameter meaning is carried by the type itself here.

UIBridge is the push half of the host contract. The pull half is
``SessionRuntime.view()`` and ``context_usage()``; raw conversation history is
never handed to the host.
"""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Protocol


class OnText(Protocol):
    """One streamed chunk of model text."""

    def __call__(self, text: str) -> None: ...


class OnNote(Protocol):
    """A system notice, such as context pruning or compaction."""

    def __call__(self, text: str) -> None: ...


class OnTool(Protocol):
    """A tool call was requested; show it before policy judges it."""

    def __call__(
        self,
        name: str,
        args: dict[str, object],
        tool_call_id: str | None,
    ) -> Awaitable[None]: ...


class OnConfirm(Protocol):
    """Ask the user to approve a tool call; return False to decline."""

    def __call__(
        self,
        name: str,
        args: dict[str, object],
    ) -> Awaitable[bool]: ...


class OnToolResult(Protocol):
    """A finished tool call: the text it produced.

    ``output`` is shown as-is; the UI does not classify it. ``tool_call_id``
    correlates it with the matching ``OnTool`` call when the provider supplies
    one.
    """

    def __call__(
        self,
        name: str,
        output: str,
        tool_call_id: str | None,
    ) -> None: ...


class OnUsage(Protocol):
    """Signal that context usage changed after a request.

    Carries no data: the host pulls the fresh snapshot via the public
    ``context_usage()`` API, so this contract stays free of runtime types.
    """

    def __call__(self) -> None: ...


@dataclass(frozen=True)
class UIBridge:
    """Everything the core needs from the UI, in one object."""

    # Streamed answer text from the model (required for every request).
    on_content: OnText
    # Show a tool call before pre_tool_use judges it (display only).
    on_tool: OnTool
    # Ask the user to approve a tool call; return False to decline.
    on_confirm: OnConfirm
    # Show the tool result after execution or policy denial.
    on_tool_result: OnToolResult
    # Optional reasoning stream; models without reasoning never call it.
    on_thinking: OnText | None = None
    # Optional system notices such as context pruning or compaction.
    on_note: OnNote | None = None
    # Optional live context usage, pushed after each request's usage is recorded.
    on_usage: OnUsage | None = None


async def _ignore_tool(
    name: str,
    args: dict[str, object],
    tool_call_id: str | None,
) -> None:
    return None


async def _deny_confirmation(name: str, args: dict[str, object]) -> bool:
    return False


def silent_ui() -> UIBridge:
    """Build a UI bridge for isolated work that reports only its final result."""
    return UIBridge(
        on_content=lambda text: None,
        on_tool=_ignore_tool,
        on_confirm=_deny_confirmation,
        on_tool_result=lambda name, output, tool_call_id: None,
    )

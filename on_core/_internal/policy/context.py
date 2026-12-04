"""Narrow session capabilities needed by tool-call policy."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from ..agent import ApprovalMode
from ..tools import ToolManager

ConfirmTool = Callable[[str, dict[str, object]], Awaitable[bool]]


@dataclass(frozen=True, slots=True)
class ToolCallContext:
    """Current tool manager, approval mode, and confirmation callback."""

    tool_manager: ToolManager
    approval: ApprovalMode
    confirm: ConfirmTool

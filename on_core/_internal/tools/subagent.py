"""subagent tool: validate a delegation request and forward it to the runner."""

from __future__ import annotations

from collections.abc import Awaitable, Mapping
from typing import Protocol

from ..agent import ToolRisk
from ._base import Tool, ToolSchedule

# Owned by the tool layer; other modules import this instead of defining a copy.
SUBAGENT_TOOL_NAME = "subagent"


class SubagentRunner(Protocol):
    """Starts one isolated child session for the chosen profile name.

    The session layer supplies this callback, so the tool layer never imports
    SessionRuntime, sees the parent runtime values, or resolves a profile.
    """

    def __call__(
        self,
        *,
        agent: str | None,
        prompt: str,
    ) -> Awaitable[str]: ...


async def run_subagent(
    description: str,
    prompt: str,
    subagent_runner: SubagentRunner | None = None,
    agent: str | None = None,
) -> str:
    """Validate the request and hand the chosen agent name to the runner."""
    if not isinstance(description, str):
        raise ValueError("description must be a string")
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    if agent is not None and not isinstance(agent, str):
        raise ValueError("agent must be a string")
    if not description.strip():
        raise ValueError("description must not be empty")
    if not prompt.strip():
        raise ValueError("prompt must not be empty")
    if subagent_runner is None:
        raise ValueError("subagent runner is not available; cannot delegate")

    return await subagent_runner(
        agent=agent or None,
        prompt=f"Delegated task: {description}\n\n{prompt}",
    )


def make_subagent_tool(
    choices: Mapping[str, str],
    *,
    max_parallel: int,
) -> Tool:
    """Build the delegation tool from the session's agent choices.

    ``choices`` maps profile names to one-line descriptions. The tool only
    forwards the chosen name; the parent session resolves it to a profile.
    ``max_parallel`` is scheduling policy supplied by the caller.
    """
    if not choices:
        raise ValueError("subagent choices must not be empty")

    names = list(choices)
    available = "; ".join(
        f"{name}: {description.rstrip('.')}"
        for name, description in choices.items()
    )
    return Tool(
        name=SUBAGENT_TOOL_NAME,
        description=(
            "Delegate a focused, self-contained task to an independent subagent. "
            "For independent tasks, emit multiple subagent calls in one response; "
            f"up to {max_parallel} can run concurrently. "
            "Do not mix subagent calls with ordinary tool calls in one response. "
            f"Available agents: {available}. "
            "The final report is returned as the tool result."
        ),
        parameters={
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Short task label (3-5 words)",
                },
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "Complete task context and expected report; the subagent "
                        "cannot see the parent conversation"
                    ),
                },
                "agent": {
                    "type": "string",
                    "enum": names,
                    "default": names[0],
                    "description": "Subagent profile to use",
                },
            },
            "required": ["description", "prompt"],
        },
        func=run_subagent,
        risk=ToolRisk.LOW,
        inject=("subagent_runner",),
        schedule=ToolSchedule.DEFERRED_BATCH,
    )

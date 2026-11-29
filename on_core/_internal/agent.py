"""Agent profile: approval modes, tool risk, profile data, and roster factories.

This module is a dependency-free leaf: it imports nothing from prompts or
config. Callers inject the prompt text and step limit into the factories.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ApprovalMode(str, Enum):
    BUILD = "build"
    PLAN = "plan"


class ToolRisk(str, Enum):
    LOW = "low"        # read-only tools
    MEDIUM = "medium"  # workspace edits
    HIGH = "high"      # shell execution or unclassified tools


class ToolPermission(str, Enum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"


class AgentMode(str, Enum):
    PRIMARY = "primary"
    SUBAGENT = "subagent"
    ALL = "all"


@dataclass(frozen=True)
class AgentProfile:
    """One agent: its prompt template, limits, and approval mode.

    ``prompt_template`` is the initial text only; the session composes the
    final prompt (filling in skills) and stores it in the context. Frozen:
    changing a field means building a new profile, never editing a shared one.
    """

    prompt_template: str
    max_steps: int
    approval: ApprovalMode = ApprovalMode.BUILD
    mode: AgentMode = AgentMode.PRIMARY
    description: str = ""


def default_agent_profiles(
    prompt_template: str,
    max_steps: int,
) -> dict[str, AgentProfile]:
    """Build the built-in build/plan roster from caller-supplied inputs.

    Insertion order matters: the first profile is the SessionRuntime's default.
    """
    return {
        "build": AgentProfile(
            prompt_template=prompt_template,
            max_steps=max_steps,
            approval=ApprovalMode.BUILD,
            description=(
                "In-workspace tools run; outside-workspace targets and "
                "destructive shell commands ask."
            ),
        ),
        "plan": AgentProfile(
            prompt_template=prompt_template,
            max_steps=max_steps,
            approval=ApprovalMode.PLAN,
            description="Read-only tools run; outside-workspace targets ask.",
        ),
    }


def default_subagent_profiles(
    prompt_template: str,
    max_steps: int,
) -> dict[str, AgentProfile]:
    """Build the built-in subagent roster from caller-supplied inputs."""
    return {
        "explore": AgentProfile(
            prompt_template=prompt_template,
            max_steps=max_steps,
            approval=ApprovalMode.PLAN,
            mode=AgentMode.SUBAGENT,
            description="Read-only codebase exploration, search, and analysis.",
        ),
    }


def copy_agent_profiles(
    agents: dict[str, AgentProfile],
) -> dict[str, AgentProfile]:
    """Return an independent roster for one session.

    Profiles are frozen, so the values cannot change; the copy only detaches the
    roster mapping, letting a session swap a profile without touching the
    module-level default.
    """
    return dict(agents)

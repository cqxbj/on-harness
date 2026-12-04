"""Prompt content and assembly.

Each prompt is one readable block. ``${skills}`` marks where the workspace
skills index is injected at session start, via :class:`string.Template` — the
single part discovered from disk. The index is rendered by ``skills.prompt``.

The system prompt depends only on the profile, never on the active approval
mode. Switching modes therefore leaves the request prefix untouched, so provider
prefix caching survives; the mode travels in the per-turn ``<agent status>``
block instead.
"""

from .render import render_project_instructions, render_system_prompt
from .templates import (
    AGENTS_FILENAME,
    COMPACTION_PROMPT,
    EXPLORE_SUBAGENT_SYSTEM_PROMPT,
    INIT_PROMPT,
    SYSTEM_PROMPT,
)

__all__ = [
    "AGENTS_FILENAME",
    "COMPACTION_PROMPT",
    "EXPLORE_SUBAGENT_SYSTEM_PROMPT",
    "INIT_PROMPT",
    "SYSTEM_PROMPT",
    "render_project_instructions",
    "render_system_prompt",
]

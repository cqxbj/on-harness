"""Skill metadata index rendered into the system prompt."""

from __future__ import annotations

from typing import Sequence

from .discovery import SKILL_SCOPE_PROJECT, SKILL_SCOPE_USER, SkillMeta

SKILL_DESCRIPTION_MAX_CHARS = 1000
SKILL_INDEX_MAX_CHARS = 30_000

_SKILLS_INDEX_HEADER = """\
## Skills

Available skills are listed below with their scope and description. When a task
matches one, call the `skill` tool with its name to load the full instructions
before acting. Loading a skill also returns a bounded structure of its bundled
files. Read a bundled file with the `skill` tool's `file` argument; run scripts
with the shell tool (build mode only).

Skills may be project-level (inside the workspace) or user-level (outside it).
The `skill` tool reads bundled files from either scope; its `file` argument is
relative to the selected skill's base directory, not `cwd`.

"""


def render_skill_index(skills: Sequence[SkillMeta]) -> str:
    """Build the metadata index shown in the system prompt."""
    if not skills:
        return ""

    skills = sorted(skills, key=lambda skill: skill.name)
    full_lines = [
        _render_index_line(skill, SKILL_DESCRIPTION_MAX_CHARS) for skill in skills
    ]
    full_text = _SKILLS_INDEX_HEADER + "\n".join(full_lines)
    if len(full_text) <= SKILL_INDEX_MAX_CHARS:
        return full_text

    # Keep every name visible. Shrink descriptions uniformly so the model
    # can still discover and activate each skill within the soft budget.
    name_only = [_render_index_name(skill) for skill in skills]
    overhead = len(_SKILLS_INDEX_HEADER) + sum(len(line) + 1 for line in name_only)
    # Every rendered description also adds ": " between the name and text.
    overhead += 2 * len(skills)
    remaining = max(0, SKILL_INDEX_MAX_CHARS - overhead)
    description_limit = min(
        SKILL_DESCRIPTION_MAX_CHARS,
        remaining // len(skills),
    )
    compact_lines = [_render_index_line(skill, description_limit) for skill in skills]
    return _SKILLS_INDEX_HEADER + "\n".join(compact_lines)


def _render_index_name(skill: SkillMeta) -> str:
    """Render a skill name with its scope for the prompt index."""
    if skill.scope in (SKILL_SCOPE_USER, SKILL_SCOPE_PROJECT):
        return f"- `{skill.name}` [{skill.scope}]"
    return f"- `{skill.name}`"


def _render_index_line(skill: SkillMeta, description_limit: int) -> str:
    """Render one skill's name, scope, and optional description."""
    name = _render_index_name(skill)
    description = _truncate_description(skill.description, description_limit)
    return f"{name}: {description}" if description else name


def _truncate_description(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"
    return text[: limit - 1].rstrip() + "…"

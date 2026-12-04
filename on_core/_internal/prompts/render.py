"""Prompt assembly: fill templates with skills and project instructions."""

from string import Template
from typing import Sequence

from ..skills import SkillMeta, render_skill_index
from .templates import AGENTS_FILENAME


def render_project_instructions(text: str) -> str:
    """Render the workspace AGENTS.md block, or empty text when absent."""
    body = text.strip()
    if not body:
        return ""
    return (
        f"## Project instructions ({AGENTS_FILENAME})\n\n"
        "Follow these workspace instructions. Harness permissions and tool "
        "rules still apply.\n\n"
        f"<project-instructions>\n{body}\n</project-instructions>"
    )


def render_system_prompt(
    template: str,
    skills: Sequence[SkillMeta],
    project_instructions: str = "",
) -> str:
    """Fill the template's project-instruction and skills placeholders.

    ``safe_substitute`` leaves any other ``$name`` in the template untouched,
    so shell snippets such as ``$HOME`` survive verbatim. Templates without a
    placeholder still get the corresponding section: project instructions are
    prepended, and the skills index is appended.
    """
    index = render_skill_index(skills).strip()
    project = render_project_instructions(project_instructions).strip()
    has_skills = "${skills}" in template
    has_project = "${project_instructions}" in template

    composed = Template(template).safe_substitute(
        skills=index if has_skills else "",
        project_instructions=project if has_project else "",
    ).lstrip("\n")
    if index and not has_skills:
        composed = f"{composed.rstrip()}\n\n{index}"
    if project and not has_project:
        composed = f"{composed.rstrip()}\n\n{project}"
    return composed.rstrip() + "\n"

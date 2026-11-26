"""Skill discovery and parsing.

A skill is a directory containing ``SKILL.md`` with YAML frontmatter
(``name`` and ``description``) followed by Markdown instructions. Discovery
only advertises each skill's metadata; the body is loaded by the ``skill``
tool in ``tools.py`` when the model calls it. Prompt index rendering lives in
``prompts.py``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import yaml

logger = logging.getLogger(__name__)

SKILL_FILENAME = "SKILL.md"
# Frontmatter is metadata, not content. Cap the raw block so a huge header
# cannot slow startup; YAML aliases can still expand, so project skills remain
# trusted input.
FRONTMATTER_MAX_CHARS = 64_000
SKILL_NAME_MAX_CHARS = 64
SKILL_SCOPE_USER = "user"
SKILL_SCOPE_PROJECT = "project"
PROJECT_SKILLS_PATH = Path(".on-harness") / "skills"


def project_skills_dir(workspace: Path) -> Path:
    """Return the project-level skills directory for a workspace."""
    return Path(workspace).expanduser() / PROJECT_SKILLS_PATH


def skill_roots(
    workspace: Path,
    user_skills_dir: Path,
) -> list[tuple[Path, str]]:
    """Return skill roots ordered low to high priority: user, then project.

    ``user_skills_dir`` is supplied by the caller so this module owns no
    config lookup. The project root is included only when it resolves inside
    the workspace, so a symlinked ``.on-harness/skills`` cannot pull in
    an outside tree.
    """
    workspace = Path(workspace).expanduser().resolve()
    roots: list[tuple[Path, str]] = [
        (Path(user_skills_dir).expanduser(), SKILL_SCOPE_USER)
    ]
    try:
        project_root = project_skills_dir(workspace).resolve()
    except OSError:
        return roots
    if project_root.is_relative_to(workspace):
        roots.append((project_root, SKILL_SCOPE_PROJECT))
    return roots


def _resolved_within(path: Path, root: Path) -> Path | None:
    """Resolve a candidate path, returning it only when it stays inside root."""
    try:
        resolved = path.resolve()
    except OSError:
        return None
    return resolved if resolved.is_relative_to(root) else None

_SKILL_NAME_RE = re.compile(
    rf"^[A-Za-z0-9][A-Za-z0-9._-]{{0,{SKILL_NAME_MAX_CHARS - 1}}}$"
)


@dataclass(frozen=True)
class SkillMeta:
    """Metadata injected into the system prompt."""

    name: str
    description: str
    scope: str = "unknown"


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split SKILL.md into YAML frontmatter fields and Markdown body."""
    text = text.removeprefix("\ufeff")
    lines = text.splitlines()
    if not lines or lines[0].rstrip() != "---":
        raise ValueError("missing opening '---' frontmatter delimiter")

    # A closing delimiter must start at column zero; an indented ``---`` is
    # ordinary text inside a block scalar.
    closing = None
    for index in range(1, len(lines)):
        if lines[index].rstrip() == "---":
            closing = index
            break
    if closing is None:
        raise ValueError("missing closing '---' frontmatter delimiter")

    raw = "\n".join(lines[1:closing])
    if len(raw) > FRONTMATTER_MAX_CHARS:
        raise ValueError("frontmatter is too large")
    # BaseLoader only constructs str/list/dict; it never instantiates Python
    # objects from YAML tags.
    try:
        data = yaml.load(raw, Loader=yaml.BaseLoader) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid frontmatter: {exc}") from exc
    except RecursionError as exc:
        raise ValueError("frontmatter is too deeply nested") from exc
    if not isinstance(data, dict):
        raise ValueError("frontmatter must be a mapping")

    # BaseLoader keeps every scalar as text, so descriptions such as "yes" or
    # "2026-01-01" survive unchanged. Lists and nested maps are parsed but
    # ignored; only the string fields are consumed below.
    fields: dict[str, str] = {
        str(key): value for key, value in data.items() if isinstance(value, str)
    }

    body = "\n".join(lines[closing + 1 :]).strip()
    return fields, body


def validate_skill_fields(
    fields: dict[str, str], body: str, directory: Path
) -> None:
    """Validate parsed SKILL.md frontmatter fields and body."""
    name = fields.get("name", "").strip()
    description = fields.get("description", "").strip()

    if not name:
        raise ValueError("frontmatter field 'name' is required")
    if not _SKILL_NAME_RE.fullmatch(name):
        raise ValueError(
            "skill name must be 1-64 characters using letters, numbers, '.', '_' or '-'"
        )
    if name != directory.name:
        raise ValueError(
            f"skill name '{name}' must match directory name '{directory.name}'"
        )
    if not description:
        raise ValueError("frontmatter field 'description' is required")
    if not body:
        raise ValueError("skill body must not be empty")


def skill_meta_from_markdown(text: str, directory: Path) -> SkillMeta:
    """Parse and validate one SKILL.md's frontmatter."""
    fields, body = _split_frontmatter(text)
    validate_skill_fields(fields, body, directory)
    return SkillMeta(
        name=fields["name"].strip(),
        # The index is one line per skill, so fold block scalars here.
        description=" ".join(fields["description"].split()),
    )


def skill_body_from_markdown(text: str, directory: Path) -> str:
    """Parse, validate, and return the Markdown body after the frontmatter."""
    fields, body = _split_frontmatter(text)
    validate_skill_fields(fields, body, directory)
    return body


def discover_skills(
    roots: Sequence[Path],
    scopes: Sequence[str] | None = None,
) -> list[SkillMeta]:
    """Discover skills from roots ordered from lowest to highest priority.

    ``scopes``, when provided, labels each root and must align with ``roots``.
    """
    if scopes is not None and len(scopes) != len(roots):
        raise ValueError("scopes must match roots")

    skills: dict[str, SkillMeta] = {}

    # Callers pass roots low-to-high: each later root overrides earlier names.
    for index, raw_root in enumerate(roots):
        root = Path(raw_root).expanduser()
        try:
            root = root.resolve()
        except OSError:
            continue
        if not root.is_dir():
            continue

        try:
            entries = sorted(root.iterdir(), key=lambda entry: entry.name)
        except OSError:
            continue

        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.is_symlink() or not entry.is_dir():
                continue

            skill_md_path = _resolved_within(entry / SKILL_FILENAME, root)
            if skill_md_path is None or not skill_md_path.is_file():
                continue

            try:
                text = skill_md_path.read_text(encoding="utf-8")
                skill = skill_meta_from_markdown(text, entry)
            except (OSError, UnicodeError, ValueError) as exc:
                logger.warning("skill %s skipped: %s", skill_md_path, exc)
                continue

            if scopes is not None:
                skill = replace(skill, scope=scopes[index])

            # Roots are ordered low to high priority, so later definitions
            # intentionally replace earlier ones with the same name.
            skills[skill.name] = skill

    return [skills[name] for name in sorted(skills)]


def discover_prompt_skills(
    workspace: Path,
    user_skills_dir: Path,
) -> list[SkillMeta]:
    """Discover user and project skills for the system prompt index."""
    roots = skill_roots(workspace, user_skills_dir)
    return discover_skills(
        [root for root, _scope in roots],
        scopes=[scope for _root, scope in roots],
    )

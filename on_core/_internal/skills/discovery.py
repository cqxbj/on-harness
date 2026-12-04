"""Skill discovery and parsing.

A skill is a directory containing ``SKILL.md`` with YAML frontmatter
(``name`` and ``description``) followed by Markdown instructions. The module
has two consumers:

- Prompt discovery (``discover_prompt_skills``) runs once at session startup
  and contributes each skill's metadata to the system prompt index.
- The ``skill`` tool in ``tools/skill.py`` loads one body on demand through
  ``skill_body_from_markdown``, lists bundled files through
  ``skill_structure``, and reads them through the same tool.

Both consumers share the root resolution and frontmatter parsing sections
below. Prompt index rendering lives in the sibling ``prompt.py``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


# ---- shared: paths and roots ----------------------------------------------
# Used by both the startup index and the `skill` tool.

SKILL_FILENAME = "SKILL.md"
SKILL_SCOPE_USER = "user"
SKILL_SCOPE_PROJECT = "project"
PROJECT_SKILLS_PATH = Path(".on-harness") / "skills"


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
        project_root = (workspace / PROJECT_SKILLS_PATH).resolve()
    except OSError:
        return roots
    if project_root.is_relative_to(workspace):
        roots.append((project_root, SKILL_SCOPE_PROJECT))
    return roots


# ---- skill tool: bundled-file structure -----------------------------------
# Shown only when a skill is loaded, so it stays out of the per-turn prompt.
# Keep the listing bounded in case a skill directory is unexpectedly large.

SKILL_STRUCTURE_MAX_ENTRIES = 100
SKILL_STRUCTURE_MAX_DEPTH = 4
SKILL_STRUCTURE_IGNORED_DIRS = frozenset(
    {".git", "node_modules", "__pycache__", ".venv", "venv", ".pytest_cache"}
)


@dataclass(frozen=True)
class SkillStructure:
    """Bounded listing of a skill's bundled paths.

    ``truncated`` means the entry quota was reached with more content possibly
    left. ``depth_truncated`` means a directory at the depth limit was listed
    but not expanded.
    """

    entries: tuple[str, ...]
    truncated: bool = False
    depth_truncated: bool = False


def skill_structure(directory: Path) -> SkillStructure:
    """Return a bounded, deterministic listing of paths inside a skill.

    Directories end with ``/``. ``SKILL.md`` is omitted because its body is
    returned by the skill tool. Hidden entries, symlinks, and common
    dependency/cache directories are skipped.
    """
    base = Path(directory).resolve()
    entries: list[str] = []
    queue: list[tuple[Path, str, int]] = [(base, "", 0)]
    depth_truncated = False

    while queue:
        current, prefix, depth = queue.pop(0)
        try:
            children = sorted(
                current.iterdir(),
                key=lambda child: (child.is_file(), child.name),
            )
        except OSError:
            continue

        for index, child in enumerate(children):
            if child.name.startswith(".") or child.name in SKILL_STRUCTURE_IGNORED_DIRS:
                continue
            if child.is_symlink():
                continue

            relative = f"{prefix}{child.name}"
            if child.is_dir():
                entries.append(f"{relative}/")
                if depth + 1 < SKILL_STRUCTURE_MAX_DEPTH:
                    queue.append((child, f"{relative}/", depth + 1))
                else:
                    depth_truncated = True
            elif child.is_file() and child.name != SKILL_FILENAME:
                entries.append(relative)

            if len(entries) >= SKILL_STRUCTURE_MAX_ENTRIES:
                # Check the unvisited children for another entry so an exact
                # quota is not reported as truncated. Queued directories are
                # assumed to have content; an empty one can only over-report.
                more_visible = any(
                    not candidate.name.startswith(".")
                    and candidate.name not in SKILL_STRUCTURE_IGNORED_DIRS
                    and not candidate.is_symlink()
                    and (
                        candidate.is_dir()
                        or (
                            candidate.is_file()
                            and candidate.name != SKILL_FILENAME
                        )
                    )
                    for candidate in children[index + 1 :]
                )
                return SkillStructure(
                    tuple(entries), more_visible or bool(queue), depth_truncated
                )

    return SkillStructure(tuple(entries), False, depth_truncated)


# ---- shared: frontmatter parsing ------------------------------------------
# Both consumers validate through these helpers. A file that fails here is
# skipped during discovery and reported as a tool error when loaded.

# Frontmatter is metadata, not content. Cap the raw block so a huge header
# cannot slow startup; YAML aliases can still expand, so project skills remain
# trusted input.
FRONTMATTER_MAX_CHARS = 64_000
SKILL_NAME_MAX_CHARS = 64
_SKILL_NAME_RE = re.compile(
    rf"^[A-Za-z0-9][A-Za-z0-9._-]{{0,{SKILL_NAME_MAX_CHARS - 1}}}$"
)


def _split_frontmatter(text: str) -> tuple[dict[str, str], str, int]:
    """Split SKILL.md into fields, body, and the body's 1-based start line."""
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

    # The body is stripped, so point at the first non-blank line after the
    # closing delimiter; a continuation offset can then index the raw file.
    body_start = closing + 1
    while body_start < len(lines) and not lines[body_start].strip():
        body_start += 1
    body = "\n".join(lines[closing + 1 :]).strip()
    return fields, body, body_start + 1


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


# ---- prompt discovery -----------------------------------------------------
# SessionRuntime calls discover_prompt_skills() once; the prompts package
# renders the returned SkillMeta entries into the system prompt index.

@dataclass(frozen=True)
class SkillMeta:
    """Metadata injected into the system prompt."""

    name: str
    description: str
    scope: str = "unknown"


@dataclass(frozen=True, slots=True)
class SkillInfo:
    """One discovered skill, safe to project to a frontend."""

    name: str
    description: str
    scope: str


def discover_prompt_skills(
    workspace: Path,
    user_skills_dir: Path,
) -> list[SkillMeta]:
    """Discover user and project skills for the system prompt index.

    Roots are scanned low to high priority, so project skills override user
    skills with the same name. Missing, hidden, and invalid entries are
    skipped.
    """
    skills: dict[str, SkillMeta] = {}

    for raw_root, scope in skill_roots(workspace, user_skills_dir):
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

            # Resolve through symlinks before checking containment: a link
            # inside the root must not point at a SKILL.md outside it. An
            # unresolvable path is treated like a missing one.
            try:
                skill_md_path = (entry / SKILL_FILENAME).resolve()
            except OSError:
                continue
            if not skill_md_path.is_relative_to(root):
                continue
            if not skill_md_path.is_file():
                continue

            try:
                text = skill_md_path.read_text(encoding="utf-8")
                fields, body, _body_line = _split_frontmatter(text)
                validate_skill_fields(fields, body, entry)
                skill = SkillMeta(
                    name=fields["name"].strip(),
                    # The index is one line per skill, so fold block scalars.
                    description=" ".join(fields["description"].split()),
                    scope=scope,
                )
            except (OSError, UnicodeError, ValueError) as exc:
                logger.warning("skill %s skipped: %s", skill_md_path, exc)
                continue

            # Later roots intentionally replace earlier definitions.
            skills[skill.name] = skill

    return [skills[name] for name in sorted(skills)]


# ---- skill tool: body load ------------------------------------------------
# The `skill` tool re-reads SKILL.md on each call instead of reusing the
# startup index, so the body always reflects the file on disk.

def skill_body_from_markdown(text: str, directory: Path) -> tuple[str, int]:
    """Parse and validate, returning the Markdown body and its start line.

    The line is 1-based and indexes ``text``, so a paginated caller can point
    a continuation offset at the body inside the original file.
    """
    fields, body, body_line = _split_frontmatter(text)
    validate_skill_fields(fields, body, directory)
    return body, body_line

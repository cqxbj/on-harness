"""skill tool: load one skill's instructions, structure, or a bundled file."""

from __future__ import annotations

from pathlib import Path

from ..agent import ToolRisk
from ..skills import (
    SKILL_FILENAME,
    skill_body_from_markdown,
    skill_roots,
    skill_structure,
)
from ._base import MAX_OUTPUT_CHARS, Tool
from .read import READ_DEFAULT_LIMIT

SKILL_FILE_MAX_BYTES = 1_000_000  # bound a single bundled-file read
# Leave room for headers and continuation notices so the dispatcher's
# MAX_OUTPUT_CHARS truncation never cuts a skill page.
SKILL_FILE_MAX_PAGE_CHARS = MAX_OUTPUT_CHARS - 6_000

# Owned by the tool layer; other modules import this instead of defining a copy.
SKILL_TOOL_NAME = "skill"


def _skill_page(
    lines: list[str],
    offset: int,
    limit: int,
    max_chars: int = SKILL_FILE_MAX_PAGE_CHARS,
) -> tuple[str, int, int, bool]:
    """Select a line page that fits ``max_chars``.

    Returns ``(text, start_line, end_line, truncated)``. A line that alone
    exceeds the page budget raises ValueError: line offsets cannot continue
    inside a line, so returning a clipped line would silently lose data.
    """
    if not lines:
        if offset > 1:
            raise ValueError("Offset out of range: the file has 0 lines")
        return "", 1, 0, False
    if offset > len(lines):
        raise ValueError(f"Offset out of range: the file has {len(lines)} lines")

    page: list[str] = []
    used = 0
    for line in lines[offset - 1 : offset - 1 + limit]:
        cost = len(line) + (1 if page else 0)
        if page and used + cost > max_chars:
            break
        if not page and cost > max_chars:
            raise ValueError(
                f"Line {offset} is too long to display "
                f"({len(line)} chars; page budget {max_chars}); "
                "use the shell tool in build mode"
            )
        page.append(line)
        used += cost

    end = offset + len(page) - 1
    return "\n".join(page), offset, end, end < len(lines)


def load_skill(
    name: str,
    workspace: Path,
    user_skills_dir: Path,
    file: str | None = None,
    offset: int = 1,
    limit: int = READ_DEFAULT_LIMIT,
) -> str:
    """Load one skill by name; project-level skills shadow user-level ones.

    Without ``file`` the result includes the bundled-file structure and the
    first page of the SKILL.md body. With ``file`` it includes only that
    bundled file; the body and structure are not repeated. Long text is paged
    by line, and a truncated page ends with the next ``offset``.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"unknown skill '{name}'")
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"unknown skill '{name}'")
    if file is not None and not isinstance(file, str):
        raise ValueError("file must be a string")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 1:
        raise ValueError("offset must be an integer >= 1")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be an integer >= 1")

    # Highest priority first: project-level wins; user-level is the fallback.
    errors: list[Exception] = []
    for root, scope in reversed(skill_roots(workspace, user_skills_dir)):
        try:
            root = root.resolve()
        except OSError:
            continue
        skill_directory = root / name
        if skill_directory.is_symlink() or not skill_directory.is_dir():
            continue
        try:
            skill_file = (skill_directory / SKILL_FILENAME).resolve()
        except OSError:
            continue
        if not skill_file.is_relative_to(root) or not skill_file.is_file():
            continue
        try:
            text = skill_file.read_text(encoding="utf-8")
            body, body_line = skill_body_from_markdown(text, skill_directory)
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(exc)
            continue

        if file is not None:
            # `file` is model-supplied and untrusted: keep it relative to the
            # validated skill directory. Directory skills can bundle files
            # outside the workspace, which the read tool cannot reach. Hidden
            # and ignored entries are only hidden from the structure listing;
            # a known path stays readable here.
            if not file or Path(file).is_absolute():
                raise ValueError(
                    "file must be a relative path inside the skill directory"
                )
            base = skill_directory.resolve()
            target = (base / file).resolve()
            if not target.is_relative_to(base):
                raise ValueError("file escapes the skill directory")
            if target.is_dir():
                raise IsADirectoryError(f"File is a directory: {file}")
            if not target.is_file():
                raise FileNotFoundError(f"File not found in skill '{name}': {file}")
            if target.stat().st_size > SKILL_FILE_MAX_BYTES:
                raise ValueError(
                    f"File is too large to read "
                    f"(max {SKILL_FILE_MAX_BYTES} bytes): {file}"
                )
            data = target.read_bytes()
            if b"\x00" in data:
                raise ValueError(f"Cannot read binary file: {file}")
            content = data.decode("utf-8", errors="replace")
            lines = content.splitlines()
            page, start, end, truncated = _skill_page(lines, offset, limit)
            header = (
                f"File: {file} (lines {start}-{end} of {len(lines)})"
                if lines
                else f"File: {file} (0 lines)"
            )
            parts = [
                f"Skill: {name}",
                f"Scope: {scope}",
                f"Base directory: {base}",
                header,
            ]
            if page:
                parts.extend(["", page])
            if truncated:
                parts.extend(
                    [
                        "",
                        (
                            "[Output truncated. Continue reading with "
                            f"offset: {end + 1}]"
                        ),
                    ]
                )
            return "\n".join(parts)

        # Structure is metadata, not content: list paths only, and keep the
        # listing bounded so a large skill cannot flood the context. Hidden
        # entries and ignored directories are skipped for display; file mode
        # can still read a known path.
        structure = skill_structure(skill_directory)
        parts = [
            f"Skill: {name}",
            f"Scope: {scope}",
            f"Base directory: {skill_directory}",
        ]
        if structure.entries:
            lines = ["Structure:", *(f"  {entry}" for entry in structure.entries)]
            if structure.truncated:
                lines.append(
                    f"  ... (structure limited to {len(structure.entries)} entries)"
                )
            if structure.depth_truncated:
                lines.append("  ... (deeper entries not listed)")
            parts.extend(["", "\n".join(lines)])

        # Page the body with the same line offsets as `file=SKILL.md`, so the
        # continuation notice indexes the raw SKILL.md file.
        header = "\n".join(parts)
        body_budget = max(MAX_OUTPUT_CHARS - len(header) - 500, 1_000)
        body_lines = body.splitlines()
        page, _start, end, truncated = _skill_page(
            body_lines, 1, len(body_lines), body_budget
        )
        parts.extend(["", page])
        if truncated:
            parts.extend(
                [
                    "",
                    (
                        '[Output truncated. Continue with file="SKILL.md" '
                        f"offset={body_line + end}]"
                    ),
                ]
            )
        return "\n".join(parts)

    if errors:
        raise errors[-1]
    raise ValueError(f"unknown skill '{name}'")


SKILL_TOOL = Tool(
    name=SKILL_TOOL_NAME,
    description=(
        "Load a skill's instructions and bundled-file structure, or read "
        "one bundled file. Omit `file` to load the skill: returns its "
        "scope, base directory, a bounded structure listing of bundled "
        "files, and the first page of the SKILL.md instructions. Set "
        "`file` to a path relative to the skill's base directory to read "
        "that one file instead; the instructions and structure are not "
        "returned again. Long content is returned in pages; a truncated "
        "result ends with the offset to use next, and `offset`/`limit` "
        "control paging. `file` only reads text; to execute a bundled "
        "script, use the shell tool with an absolute path under the base "
        "directory."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": (
                    "Exact skill name from the available skills list"
                ),
            },
            "file": {
                "type": "string",
                "description": (
                    "Optional. Omit to load the skill itself (structure + "
                    "instructions). Set to a path relative to the skill base "
                    "directory, e.g. 'references/spec.md', to read that one "
                    "bundled file instead. The body and structure are not "
                    "repeated in file mode. Must not be absolute or leave the "
                    "skill directory. Reading does not execute scripts. Use "
                    "`offset` and `limit` to page through a long file."
                ),
            },
            "offset": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "With `file`: 1-based line to start from (default 1). "
                    "Use the value from a truncated result's continuation "
                    "notice. Ignored when `file` is omitted."
                ),
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "With `file`: maximum lines per page "
                    f"(default {READ_DEFAULT_LIMIT}). Ignored when "
                    "`file` is omitted."
                ),
            },
        },
        "required": ["name"],
    },
    func=load_skill,
    risk=ToolRisk.LOW,
)

"""skill tool: load one skill's instructions, structure, or a bundled file."""

from __future__ import annotations

from ...config import READ_DEFAULT_LIMIT
from ..agent import ToolRisk
from ..skills.loader import load_skill
from ._base import Tool

SKILL_TOOL_NAME = "skill"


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
    inject=("workspace", "user_skills_dir"),
)

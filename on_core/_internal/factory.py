"""Session assembly: build core collaborators and wire a SessionRuntime."""

from __future__ import annotations

from pathlib import Path

from .. import config as _config
from ..config import (
    DEFAULT_MAX_STEPS,
    REASONING_EFFORT_DEFAULT,
    SUBAGENT_MAX_PARALLEL,
    WEB_SEARCH_DEFAULT_ENABLED,
    CoreConfig,
)
from .agent import AgentProfile, default_agent_profiles, default_subagent_profiles
from .input import InputInterpreter
from .llm import build_llm_client
from .prompts import AGENTS_FILENAME, EXPLORE_SUBAGENT_SYSTEM_PROMPT, SYSTEM_PROMPT
from .session.runtime import SessionRuntime
from .skills import discover_prompt_skills
from .tools import ToolManager, default_tools, make_subagent_tool

# Built-in roster: agent.py only provides the factory; prompt text and step
# limit are injected here. Insertion order sets the default agent (build).
DEFAULT_AGENT_PROFILES = default_agent_profiles(SYSTEM_PROMPT, DEFAULT_MAX_STEPS)

# Built-in subagent roster: the runtime owns profile resolution, so the tool
# layer only needs the names and descriptions that shape its schema.
DEFAULT_SUBAGENT_PROFILES = default_subagent_profiles(
    EXPLORE_SUBAGENT_SYSTEM_PROMPT, DEFAULT_MAX_STEPS
)
DEFAULT_SUBAGENT_CHOICES = {
    name: profile.description
    for name, profile in DEFAULT_SUBAGENT_PROFILES.items()
}

AGENTS_MAX_CHARS = 32_000


def load_project_instructions(workspace: Path) -> str:
    """Read the workspace AGENTS.md once; return empty text when unavailable.

    The file must resolve inside the workspace, so a symlink cannot pull in an
    outside tree. Unreadable or non-UTF-8 files are ignored rather than failing
    the session.
    """
    root = Path(workspace).expanduser().resolve()
    try:
        path = (root / AGENTS_FILENAME).resolve()
    except OSError:
        return ""
    if not path.is_relative_to(root) or not path.is_file():
        return ""

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ""
    if not text.strip():
        return ""

    if len(text) > AGENTS_MAX_CHARS:
        # Bound prompt size; keep the beginning, where setup/commands live.
        return (
            text[:AGENTS_MAX_CHARS].rstrip()
            + f"\n\n... (truncated at {AGENTS_MAX_CHARS} characters)"
        )
    return text.strip()


def assemble_session(
    core_config: CoreConfig,
    workspace: Path,
    *,
    parent_id: str | None = None,
    agents: dict[str, AgentProfile] | None = None,
    reasoning_effort: str = REASONING_EFFORT_DEFAULT,
    web_search_enabled: bool = WEB_SEARCH_DEFAULT_ENABLED,
    session_id: str | None = None,
) -> SessionRuntime:
    """Build the core parts and inject them into a runtime.

    All assembly lives here; the runtime only coordinates what it is given.
    A primary session also gets the subagent roster and a child factory for
    isolated subagent runs.
    """
    if workspace is None:
        raise TypeError("workspace is required")
    llm_client = build_llm_client(core_config)
    tools = default_tools()
    if parent_id is None:
        tools.append(
            make_subagent_tool(
                DEFAULT_SUBAGENT_CHOICES, max_parallel=SUBAGENT_MAX_PARALLEL
            )
        )
    user_root = _config.user_skills_dir()
    tool_manager = ToolManager(
        workspace,
        tools,
        user_skills_dir=user_root,
        shell_backend_mode=core_config.shell_backend_mode,
    )
    skills = discover_prompt_skills(tool_manager.workspace, user_root)
    project_instructions = load_project_instructions(tool_manager.workspace)
    input_interpreter = InputInterpreter(tool_manager.workspace)
    return SessionRuntime(
        core_config=core_config,
        workspace=workspace,
        llm_client=llm_client,
        tool_manager=tool_manager,
        input_interpreter=input_interpreter,
        skills=skills,
        project_instructions=project_instructions,
        agents=DEFAULT_AGENT_PROFILES if agents is None else agents,
        reasoning_effort=reasoning_effort,
        web_search_enabled=web_search_enabled,
        session_id=session_id,
        parent_id=parent_id,
        subagent_profiles=DEFAULT_SUBAGENT_PROFILES if parent_id is None else None,
        child_factory=assemble_session if parent_id is None else None,
    )

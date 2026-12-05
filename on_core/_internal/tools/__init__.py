"""Tool layer: tool definitions plus the ToolManager that dispatches them.

Naming rule: a bare filename is one model-facing tool (read.py, glob.py,
grep.py, edit.py, shell.py, skill.py, subagent.py, web_search.py,
web_fetch.py); an underscore filename or package is machinery behind those
tools (_base.py, _lines.py, _manager.py, _shell/, _web/). Each tool file keeps
the implementation function followed directly by the module-level ``Tool``
constant that names it, describes it to the model, declares its path rule /
injected dependencies / schedule, and points at the function. The skill tool
wraps ``skills.loader.load_skill`` directly.
``_shell/`` owns shell execution, sandbox backend selection, and the
login-shell environment; ``ToolManager`` is the only entry point into it.
``_web/`` owns web search (ddgs), fetch transport (httpx), and HTML extraction
(trafilatura); the web tool modules only see its normalized results.
``default_tools()`` in _manager.py is only the ordered collection of those
constants.

This package root re-exports the layer's public surface (Tool, ToolManager,
PathRule, ToolSchedule, the tool-name constants, and shared constants). Tool
functions and per-tool constants are imported from their own modules.

read / write / edit / shell / glob / grep / web_search / web_fetch. ``read``
handles both files and non-recursive directory listings; ``web_search`` and
``web_fetch`` are read-only public-web tools.
Names, parameters, and output style follow OpenCode's core tool set.
"""

from ._base import (
    MAX_OUTPUT_CHARS,
    PROTECTED_PATH_PARTS,
    PathRule,
    Tool,
    ToolSchedule,
)
from ._manager import WEB_TOOL_NAMES, ToolManager, default_tools
from .shell import SHELL_TOOL_NAME
from .skill import SKILL_TOOL_NAME
from .subagent import SUBAGENT_TOOL_NAME, SubagentRunner, make_subagent_tool

__all__ = [
    "MAX_OUTPUT_CHARS",
    "PROTECTED_PATH_PARTS",
    "PathRule",
    "SHELL_TOOL_NAME",
    "SKILL_TOOL_NAME",
    "SUBAGENT_TOOL_NAME",
    "SubagentRunner",
    "Tool",
    "ToolManager",
    "ToolSchedule",
    "WEB_TOOL_NAMES",
    "default_tools",
    "make_subagent_tool",
]

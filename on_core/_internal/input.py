"""Input interpretation: path commands and @file mentions for composer text.

``InputInterpreter`` owns the command tree, mention validation, prompt rendering,
and the file-completion index. Only leaf commands execute; intermediate nodes
exist to provide hierarchical completion. SessionRuntime injects no-argument
handlers and runs the resulting prompt, so this module never imports session.

@file and /skill are reminders: they point the model at files/skills to load
through the read/skill tools rather than stuffing their content into the prompt.
"""

from __future__ import annotations

import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from .tools import PROTECTED_PATH_PARTS

# ===========================================================================
# Commands
# ===========================================================================


@dataclass(frozen=True)
class CommandInfo:
    """One public command-tree node, projected without its handler."""

    name: str
    summary: str
    path: str
    executable: bool
    children: tuple[CommandInfo, ...] = ()


@dataclass(frozen=True)
class InputOutcome:
    """The effect of interpreting input or executing one of its commands.

    ``prompt`` is text for SessionRuntime to run as a turn, or None when no
    turn is needed. ``note`` is an optional message for the UI bridge.
    """

    prompt: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class CommandSpec:
    """One command-tree node; only nodes with handlers execute."""

    name: str
    summary: str
    handler: Callable[[], Awaitable[InputOutcome]] | None = None
    children: tuple[CommandSpec, ...] = ()


# ===========================================================================
# File mentions (project-level)
# ===========================================================================


_SUGGEST_LIMIT = 50
# Bound the cached file index so a huge tree cannot grow memory without limit;
# @ completion only ever shows the first few matches anyway.
_FILE_INDEX_LIMIT = 20_000
_MENTION_RE = re.compile(r"@([^\s@]+)")


def _parse_mentions(text: str) -> list[str]:
    """Extract whitespace-delimited @paths; completion inserts exact paths."""
    return [match.group(1) for match in _MENTION_RE.finditer(text)]


def _resolve_mention(path: str, workspace: Path) -> str:
    """Validate one workspace file and return its relative path.

    This is a reminder, not content: the model reads the referenced file itself
    through the read tool. Invalid paths raise ValueError for the interpreter
    to normalize into a note.
    """
    root = workspace.resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"@{path} is outside the workspace")
    if any(part.casefold() in PROTECTED_PATH_PARTS for part in target.parts):
        raise ValueError(f"@{path} targets a protected path")
    if not target.is_file():
        raise ValueError(f"@{path} is not a file")
    return str(target.relative_to(root))


def _render_prompt(text: str, refs: list[str]) -> str:
    """Keep the user's text intact and append the referenced-files reminder."""
    if not refs:
        return text
    listing = "\n".join(f"- {ref}" for ref in refs)
    return (
        f"{text}\n\n<referenced-files>\n"
        f"Read these workspace files with the read tool as needed:\n"
        f"{listing}\n</referenced-files>"
    )


def _build_file_index(workspace: Path) -> list[str]:
    """Walk the workspace once, returning a bounded relative-path index.

    Hidden and protected directories are skipped. InputInterpreter caches the
    result so per-keystroke completion filters memory instead of walking disk.
    """
    root = workspace.resolve()
    index: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not name.startswith(".")
            and name.casefold() not in PROTECTED_PATH_PARTS
        )
        rel_dir = Path(dirpath).relative_to(root)
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            index.append(name if str(rel_dir) == "." else str(rel_dir / name))
            if len(index) >= _FILE_INDEX_LIMIT:
                return index
    return index


# ===========================================================================
# Managing component
# ===========================================================================


class InputInterpreter:
    """Interpret composer text and own its command tree and file index.

    Command handlers are injected by SessionRuntime; this object never calls
    session itself, keeping the dependency one-way.
    """

    def __init__(self, workspace: Path) -> None:
        self._workspace = workspace
        self._commands: dict[str, CommandSpec] = {}
        self._file_index: list[str] | None = None

    def register(self, spec: CommandSpec) -> None:
        self._commands[spec.name] = spec

    def command_infos(self) -> tuple[CommandInfo, ...]:
        def project(spec: CommandSpec, path: str) -> CommandInfo:
            return CommandInfo(
                name=spec.name,
                summary=spec.summary,
                path=path,
                executable=spec.handler is not None,
                children=tuple(
                    project(child, f"{path}/{child.name}")
                    for child in spec.children
                ),
            )

        return tuple(
            project(spec, spec.name) for spec in self._commands.values()
        )

    def suggest_files(self, partial: str) -> tuple[str, ...]:
        # Build the workspace index once, then filter in memory per keystroke.
        if self._file_index is None:
            self._file_index = _build_file_index(self._workspace)
        needle = partial.lstrip("@")
        matches = [path for path in self._file_index if needle in path]
        return tuple(matches[:_SUGGEST_LIMIT])

    def invalidate_files(self) -> None:
        """Refresh completion after a turn may have changed workspace files."""
        self._file_index = None

    async def handle(self, text: str) -> InputOutcome:
        text = text.strip()
        if text.startswith("/"):
            spec: CommandSpec | None = None
            commands = self._commands
            for segment in text[1:].split("/"):
                spec = commands.get(segment) if segment else None
                if spec is None:
                    break
                commands = {child.name: child for child in spec.children}

            if spec is None:
                return InputOutcome(note=f"Error: unknown command '{text}'")
            if spec.handler is None:
                choices = ", ".join(child.name for child in spec.children)
                detail = f"; choices: {choices}" if choices else ""
                return InputOutcome(
                    note=f"Command '{text}' requires a subcommand{detail}"
                )
            try:
                return await spec.handler()
            except Exception as exc:
                # Normalize handler failure into a note, like ToolManager.execute.
                return InputOutcome(note=f"Error: {type(exc).__name__}: {exc}")

        try:
            refs = [
                _resolve_mention(path, self._workspace)
                for path in _parse_mentions(text)
            ]
        except ValueError as exc:
            return InputOutcome(note=f"Error: {exc}")
        # A file mentioned twice is listed once, in first-seen order.
        refs = list(dict.fromkeys(refs))
        return InputOutcome(prompt=_render_prompt(text, refs))

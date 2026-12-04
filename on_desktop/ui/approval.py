"""Approval dialog content: raw arguments plus a side-by-side file diff.

No synthesized preview replaces the model's data: the exact JSON arguments are
shown directly. For write/edit, a two-column diff (current vs after) makes the
actual change readable without prefixes or a unified-diff hunk format.
"""

from __future__ import annotations

import difflib
from pathlib import Path

import flet as ft

from ..formatting import format_tool_args, format_workspace
from .theme import Palette

_DIALOG_WIDTH = 760
_DIALOG_HEIGHT = 440
_MAX_PREVIEW_BYTES = 1_000_000
_DIFF_ROW_LIMIT = 80


def approval_title(name: str) -> str:
    return {
        "shell": "Run this command?",
        "write": "Write this file?",
        "edit": "Edit this file?",
    }.get(name, "Allow this action?")


def _icon(name: str) -> ft.IconData:
    if name == "shell":
        return ft.Icons.TERMINAL
    if name in ("write", "edit"):
        return ft.Icons.EDIT_NOTE
    return ft.Icons.BUILD


def _description(name: str) -> str:
    if name == "shell":
        return "Runs a command through the configured shell backend."
    if name == "write":
        return "Writes a file on disk."
    if name == "edit":
        return "Applies an edit to a file on disk."
    return f"Uses the {name} tool."


def _resolve(value: object, workspace: Path) -> Path | None:
    try:
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = workspace / path
        return path.resolve()
    except (OSError, ValueError):
        return None


def _outside_paths(
    name: str, args: dict[str, object], workspace: Path
) -> list[Path]:
    keys = (
        ("workdir",)
        if name == "shell"
        else ("path",)
        if name in ("read", "write", "edit", "list", "glob", "grep")
        else ()
    )
    workspace = workspace.resolve()
    outside: list[Path] = []
    for key in keys:
        value = args.get(key)
        if not value:
            continue
        path = _resolve(value, workspace)
        if path is not None and not path.is_relative_to(workspace):
            if path not in outside:
                outside.append(path)
    return outside


def _normalize_newlines(text: str) -> str:
    # Mirrors the edit tool's matching behavior.
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_text(path: Path | None) -> str | None:
    """Read the current file for a diff preview; None when unavailable."""
    if path is None:
        return None
    try:
        if not path.is_file() or path.stat().st_size > _MAX_PREVIEW_BYTES:
            return None
        return _normalize_newlines(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError):
        return None


def _warning(text: str, color: str, palette: Palette) -> ft.Container:
    return ft.Container(
        content=ft.Row(
            [
                ft.Icon(ft.Icons.WARNING_AMBER, size=16, color=color),
                ft.Text(
                    text,
                    size=11,
                    color=palette.text_secondary,
                    expand=True,
                ),
            ],
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.START,
        ),
        bgcolor=ft.Colors.with_opacity(0.12, color),
        border_radius=8,
        padding=ft.Padding.symmetric(horizontal=10, vertical=8),
    )


def _label(text: str, palette: Palette) -> ft.Text:
    return ft.Text(
        text.upper(),
        size=10,
        weight=ft.FontWeight.W_600,
        color=palette.text_tertiary,
        style=ft.TextStyle(letter_spacing=0.6),
    )


def _section(label: str, control: ft.Control, palette: Palette) -> ft.Column:
    return ft.Column(
        [_label(label, palette), control],
        spacing=4,
        tight=True,
    )


def _mono(
    text: str,
    palette: Palette,
    *,
    color: str | None = None,
) -> ft.Text:
    return ft.Text(
        text,
        size=11,
        color=color or palette.text_secondary,
        font_family="monospace",
        selectable=True,
    )


def _code_block(text: str, palette: Palette) -> ft.Container:
    # One Text control, not one per line: a large raw JSON payload should not
    # create thousands of controls in the dialog tree.
    return ft.Container(
        content=ft.Text(
            text,
            size=11,
            color=palette.text_secondary,
            font_family="monospace",
            selectable=True,
        ),
        bgcolor=palette.code_bg,
        border=ft.Border.all(1, palette.border),
        border_radius=8,
        padding=ft.Padding.all(10),
    )


def _side_cell(
    text: str | None,
    tint: str | None,
    palette: Palette,
    *,
    color: str | None = None,
) -> ft.Container:
    return ft.Container(
        content=ft.Text(
            text if text is not None else "",
            size=11,
            color=color or palette.text_secondary,
            font_family="monospace",
            selectable=True,
        ),
        bgcolor=ft.Colors.with_opacity(0.10, tint) if tint else None,
        border_radius=4,
        padding=ft.Padding.symmetric(horizontal=6, vertical=3),
        expand=True,
    )


def _side_row(
    left: str | None,
    right: str | None,
    palette: Palette,
    *,
    left_tint: str | None = None,
    right_tint: str | None = None,
) -> ft.Row:
    return ft.Row(
        [
            _side_cell(
                left,
                left_tint,
                palette,
                color=palette.red if left_tint else None,
            ),
            _side_cell(
                right,
                right_tint,
                palette,
                color=palette.green if right_tint else None,
            ),
        ],
        spacing=6,
        vertical_alignment=ft.CrossAxisAlignment.START,
    )


def _side_by_side(
    old_text: str,
    new_text: str,
    palette: Palette,
    *,
    left_label: str,
    right_label: str,
) -> ft.Control:
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    rows: list[ft.Control] = []
    hidden = 0

    def add(
        left: str | None,
        right: str | None,
        left_tint: str | None,
        right_tint: str | None,
    ) -> None:
        nonlocal hidden
        if len(rows) >= _DIFF_ROW_LIMIT:
            hidden += 1
            return
        rows.append(
            _side_row(
                left,
                right,
                palette,
                left_tint=left_tint,
                right_tint=right_tint,
            )
        )

    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
    groups = list(matcher.get_grouped_opcodes(3))
    for index, group in enumerate(groups):
        if index and rows:
            rows.append(
                ft.Divider(height=6, thickness=1, color=palette.border)
            )
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for left, right in zip(
                    old_lines[i1:i2], new_lines[j1:j2]
                ):
                    add(left, right, None, None)
            elif tag == "replace":
                for offset in range(max(i2 - i1, j2 - j1)):
                    left = (
                        old_lines[i1 + offset]
                        if i1 + offset < i2
                        else None
                    )
                    right = (
                        new_lines[j1 + offset]
                        if j1 + offset < j2
                        else None
                    )
                    add(left, right, palette.red, palette.green)
            elif tag == "delete":
                for line in old_lines[i1:i2]:
                    add(line, None, palette.red, None)
            elif tag == "insert":
                for line in new_lines[j1:j2]:
                    add(None, line, None, palette.green)

    if hidden:
        rows.append(
            ft.Text(
                f"… {hidden} more diff rows",
                size=11,
                color=palette.text_tertiary,
            )
        )
    header = ft.Row(
        [
            ft.Container(
                content=_label(left_label, palette),
                expand=True,
            ),
            ft.Container(
                content=_label(right_label, palette),
                expand=True,
            ),
        ],
        spacing=6,
    )
    if not rows:
        return ft.Column(
            [header, _mono("(no changes)", palette)],
            spacing=6,
            tight=True,
        )
    return ft.Column(
        [
            header,
            ft.Container(
                content=ft.Column(rows, spacing=1, tight=True),
                bgcolor=palette.code_bg,
                border=ft.Border.all(1, palette.border),
                border_radius=8,
                padding=ft.Padding.all(8),
            ),
        ],
        spacing=6,
        tight=True,
    )


def _header(palette: Palette, name: str) -> ft.Row:
    tint = palette.yellow if name == "shell" else palette.accent
    return ft.Row(
        [
            ft.Container(
                width=36,
                height=36,
                bgcolor=ft.Colors.with_opacity(0.14, tint),
                border_radius=10,
                alignment=ft.Alignment.CENTER,
                content=ft.Icon(_icon(name), size=18, color=tint),
            ),
            ft.Column(
                [
                    ft.Text(
                        _description(name),
                        size=12,
                        color=palette.text_secondary,
                    ),
                    ft.Text(
                        f"{name} tool",
                        size=11,
                        color=palette.text_tertiary,
                    ),
                ],
                spacing=1,
                tight=True,
                expand=True,
            ),
        ],
        spacing=12,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )


def _write_diff(
    args: dict[str, object], workspace: Path, palette: Palette
) -> tuple[ft.Control, list[ft.Control]]:
    path = args.get("path")
    target = _resolve(path, workspace) if path else None
    exists = target is not None and target.exists()
    existing = _read_text(target)
    content = str(args.get("content") or "")
    warnings: list[ft.Control] = []
    if exists and existing is None:
        warnings.append(
            _warning(
                "The existing file could not be read; the diff shows an "
                "empty current side.",
                palette.yellow,
                palette,
            )
        )
        left_label = "Current (unreadable)"
        left_text = ""
    elif existing is not None:
        left_label = "Current file"
        left_text = existing
    else:
        left_label = "New file"
        left_text = ""
    diff = _side_by_side(
        left_text,
        content,
        palette,
        left_label=left_label,
        right_label="After write",
    )
    return diff, warnings


def _edit_diff(
    args: dict[str, object], workspace: Path, palette: Palette
) -> tuple[ft.Control, list[ft.Control]]:
    old = str(args.get("oldString") or "")
    new = str(args.get("newString") or "")
    old_norm = _normalize_newlines(old)
    new_norm = _normalize_newlines(new)
    path = args.get("path")
    target = _resolve(path, workspace) if path else None
    file_text = _read_text(target)
    replace_all = bool(args.get("replaceAll"))
    warnings: list[ft.Control] = []
    count = (
        file_text.count(old_norm)
        if file_text is not None and old_norm
        else 0
    )
    if path and file_text is None:
        warnings.append(
            _warning(
                "Could not read the target file; the diff shows the "
                "requested replacement only.",
                palette.yellow,
                palette,
            )
        )
        left_text, right_text = old_norm, new_norm
        left_label, right_label = "Requested text", "Replacement"
    elif count == 0:
        warnings.append(
            _warning(
                "The requested text was not found in the current file; "
                "it may have changed since the model read it.",
                palette.yellow,
                palette,
            )
        )
        left_text, right_text = old_norm, new_norm
        left_label, right_label = "Requested text", "Replacement"
    elif count > 1 and not replace_all:
        warnings.append(
            _warning(
                f"The requested text appears {count} times; the edit "
                "requires a unique match.",
                palette.yellow,
                palette,
            )
        )
        left_text, right_text = old_norm, new_norm
        left_label, right_label = "Requested text", "Replacement"
    else:
        left_text = file_text
        right_text = (
            file_text.replace(old_norm, new_norm)
            if replace_all
            else file_text.replace(old_norm, new_norm, 1)
        )
        left_label, right_label = "Current file", "After edit"
    diff = _side_by_side(
        left_text,
        right_text,
        palette,
        left_label=left_label,
        right_label=right_label,
    )
    return diff, warnings


def approval_content(
    palette: Palette,
    name: str,
    args: dict[str, object],
    workspace: Path,
    shell_backend: str,
) -> ft.Control:
    sections: list[ft.Control] = [_header(palette, name)]

    for path in _outside_paths(name, args, workspace):
        sections.append(
            _warning(
                f"Targets a path outside the workspace: "
                f"{format_workspace(path)}",
                palette.yellow,
                palette,
            )
        )
    if name == "shell" and (
        "unsandboxed" in shell_backend.lower()
        or shell_backend.lower().startswith("local")
    ):
        sections.append(
            _warning(
                "Shell is unsandboxed; this command can affect files "
                "outside the workspace.",
                palette.red,
                palette,
            )
        )

    if name == "write":
        diff, warnings = _write_diff(args, workspace, palette)
        sections.extend(warnings)
        sections.append(
            _section("Raw arguments", _code_block(format_tool_args(args), palette), palette)
        )
        sections.append(_section("Diff", diff, palette))
    elif name == "edit":
        diff, warnings = _edit_diff(args, workspace, palette)
        sections.extend(warnings)
        sections.append(
            _section("Raw arguments", _code_block(format_tool_args(args), palette), palette)
        )
        sections.append(_section("Diff", diff, palette))
    else:
        sections.append(
            _section("Raw arguments", _code_block(format_tool_args(args), palette), palette)
        )

    return ft.Container(
        width=_DIALOG_WIDTH,
        height=_DIALOG_HEIGHT,
        content=ft.Column(
            sections,
            spacing=14,
            tight=True,
            scroll=ft.ScrollMode.AUTO,
        ),
    )

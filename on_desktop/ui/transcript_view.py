"""Transcript widgets: pure functions of (state, palette).

There is no manual ``page.update`` and no ``apply_palette`` registry: a palette
change is just a prop change that re-renders the tree. Streaming text renders
as plain Text, finalized answers as Markdown.
"""

from __future__ import annotations

import flet as ft

from ..formatting import format_args, format_tool_args, preview
from ..state.transcript import (
    AssistantItem,
    Item,
    NoteItem,
    Segment,
    ToolCall,
    ToolGroup,
    UserItem,
)
from .theme import Palette

CONTENT_MAX_WIDTH = 680

# Transcript rhythm: turns breathe. A tool run lives inside the merged
# assistant block, so it needs no transcript gap of its own.
GAP_TURN = 26


def _icon_for_tool(name: str) -> ft.IconData:
    if name == "shell":
        return ft.Icons.TERMINAL
    if name in ("read", "list"):
        return ft.Icons.DESCRIPTION
    if name in ("glob", "grep"):
        return ft.Icons.SEARCH
    if name in ("write", "edit"):
        return ft.Icons.EDIT_NOTE
    if name == "skill":
        return ft.Icons.AUTO_AWESOME
    if name == "subagent":
        return ft.Icons.ACCOUNT_TREE
    return ft.Icons.BUILD


def _markdown_control(text: str, palette: Palette) -> ft.Markdown:
    """Render one answer body as themed Markdown."""
    style = ft.MarkdownStyleSheet(
        p_text_style=ft.TextStyle(
            color=palette.text,
            size=14,
            height=1.55,
        ),
        h1_text_style=ft.TextStyle(
            color=palette.text,
            size=24,
            weight=ft.FontWeight.W_700,
        ),
        h2_text_style=ft.TextStyle(
            color=palette.text,
            size=19,
            weight=ft.FontWeight.W_600,
        ),
        h3_text_style=ft.TextStyle(
            color=palette.text,
            size=16,
            weight=ft.FontWeight.W_600,
        ),
        a_text_style=ft.TextStyle(color=palette.accent),
        code_text_style=ft.TextStyle(
            color=palette.text,
            bgcolor=palette.code_bg,
        ),
        blockquote_text_style=ft.TextStyle(
            color=palette.text_secondary,
            italic=True,
        ),
    )
    return ft.Markdown(
        text,
        selectable=True,
        extension_set=ft.MarkdownExtensionSet.GITHUB_FLAVORED,
        code_theme=(
            ft.MarkdownCodeTheme.ATOM_ONE_DARK
            if palette.is_dark
            else ft.MarkdownCodeTheme.ATOM_ONE_LIGHT
        ),
        auto_follow_links=True,
        soft_line_break=True,
        fit_content=True,
        shrink_wrap=True,
        md_style_sheet=style,
    )


@ft.component
def ReasoningPane(text: str, palette: Palette):
    open_, set_open = ft.use_state(False)
    return ft.Column(
        [
            ft.Container(
                content=ft.Row(
                    [
                        ft.Icon(
                            ft.Icons.PSYCHOLOGY,
                            size=14,
                            color=palette.text_tertiary,
                        ),
                        ft.Text(
                            "Reasoning", size=11, color=palette.text_secondary
                        ),
                        ft.Icon(
                            ft.Icons.EXPAND_LESS
                            if open_
                            else ft.Icons.EXPAND_MORE,
                            size=15,
                            color=palette.text_tertiary,
                        ),
                    ],
                    spacing=5,
                    tight=True,
                ),
                on_click=lambda _e: set_open(not open_),
                padding=ft.Padding.symmetric(vertical=2),
                border_radius=6,
            ),
            ft.Text(
                text,
                size=12,
                color=palette.text_secondary,
                italic=True,
                selectable=True,
                visible=open_,
            ),
        ],
        spacing=6,
        tight=True,
    )


@ft.component
def SegmentView(seg: Segment, palette: Palette, markdown: bool):
    controls: list[ft.Control] = []
    if seg.thinking.strip():
        # key is consumed by @ft.component, absent from the typed signature.
        controls.append(ReasoningPane(seg.thinking, palette, key=seg.id))  # pyright: ignore[reportCallIssue]
    if seg.answer.strip():
        # Streaming stays plain Text; only finalized answers pay for Markdown.
        body = (
            _markdown_control(seg.answer, palette)
            if seg.done and markdown
            else ft.Text(seg.answer, size=14, color=palette.text, selectable=True)
        )
        controls.append(body)
    return ft.Column(controls, spacing=6, tight=True)


@ft.component
def ToolCallView(
    call: ToolCall, palette: Palette, preview_chars: int, divided: bool
):
    expanded, set_expanded = ft.use_state(False)
    details: list[ft.Control] = []
    if expanded:
        details.extend(
            [
                ft.Text("Arguments", size=11, color=palette.text_tertiary),
                ft.Container(
                    content=ft.Text(
                        format_tool_args(call.args),
                        size=11,
                        color=palette.text_secondary,
                        font_family="monospace",
                        selectable=True,
                    ),
                    bgcolor=palette.code_bg,
                    border_radius=8,
                    padding=ft.Padding.all(10),
                ),
            ]
        )
        if call.output is not None:
            details.extend(
                [
                    ft.Text("Result", size=11, color=palette.text_tertiary),
                    ft.Container(
                        content=ft.Text(
                            preview(call.output, preview_chars),
                            size=11,
                            color=palette.text_secondary,
                            font_family="monospace",
                            selectable=True,
                        ),
                        bgcolor=palette.code_bg,
                        border_radius=8,
                        padding=ft.Padding.all(10),
                    ),
                ]
            )
    return ft.Container(
        content=ft.Column(
            [
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Icon(
                                _icon_for_tool(call.name),
                                size=16,
                                color=palette.accent,
                            ),
                            ft.Text(
                                call.name,
                                size=13,
                                weight=ft.FontWeight.W_600,
                                color=palette.text,
                            ),
                            ft.Text(
                                format_args(call.args),
                                size=11,
                                color=palette.text_secondary,
                                font_family="monospace",
                                max_lines=1,
                                overflow=ft.TextOverflow.ELLIPSIS,
                                expand=True,
                            ),
                            ft.Icon(
                                ft.Icons.EXPAND_LESS
                                if expanded
                                else ft.Icons.EXPAND_MORE,
                                size=16,
                                color=palette.text_tertiary,
                            ),
                        ],
                        spacing=10,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    on_click=lambda _e: set_expanded(not expanded),
                    padding=ft.Padding.symmetric(vertical=2),
                    border_radius=8,
                ),
                ft.Column(
                    details,
                    spacing=6,
                    visible=expanded,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
            ],
            spacing=8,
            tight=True,
        ),
        padding=ft.Padding.symmetric(horizontal=14, vertical=6),
        border=(
            ft.Border.only(top=ft.BorderSide(width=1, color=palette.border))
            if divided
            else None
        ),
    )


@ft.component
def ToolGroupView(group: ToolGroup, palette: Palette, preview_chars: int):
    # Runs start expanded so tool activity stays visible while it happens.
    expanded, set_expanded = ft.use_state(True)
    multiple = len(group.calls) > 1
    return ft.Container(
        content=ft.Column(
            [
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Icon(
                                ft.Icons.BUILD,
                                size=14,
                                color=palette.text_tertiary,
                            ),
                            ft.Text(
                                f"{len(group.calls)} tools",
                                size=11,
                                color=palette.text_secondary,
                            ),
                            ft.Container(expand=True),
                            ft.Icon(
                                ft.Icons.EXPAND_LESS
                                if expanded
                                else ft.Icons.EXPAND_MORE,
                                size=15,
                                color=palette.text_tertiary,
                            ),
                        ],
                        spacing=6,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    on_click=lambda _e: set_expanded(not expanded),
                    padding=ft.Padding.symmetric(horizontal=14, vertical=5),
                    visible=multiple,
                ),
                ft.Column(
                    [
                        ToolCallView(
                            call,
                            palette,
                            preview_chars,
                            multiple,
                            key=call.id or f"call{i}",  # pyright: ignore[reportCallIssue]
                        )
                        for i, call in enumerate(group.calls)
                    ],
                    spacing=0,
                    tight=True,
                    visible=expanded,
                ),
            ],
            spacing=0,
            tight=True,
        ),
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=12,
    )


@ft.component
def AssistantView(
    item: AssistantItem,
    palette: Palette,
    markdown: bool,
    preview_chars: int,
    model_name: str,
):
    body: list[ft.Control] = []
    for i, part in enumerate(item.body):
        if isinstance(part, Segment):
            # Keyed by segment id: the live reply keeps its key when it
            # commits, so an open reasoning pane survives finalization.
            body.append(SegmentView(part, palette, markdown, key=part.id))  # pyright: ignore[reportCallIssue]
        else:
            body.append(
                ToolGroupView(part, palette, preview_chars, key=f"grp{i}")  # pyright: ignore[reportCallIssue]
            )
    if item.live is not None:
        body.append(SegmentView(item.live, palette, markdown, key=item.live.id))  # pyright: ignore[reportCallIssue]
    return ft.Row(
        [
            ft.Container(
                width=30,
                height=30,
                bgcolor=palette.accent_soft,
                border_radius=10,
                alignment=ft.Alignment.CENTER,
                content=ft.Icon(
                    ft.Icons.AUTO_AWESOME, size=17, color=palette.accent
                ),
            ),
            ft.Column(
                [
                    ft.Row(
                        [
                            ft.Text(
                                "On Harness",
                                size=13,
                                weight=ft.FontWeight.W_600,
                                color=palette.text,
                            ),
                            ft.Text(
                                model_name, size=11, color=palette.text_tertiary
                            ),
                        ],
                        spacing=8,
                        tight=True,
                    ),
                    *body,
                ],
                spacing=8,
                tight=True,
                expand=True,
            ),
        ],
        spacing=12,
        vertical_alignment=ft.CrossAxisAlignment.START,
    )


@ft.component
def ItemView(
    item: Item,
    palette: Palette,
    markdown: bool,
    preview_chars: int,
    model_name: str,
):
    if isinstance(item, UserItem):
        return ft.Row(
            [
                ft.Container(
                    content=ft.Text(
                        item.text, size=14, color=palette.text, selectable=True
                    ),
                    bgcolor=palette.accent_soft,
                    border=ft.Border.all(1, palette.border),
                    border_radius=18,
                    padding=ft.Padding.symmetric(horizontal=18, vertical=12),
                    max_width=560,
                )
            ],
            alignment=ft.MainAxisAlignment.END,
            vertical_alignment=ft.CrossAxisAlignment.START,
        )
    if isinstance(item, NoteItem):
        # Long or multi-line notices (e.g. a compaction summary) read better as
        # a left-aligned block; short notices stay a small centered pill.
        if "\n" in item.text or len(item.text) > 100:
            return ft.Container(
                content=ft.Text(item.text, size=12, color=palette.text_secondary),
                bgcolor=palette.surface,
                border=ft.Border.all(1, palette.border),
                border_radius=9,
                padding=ft.Padding.all(12),
                margin=ft.Margin.symmetric(vertical=6),
            )
        return ft.Row(
            [
                ft.Container(
                    content=ft.Text(
                        item.text, size=11, color=palette.text_secondary
                    ),
                    bgcolor=palette.surface,
                    border=ft.Border.all(1, palette.border),
                    border_radius=999,
                    padding=ft.Padding.symmetric(horizontal=12, vertical=6),
                )
            ],
            alignment=ft.MainAxisAlignment.CENTER,
        )
    return AssistantView(item, palette, markdown, preview_chars, model_name)


MemoItem = ft.memo(ItemView)


_SUGGESTIONS = (
    (
        ft.Icons.EXPLORE,
        "Explore this codebase",
        "Get a guided tour of the entry points and core modules.",
        "Give me a tour of this codebase: entry points, core modules, "
        "and how they fit together.",
    ),
    (
        ft.Icons.BUG_REPORT,
        "Find and fix a bug",
        "Run the tests, inspect the first failure, and propose a fix.",
        "Run the tests, find the first failure, and propose a fix.",
    ),
    (
        ft.Icons.ADD_BOX,
        "Build a feature",
        "Start from a goal and let the agent plan the changes.",
        "Help me add a feature. Start by asking what I want to build.",
    ),
)


@ft.component
def EmptyStateView(palette: Palette, workspace_name: str, on_prompt):
    cards = []
    for icon, title, subtitle, prompt in _SUGGESTIONS:
        cards.append(
            ft.Container(
                content=ft.Column(
                    [
                        ft.Icon(icon, size=20, color=palette.accent),
                        ft.Container(
                            content=ft.Column(
                                [
                                    ft.Text(
                                        title,
                                        size=13,
                                        weight=ft.FontWeight.W_600,
                                        color=palette.text,
                                    ),
                                    ft.Text(
                                        subtitle,
                                        size=12,
                                        color=palette.text_secondary,
                                    ),
                                ],
                                spacing=3,
                                tight=True,
                            ),
                            margin=ft.Margin.only(top=6),
                        ),
                    ],
                    spacing=0,
                    tight=True,
                ),
                bgcolor=palette.surface,
                border=ft.Border.all(1, palette.border),
                border_radius=14,
                padding=ft.Padding.all(16),
                expand=True,
                on_click=lambda _e, p=prompt: on_prompt(p),
            )
        )
    return ft.Container(
        expand=True,
        content=ft.Column(
            [
                ft.Container(
                    width=58,
                    height=58,
                    bgcolor=palette.accent_soft,
                    border_radius=18,
                    alignment=ft.Alignment.CENTER,
                    content=ft.Icon(
                        ft.Icons.AUTO_AWESOME, size=30, color=palette.accent
                    ),
                ),
                ft.Column(
                    [
                        ft.Text(
                            "What would you like to build?",
                            size=28,
                            weight=ft.FontWeight.W_700,
                            color=palette.text,
                            text_align=ft.TextAlign.CENTER,
                        ),
                        ft.Text(
                            "On Harness can read, edit, and run commands "
                            f"in {workspace_name}.",
                            size=14,
                            color=palette.text_secondary,
                            text_align=ft.TextAlign.CENTER,
                        ),
                    ],
                    spacing=8,
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                ft.Row(
                    cards,
                    spacing=12,
                    width=CONTENT_MAX_WIDTH,
                    alignment=ft.MainAxisAlignment.CENTER,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                ),
            ],
            expand=True,
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=24,
        ),
    )


@ft.component
def TranscriptView(
    items: list[Item],
    palette: Palette,
    *,
    markdown: bool,
    preview_chars: int,
    model_name: str,
    workspace_name: str,
    on_prompt,
    busy: bool = False,
):
    if not items and not busy:
        return EmptyStateView(palette, workspace_name, on_prompt)
    children: list[ft.Control] = [
        MemoItem(
            item,
            palette,
            markdown,
            preview_chars,
            model_name,
            key=item.id,
        )
        for item in items
    ]
    # One turn-level spinner: the agent is still working until it gives a final
    # answer (busy clears at end_turn). Not per-tool — covers the whole turn.
    if busy:
        children.append(
            ft.Row(
                [
                    ft.ProgressRing(
                        width=16, height=16, stroke_width=2, color=palette.accent
                    ),
                    ft.Text("Working…", size=12, color=palette.text_tertiary),
                ],
                spacing=10,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
        )
    return ft.ListView(
        [
            ft.Row(
                [
                    ft.Column(
                        children,
                        width=CONTENT_MAX_WIDTH,
                        spacing=GAP_TURN,
                        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    )
                ],
                alignment=ft.MainAxisAlignment.CENTER,
                vertical_alignment=ft.CrossAxisAlignment.START,
            )
        ],
        expand=True,
        auto_scroll=True,
        padding=ft.Padding.symmetric(horizontal=24, vertical=28),
    )

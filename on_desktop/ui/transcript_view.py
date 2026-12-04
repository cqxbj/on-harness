"""Transcript widgets: pure functions of (state, palette).

There is no manual ``page.update`` and no ``apply_palette`` registry: a palette
change is just a prop change that re-renders the tree. Streaming text renders
as plain Text, finalized answers as Markdown.
"""

from __future__ import annotations

from collections.abc import Callable

import flet as ft

from ..formatting import format_tool_args, preview, tool_summary
from ..state.transcript import (
    AssistantItem,
    Item,
    NoteItem,
    Segment,
    ToolCall,
    ToolGroup,
    UserItem,
)
from .theme import DEFAULT_CONTENT_WIDTH, Palette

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
        codeblock_decoration=ft.BoxDecoration(
            bgcolor=palette.code_bg,
            border=ft.Border.all(1, palette.border),
            border_radius=ft.BorderRadius.all(8),
        ),
        codeblock_padding=12,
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
                ink=True,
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


def _tool_failed(output: str | None) -> bool:
    return output is not None and output.lstrip().startswith("Error:")


def _diff_preview_line(
    prefix: str, text: str, color: str, palette: Palette
) -> ft.Container:
    return ft.Container(
        content=ft.Text(
            f"{prefix} {text}",
            size=11,
            color=color,
            font_family="monospace",
            selectable=True,
        ),
        bgcolor=ft.Colors.with_opacity(0.10, color),
        border_radius=4,
        padding=ft.Padding.symmetric(horizontal=8, vertical=2),
    )


def _change_preview(
    call: ToolCall, palette: Palette, limit: int
) -> ft.Control | None:
    """Compact inline change block for write/edit tool cards."""
    rows: list[ft.Control] = []
    hidden = 0
    if call.name == "write":
        lines = str(call.args.get("content") or "").splitlines()
        shown = lines[:limit]
        rows = [
            _diff_preview_line("+", line, palette.green, palette)
            for line in shown
        ]
        hidden = len(lines) - len(shown)
    elif call.name == "edit":
        old_lines = str(call.args.get("oldString") or "").splitlines()
        new_lines = str(call.args.get("newString") or "").splitlines()
        old_shown = old_lines[: max(0, limit // 2)]
        new_shown = new_lines[: limit - len(old_shown)]
        rows = [
            _diff_preview_line("-", line, palette.red, palette)
            for line in old_shown
        ]
        rows.extend(
            _diff_preview_line("+", line, palette.green, palette)
            for line in new_shown
        )
        hidden = (
            len(old_lines)
            - len(old_shown)
            + len(new_lines)
            - len(new_shown)
        )
    else:
        return None
    if not rows:
        return None
    if hidden:
        rows.append(
            ft.Text(
                f"… {hidden} more lines",
                size=11,
                color=palette.text_tertiary,
            )
        )
    return ft.Container(
        content=ft.Column(rows, spacing=1, tight=True),
        margin=ft.Margin.only(left=26, top=2),
    )


def _tool_status(call: ToolCall, palette: Palette) -> ft.Row:
    """One status cluster per call: spinner, a check, or failure."""
    controls: list[ft.Control]
    if call.output is None:
        controls = [
            ft.ProgressRing(
                width=13, height=13, stroke_width=2, color=palette.accent
            ),
            ft.Text("Running", size=11, color=palette.accent),
        ]
    elif _tool_failed(call.output):
        controls = [
            ft.Icon(ft.Icons.ERROR_OUTLINE, size=15, color=palette.red),
            ft.Text("Failed", size=11, color=palette.red),
        ]
    else:
        controls = [
            ft.Icon(
                ft.Icons.CHECK_CIRCLE_OUTLINE, size=15, color=palette.green
            )
        ]
    return ft.Row(
        controls,
        spacing=4,
        tight=True,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )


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

    header: list[ft.Control] = [
        ft.Icon(_icon_for_tool(call.name), size=16, color=palette.accent)
    ]
    if call.name == "subagent":
        description = str(call.args.get("description") or "Delegated task")
        agent = str(call.args.get("agent") or "explore")
        header.extend(
            [
                ft.Text(
                    description,
                    size=13,
                    weight=ft.FontWeight.W_600,
                    color=palette.text,
                    max_lines=1,
                    overflow=ft.TextOverflow.ELLIPSIS,
                    expand=True,
                ),
                ft.Container(
                    content=ft.Text(agent, size=11, color=palette.accent),
                    bgcolor=palette.accent_soft,
                    border_radius=999,
                    padding=ft.Padding.symmetric(horizontal=8, vertical=3),
                ),
            ]
        )
    else:
        header.extend(
            [
                ft.Text(
                    call.name,
                    size=13,
                    weight=ft.FontWeight.W_600,
                    color=palette.text,
                ),
                ft.Text(
                    tool_summary(call.name, call.args),
                    size=11,
                    color=palette.text_secondary,
                    font_family="monospace",
                    max_lines=1,
                    overflow=ft.TextOverflow.ELLIPSIS,
                    expand=True,
                ),
            ]
        )
    header.append(_tool_status(call, palette))
    header.append(
        ft.Icon(
            ft.Icons.EXPAND_LESS if expanded else ft.Icons.EXPAND_MORE,
            size=16,
            color=palette.text_tertiary,
        )
    )
    body: list[ft.Control] = [
        ft.Container(
            content=ft.Row(
                header,
                spacing=10,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            on_click=lambda _e: set_expanded(not expanded),
            padding=ft.Padding.symmetric(vertical=2),
            border_radius=8,
            ink=True,
        )
    ]
    change = _change_preview(
        call, palette, 30 if expanded else 6
    )
    if change is not None:
        body.append(change)
    body.append(
        ft.Column(
            details,
            spacing=6,
            visible=expanded,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
    )
    return ft.Container(
        content=ft.Column(body, spacing=8, tight=True),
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
    subagents_only = all(call.name == "subagent" for call in group.calls)
    return ft.Container(
        content=ft.Column(
            [
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Icon(
                                (
                                    ft.Icons.ACCOUNT_TREE
                                    if subagents_only
                                    else ft.Icons.BUILD
                                ),
                                size=14,
                                color=palette.text_tertiary,
                            ),
                            ft.Text(
                                (
                                    f"{len(group.calls)} agents"
                                    if subagents_only
                                    else f"{len(group.calls)} tools"
                                ),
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
                    ink=True,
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
def AssistantTurnView(
    items: tuple[AssistantItem, ...],
    palette: Palette,
    markdown: bool,
    preview_chars: int,
):
    """One assistant identity for a whole turn, including its tool loop.

    The turn's intermediate replies, tool runs, and final answer live in the
    same visual block; only the header is shared, so a long run does not repeat
    the avatar and name at every step.
    """
    body: list[ft.Control] = []
    for index, item in enumerate(items):
        if index:
            # Separates the tool loop from the answer without starting a new
            # assistant card.
            body.append(ft.Container(height=8))
        for part_index, part in enumerate(item.body):
            if isinstance(part, Segment):
                # Keyed by segment id: the live reply keeps its key when it
                # commits, so an open reasoning pane survives finalization.
                body.append(
                    SegmentView(part, palette, markdown, key=part.id)  # pyright: ignore[reportCallIssue]
                )
            else:
                body.append(
                    ToolGroupView(
                        part,
                        palette,
                        preview_chars,
                        key=f"grp{index}-{part_index}",  # pyright: ignore[reportCallIssue]
                    )
                )
        if item.live is not None:
            body.append(
                SegmentView(item.live, palette, markdown, key=item.live.id)  # pyright: ignore[reportCallIssue]
            )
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
                    ft.Text(
                        "On Harness",
                        size=13,
                        weight=ft.FontWeight.W_600,
                        color=palette.text,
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
def ItemView(item: UserItem | NoteItem, palette: Palette):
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


MemoItem = ft.memo(ItemView)
MemoAssistantTurn = ft.memo(AssistantTurnView)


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
def EmptyStateView(
    palette: Palette,
    workspace_name: str,
    on_prompt: Callable[[str], None],
    configured: bool = True,
    on_connect: Callable[[], None] | None = None,
    content_width: int = DEFAULT_CONTENT_WIDTH,
):
    hero = ft.Container(
        width=58,
        height=58,
        bgcolor=palette.accent_soft,
        border_radius=18,
        alignment=ft.Alignment.CENTER,
        content=ft.Icon(
            ft.Icons.AUTO_AWESOME, size=30, color=palette.accent
        ),
    )
    if not configured:
        connect = None
        if on_connect is not None:
            connect = ft.FilledButton(
                "Connect a model",
                icon=ft.Icons.KEY,
                bgcolor=palette.accent,
                color=palette.accent_text,
                on_click=lambda _e, open_settings=on_connect: open_settings(),
            )
        return ft.Container(
            expand=True,
            content=ft.Column(
                [
                    hero,
                    ft.Column(
                        [
                            ft.Text(
                                "Connect a model to get started",
                                size=28,
                                weight=ft.FontWeight.W_700,
                                color=palette.text,
                                text_align=ft.TextAlign.CENTER,
                            ),
                            ft.Text(
                                "Add a model and API key in Settings, then "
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
                    *([connect] if connect is not None else []),
                ],
                expand=True,
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=24,
            ),
        )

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
                ink=True,
            )
        )
    return ft.Container(
        expand=True,
        content=ft.Column(
            [
                hero,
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
                    width=content_width,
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
    content_width: int = DEFAULT_CONTENT_WIDTH,
    markdown: bool,
    preview_chars: int,
    workspace_name: str,
    on_prompt: Callable[[str], None],
    configured: bool = True,
    on_connect: Callable[[], None] | None = None,
    busy: bool = False,
):
    if not items and not busy:
        return EmptyStateView(
            palette,
            workspace_name,
            on_prompt,
            configured,
            on_connect,
            content_width,
        )
    children: list[ft.Control] = []
    turn: list[AssistantItem] = []

    def flush_turn() -> None:
        if not turn:
            return
        children.append(
            MemoAssistantTurn(
                tuple(turn),
                palette,
                markdown,
                preview_chars,
                key=f"turn-{turn[0].id}",
            )
        )
        turn.clear()

    for item in items:
        if isinstance(item, AssistantItem):
            turn.append(item)
            continue
        flush_turn()
        children.append(MemoItem(item, palette, key=item.id))
    flush_turn()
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
                        width=content_width,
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

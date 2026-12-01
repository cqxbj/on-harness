"""Declarative shell chrome: sidebar, top bar, and the floating composer.

Every widget is a pure component of its props; state changes arrive as new
props and Flet patches the tree. The composer input stays uncontrolled (no
``on_change``, constant ``value`` prop) so IME composition is never disturbed;
clearing or filling it remounts the field under a new key instead of mutating
a live control.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import flet as ft

from on_core.config import REASONING_EFFORT_CHOICES
from on_core.session import UsageSnapshot
from on_core.version import DISPLAY_VERSION

from .theme import Palette

SIDEBAR_WIDTH = 248

_SEND_HINT = "Enter to send · Shift+Enter for a new line"
_BUSY_HINT = "Working… · Stop cancels the task"
_UNCONFIGURED_HINT = "Connect a model to start"


def _section_label(text: str, palette: Palette) -> ft.Text:
    return ft.Text(
        text.upper(),
        size=11,
        weight=ft.FontWeight.W_600,
        color=palette.text_tertiary,
        style=ft.TextStyle(letter_spacing=0.7),
    )


# Agent menu icons; unknown names fall back to SMART_TOY. Policy descriptions
# are core-owned and model-facing only (<agent status>), not shown in the menu.
_AGENT_ICONS: dict[str, ft.IconData] = {
    "build": ft.Icons.BUILD,
    "plan": ft.Icons.LOCK_OUTLINE,
}


@ft.component
def SidebarView(
    palette: Palette,
    *,
    workspace_name: str,
    workspace_path: str,
    usage: UsageSnapshot | None,
    busy: bool,
    settings_selected: bool,
    on_new_chat: Callable[[], None],
    on_workspace: Callable[[], None],
    on_compact: Callable[[], None],
    on_settings: Callable[[], None],
):
    ratio = (
        0.0
        if usage is None
        else max(0.0, min(1.0, float(usage.get("ratio", 0.0))))
    )
    if usage is None:
        usage_text = "No usage yet"
        token_text = ""
    else:
        # Character-based fallback, not a provider measurement: mark it so the
        # number is never mistaken for exact usage.
        prefix = "≈" if usage.get("estimated") else ""
        used = int(usage.get("context_tokens", 0))
        window = int(usage.get("window", 0))
        usage_text = f"{prefix}{ratio * 100:.0f}%"
        token_text = f"{prefix}{used:,} / {window:,} tokens"
    return ft.Container(
        width=SIDEBAR_WIDTH,
        bgcolor=palette.sidebar,
        border=ft.Border.only(
            right=ft.BorderSide(width=1, color=palette.border)
        ),
        padding=ft.Padding.only(left=14, right=14, top=18, bottom=14),
        content=ft.Column(
            [
                ft.Row(
                    [
                        ft.Container(
                            width=30,
                            height=30,
                            bgcolor=palette.accent,
                            border_radius=9,
                            alignment=ft.Alignment.CENTER,
                            content=ft.Icon(
                                ft.Icons.AUTO_AWESOME,
                                size=17,
                                color=palette.accent_text,
                            ),
                        ),
                        # Stacked, not side by side: brand + version in one
                        # row overflows the 248px sidebar.
                        ft.Column(
                            [
                                ft.Text(
                                    "On Harness",
                                    size=16,
                                    weight=ft.FontWeight.W_700,
                                    color=palette.text,
                                ),
                                ft.Text(
                                    DISPLAY_VERSION,
                                    size=11,
                                    color=palette.text_tertiary,
                                ),
                            ],
                            spacing=0,
                            tight=True,
                        ),
                    ],
                    spacing=8,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                ft.FilledButton(
                    "New chat",
                    icon=ft.Icons.ADD_COMMENT,
                    height=40,
                    bgcolor=palette.accent,
                    color=palette.accent_text,
                    disabled=busy,
                    style=ft.ButtonStyle(
                        shape=ft.RoundedRectangleBorder(radius=10),
                        padding=ft.Padding.symmetric(horizontal=12),
                    ),
                    on_click=lambda _e: on_new_chat(),
                ),
                _section_label("Workspace", palette),
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Icon(
                                ft.Icons.FOLDER_OPEN,
                                size=18,
                                color=palette.accent,
                            ),
                            ft.Column(
                                [
                                    ft.Text(
                                        workspace_name,
                                        size=13,
                                        weight=ft.FontWeight.W_600,
                                        color=palette.text,
                                        max_lines=1,
                                        overflow=ft.TextOverflow.ELLIPSIS,
                                    ),
                                    ft.Text(
                                        workspace_path,
                                        size=11,
                                        color=palette.text_tertiary,
                                        max_lines=1,
                                        overflow=ft.TextOverflow.ELLIPSIS,
                                    ),
                                ],
                                spacing=1,
                                tight=True,
                                expand=True,
                            ),
                            ft.Icon(
                                ft.Icons.SWAP_HORIZ,
                                size=15,
                                color=palette.text_tertiary,
                            ),
                        ],
                        spacing=10,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    bgcolor=palette.surface,
                    border=ft.Border.all(1, palette.border),
                    border_radius=10,
                    padding=ft.Padding.symmetric(horizontal=10, vertical=9),
                    disabled=busy,
                    on_click=lambda _e: on_workspace(),
                ),
                _section_label("Session", palette),
                ft.Container(
                    content=ft.Column(
                        [
                            ft.Row(
                                [
                                    ft.Text(
                                        "Context",
                                        size=11,
                                        weight=ft.FontWeight.W_600,
                                        color=palette.text_secondary,
                                    ),
                                    ft.Text(
                                        usage_text,
                                        size=11,
                                        color=palette.text_tertiary,
                                    ),
                                ],
                                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                            ),
                            ft.ProgressBar(
                                value=ratio,
                                bar_height=4,
                                color=palette.accent,
                                bgcolor=palette.border,
                                border_radius=2,
                            ),
                            ft.Text(
                                token_text,
                                size=10,
                                color=palette.text_tertiary,
                                visible=bool(token_text),
                            ),
                            ft.Row(
                                [
                                    ft.Container(
                                        content=ft.Row(
                                            [
                                                ft.Icon(
                                                    ft.Icons.COMPRESS,
                                                    size=14,
                                                    color=palette.text_secondary,
                                                ),
                                                ft.Text(
                                                    "Compact",
                                                    size=11,
                                                    color=palette.text_secondary,
                                                ),
                                            ],
                                            spacing=4,
                                            tight=True,
                                        ),
                                        padding=ft.Padding.symmetric(
                                            horizontal=6, vertical=3
                                        ),
                                        border_radius=6,
                                        disabled=busy,
                                        on_click=lambda _e: on_compact(),
                                    )
                                ],
                                alignment=ft.MainAxisAlignment.END,
                            ),
                        ],
                        spacing=8,
                        tight=True,
                    ),
                    bgcolor=palette.surface,
                    border=ft.Border.all(1, palette.border),
                    border_radius=12,
                    padding=ft.Padding.all(12),
                ),
                ft.Container(expand=True),
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Icon(
                                ft.Icons.SETTINGS,
                                size=18,
                                color=(
                                    palette.accent
                                    if settings_selected
                                    else palette.text_secondary
                                ),
                            ),
                            ft.Text(
                                "Settings",
                                size=13,
                                color=palette.text_secondary,
                            ),
                        ],
                        spacing=10,
                    ),
                    bgcolor=(
                        palette.accent_soft if settings_selected else "transparent"
                    ),
                    border_radius=9,
                    padding=ft.Padding.symmetric(horizontal=10, vertical=9),
                    disabled=busy,
                    on_click=lambda _e: on_settings(),
                ),
            ],
            spacing=12,
            expand=True,
        ),
    )


@ft.component
def TopBarView(
    palette: Palette,
    *,
    title: str,
    subtitle: str,
    model: str,
    settings_open: bool,
    on_back: Callable[[], None],
    on_connection: Callable[[], None],
    on_compact: Callable[[], None],
    on_workspace: Callable[[], None],
    on_settings: Callable[[], None],
    on_quit: Callable[[], None],
):
    return ft.Container(
        height=60,
        padding=ft.Padding.symmetric(horizontal=20),
        border=ft.Border.only(
            bottom=ft.BorderSide(width=1, color=palette.border)
        ),
        content=ft.Row(
            [
                ft.IconButton(
                    icon=ft.Icons.ARROW_BACK,
                    icon_size=20,
                    icon_color=palette.text_secondary,
                    visible=settings_open,
                    tooltip="Back",
                    on_click=lambda _e: on_back(),
                ),
                ft.Column(
                    [
                        ft.Text(
                            title,
                            size=16,
                            weight=ft.FontWeight.W_600,
                            color=palette.text,
                            max_lines=1,
                            overflow=ft.TextOverflow.ELLIPSIS,
                        ),
                        ft.Text(
                            subtitle,
                            size=11,
                            color=palette.text_tertiary,
                            max_lines=1,
                            overflow=ft.TextOverflow.ELLIPSIS,
                        ),
                    ],
                    spacing=0,
                    tight=True,
                    expand=True,
                ),
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Icon(
                                ft.Icons.MEMORY,
                                size=15,
                                color=palette.text_secondary,
                            ),
                            ft.Text(
                                model or "Connect a model",
                                size=11,
                                color=palette.text_secondary,
                                max_lines=1,
                                overflow=ft.TextOverflow.ELLIPSIS,
                            ),
                        ],
                        spacing=6,
                        tight=True,
                    ),
                    bgcolor=palette.surface,
                    border=ft.Border.all(1, palette.border),
                    border_radius=999,
                    padding=ft.Padding.symmetric(horizontal=12, vertical=6),
                    on_click=lambda _e: on_connection(),
                ),
                ft.PopupMenuButton(
                    icon=ft.Icons.MORE_HORIZ,
                    icon_color=palette.text_secondary,
                    bgcolor="transparent",
                    items=[
                        ft.PopupMenuItem(
                            content=ft.Text("Compact context"),
                            icon=ft.Icons.COMPRESS,
                            on_click=lambda _e: on_compact(),
                        ),
                        ft.PopupMenuItem(
                            content=ft.Text("Change workspace"),
                            icon=ft.Icons.FOLDER_OPEN,
                            on_click=lambda _e: on_workspace(),
                        ),
                        ft.PopupMenuItem(
                            content=ft.Text("Settings"),
                            icon=ft.Icons.SETTINGS,
                            on_click=lambda _e: on_settings(),
                        ),
                        ft.PopupMenuItem(
                            content=ft.Text("Quit"),
                            icon=ft.Icons.CLOSE,
                            on_click=lambda _e: on_quit(),
                        ),
                    ],
                ),
            ],
            spacing=10,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    )


@ft.component
def ComposerInput(
    seed_text: str,
    palette: Palette,
    disabled: bool,
    on_submit: Callable[[], None],
    register: Callable[[ft.TextField], None],
):
    # Uncontrolled on purpose: the value prop never changes between remounts,
    # so re-renders never patch the client text and IME composition survives.
    # Note: Flet's shift_enter fires on_submit even while an IME is composing,
    # so the Enter that confirms a Chinese candidate can send the raw pinyin.
    # Flet exposes no composing state to gate this; commit with Space first,
    # then press Enter to send.
    field = ft.TextField(
        value=seed_text,
        hint_text="Ask about this workspace…",
        multiline=True,
        min_lines=1,
        max_lines=8,
        shift_enter=True,
        filled=False,
        border=ft.NoInputBorder(),
        text_size=14,
        color=palette.text,
        hint_style=ft.TextStyle(color=palette.text_tertiary),
        content_padding=ft.Padding.symmetric(horizontal=2, vertical=2),
        autofocus=True,
        disabled=disabled,
        on_submit=lambda _e: on_submit(),
    )
    # Hand the live instance to the host for read-on-submit and focus().
    register(field)
    return field


@ft.component
def ComposerView(
    palette: Palette,
    *,
    busy: bool,
    configured: bool,
    agent_names: tuple[str, ...],
    agent_name: str,
    effort: str,
    model: str,
    seed_nonce: int,
    seed_text: str,
    on_send: Callable[[], None],
    on_stop: Callable[[], None],
    on_agent: Callable[[str], None],
    on_effort: Callable[[str], None],
    on_model: Callable[[], None],
    register_input: Callable[[ft.TextField], None],
):
    def submit() -> None:
        if busy:
            on_stop()
        else:
            on_send()

    locked = busy or not configured
    hint = (
        _BUSY_HINT
        if busy
        else (_SEND_HINT if configured else _UNCONFIGURED_HINT)
    )

    def chip(icon: ft.IconData, label: str, color: str) -> ft.Container:
        return ft.Container(
            content=ft.Row(
                [
                    ft.Icon(icon, size=15, color=color),
                    ft.Text(label, size=11, color=palette.text_secondary),
                    ft.Icon(
                        ft.Icons.ARROW_DROP_DOWN,
                        size=15,
                        color=palette.text_tertiary,
                    ),
                ],
                spacing=4,
                tight=True,
            ),
            border=ft.Border.all(1, palette.border),
            border_radius=999,
            padding=ft.Padding.symmetric(horizontal=10, vertical=5),
            bgcolor=palette.surface_raised,
        )

    agent_items = [
        ft.PopupMenuItem(
            content=ft.Text(name.title(), size=12),
            icon=_AGENT_ICONS.get(name, ft.Icons.SMART_TOY),
            checked=name == agent_name,
            on_click=lambda _e, n=name: on_agent(n),
        )
        for name in agent_names
    ]
    # Explicit list[ft.Control]: list is invariant, so inferred narrow list
    # types would not match the controls parameters.
    model_chip_controls: list[ft.Control] = [
        ft.Icon(ft.Icons.MEMORY, size=14, color=palette.text_tertiary),
        ft.Text(
            model or "No model",
            size=11,
            color=palette.text_tertiary,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        ),
    ]
    chips: list[ft.Control] = [
        ft.PopupMenuButton(
            content=chip(
                ft.Icons.SMART_TOY, agent_name.title(), palette.accent
            ),
            items=agent_items,
            disabled=locked,
        ),
        ft.PopupMenuButton(
            content=chip(
                ft.Icons.PSYCHOLOGY, effort.title(), palette.text_tertiary
            ),
            items=[
                ft.PopupMenuItem(
                    content=ft.Text(value.title(), size=12),
                    checked=value == effort,
                    on_click=lambda _e, v=value: on_effort(v),
                )
                for value in REASONING_EFFORT_CHOICES
            ],
            disabled=locked,
        ),
        ft.Container(
            content=ft.Row(model_chip_controls, spacing=5, tight=True),
            border=ft.Border.all(1, palette.border),
            border_radius=999,
            padding=ft.Padding.symmetric(horizontal=10, vertical=5),
            disabled=not configured,
            on_click=lambda _e: on_model(),
        ),
        ft.Container(expand=True),
        ft.Text(hint, size=11, color=palette.text_tertiary),
        ft.FilledButton(
            content=ft.Icon(
                ft.Icons.STOP if busy else ft.Icons.SEND,
                size=18,
                color=palette.accent_text,
            ),
            width=38,
            height=38,
            bgcolor=palette.red if busy else palette.accent,
            # Stop stays clickable while busy, even with no model configured.
            disabled=not (configured or busy),
            style=ft.ButtonStyle(
                shape=ft.CircleBorder(),
                padding=0,
            ),
            on_click=lambda _e: submit(),
        ),
    ]
    composer_controls: list[ft.Control] = [
        # The key kwarg (consumed by @ft.component, absent from the typed
        # signature) makes the call resolve to Unknown; cast it back.
        cast(
            ft.Control,
            ComposerInput(
                seed_text,
                palette,
                locked,
                submit,
                register_input,
                # A new nonce remounts the field: this is how the host clears
                # or fills the input without touching live text.
                key=seed_nonce,  # pyright: ignore[reportCallIssue]
            ),
        ),
        ft.Row(
            chips,
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    ]
    return ft.Container(
        margin=ft.Margin.only(left=24, right=24, top=4, bottom=18),
        padding=ft.Padding.symmetric(horizontal=14, vertical=10),
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=18,
        shadow=ft.BoxShadow(
            blur_radius=24,
            color=palette.shadow,
            offset=ft.Offset(0, 6),
        ),
        # STRETCH: under loose width constraints the multiline TextField
        # shrink-wraps to its intrinsic width, so the editable area stays
        # narrow while the chips row below stretches the box wide.
        content=ft.Column(
            composer_controls,
            spacing=6,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
    )

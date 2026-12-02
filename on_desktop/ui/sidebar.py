"""Sidebar widget: brand, workspace, session usage, and settings entry."""

from __future__ import annotations

from collections.abc import Callable

import flet as ft

from on_core.session import UsageSnapshot
from on_core.version import DISPLAY_VERSION

from .theme import Palette

SIDEBAR_WIDTH = 248


def _section_label(text: str, palette: Palette) -> ft.Text:
    return ft.Text(
        text.upper(),
        size=11,
        weight=ft.FontWeight.W_600,
        color=palette.text_tertiary,
        style=ft.TextStyle(letter_spacing=0.7),
    )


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

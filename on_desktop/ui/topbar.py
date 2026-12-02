"""Top bar widget: title, model chip, and the overflow menu."""

from __future__ import annotations

from collections.abc import Callable

import flet as ft

from .theme import Palette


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

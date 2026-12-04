"""Top bar widget: back button and the conversation title."""

from __future__ import annotations

from collections.abc import Callable

import flet as ft

from .theme import DEFAULT_CONTENT_WIDTH, Palette


@ft.component
def TopBarView(
    palette: Palette,
    *,
    content_width: int = DEFAULT_CONTENT_WIDTH,
    title: str,
    subtitle: str,
    show_back: bool,
    on_back: Callable[[], None],
):
    return ft.Container(
        height=60,
        padding=ft.Padding.symmetric(horizontal=20),
        border=ft.Border.only(
            bottom=ft.BorderSide(width=1, color=palette.border)
        ),
        alignment=ft.Alignment.CENTER,
        content=ft.Row(
            width=content_width,
            controls=[
                ft.IconButton(
                    icon=ft.Icons.ARROW_BACK,
                    icon_size=20,
                    icon_color=palette.text_secondary,
                    visible=show_back,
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
            ],
            spacing=10,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    )

"""Floating composer widget: input, agent/effort/model chips, send/stop.

The composer input stays uncontrolled (no ``on_change``, constant ``value``
prop) so IME composition is never disturbed; clearing or filling it remounts
the field under a new key instead of mutating a live control.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import flet as ft

from on_core.config import REASONING_EFFORT_CHOICES

from .theme import Palette

_SEND_HINT = "Enter to send · Shift+Enter for a new line"
_BUSY_HINT = "Working… · Stop cancels the task"
_UNCONFIGURED_HINT = "Connect a model to start"

# Agent menu icons; unknown names fall back to SMART_TOY. Policy descriptions
# are core-owned and model-facing only (<agent status>), not shown in the menu.
_AGENT_ICONS: dict[str, ft.IconData] = {
    "build": ft.Icons.BUILD,
    "plan": ft.Icons.LOCK_OUTLINE,
}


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

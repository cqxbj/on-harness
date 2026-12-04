"""Floating composer widget: input, autocomplete, agent/effort/model chips.

The composer input stays uncontrolled (constant ``value`` prop) so IME
composition is never disturbed; clearing or filling it remounts the field under
a new key instead of mutating a live control. ``on_change`` only READS the text
to drive /command and @file autocomplete (a separate list); it never sets the
value prop, so the field is not remounted while typing.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import flet as ft

from on_core.config import REASONING_EFFORT_CHOICES

from .theme import DEFAULT_CONTENT_WIDTH, Palette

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
    max_lines: int,
    on_submit: Callable[[], None],
    on_change: Callable[[str], None],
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
        max_lines=max_lines,
        shift_enter=True,
        # Arrow Up/Down drive the autocomplete highlight instead of moving the
        # caret (page-level key events handle them).
        ignore_up_down_keys=True,
        filled=False,
        border=ft.NoInputBorder(),
        text_size=14,
        color=palette.text,
        hint_style=ft.TextStyle(color=palette.text_tertiary),
        content_padding=ft.Padding.symmetric(horizontal=2, vertical=2),
        autofocus=True,
        disabled=disabled,
        on_submit=lambda _e: on_submit(),
        on_change=lambda e: on_change(e.control.value),
    )
    # Hand the live instance to the host for read-on-submit and focus().
    register(field)
    return field


@ft.component
def ComposerView(
    palette: Palette,
    *,
    content_width: int = DEFAULT_CONTENT_WIDTH,
    max_input_lines: int = 8,
    model: str = "",
    on_model: Callable[[], None] | None = None,
    on_mention: Callable[[], None] | None = None,
    status: ft.Control | None = None,
    busy: bool,
    configured: bool,
    agent_names: tuple[str, ...],
    agent_name: str,
    effort: str,
    seed_nonce: int,
    seed_text: str,
    on_send: Callable[[], None],
    on_stop: Callable[[], None],
    on_agent: Callable[[str], None],
    on_effort: Callable[[str], None],
    on_change: Callable[[str], None],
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
    # The model is informational here, not a dropdown: the chip shows which
    # endpoint answers and opens connection settings when clicked.
    compact = content_width < 760
    model_label = model or "No model"
    model_limit = 22 if compact else 28
    if len(model_label) > model_limit:
        model_label = f"{model_label[: model_limit - 1]}…"
    model_chip = ft.Container(
        content=ft.Row(
            [
                ft.Icon(
                    ft.Icons.MEMORY, size=14, color=palette.text_tertiary
                ),
                ft.Text(
                    model_label,
                    size=11,
                    color=palette.text_tertiary,
                    max_lines=1,
                ),
            ],
            spacing=5,
            tight=True,
        ),
        border=ft.Border.all(1, palette.border),
        border_radius=999,
        padding=ft.Padding.symmetric(horizontal=10, vertical=5),
        tooltip=model or "Model settings",
        on_click=(lambda _e: on_model()) if on_model is not None else None,
        ink=on_model is not None,
    )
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
        model_chip,
    ]
    if on_mention is not None:
        chips.append(
            ft.IconButton(
                ft.Icons.ALTERNATE_EMAIL,
                icon_size=18,
                icon_color=palette.text_secondary,
                tooltip="Mention a file",
                width=28,
                height=28,
                disabled=locked,
                style=ft.ButtonStyle(
                    shape=ft.CircleBorder(),
                    padding=0,
                ),
                on_click=lambda _e, insert=on_mention: insert(),
            )
        )
    chips.extend(
        [
            ft.Container(expand=True),
            # Status telemetry sits inside the input card, after the chips,
            # so it reads as composer chrome, not another transcript line.
            status
            if status is not None
            else ft.Text(hint, size=11, color=palette.text_tertiary),
            ft.FilledButton(
                content=ft.Icon(
                    ft.Icons.STOP if busy else ft.Icons.SEND,
                    size=18,
                    color=palette.accent_text,
                ),
                width=38,
                height=38,
                bgcolor=palette.red if busy else palette.accent,
                # Stop stays clickable while busy, even with no model
                # configured.
                disabled=not (configured or busy),
                tooltip="Stop" if busy else "Send · Enter",
                style=ft.ButtonStyle(
                    shape=ft.CircleBorder(),
                    padding=0,
                ),
                on_click=lambda _e: submit(),
            ),
        ]
    )
    composer_controls: list[ft.Control] = [
        # The key kwarg (consumed by @ft.component, absent from the typed
        # signature) makes the call resolve to Unknown; cast it back.
        cast(
            ft.Control,
            ComposerInput(
                seed_text,
                palette,
                locked,
                max_input_lines,
                submit,
                on_change,
                register_input,
                # A new nonce remounts the field: this is how the host clears
                # or fills the input without touching live text.
                key=seed_nonce,  # pyright: ignore[reportCallIssue]
            ),
        ),
        ft.Row(
            chips,
            spacing=6 if compact else 8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
    ]
    composer_box = ft.Container(
        width=content_width,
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
    # Centering aligns the composer with the transcript's reading column; the
    # margins keep it off the window edge when the window is narrow.
    return ft.Container(
        margin=ft.Margin.only(left=24, right=24, top=6, bottom=14),
        alignment=ft.Alignment.CENTER,
        content=composer_box,
    )

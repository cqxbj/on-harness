"""Floating composer widget: input, autocomplete, agent/effort/web chips.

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
    on_mention: Callable[[], None] | None = None,
    status: ft.Control | None = None,
    busy: bool,
    configured: bool,
    agent_names: tuple[str, ...],
    agent_name: str,
    effort: str,
    web_search_enabled: bool,
    seed_nonce: int,
    seed_text: str,
    on_send: Callable[[], None],
    on_stop: Callable[[], None],
    on_agent: Callable[[str], None],
    on_effort: Callable[[str], None],
    on_web_search: Callable[[bool], None],
    on_change: Callable[[str], None],
    register_input: Callable[[ft.TextField], None],
):
    def submit() -> None:
        if busy:
            on_stop()
        else:
            on_send()

    locked = busy or not configured
    compact = content_width < 760
    hint = (
        _BUSY_HINT
        if busy
        else (_SEND_HINT if configured else _UNCONFIGURED_HINT)
    )

    def chip(
        icon: ft.IconData,
        label: str,
        color: str,
        *,
        tooltip: str | None = None,
        on_click: Callable[[ft.ControlEvent], None] | None = None,
    ) -> ft.Container:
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
            tooltip=tooltip,
            on_click=on_click,
            ink=on_click is not None,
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
    # Web search is a per-session on/off toggle, not a menu: the accent border
    # and icon show the current opt-in state.
    web_on = web_search_enabled
    web_chip = ft.Container(
        content=ft.Row(
            [
                ft.Icon(
                    ft.Icons.PUBLIC,
                    size=15,
                    color=palette.accent if web_on else palette.text_tertiary,
                ),
                ft.Text("Web", size=11, color=palette.text_secondary),
            ],
            spacing=5,
            tight=True,
        ),
        border=ft.Border.all(
            1, palette.accent if web_on else palette.border
        ),
        border_radius=999,
        padding=ft.Padding.symmetric(horizontal=10, vertical=5),
        bgcolor=palette.surface_raised,
        tooltip="Web search on" if web_on else "Web search off",
        on_click=(None if locked else (lambda _e: on_web_search(not web_on))),
        ink=not locked,
    )
    effort_choices = REASONING_EFFORT_CHOICES
    effort_index = (
        effort_choices.index(effort) if effort in effort_choices else 0
    )
    effort_labels = {
        "none": "None",
        "low": "Low",
        "medium": "Medium",
        "high": "High",
        "xhigh": "XHigh",
        "max": "Max",
    }
    # Floating level rail: one full-height band per level (Max at the top),
    # with a footer naming the control and the current level. A groove +
    # gradient fill form one continuous track; the current level gets a
    # glowing slider thumb.
    row_height = 34
    levels = list(reversed(effort_choices))
    effort_items: list[ft.Control] = []
    for position, value in enumerate(levels):
        index = effort_choices.index(value)
        selected = index == effort_index
        filled = index <= effort_index
        label = effort_labels.get(value, value.title())
        label_color = (
            palette.accent
            if selected
            else (
                palette.text_secondary
                if filled
                else palette.text_tertiary
            )
        )
        if position == 0:
            groove_radius = ft.BorderRadius.only(top_left=6, top_right=6)
        elif position == len(levels) - 1:
            groove_radius = ft.BorderRadius.only(bottom_left=6, bottom_right=6)
        else:
            groove_radius = ft.BorderRadius.all(0)
        groove = ft.Container(
            width=12,
            height=row_height,
            bgcolor=palette.surface_hover,
            border_radius=groove_radius,
        )
        rail_controls: list[ft.Control] = [groove]
        if filled:
            fill_top = index == effort_index
            fill_bottom = index == 0
            if fill_top and fill_bottom:
                fill_radius = ft.BorderRadius.all(3)
            elif fill_top:
                fill_radius = ft.BorderRadius.only(top_left=3, top_right=3)
            elif fill_bottom:
                fill_radius = ft.BorderRadius.only(
                    bottom_left=3, bottom_right=3
                )
            else:
                fill_radius = ft.BorderRadius.all(0)
            rail_controls.append(
                ft.Container(
                    width=6,
                    height=row_height,
                    border_radius=fill_radius,
                    bgcolor=ft.Colors.with_opacity(
                        0.55 + 0.45 * (index + 1) / len(effort_choices),
                        palette.accent,
                    ),
                )
            )
        if selected:
            rail_controls.append(
                ft.Container(
                    width=26,
                    height=26,
                    border_radius=13,
                    bgcolor=ft.Colors.with_opacity(0.22, palette.accent),
                )
            )
            rail_controls.append(
                ft.Container(
                    width=18,
                    height=18,
                    border_radius=9,
                    bgcolor=palette.surface_raised,
                    border=ft.Border.all(2, palette.accent),
                    alignment=ft.Alignment.CENTER,
                    content=ft.Container(
                        width=6,
                        height=6,
                        border_radius=3,
                        bgcolor=palette.accent,
                    ),
                )
            )
        rail = ft.Stack(
            rail_controls,
            width=26,
            height=row_height,
            alignment=ft.Alignment.CENTER,
        )
        effort_items.append(
            ft.PopupMenuItem(
                height=row_height,
                padding=ft.Padding.symmetric(horizontal=12, vertical=0),
                content=ft.Container(
                    content=ft.Row(
                        [
                            ft.Text(
                                label,
                                size=12,
                                color=label_color,
                                weight=(
                                    ft.FontWeight.W_600
                                    if selected
                                    else ft.FontWeight.NORMAL
                                ),
                            ),
                            rail,
                        ],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    ),
                    width=156,
                    height=row_height,
                    border_radius=8,
                    bgcolor=palette.accent_soft if selected else None,
                ),
                on_click=lambda _e, v=value: on_effort(v),
            )
        )
    effort_items.append(
        ft.PopupMenuItem(
            height=34,
            padding=ft.Padding.symmetric(horizontal=12, vertical=0),
            disabled=True,
            content=ft.Container(
                content=ft.Row(
                    [
                        ft.Text(
                            "REASONING EFFORT",
                            size=9,
                            color=palette.text_tertiary,
                            weight=ft.FontWeight.W_600,
                        ),
                        ft.Text(
                            effort.title(),
                            size=11,
                            color=palette.accent,
                            weight=ft.FontWeight.W_600,
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                ),
                width=156,
                height=34,
                border=ft.Border.only(
                    top=ft.BorderSide(1, palette.border)
                ),
            ),
        )
    )
    effort_control = ft.PopupMenuButton(
        content=chip(
            ft.Icons.PSYCHOLOGY,
            effort.title(),
            palette.text_tertiary,
            tooltip=f"Reasoning effort: {effort.title()}",
        ),
        items=effort_items,
        disabled=locked,
    )
    chips: list[ft.Control] = [
        ft.PopupMenuButton(
            content=chip(
                ft.Icons.SMART_TOY, agent_name.title(), palette.accent
            ),
            items=agent_items,
            disabled=locked,
        ),
        effort_control,
        web_chip,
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

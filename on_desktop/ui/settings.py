"""Declarative full-page settings surface.

The page is split into General, Connection, Runtime, and Skills panels. Form
fields keep
their text uncontrolled (value prop mirrors the persisted config, ``on_change``
only syncs the live instance) so typing never triggers a value patch; save
handlers read the registered instances. Switches and segmented buttons use
local component state. Status lines are local state; persisted changes flow
back through props.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import flet as ft

from on_core.config import (
    COMPACT_AT_PERCENT,
    SHELL_BACKEND_MODE_CHOICES,
    CoreConfig,
)
from on_core.session import SkillInfo

from ..config import DesktopConfig
from .skills import SkillsPanel
from .theme import (
    ACCENT_NAMES,
    ACCENTS,
    APPEARANCE_CHOICES,
    DEFAULT_CONTENT_WIDTH,
    Palette,
    accent_label,
    appearance_label,
    normalize_accent,
    normalize_appearance,
)


def _field(
    palette: Palette,
    label: str,
    value: str,
    *,
    password: bool = False,
    hint: str | None = None,
) -> ft.TextField:
    return ft.TextField(
        label=label,
        value=value,
        hint_text=hint,
        password=password,
        can_reveal_password=password,
        text_size=13,
        filled=True,
        fill_color=palette.surface_raised,
        border_radius=10,
        border_color=palette.border,
        focused_border_color=palette.accent,
        content_padding=ft.Padding.symmetric(horizontal=14, vertical=12),
        # No state update on change: the handler exists so Flet keeps the
        # instance's .value synced for the save handlers to read.
        on_change=lambda _e: None,
    )


def _section(
    palette: Palette,
    title: str,
    description: str,
    controls: Sequence[ft.Control],
) -> ft.Container:
    return ft.Container(
        content=ft.Column(
            [
                ft.Text(
                    title,
                    size=16,
                    weight=ft.FontWeight.W_600,
                    color=palette.text,
                ),
                ft.Text(description, size=12, color=palette.text_secondary),
                ft.Container(height=2),
                *controls,
            ],
            spacing=12,
            tight=True,
        ),
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=14,
        padding=ft.Padding.all(20),
    )


def _no_status() -> tuple[str, bool]:
    """Wide-typed initial status; a literal tuple would infer Literal types."""
    return "", False


def _status_text(palette: Palette, status: tuple[str, bool]) -> ft.Text:
    text, error = status
    return ft.Text(
        text,
        size=11,
        color=palette.red if error else palette.green,
    )


@ft.component
def SettingsView(
    palette: Palette,
    *,
    content_width: int = DEFAULT_CONTENT_WIDTH,
    core: CoreConfig,
    desktop: DesktopConfig,
    configured: bool,
    shell_backend: str,
    on_appearance: Callable[[DesktopConfig], None],
    on_chat_options: Callable[[DesktopConfig], None],
    on_save_context: Callable[[CoreConfig], None],
    on_save_connection: Callable[[CoreConfig], None],
    on_save_shell: Callable[[CoreConfig], str],
    skills: tuple[SkillInfo, ...],
    user_skills_path: str,
    config_dir: str,
    on_open_config_folder: Callable[[], None],
):
    # Local form state: toggles, shell mode, the API key (clearable after
    # save), active settings panel, and per-section status lines.
    panel, set_panel = ft.use_state("general")
    show_thinking, set_show_thinking = ft.use_state(desktop.show_thinking)
    markdown, set_markdown = ft.use_state(desktop.markdown)
    shell_mode, set_shell_mode = ft.use_state(core.shell_backend_mode)
    api_key, set_api_key = ft.use_state("")
    backend_text, set_backend_text = ft.use_state(
        f"Current backend: {shell_backend}" if shell_backend else ""
    )
    chat_status, set_chat_status = ft.use_state(_no_status)
    context_status, set_context_status = ft.use_state(_no_status)
    shell_status, set_shell_status = ft.use_state(_no_status)
    connection_status, set_connection_status = ft.use_state(_no_status)
    config_status, set_config_status = ft.use_state(_no_status)

    # Live instances of the uncontrolled text fields, for save handlers.
    # MutableRef.current is typed Optional; normalize it once per render.
    field_map_init: dict[str, ft.TextField] = {}
    fields = ft.use_ref(field_map_init)
    field_map = fields.current or {}
    fields.current = field_map

    preview_field = _field(
        palette,
        "Tool result preview (characters)",
        str(desktop.tool_result_preview_chars),
    )
    context_field = _field(
        palette, "Context window (tokens)", str(core.context_window)
    )
    compact_field = _field(
        palette,
        f"Compact at (% of window, 1–{COMPACT_AT_PERCENT})",
        str(core.compact_at_percent),
    )
    model_field = _field(palette, "Model", core.model)
    base_url_field = _field(
        palette, "Base URL", core.base_url or "", hint="OpenAI default if blank"
    )
    field_map.update(
        preview=preview_field,
        context=context_field,
        compact=compact_field,
        model=model_field,
        base_url=base_url_field,
    )

    def save_chat() -> None:
        try:
            preview = int((field_map["preview"].value or "").strip())
        except ValueError:
            set_chat_status(("Preview must be an integer", True))
            return
        if preview < 1:
            set_chat_status(("Preview must be at least 1", True))
            return
        on_chat_options(
            replace(
                desktop,
                show_thinking=show_thinking,
                markdown=markdown,
                tool_result_preview_chars=preview,
            )
        )
        set_chat_status(("Saved", False))

    def save_context() -> None:
        try:
            window = int((field_map["context"].value or "").strip())
            compact = int((field_map["compact"].value or "").strip())
        except ValueError:
            set_context_status(
                ("Context window and compact percent must be integers", True)
            )
            return
        if window < 1:
            set_context_status(("Context window must be at least 1", True))
            return
        if not 1 <= compact <= COMPACT_AT_PERCENT:
            set_context_status(
                (
                    f"Compact percent must be between 1 and {COMPACT_AT_PERCENT}",
                    True,
                )
            )
            return
        try:
            on_save_context(
                replace(core, context_window=window, compact_at_percent=compact)
            )
        except Exception as exc:  # noqa: BLE001 - surface persistence errors
            set_context_status((f"Save failed: {exc}", True))
            return
        set_context_status(("Saved", False))

    def save_shell() -> None:
        if shell_mode not in SHELL_BACKEND_MODE_CHOICES:
            set_shell_status(("Unknown sandbox mode", True))
            return
        try:
            # The callback persists, applies to the live session, and returns
            # the backend actually active (auto may fall back to local).
            backend = on_save_shell(replace(core, shell_backend_mode=shell_mode))
        except Exception as exc:  # noqa: BLE001 - surface persistence errors
            set_shell_status((f"Save failed: {exc}", True))
            return
        if backend:
            set_backend_text(f"Current backend: {backend}")
        set_shell_status(("Saved", False))

    def save_connection() -> None:
        model = (field_map["model"].value or "").strip()
        if not model:
            set_connection_status(("Model is required", True))
            return
        key = api_key.strip()
        if not core.api_key and not configured and not key:
            set_connection_status(("API key is required", True))
            return
        updated = replace(
            core,
            model=model,
            base_url=(field_map["base_url"].value or "").strip() or None,
        )
        if key:
            updated = replace(updated, api_key=key)
        try:
            on_save_connection(updated)
        except Exception as exc:  # noqa: BLE001 - surface persistence errors
            set_connection_status((f"Save failed: {exc}", True))
            return
        set_api_key("")
        set_connection_status(("Saved", False))

    def open_config_folder() -> None:
        try:
            on_open_config_folder()
        except Exception as exc:  # noqa: BLE001 - surface platform errors
            set_config_status((f"Could not open folder: {exc}", True))
            return
        set_config_status(("Opened in file manager", False))

    def appearance_changed(event: ft.Event[ft.SegmentedButton]) -> None:
        selected = list(event.control.selected or [])
        if not selected:
            return
        appearance = normalize_appearance(selected[0])
        if appearance != desktop.appearance:
            on_appearance(replace(desktop, appearance=appearance))

    def accent_clicked(key: str) -> None:
        accent = normalize_accent(key)
        if accent != desktop.accent:
            on_appearance(replace(desktop, accent=accent))

    accent_row: list[ft.Control] = []
    selected_accent = normalize_accent(desktop.accent)
    for key in ACCENT_NAMES:
        accent = ACCENTS[key]
        active = key == selected_accent
        accent_row.append(
            ft.Column(
                [
                    ft.Container(
                        width=28,
                        height=28,
                        bgcolor=(
                            accent.light if not palette.is_dark else accent.dark
                        ),
                        border_radius=999,
                        alignment=ft.Alignment.CENTER,
                        border=ft.Border.all(
                            2, palette.text if active else "transparent"
                        ),
                        content=ft.Icon(
                            ft.Icons.CHECK,
                            size=15,
                            color=palette.accent_text,
                            visible=active,
                        ),
                        on_click=lambda _e, k=key: accent_clicked(k),
                    ),
                    ft.Text(
                        accent_label(key),
                        size=11,
                        color=palette.text_tertiary,
                    ),
                ],
                spacing=4,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                tight=True,
            )
        )

    def save_button(label: str, on_click) -> ft.FilledButton:
        return ft.FilledButton(
            label,
            bgcolor=palette.accent,
            color=palette.accent_text,
            on_click=lambda _e: on_click(),
        )

    cards: list[ft.Control] = [
        _section(
            palette,
            "Appearance",
            "Follow the operating system or pin a light/dark theme, then pick an accent.",
            [
                ft.SegmentedButton(
                    segments=[
                        ft.Segment(
                            value=choice,
                            label=ft.Text(appearance_label(choice)),
                            icon=ft.Icons.COMPUTER
                            if choice == "system"
                            else (
                                ft.Icons.LIGHT_MODE
                                if choice == "light"
                                else ft.Icons.DARK_MODE
                            ),
                        )
                        for choice in APPEARANCE_CHOICES
                    ],
                    selected=[normalize_appearance(desktop.appearance)],
                    show_selected_icon=False,
                    on_change=appearance_changed,
                ),
                ft.Row(
                    accent_row,
                    spacing=16,
                    alignment=ft.MainAxisAlignment.START,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                ),
            ],
        ),
        _section(
            palette,
            "Conversation",
            "Control how answers and tool output are shown in the transcript.",
            [
                ft.Switch(
                    label="Show model reasoning",
                    value=show_thinking,
                    active_color=palette.accent,
                    on_change=lambda e: set_show_thinking(bool(e.control.value)),
                ),
                ft.Switch(
                    label="Render Markdown answers",
                    value=markdown,
                    active_color=palette.accent,
                    on_change=lambda e: set_markdown(bool(e.control.value)),
                ),
                preview_field,
                ft.Row(
                    [
                        save_button("Save chat preferences", save_chat),
                        _status_text(palette, chat_status),
                    ],
                    spacing=12,
                ),
            ],
        ),
        _section(
            palette,
            "Config folder",
            (
                "config.json (connection and runtime settings) and "
                "desktop.json (appearance and window state) live here."
            ),
            [
                ft.Row(
                    [
                        ft.Icon(
                            ft.Icons.FOLDER_OPEN,
                            size=18,
                            color=palette.accent,
                        ),
                        ft.Text(
                            config_dir or "~/.config/on-harness",
                            size=11,
                            color=palette.text_secondary,
                            font_family="monospace",
                            selectable=True,
                            max_lines=1,
                            overflow=ft.TextOverflow.ELLIPSIS,
                            expand=True,
                        ),
                        ft.OutlinedButton(
                            "Open folder",
                            icon=ft.Icons.OPEN_IN_NEW,
                            style=ft.ButtonStyle(
                                color=palette.accent,
                                side=ft.BorderSide(1, palette.border),
                            ),
                            on_click=lambda _e: open_config_folder(),
                        ),
                    ],
                    spacing=10,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                _status_text(palette, config_status),
            ],
        ),
        _section(
            palette,
            "Context",
            "Token budget and automatic compaction. Changes apply to the active session.",
            [
                context_field,
                compact_field,
                ft.Row(
                    [
                        save_button("Save context settings", save_context),
                        _status_text(palette, context_status),
                    ],
                    spacing=12,
                ),
            ],
        ),
        _section(
            palette,
            "Shell",
            (
                "Require (default) fails closed when the sandbox is "
                "unavailable. Auto uses the macOS seatbelt sandbox when "
                "available. Off runs shell as a local process."
            ),
            [
                ft.SegmentedButton(
                    segments=[
                        ft.Segment(
                            value=choice,
                            label=ft.Text(choice.title()),
                        )
                        for choice in SHELL_BACKEND_MODE_CHOICES
                    ],
                    selected=[shell_mode],
                    show_selected_icon=False,
                    on_change=lambda e: set_shell_mode(
                        list(e.control.selected or [shell_mode])[0]
                    ),
                ),
                ft.Text(backend_text, size=11, color=palette.text_tertiary),
                ft.Row(
                    [
                        save_button("Save shell settings", save_shell),
                        _status_text(palette, shell_status),
                    ],
                    spacing=12,
                ),
            ],
        ),
        _section(
            palette,
            "Connection",
            "The OpenAI-compatible endpoint used by this app.",
            [
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Icon(ft.Icons.KEY, size=16, color=palette.yellow),
                            ft.Text(
                                "Add a model and API key to start chatting.",
                                size=12,
                                color=palette.text_secondary,
                            ),
                        ],
                        spacing=8,
                    ),
                    bgcolor=palette.surface_raised,
                    border=ft.Border.all(1, palette.border),
                    border_radius=10,
                    padding=ft.Padding.all(12),
                    visible=not configured,
                ),
                model_field,
                base_url_field,
                ft.TextField(
                    label="API key",
                    value=api_key,
                    hint_text=(
                        "Leave blank to keep the current key"
                        if core.api_key
                        else "sk-…"
                    ),
                    password=True,
                    can_reveal_password=True,
                    text_size=13,
                    filled=True,
                    fill_color=palette.surface_raised,
                    border_radius=10,
                    border_color=palette.border,
                    focused_border_color=palette.accent,
                    content_padding=ft.Padding.symmetric(
                        horizontal=14, vertical=12
                    ),
                    on_change=lambda e: set_api_key(e.control.value or ""),
                ),
                ft.Row(
                    [
                        save_button("Save connection", save_connection),
                        _status_text(palette, connection_status),
                    ],
                    spacing=12,
                ),
            ],
        ),
    ]

    (
        appearance_card,
        conversation_card,
        config_card,
        context_card,
        shell_card,
        connection_card,
    ) = cards
    panel_tabs = ft.SegmentedButton(
        segments=[
            ft.Segment(
                value="general",
                label=ft.Text("General"),
                icon=ft.Icons.TUNE,
            ),
            ft.Segment(
                value="connection",
                label=ft.Text("Connection"),
                icon=ft.Icons.KEY,
            ),
            ft.Segment(
                value="runtime",
                label=ft.Text("Runtime"),
                icon=ft.Icons.MEMORY,
            ),
            ft.Segment(
                value="skills",
                label=ft.Text("Skills"),
                icon=ft.Icons.EXTENSION,
            ),
        ],
        selected=[panel],
        show_selected_icon=False,
        on_change=lambda e: set_panel(
            list(e.control.selected or [panel])[0]
        ),
    )
    panel_cards: dict[str, list[ft.Control]] = {
        "general": [appearance_card, conversation_card, config_card],
        "connection": [connection_card],
        "runtime": [context_card, shell_card],
        "skills": [
            SkillsPanel(
                palette,
                skills=skills,
                user_skills_path=user_skills_path,
            )
        ],
    }
    row_controls: list[ft.Control] = [
        ft.Column(
            [panel_tabs, *panel_cards.get(panel, cards)],
            width=content_width,
            spacing=14,
        )
    ]
    list_controls: list[ft.Control] = [
        ft.Row(
            row_controls,
            alignment=ft.MainAxisAlignment.CENTER,
            vertical_alignment=ft.CrossAxisAlignment.START,
        )
    ]
    return ft.ListView(
        list_controls,
        expand=True,
        padding=ft.Padding.symmetric(horizontal=24, vertical=28),
    )

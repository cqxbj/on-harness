"""App root component and entry point: read state, compose widgets.

``App`` owns all display state (UI snapshot, transcript, configs, composer
seed) via ``ft.use_state`` and wires the host's setters once after the first
render. It contains no business logic -- commands and refreshes live in
``DesktopHost``; this file only reads state and builds the widget tree.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

import flet as ft

from on_core.config import load_core_config, user_config_path
from on_core.session import create_session

from .config import load_desktop_config, user_desktop_config_path
from .host import DesktopHost
from .state.transcript import Transcript
from .ui.composer import ComposerView
from .ui.settings import SettingsView
from .ui.sidebar import SidebarView
from .ui.status_bar import status_pill
from .ui.theme import (
    content_width_for,
    input_max_lines_for,
    normalize_accent,
    normalize_appearance,
    resolve_palette,
)
from .ui.topbar import TopBarView
from .ui.transcript_view import TranscriptView


@ft.component
def App(host: DesktopHost):
    ui, set_ui = ft.use_state(host.snapshot)
    transcript, set_transcript = ft.use_state(Transcript([]))
    desktop, set_desktop = ft.use_state(host.desktop_config)
    core, set_core = ft.use_state(host.core_config)
    brightness, set_brightness = ft.use_state(host.page.platform_brightness)
    # (nonce, text): a new nonce remounts the composer input, which is how the
    # host clears or fills it without patching live (IME-sensitive) text.
    seed, set_seed = ft.use_state((0, ""))

    palette = ft.use_memo(
        lambda: resolve_palette(
            normalize_appearance(desktop.appearance),
            normalize_accent(desktop.accent),
            brightness,
        ),
        [desktop.appearance, desktop.accent, brightness],
    )
    content_width = ft.use_memo(
        lambda: content_width_for(ui.viewport_width),
        [ui.viewport_width],
    )
    input_lines = ft.use_memo(
        lambda: input_max_lines_for(ui.viewport_height),
        [ui.viewport_height],
    )

    def setup() -> None:
        host.bind_ui(
            set_ui=set_ui,
            set_transcript=set_transcript,
            set_desktop=set_desktop,
            set_core=set_core,
            set_seed=set_seed,
            set_brightness=set_brightness,
        )
        host.after_bind()

    ft.use_effect(setup, [])

    def register_input(field: ft.TextField) -> None:
        host.composer_input = field

    def launch(handler: Callable[[], Awaitable[None]]) -> None:
        host._launch(handler)

    def pick_workspace() -> None:
        host.page.run_task(host.pick_workspace)

    def new_chat() -> None:
        host.page.run_task(host.new_chat)

    page = ui.page
    if page == "settings":
        content = SettingsView(
            palette,
            content_width=content_width,
            core=core,
            desktop=desktop,
            configured=ui.configured,
            shell_backend=ui.shell_backend,
            on_appearance=host.save_appearance,
            on_chat_options=host.save_chat_options,
            on_save_context=host.save_context,
            on_save_connection=host.save_connection,
            on_save_shell=host.save_shell,
            skills=ui.skills,
            user_skills_path=ui.user_skills_path,
            config_dir=ui.config_dir,
            on_open_config_folder=host.open_config_folder,
        )
        title, subtitle = (
            "Settings",
            "Appearance, connection, runtime, and skills",
        )
    else:
        content = TranscriptView(
            transcript.items,
            palette,
            content_width=content_width,
            markdown=desktop.markdown,
            preview_chars=desktop.tool_result_preview_chars,
            workspace_name=ui.workspace_name,
            on_prompt=host.fill_composer,
            configured=ui.configured,
            on_connect=host.open_settings,
            busy=ui.busy,
        )
        title, subtitle = ui.title, ui.workspace_name

    # STRETCH on every column in the chain: without it a Column sizes to
    # its widest child and left-aligns, which pins the shared content column
    # to the sidebar edge instead of centering it in the main area.
    # Explicit list[ft.Control]: list is invariant, so an inferred
    # list[Container | Column] would not match the controls parameter.
    main_controls: list[ft.Control] = [
        TopBarView(
            palette,
            content_width=content_width,
            title=title,
            subtitle=subtitle,
            show_back=page != "chat",
            on_back=host.close_page,
        ),
        ft.Container(content=content, expand=True),
        # Hidden, not unmounted: the composer draft survives a trip through
        # settings.
        ft.Container(
            content=ComposerView(
                palette,
                content_width=content_width,
                max_input_lines=input_lines,
                on_mention=host.insert_mention,
                status=(
                    status_pill(
                        palette,
                        usage=ui.usage,
                        activity=ui.activity,
                        shell_backend=ui.shell_backend,
                        model_name=ui.model_name,
                        on_model=host.open_settings,
                    )
                    if ui.configured
                    else None
                ),
                busy=ui.busy,
                configured=ui.configured,
                agent_names=ui.agent_names,
                agent_name=ui.agent_name,
                effort=ui.effort,
                web_search_enabled=ui.web_search_enabled,
                seed_nonce=seed[0],
                seed_text=seed[1],
                on_send=lambda: launch(host.send_current),
                on_stop=host._cancel_current,
                on_agent=host.set_agent,
                on_effort=host.set_reasoning_effort,
                on_web_search=host.set_web_search,
                on_change=host.on_composer_change,
                register_input=register_input,
            ),
            visible=page == "chat",
        ),
    ]
    root_controls: list[ft.Control] = [
        SidebarView(
            palette,
            workspace_name=ui.workspace_name,
            workspace_path=ui.workspace_path,
            busy=ui.busy,
            settings_selected=page == "settings",
            sessions=ui.sessions,
            on_new_chat=new_chat,
            on_workspace=pick_workspace,
            on_settings=host.open_settings,
            on_select_session=host.switch_session,
            on_close_session=host.request_close_session,
        ),
        ft.Column(
            main_controls,
            expand=True,
            spacing=0,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
    ]
    return ft.Row(root_controls, expand=True, spacing=0)


def main() -> None:
    """Launch the desktop app with the user-level config files."""
    core_path = user_config_path()
    desktop_path = user_desktop_config_path()
    core_config = load_core_config(core_path)
    desktop_config = load_desktop_config(desktop_path)

    workspace = Path.cwd()
    if desktop_config.workspace:
        saved = Path(desktop_config.workspace).expanduser()
        if saved.is_dir():
            workspace = saved
    if workspace == Path("/") and not desktop_config.workspace:
        workspace = Path.home()

    async def app_main(page: ft.Page) -> None:
        # One session per page connection: a reconnect gets a fresh runtime
        # instead of rebinding a bridge that is already bound.
        session = create_session(core_config, workspace)
        host = DesktopHost(
            page,
            session,
            core_config,
            desktop_config,
            core_path,
            desktop_path,
        )
        await host.mount()
        page.render(App, host=host)

    ft.run(app_main)


if __name__ == "__main__":
    main()

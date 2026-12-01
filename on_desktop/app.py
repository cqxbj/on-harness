"""Desktop composition root: config -> session -> declarative Flet app.

Split of responsibilities:
  * ``DesktopHost`` owns the imperative lifecycle -- session creation and
    replacement, config persistence, the approval dialog, the file picker,
    window events. Dialogs and services are page-level APIs, orthogonal to
    the render tree, so they stay imperative.
  * ``App`` owns all display state (UI snapshot, transcript, configs,
    composer seed). The host pushes changes through setters registered once
    after the first render; UIBridge events flow through ``TranscriptStream``
    into transcript state. Nothing calls ``page.update`` on tree controls.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path

import flet as ft
from flet.controls.page import TaskFuture

from on_core.callbacks import UIBridge
from on_core.config import (
    CoreConfig,
    load_core_config,
    save_core_config,
    user_config_path,
)
from on_core.session import (
    ContextLimitReached,
    SessionRuntime,
    UsageSnapshot,
    create_on_session,
)

from .config import (
    DesktopConfig,
    load_desktop_config,
    save_desktop_config,
    user_desktop_config_path,
)
from .formatting import format_tool_args, format_workspace
from .settings import SettingsView
from .shell import ComposerView, SidebarView, TopBarView
from .theme import (
    Palette,
    normalize_accent,
    normalize_appearance,
    resolve_palette,
)
from .view import (
    Transcript,
    TranscriptStream,
    TranscriptView,
    add_note,
    add_tool,
    add_user,
    end_turn,
    set_tool_result,
)


@dataclass(frozen=True)
class UiState:
    """Everything the chrome displays, derived from the live session."""

    busy: bool = False
    settings_open: bool = False
    configured: bool = False
    workspace_name: str = ""
    workspace_path: str = ""
    model_name: str = ""
    agent_names: tuple[str, ...] = ()
    agent_name: str = ""
    effort: str = ""
    usage: UsageSnapshot | None = None
    title: str = "New conversation"
    shell_backend: str = ""


class DesktopHost:
    """Imperative lifecycle owner; one page owns one SessionRuntime."""

    def __init__(
        self,
        page: ft.Page,
        session: SessionRuntime,
        core_config: CoreConfig,
        desktop_config: DesktopConfig,
        core_path: Path,
        desktop_path: Path,
    ) -> None:
        self.page = page
        self.session = session
        self.core_config = core_config
        self.desktop_config = desktop_config
        self.core_path = core_path
        self.desktop_path = desktop_path
        self.composer_input: ft.TextField | None = None

        self._busy = False
        self._closing = False
        self._settings_open = False
        self._current_task: TaskFuture | None = None
        self._picker: ft.FilePicker | None = None
        self._conversation_title: str | None = None
        self._stream: TranscriptStream | None = None

        # Setters registered by App once, after the first render.
        self._set_ui: Callable | None = None
        self._set_transcript: Callable | None = None
        self._set_desktop: Callable | None = None
        self._set_core: Callable | None = None
        self._set_seed: Callable | None = None
        self._set_brightness: Callable | None = None

        self.snapshot = self._snapshot()

    @property
    def configured(self) -> bool:
        """Derived from the live config, so it can never go stale."""
        return bool(self.core_config.api_key and self.core_config.model)

    def _palette(self) -> Palette:
        return resolve_palette(
            normalize_appearance(self.desktop_config.appearance),
            normalize_accent(self.desktop_config.accent),
            self.page.platform_brightness,
        )

    def _snapshot(self) -> UiState:
        view = self.session.view()
        workspace = view.workspace
        return UiState(
            busy=self._busy,
            settings_open=self._settings_open,
            configured=self.configured,
            workspace_name=workspace.name or str(workspace),
            workspace_path=format_workspace(workspace),
            model_name=view.model_name,
            agent_names=view.agent_names,
            agent_name=view.agent_name,
            effort=view.reasoning_effort,
            # Hide usage until the conversation starts: before the first message
            # there is no real usage, only the system-prompt estimate, which would
            # otherwise show a token count before the user has said anything.
            usage=(
                self.session.context_usage()
                if self._conversation_title is not None
                else None
            ),
            title=self._conversation_title or "New conversation",
            shell_backend=view.shell_backend,
        )

    # -- wiring ----------------------------------------------------------

    def bind_ui(
        self,
        *,
        set_ui: Callable,
        set_transcript: Callable,
        set_desktop: Callable,
        set_core: Callable,
        set_seed: Callable,
        set_brightness: Callable,
    ) -> None:
        self._set_ui = set_ui
        self._set_transcript = set_transcript
        self._set_desktop = set_desktop
        self._set_core = set_core
        self._set_seed = set_seed
        self._set_brightness = set_brightness
        self._stream = TranscriptStream(set_transcript)

    def after_bind(self) -> None:
        """First-render follow-up: open settings or focus the composer."""
        if not self.configured:
            self.open_settings()
        else:
            self.page.run_task(self._focus_composer)

    def _push(self, **changes: object) -> None:
        if self._set_ui is not None:
            self._set_ui(lambda s: replace(s, **changes))

    def _refresh(self) -> None:
        if self._set_ui is not None:
            self._set_ui(lambda _s: self._snapshot())

    def _text(self, kind: str, delta: str) -> None:
        if self._stream is not None:
            self._stream.emit_text(kind, delta)

    def _event(self, fn: Callable[..., Transcript], *args: object) -> None:
        if self._stream is not None:
            self._stream.emit_event(fn, *args)

    def _make_bridge(self) -> UIBridge:
        # Lambda parameter names must match the Protocol signatures exactly.
        return UIBridge(
            on_content=lambda text: self._text("answer", text),
            on_thinking=(
                lambda text: self._text("thinking", text)
                if self.desktop_config.show_thinking
                else None
            ),
            on_tool=self._on_tool,
            on_confirm=self.confirm_tool,
            on_tool_result=(
                lambda name, output, tool_call_id: self._event(
                    set_tool_result, tool_call_id or "", name, output
                )
            ),
            on_note=lambda text: self._event(add_note, text),
            on_usage=lambda: self._push(usage=self.session.context_usage()),
        )

    async def _on_tool(
        self, name: str, args: dict[str, object], tool_call_id: str | None
    ) -> None:
        self._event(add_tool, name, args, tool_call_id or "")

    # -- lifecycle -------------------------------------------------------

    async def mount(self) -> None:
        """Configure the page, bind the bridge, and start the session."""
        self._configure_page()
        # Deliver window props with an imperative-mode page patch, exactly
        # like the old page.add() flow did. Once page.render() switches the
        # session into components mode, window patches no longer reach the
        # client, so this must happen before render.
        self.page.update()
        self.session.bind_ui_bridge_callbacks(self._make_bridge())
        await self.session.start()

        self._picker = ft.FilePicker()
        self.page.services.append(self._picker)
        self.snapshot = self._snapshot()

    def _configure_page(self) -> None:
        self.page.title = "On Harness"
        self._apply_theme_properties()
        self.page.padding = 0
        self.page.spacing = 0
        self.page.on_platform_brightness_change = self._on_brightness_change

        window = self.page.window
        window.width = self.desktop_config.window_width
        window.height = self.desktop_config.window_height
        window.min_width = 1080
        window.min_height = 640
        window.prevent_close = True
        window.on_event = self._on_window_event

    def _apply_theme_properties(self) -> None:
        palette = self._palette()
        mode = normalize_appearance(self.desktop_config.appearance)
        self.page.theme_mode = {
            "light": ft.ThemeMode.LIGHT,
            "dark": ft.ThemeMode.DARK,
        }.get(mode, ft.ThemeMode.SYSTEM)
        self.page.theme = ft.Theme(
            color_scheme_seed=palette.accent,
            use_material3=True,
        )
        self.page.bgcolor = palette.bg
        if self.page.window is not None:
            self.page.window.bgcolor = palette.bg

    def _on_brightness_change(self, _event: object = None) -> None:
        if normalize_appearance(self.desktop_config.appearance) != "system":
            return
        if self._set_brightness is not None:
            self._set_brightness(self.page.platform_brightness)
        self._apply_theme_properties()

    # -- actions ---------------------------------------------------------

    async def send_current(self) -> None:
        if self._busy or self._closing:
            return
        if self._settings_open:
            self.close_settings()
        field = self.composer_input
        text = ((field.value if field is not None else "") or "").strip()
        if not text:
            return
        if not self.configured:
            self.open_settings()
            return

        self._seed_composer("")
        self._set_busy(True)
        self._event(add_user, text)
        if self._conversation_title is None:
            self._conversation_title = text.replace("\n", " ")[:52]
        self._refresh()
        try:
            await self.session.prompt(text)
        except ContextLimitReached as exc:
            self._event(add_note, f"Context limit reached: {exc}")
        except asyncio.CancelledError:
            self._event(add_note, "Task cancelled")
            raise
        except Exception as exc:  # noqa: BLE001 - keep the turn loop alive
            self._event(add_note, f"{type(exc).__name__}: {exc}")
        finally:
            self._event(end_turn)
            self._set_busy(False)
            self._refresh()
            await self._focus_composer()

    async def compact_current(self) -> None:
        if self._busy or self._closing:
            return
        self._set_busy(True)
        self._event(add_note, "Compacting context…")
        try:
            # compact_now emits the result note itself (success / failure /
            # nothing-to-compact) through on_note, so the UI only displays strings.
            await self.session.compact_now()
        except asyncio.CancelledError:
            # History is replaced only after a successful summary, so a
            # cancelled compaction leaves the conversation untouched.
            self._event(add_note, "Compaction cancelled")
            raise
        except Exception as exc:  # noqa: BLE001 - report in the transcript
            self._event(
                add_note,
                f"Context compaction failed: {type(exc).__name__}: {exc}",
            )
        finally:
            self._set_busy(False)
            self._refresh()

    async def new_chat(self) -> None:
        if self._busy or self._closing:
            return
        if self._settings_open:
            self.close_settings()
        workspace = self.session.view().workspace
        await self._replace_session(workspace, reset_ui=True)
        self._conversation_title = None
        self._refresh()
        await self._focus_composer()

    async def pick_workspace(self) -> None:
        if self._busy or self._closing or self._picker is None:
            return
        try:
            path = await self._picker.get_directory_path(
                dialog_title="Choose a workspace",
                initial_directory=str(self.session.view().workspace),
            )
        except Exception as exc:  # noqa: BLE001 - platform picker failures
            self._event(
                add_note, f"Workspace picker failed: {type(exc).__name__}: {exc}"
            )
            return
        if not path:
            return
        workspace = Path(path).expanduser()
        if not workspace.is_dir():
            self._event(add_note, f"Not a directory: {workspace}")
            return
        await self._replace_session(workspace, reset_ui=True)
        self._conversation_title = None
        self.desktop_config = replace(
            self.desktop_config,
            workspace=str(workspace),
        )
        save_desktop_config(self.desktop_path, self.desktop_config)
        if self._set_desktop is not None:
            self._set_desktop(self.desktop_config)
        self._refresh()

    async def _replace_session(
        self, workspace: Path, *, reset_ui: bool
    ) -> None:
        if self._busy or self._closing:
            return
        self._set_busy(True)
        try:
            reasoning_effort = self.session.view().reasoning_effort
            new_session = create_on_session(
                self.core_config,
                workspace,
                reasoning_effort=reasoning_effort,
            )
            new_session.bind_ui_bridge_callbacks(self._make_bridge())
            await new_session.start()

            old_session = self.session
            self.session = new_session
            await old_session.stop()

            if reset_ui and self._set_transcript is not None:
                self._set_transcript(lambda _t: Transcript([]))
            self._refresh()
        except Exception as exc:  # noqa: BLE001 - keep the old session usable
            self._event(
                add_note,
                f"Could not switch session: {type(exc).__name__}: {exc}",
            )
        finally:
            self._set_busy(False)

    def set_agent(self, name: str) -> None:
        if self._busy or self._closing:
            return
        view = self.session.view()
        if name not in view.agent_names:
            return
        self.session.switch_agent(name)
        self._refresh()

    def set_reasoning_effort(self, effort: str) -> None:
        if self._busy or self._closing:
            return
        try:
            self.session.set_reasoning_effort(effort)
        except ValueError:
            return
        self._refresh()

    def open_settings(self) -> None:
        if self._closing or self._busy:
            return
        self._settings_open = True
        self._push(
            settings_open=True,
            shell_backend=self.session.view().shell_backend,
        )

    def close_settings(self) -> None:
        if not self._settings_open:
            return
        self._settings_open = False
        self._push(settings_open=False)
        if not self.configured:
            return
        self.page.run_task(self._focus_composer)

    def fill_composer(self, prompt: str) -> None:
        if self._settings_open:
            self.close_settings()
        # Remount the input with the prompt as its seed; autofocus focuses it.
        self._seed_composer(prompt)

    def _seed_composer(self, text: str) -> None:
        if self._set_seed is not None:
            self._set_seed(lambda s: (s[0] + 1, text))

    # -- approval dialog (page-level overlay, stays imperative) ----------

    async def confirm_tool(self, name: str, args: dict[str, object]) -> bool:
        """Ask the user to approve a mutating tool call."""
        palette = self._palette()
        loop = asyncio.get_running_loop()
        decision: asyncio.Future[bool] = loop.create_future()

        closed = False

        def close_dialog() -> None:
            nonlocal closed
            if not closed:
                closed = True
                self.page.pop_dialog()

        def resolve(allowed: bool) -> None:
            if decision.done():
                return
            decision.set_result(allowed)
            close_dialog()

        dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text("Allow this action?", color=palette.text),
            content=ft.Container(
                width=520,
                height=300,
                content=ft.Column(
                    [
                        ft.Text(
                            f"On Harness wants to run {name}.",
                            size=13,
                            color=palette.text_secondary,
                        ),
                        ft.Container(
                            content=ft.Text(
                                format_tool_args(args),
                                size=11,
                                color=palette.text_secondary,
                                font_family="monospace",
                                selectable=True,
                            ),
                            bgcolor=palette.code_bg,
                            border_radius=10,
                            padding=ft.Padding.all(12),
                        ),
                    ],
                    spacing=12,
                    tight=True,
                    scroll=ft.ScrollMode.AUTO,
                ),
            ),
            actions=[
                ft.TextButton("Deny", on_click=lambda _e: resolve(False)),
                ft.FilledButton(
                    "Allow",
                    bgcolor=palette.accent,
                    color=palette.accent_text,
                    on_click=lambda _e: resolve(True),
                ),
            ],
            actions_alignment=ft.MainAxisAlignment.END,
            on_dismiss=lambda _e: resolve(False),
        )
        self.page.show_dialog(dialog)
        try:
            return await decision
        finally:
            # Stop (or a shutdown) cancels this await. Without closing here the
            # modal dialog would stay on screen and block the whole window.
            close_dialog()

    # -- settings callbacks ---------------------------------------------

    def save_appearance(self, desktop: DesktopConfig) -> None:
        self.desktop_config = desktop
        save_desktop_config(self.desktop_path, desktop)
        if self._set_desktop is not None:
            self._set_desktop(desktop)
        self._apply_theme_properties()
        self.page.update()

    def save_chat_options(self, desktop: DesktopConfig) -> None:
        self.desktop_config = desktop
        save_desktop_config(self.desktop_path, desktop)
        if self._set_desktop is not None:
            self._set_desktop(desktop)

    def _apply_core(self, core: CoreConfig) -> None:
        """Persist one core config and hand the same snapshot to the session."""
        save_core_config(self.core_path, core)
        self.session.apply_config(core)
        self.core_config = core
        if self._set_core is not None:
            self._set_core(core)

    def save_context(self, core: CoreConfig) -> None:
        self._apply_core(core)
        self._refresh()

    def save_connection(self, core: CoreConfig) -> None:
        self._apply_core(core)
        self._refresh()

    def save_shell(self, core: CoreConfig) -> str:
        """Persist sandbox mode, apply it to the live session, return the backend."""
        self._apply_core(core)
        self._refresh()
        return self.session.view().shell_backend

    # -- state -----------------------------------------------------------

    def _launch(self, handler: Callable[[], Awaitable[None]]) -> None:
        if self._busy or self._closing or self._current_task is not None:
            return
        task = self.page.run_task(handler)
        self._current_task = task

        def clear(done: Future[None]) -> None:
            if self._current_task is done:
                self._current_task = None

        task.add_done_callback(clear)

    def _cancel_current(self) -> None:
        task = self._current_task
        if task is not None and not task.done():
            task.cancel()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._push(busy=busy)

    async def _focus_composer(self) -> None:
        """Best-effort focus; the client may already be gone."""
        if self._closing or self.composer_input is None:
            return
        try:
            await self.composer_input.focus()
        except Exception:  # noqa: BLE001 - focus is best-effort
            pass

    # -- shutdown --------------------------------------------------------

    def quit(self) -> None:
        if self._closing:
            return
        self._closing = True
        self.page.run_task(self._shutdown)

    def _on_window_event(self, event: ft.WindowEvent) -> None:
        if event.type != ft.WindowEventType.CLOSE or self._closing:
            return
        self._closing = True
        self.page.run_task(self._shutdown)

    async def _shutdown(self) -> None:
        task = self._current_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:  # noqa: BLE001 - cancellation is expected
                pass
        try:
            await self.session.stop()
        finally:
            try:
                await self.page.window.destroy()
            except Exception:  # noqa: BLE001 - the client may already be gone
                pass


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

    settings_open = ui.settings_open
    if settings_open:
        content = SettingsView(
            palette,
            core=core,
            desktop=desktop,
            configured=ui.configured,
            shell_backend=ui.shell_backend,
            on_appearance=host.save_appearance,
            on_chat_options=host.save_chat_options,
            on_save_context=host.save_context,
            on_save_connection=host.save_connection,
            on_save_shell=host.save_shell,
        )
        title, subtitle = "Settings", "Appearance and connection"
    else:
        content = TranscriptView(
            transcript.items,
            palette,
            markdown=desktop.markdown,
            preview_chars=desktop.tool_result_preview_chars,
            model_name=ui.model_name,
            workspace_name=ui.workspace_name,
            on_prompt=host.fill_composer,
        )
        title, subtitle = ui.title, ui.workspace_name

    # STRETCH on every column in the chain: without it a Column sizes to
    # its widest child and left-aligns, which pins the 680px reading column
    # to the sidebar edge instead of centering it in the main area.
    # Explicit list[ft.Control]: list is invariant, so an inferred
    # list[Container | Column] would not match the controls parameter.
    main_controls: list[ft.Control] = [
        TopBarView(
            palette,
            title=title,
            subtitle=subtitle,
            model=ui.model_name,
            settings_open=settings_open,
            on_back=host.close_settings,
            on_connection=host.open_settings,
            on_compact=lambda: launch(host.compact_current),
            on_workspace=pick_workspace,
            on_settings=host.open_settings,
            on_quit=host.quit,
        ),
        ft.Container(content=content, expand=True),
        # Hidden, not unmounted: the composer draft survives a trip through
        # settings.
        ft.Container(
            content=ComposerView(
                palette,
                busy=ui.busy,
                configured=ui.configured,
                agent_names=ui.agent_names,
                agent_name=ui.agent_name,
                effort=ui.effort,
                model=ui.model_name,
                seed_nonce=seed[0],
                seed_text=seed[1],
                on_send=lambda: launch(host.send_current),
                on_stop=host._cancel_current,
                on_agent=host.set_agent,
                on_effort=host.set_reasoning_effort,
                on_model=host.open_settings,
                register_input=register_input,
            ),
            visible=not settings_open,
        ),
    ]
    root_controls: list[ft.Control] = [
        SidebarView(
            palette,
            workspace_name=ui.workspace_name,
            workspace_path=ui.workspace_path,
            usage=ui.usage,
            busy=ui.busy,
            settings_selected=settings_open,
            on_new_chat=new_chat,
            on_workspace=pick_workspace,
            on_compact=lambda: launch(host.compact_current),
            on_settings=host.open_settings,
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
        session = create_on_session(core_config, workspace)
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

"""DesktopHost: the imperative lifecycle owner (the desktop controller).

One page owns one SessionRuntime. The host owns session creation/replacement,
config persistence, the approval dialog, the file picker, and window events --
page-level services orthogonal to the render tree, so they stay imperative.

All view refreshes flow through here: ``_push``/``_refresh`` call ``set_ui`` and
``_event``/``_text`` call ``set_transcript`` (via TranscriptStream). The setters
are registered once by ``App`` after the first render; UIBridge events from the
core flow through the host into state. Nothing calls ``page.update`` on tree
controls.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path

import flet as ft
from flet.controls.page import TaskFuture

from on_core.callbacks import UIBridge
from on_core.config import CoreConfig, save_core_config
from on_core.session import (
    ContextLimitReached,
    SessionRuntime,
    create_on_session,
)

from .config import DesktopConfig, save_desktop_config
from .formatting import format_tool_args, format_workspace
from .state.transcript import (
    Transcript,
    TranscriptStream,
    add_note,
    add_tool,
    add_user,
    end_turn,
    set_tool_result,
)
from .state.ui_state import UiState
from .ui.theme import (
    Palette,
    normalize_accent,
    normalize_appearance,
    resolve_palette,
)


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

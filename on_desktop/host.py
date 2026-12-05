"""DesktopHost: the imperative lifecycle owner (the desktop controller).

One page owns several Sessions (one active at a time). The host owns creation,
switching, closing,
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
import os
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from pathlib import Path

import flet as ft
from flet.controls.page import KeyboardEvent, TaskFuture

from on_core.callbacks import UIBridge
from on_core.config import CoreConfig, save_core_config, user_skills_dir
from on_core.session import (
    ContextLimitReached,
    Session,
    create_session,
)

from .config import DesktopConfig, save_desktop_config
from .formatting import format_workspace
from .state.transcript import (
    Transcript,
    TranscriptStream,
    add_note,
    add_tool,
    add_user,
    end_turn,
    set_tool_result,
)
from .state.ui_state import (
    ActivitySnapshot,
    Page,
    SessionTab,
    Suggestion,
    Suggestions,
    UiState,
)
from .ui.approval import approval_content, approval_title
from .ui.theme import (
    SIDEBAR_WIDTH,
    Palette,
    content_width_for,
    normalize_accent,
    normalize_appearance,
    resolve_palette,
)


def _open_directory(path: Path) -> None:
    """Open ``path`` in the platform's file manager."""
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined] - Windows only
        return
    command = ["open" if sys.platform == "darwin" else "xdg-open", str(path)]
    subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


@dataclass
class _SessionEntry:
    """One open conversation: its core Session and frontend run state."""

    session: Session
    transcript: Transcript
    stream: TranscriptStream | None = None
    title: str | None = None
    busy: bool = False
    unseen: bool = False
    last_active_at: float = 0.0
    task: TaskFuture | None = None
    activity_started: float | None = None
    activity_last_seconds: int | None = None
    activity_phase: str = "Thinking"
    activity_waiting: bool = False
    activity_agents: set[str] = field(default_factory=set)
    activity_tool_calls: int = 0
    activity_agent_calls: int = 0
    activity_model_calls: int = 0


class DesktopHost:
    """Imperative lifecycle owner; one page owns several conversations."""

    def __init__(
        self,
        page: ft.Page,
        session: Session,
        core_config: CoreConfig,
        desktop_config: DesktopConfig,
        core_path: Path,
        desktop_path: Path,
    ) -> None:
        self.page = page
        self._entries: dict[str, _SessionEntry] = {}
        self._active_id = ""
        self._register_entry(session)
        self.core_config = core_config
        self.desktop_config = desktop_config
        self.core_path = core_path
        self.desktop_path = desktop_path
        self.composer_input: ft.TextField | None = None

        self._closing = False
        self._page: Page = "chat"
        self._activity_ticker: TaskFuture | None = None
        self._picker: ft.FilePicker | None = None

        # Setters registered by App once, after the first render.
        self._set_ui: Callable | None = None
        self._set_transcript: Callable | None = None
        self._set_desktop: Callable | None = None
        self._set_core: Callable | None = None
        self._set_seed: Callable | None = None
        self._set_brightness: Callable | None = None
        self._suggestions: Suggestions | None = None
        self._composer_text = ""
        self._dropdown: ft.Control | None = None
        self._highlight = 0

        self.snapshot = self._snapshot()

    @property
    def active(self) -> _SessionEntry:
        return self._entries[self._active_id]

    @property
    def session(self) -> Session:
        return self.active.session

    def _register_entry(self, session: Session) -> _SessionEntry:
        entry = _SessionEntry(
            session=session,
            transcript=Transcript([]),
            last_active_at=time.time(),
        )
        entry.stream = TranscriptStream(
            lambda mutator: self._apply_transcript(entry, mutator)
        )
        self._entries[session.session_id] = entry
        if not self._active_id:
            self._active_id = session.session_id
        return entry

    def _apply_transcript(
        self,
        entry: _SessionEntry,
        mutator: Callable[[Transcript], Transcript],
    ) -> None:
        entry.transcript = mutator(entry.transcript)
        if (
            entry.session.session_id == self._active_id
            and self._set_transcript is not None
        ):
            self._set_transcript(lambda _t: entry.transcript)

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
        entry = self.active
        view = entry.session.snapshot()
        workspace = view.workspace
        tabs: list[SessionTab] = []
        for item in self._entries.values():
            item_view = item.session.snapshot()
            item_workspace = item_view.workspace
            tabs.append(
                SessionTab(
                    id=item.session.session_id,
                    title=item.title or "New conversation",
                    workspace_name=item_workspace.name or str(item_workspace),
                    workspace_path=format_workspace(item_workspace),
                    active=item is entry,
                    busy=item.busy,
                    unseen=item.unseen,
                    last_active_at=item.last_active_at,
                )
            )
        return UiState(
            busy=entry.busy,
            page=self._page,
            configured=self.configured,
            viewport_width=float(getattr(self.page, "width", 0) or 0),
            viewport_height=float(getattr(self.page, "height", 0) or 0),
            workspace_name=workspace.name or str(workspace),
            workspace_path=format_workspace(workspace),
            model_name=view.model_name,
            agent_names=view.agent_names,
            agent_name=view.agent_name,
            effort=view.reasoning_effort,
            web_search_enabled=view.web_search_enabled,
            # Hide usage until the conversation starts: before the first message
            # there is no real usage, only the system-prompt estimate, which would
            # otherwise show a token count before the user has said anything.
            usage=(
                entry.session.context_usage()
                if entry.title is not None
                else None
            ),
            activity=self._activity_snapshot(entry),
            title=entry.title or "New conversation",
            sessions=tuple(tabs),
            shell_backend=view.shell_backend,
            skills=entry.session.skills(),
            user_skills_path=format_workspace(user_skills_dir()),
            config_dir=format_workspace(self.core_path.parent),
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
        self._set_transcript(lambda _t: self.active.transcript)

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

    def _activity_snapshot(self, entry: _SessionEntry) -> ActivitySnapshot:
        if entry.activity_started is None:
            return ActivitySnapshot(
                elapsed_seconds=entry.activity_last_seconds,
                tool_calls=entry.activity_tool_calls,
                agent_calls=entry.activity_agent_calls,
                model_calls=entry.activity_model_calls,
            )
        elapsed = max(0, int(time.monotonic() - entry.activity_started))
        return ActivitySnapshot(
            active=True,
            elapsed_seconds=elapsed,
            phase=entry.activity_phase,
            waiting=entry.activity_waiting,
            agents_running=len(entry.activity_agents),
            tool_calls=entry.activity_tool_calls,
            agent_calls=entry.activity_agent_calls,
            model_calls=entry.activity_model_calls,
        )

    def _update_activity(
        self,
        entry: _SessionEntry,
        *,
        phase: str | None = None,
        waiting: bool | None = None,
    ) -> None:
        if entry.activity_started is None:
            return
        if phase is not None:
            entry.activity_phase = phase
        if waiting is not None:
            entry.activity_waiting = waiting
        if entry.session.session_id == self._active_id:
            self._push(activity=self._activity_snapshot(entry))

    def _text(self, entry: _SessionEntry, kind: str, delta: str) -> None:
        stream = entry.stream
        if stream is not None:
            stream.emit_text(kind, delta)

    def _event(
        self, entry: _SessionEntry, fn: Callable[..., Transcript], *args: object
    ) -> None:
        stream = entry.stream
        if stream is not None:
            stream.emit_event(fn, *args)

    def _make_bridge(self, entry: _SessionEntry) -> UIBridge:
        return UIBridge(
            on_content=lambda text: self._text(entry, "answer", text),
            on_thinking=(
                lambda text: self._text(entry, "thinking", text)
                if self.desktop_config.show_thinking
                else None
            ),
            on_tool=lambda name, args, call_id: self._on_tool(
                entry, name, args, call_id
            ),
            on_confirm=lambda name, args: self.confirm_tool(entry, name, args),
            on_tool_result=lambda name, output, call_id: self._on_tool_result(
                entry, name, output, call_id
            ),
            on_note=lambda text: self._event(entry, add_note, text),
            on_usage=lambda: self._on_usage(entry),
        )

    def _on_usage(self, entry: _SessionEntry) -> None:
        if entry.activity_started is not None:
            entry.activity_model_calls += 1
        if entry.session.session_id == self._active_id:
            self._push(
                usage=entry.session.context_usage(),
                activity=self._activity_snapshot(entry),
            )

    async def _on_tool(
        self,
        entry: _SessionEntry,
        name: str,
        args: dict[str, object],
        tool_call_id: str | None,
    ) -> None:
        self._event(entry, add_tool, name, args, tool_call_id or "")
        if entry.activity_started is not None:
            entry.activity_tool_calls += 1
            if name == "subagent":
                entry.activity_agent_calls += 1
                entry.activity_agents.add(tool_call_id or name)
        self._update_activity(
            entry,
            phase="Running agents" if name == "subagent" else "Running tools",
            waiting=False,
        )

    def _on_tool_result(
        self,
        entry: _SessionEntry,
        name: str,
        output: str,
        tool_call_id: str | None,
    ) -> None:
        self._event(
            entry,
            set_tool_result,
            tool_call_id or "",
            name,
            output,
        )
        if name == "subagent":
            entry.activity_agents.discard(tool_call_id or name)
        remaining = len(entry.activity_agents)
        self._update_activity(
            entry,
            phase=(
                f"{remaining} agent{'s' if remaining != 1 else ''} running"
                if remaining
                else "Thinking"
            ),
            waiting=False,
        )

    # -- lifecycle -------------------------------------------------------

    async def mount(self) -> None:
        """Configure the page, bind the bridge, and start the session."""
        self._configure_page()
        # Page-level key events drive the autocomplete highlight (Arrow Up/Down).
        self.page.on_keyboard_event = self._on_keyboard
        # Deliver window props with an imperative-mode page patch, exactly
        # like the old page.add() flow did. Once page.render() switches the
        # session into components mode, window patches no longer reach the
        # client, so this must happen before render.
        self.page.update()
        self.session.bind_ui_bridge(self._make_bridge(self.active))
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
        self.page.on_resize = self._on_resize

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

    def _on_resize(self, event: ft.PageResizeEvent) -> None:
        """Keep the resolved content width in sync with the window size."""
        self._push(
            viewport_width=event.width,
            viewport_height=event.height,
        )

    # -- actions ---------------------------------------------------------

    async def send_current(self) -> None:
        entry = self.active
        if entry.busy or self._closing:
            return
        # Autocomplete open: Enter completes the highlighted item instead of
        # sending; the next Enter then sends the completed input.
        if self._suggestions is not None and self._suggestions.items:
            self.pick_suggestion(
                self._suggestions.items[self._highlight].value
            )
            return
        if self._page != "chat":
            self.close_page()
        field = self.composer_input
        text = ((field.value if field is not None else "") or "").strip()
        if not text:
            return
        if not self.configured:
            self.open_settings()
            return

        session = entry.session
        self._seed_composer("")
        self._set_busy(entry, True)
        self._event(entry, add_user, text)
        if entry.title is None:
            entry.title = text.replace("\n", " ")[:52]
        self._refresh()
        try:
            await session.submit(text)
        except ContextLimitReached as exc:
            self._event(entry, add_note, f"Context limit reached: {exc}")
        except asyncio.CancelledError:
            self._event(entry, add_note, "Task cancelled")
            raise
        except Exception as exc:  # noqa: BLE001 - keep the turn loop alive
            self._event(entry, add_note, f"{type(exc).__name__}: {exc}")
        finally:
            self._event(entry, end_turn)
            self._set_busy(entry, False)
            self._refresh()
            if entry.session.session_id == self._active_id:
                await self._focus_composer()

    async def compact_current(self) -> None:
        entry = self.active
        if entry.busy or self._closing:
            return
        session = entry.session
        self._set_busy(entry, True, phase="Compacting context")
        self._event(entry, add_note, "Compacting context…")
        try:
            # compact emits the result note itself (success / failure /
            # nothing-to-compact) through on_note, so the UI only displays strings.
            await session.compact()
        except asyncio.CancelledError:
            # History is replaced only after a successful summary, so a
            # cancelled compaction leaves the conversation untouched.
            self._event(entry, add_note, "Compaction cancelled")
            raise
        except Exception as exc:  # noqa: BLE001 - report in the transcript
            self._event(
                entry,
                add_note,
                f"Context compaction failed: {type(exc).__name__}: {exc}",
            )
        finally:
            self._set_busy(entry, False)
            self._refresh()

    async def new_chat(self) -> None:
        if self._closing:
            return
        if self._page != "chat":
            self.close_page()
        await self._open_session(self.active.session.snapshot().workspace)

    async def pick_workspace(self) -> None:
        if self._closing or self._picker is None:
            return
        entry = self.active
        try:
            path = await self._picker.get_directory_path(
                dialog_title="Choose a workspace",
                initial_directory=str(entry.session.snapshot().workspace),
            )
        except Exception as exc:  # noqa: BLE001 - platform picker failures
            self._event(
                entry,
                add_note,
                f"Workspace picker failed: {type(exc).__name__}: {exc}",
            )
            return
        if not path:
            return
        workspace = Path(path).expanduser()
        if not workspace.is_dir():
            self._event(entry, add_note, f"Not a directory: {workspace}")
            return
        await self._open_session(workspace)
        self.desktop_config = replace(
            self.desktop_config,
            workspace=str(workspace),
        )
        save_desktop_config(self.desktop_path, self.desktop_config)
        if self._set_desktop is not None:
            self._set_desktop(self.desktop_config)
        self._refresh()

    async def _open_session(self, workspace: Path) -> None:
        """Create, bind, start, and activate a conversation in ``workspace``."""
        if self._closing:
            return
        reasoning_effort = self.active.session.snapshot().reasoning_effort
        try:
            session = create_session(
                self.core_config,
                workspace,
                reasoning_effort=reasoning_effort,
            )
            entry = self._register_entry(session)
            self._active_id = session.session_id
            session.bind_ui_bridge(self._make_bridge(entry))
            await session.start()
            if self._set_transcript is not None:
                self._set_transcript(lambda _t: entry.transcript)
            self._page = "chat"
            self._seed_composer("")
            self._refresh()
        except Exception as exc:  # noqa: BLE001 - keep existing sessions usable
            self._event(
                self.active,
                add_note,
                f"Could not open session: {type(exc).__name__}: {exc}",
            )
        finally:
            self._refresh()
            await self._focus_composer()

    def switch_session(self, session_id: str) -> None:
        """Activate an existing conversation; running turns keep going."""
        if self._closing:
            return
        entry = self._entries.get(session_id)
        if entry is None or session_id == self._active_id:
            return
        entry.unseen = False
        entry.last_active_at = time.time()
        self._active_id = session_id
        self._page = "chat"
        self._suggestions = None
        self._seed_composer("")
        if self._set_transcript is not None:
            self._set_transcript(lambda _t: entry.transcript)
        self._refresh()
        self.page.run_task(self._focus_composer)

    def request_close_session(self, session_id: str) -> None:
        if self._closing:
            return
        self.page.run_task(self._close_session, session_id)

    async def _close_session(self, session_id: str) -> None:
        entry = self._entries.get(session_id)
        if entry is None:
            return
        task = entry.task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:  # noqa: BLE001 - cancellation is expected
                pass
        workspace = entry.session.snapshot().workspace
        was_active = session_id == self._active_id
        # Keep one conversation alive: open its replacement before dropping the
        # last entry, so host state always has an active session.
        if was_active and len(self._entries) == 1:
            await self._open_session(workspace)
        del self._entries[session_id]
        await entry.session.close()
        if was_active and self._entries:
            self._active_id = next(reversed(self._entries))
            target = self.active
            if self._set_transcript is not None:
                self._set_transcript(lambda _t: target.transcript)
            self._seed_composer("")
        self._refresh()

    def set_agent(self, name: str) -> None:
        if self.active.busy or self._closing:
            return
        view = self.session.snapshot()
        if name not in view.agent_names:
            return
        self.session.switch_agent(name)
        self._refresh()

    def set_reasoning_effort(self, effort: str) -> None:
        if self.active.busy or self._closing:
            return
        try:
            self.session.set_reasoning_effort(effort)
        except ValueError:
            return
        self._refresh()

    def set_web_search(self, enabled: bool) -> None:
        if self.active.busy or self._closing:
            return
        try:
            self.session.set_web_search_enabled(bool(enabled))
        except ValueError:
            return
        self._refresh()

    def open_settings(self) -> None:
        if self._closing or any(entry.busy for entry in self._entries.values()):
            return
        self._page = "settings"
        self._push(
            page="settings",
            shell_backend=self.session.snapshot().shell_backend,
        )

    def close_page(self) -> None:
        if self._page == "chat":
            return
        self._page = "chat"
        self._push(page="chat")
        if not self.configured:
            return
        self.page.run_task(self._focus_composer)

    def fill_composer(self, prompt: str) -> None:
        if self._page != "chat":
            self.close_page()
        # Remount the input with the prompt as its seed; autofocus focuses it.
        self._seed_composer(prompt)

    def insert_mention(self) -> None:
        """Append @ and open the file completion list from the mention button."""
        if self._closing or self.active.busy or not self.configured:
            return
        text = self._composer_text
        mention = f"{text} @" if text and not text[-1].isspace() else f"{text}@"
        # fill_composer remounts the input with the caret at the end, then the
        # normal completion path lists workspace files for the trailing "@".
        self.fill_composer(mention)
        self.on_composer_change(mention)

    def on_composer_change(self, text: str) -> None:
        """Detect a trailing /command or @file token and push autocomplete.

        Reads the live text only; the input stays uncontrolled (value prop is
        the seed), so IME composition is never disturbed. Suggestions render as
        a separate list, not by patching the field.
        """
        self._composer_text = text
        self._suggestions = self._compute_suggestions(text)
        self._highlight = 0
        self._render_dropdown()

    def _compute_suggestions(self, text: str) -> Suggestions | None:
        if not text or text[-1].isspace():
            return None
        token = text.rsplit(maxsplit=1)[-1]
        if token.startswith("/") and text.strip() == token:
            # Commands complete one path segment at a time. Selecting a group
            # inserts its trailing slash and reopens this menu for its children.
            infos = self.session.commands()
            *parents, query = token[1:].split("/")
            for parent in parents:
                group = next(
                    (
                        info
                        for info in infos
                        if info.name == parent and not info.executable
                    ),
                    None,
                )
                if group is None:
                    return None
                infos = group.children
            needle = query.lower()
            items = [
                Suggestion(
                    f"/{info.path}{'' if info.executable else '/'}  ·  "
                    f"{info.summary}",
                    info.path,
                    info.executable,
                )
                for info in infos
                if needle in info.name.lower()
                and (info.executable or info.children)
            ]
            return Suggestions("command", token, tuple(items)) if items else None
        if token.startswith("@"):
            items = tuple(
                Suggestion(path, path)
                for path in self.session.suggest_files(token[1:])
            )[:8]
            return Suggestions("file", token, items) if items else None
        return None

    def pick_suggestion(self, value: str) -> None:
        """Complete a leaf, or enter a command group and show its children."""
        if self.active.busy or self._closing or self._suggestions is None:
            return
        suggestions = self._suggestions
        item = next((item for item in suggestions.items if item.value == value), None)
        if item is None:
            return
        current = self._composer_text
        token = suggestions.token
        head = (
            current[: len(current) - len(token)]
            if current.endswith(token)
            else current
        )
        if suggestions.mode == "command":
            completed = f"{head}/{item.value}"
            if not item.executable:
                completed += "/"
        else:
            completed = f"{head}@{item.value} "
        self._suggestions = None
        self._render_dropdown()
        self.fill_composer(completed)
        if suggestions.mode == "command" and not item.executable:
            self.on_composer_change(completed)

    def _on_keyboard(self, e: KeyboardEvent) -> None:
        """Global shortcuts plus autocomplete highlight movement."""
        command = getattr(e, "meta", False) or getattr(e, "ctrl", False)
        if command and e.key.lower() == "n":
            self.page.run_task(self.new_chat)
            return
        if command and e.key.lower() == "o":
            self.page.run_task(self.pick_workspace)
            return
        if command and e.key.isdigit() and e.key != "0":
            ids = list(self._entries)
            index = int(e.key) - 1
            if 0 <= index < len(ids):
                self.switch_session(ids[index])
            return
        if self._suggestions is None or not self._suggestions.items:
            return
        key = e.key.lower().replace(" ", "")
        count = len(self._suggestions.items)
        if key in ("arrowdown", "down"):
            self._highlight = (self._highlight + 1) % count
        elif key in ("arrowup", "up"):
            self._highlight = (self._highlight - 1) % count
        else:
            return
        self._render_dropdown()

    def _render_dropdown(self) -> None:
        """Show/hide the autocomplete as a page overlay, imperatively.

        The dropdown lives in ``page.overlay``, NOT in the composer's render
        tree, so showing it never re-renders (and thus never remounts or resets)
        the IME-sensitive TextField. Only page-level overlay + update here.
        """
        overlay = self.page.overlay
        if self._dropdown is not None:
            if self._dropdown in overlay:
                overlay.remove(self._dropdown)
            self._dropdown = None
        suggestions = self._suggestions
        if suggestions is not None and suggestions.items:
            palette = self._palette()
            # Sit exactly above the composer's reading column. The composer
            # grows upward with the input, so the dropdown rises with it.
            page_width = float(getattr(self.page, "width", 0) or 0)
            if page_width > SIDEBAR_WIDTH:
                main_width = page_width - SIDEBAR_WIDTH
                column = content_width_for(page_width)
                side = max(24.0, (main_width - column) / 2)
                left, right = SIDEBAR_WIDTH + side, side
            else:
                left, right = SIDEBAR_WIDTH + 24, 24
            lines = min(8, max(1, self._composer_text.count("\n") + 1))
            bottom = 110 + (lines - 1) * 21
            rows = [
                ft.Container(
                    content=ft.Text(item.label, size=12, color=palette.text),
                    padding=ft.Padding.symmetric(horizontal=10, vertical=6),
                    border_radius=6,
                    ink=True,
                    bgcolor=(
                        palette.code_bg if index == self._highlight else None
                    ),
                    on_click=lambda _e, v=item.value: self.pick_suggestion(v),
                )
                for index, item in enumerate(suggestions.items)
            ]
            self._dropdown = ft.Container(
                content=ft.Column(
                    rows,
                    spacing=0,
                    tight=True,
                    scroll=ft.ScrollMode.AUTO,
                    # Grow with content, cap so a long list scrolls instead of
                    # overflowing the window.
                    height=min(len(rows) * 30 + 8, 340),
                ),
                left=left,
                right=right,
                bottom=bottom,
                padding=ft.Padding.symmetric(vertical=4),
                bgcolor=palette.surface_raised,
                border=ft.Border.all(1, palette.border),
                border_radius=12,
                shadow=ft.BoxShadow(
                    blur_radius=16,
                    color=palette.shadow,
                    offset=ft.Offset(0, 4),
                ),
            )
            overlay.append(self._dropdown)
        self.page.update()

    def _seed_composer(self, text: str) -> None:
        if self._set_seed is not None:
            self._set_seed(lambda s: (s[0] + 1, text))
        # A programmatic clear/fill remounts the field, so it never fires
        # on_change — dismiss the autocomplete explicitly here (send, fill,
        # pick all route through this).
        self._composer_text = text
        if self._suggestions is not None:
            self._suggestions = None
            self._render_dropdown()

    # -- approval dialog (page-level overlay, stays imperative) ----------

    async def confirm_tool(
        self,
        entry: _SessionEntry,
        name: str,
        args: dict[str, object],
    ) -> bool:
        """Ask the user to approve a mutating tool call."""
        previous_phase = entry.activity_phase
        self._update_activity(
            entry,
            phase=f"{name} requires confirmation",
            waiting=True,
        )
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

        view = entry.session.snapshot()
        dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text(
                approval_title(name),
                color=palette.text,
                size=18,
                weight=ft.FontWeight.W_600,
            ),
            content=approval_content(
                palette,
                name,
                args,
                view.workspace,
                view.shell_backend,
            ),
            actions=[
                ft.TextButton("Deny", on_click=lambda _e: resolve(False)),
                ft.FilledButton(
                    "Allow once",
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
            self._update_activity(
                entry,
                phase=previous_phase,
                waiting=False,
            )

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
        """Persist one core config and apply it to every open conversation."""
        save_core_config(self.core_path, core)
        for entry in self._entries.values():
            entry.session.apply_config(core)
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
        return self.session.snapshot().shell_backend

    def open_config_folder(self) -> None:
        """Open the folder holding config.json and desktop.json."""
        folder = self.core_path.parent
        # The files appear only after the first save; opening the folder should
        # still work before that.
        folder.mkdir(parents=True, exist_ok=True)
        _open_directory(folder)

    # -- state -----------------------------------------------------------

    def _launch(self, handler: Callable[[], Awaitable[None]]) -> None:
        entry = self.active
        if self._closing or entry.busy or entry.task is not None:
            return
        task = self.page.run_task(handler)
        entry.task = task

        def clear(done: Future[None]) -> None:
            if entry.task is done:
                entry.task = None

        task.add_done_callback(clear)

    def _cancel_current(self) -> None:
        task = self.active.task
        if task is not None and not task.done():
            task.cancel()

    def _set_busy(
        self,
        entry: _SessionEntry,
        busy: bool,
        *,
        phase: str = "Thinking",
    ) -> None:
        entry.busy = busy
        entry.last_active_at = time.time()
        if busy:
            entry.unseen = False
            entry.activity_started = time.monotonic()
            entry.activity_phase = phase
            entry.activity_waiting = False
            entry.activity_agents.clear()
            entry.activity_tool_calls = 0
            entry.activity_agent_calls = 0
            entry.activity_model_calls = 0
            self._start_activity_ticker()
        else:
            if entry.activity_started is not None:
                entry.activity_last_seconds = max(
                    0, int(time.monotonic() - entry.activity_started)
                )
            entry.activity_started = None
            entry.activity_waiting = False
            # A turn finishing in the background is the signal the row needs.
            if entry.session.session_id != self._active_id:
                entry.unseen = True
            if not any(item.busy for item in self._entries.values()):
                self._stop_activity_ticker()
        self._refresh()

    def _start_activity_ticker(self) -> None:
        task = self._activity_ticker
        if task is None or task.done():
            self._activity_ticker = self.page.run_task(self._tick_activity)

    def _stop_activity_ticker(self) -> None:
        task = self._activity_ticker
        self._activity_ticker = None
        if task is not None and not task.done():
            task.cancel()

    async def _tick_activity(self) -> None:
        while not self._closing and any(
            entry.busy for entry in self._entries.values()
        ):
            await asyncio.sleep(1)
            if self._closing:
                return
            entry = self.active
            if entry.busy:
                self._push(activity=self._activity_snapshot(entry))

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
        self._stop_activity_ticker()
        for entry in list(self._entries.values()):
            task = entry.task
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:  # noqa: BLE001 - cancellation is expected
                    pass
        try:
            for entry in list(self._entries.values()):
                await entry.session.close()
        finally:
            try:
                await self.page.window.destroy()
            except Exception:  # noqa: BLE001 - the client may already be gone
                pass

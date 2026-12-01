"""Declarative transcript: state model, reducers, and components.

The transcript is passive data (``Transcript``); every UIBridge event is a
pure reducer returning a new transcript with copy-on-write identity, so
unchanged turns keep their object identity and ``ft.memo`` skips them.
Components are pure functions of (state, palette) -- there is no manual
``page.update`` and no ``apply_palette`` registry: a palette change is just
a prop change that re-renders the tree.

Turn-loop rules (mirroring the former imperative ChatView):
  * one assistant block owns a turn's tool loop; intermediate replies fold
    into it as committed segments, tool runs nest inside it in time order;
  * the final answer keeps its own card;
  * streaming text renders as plain Text, finalized answers as Markdown;
  * user messages and notes are turn boundaries.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace

import flet as ft

from .formatting import format_args, format_tool_args, preview
from .theme import Palette

CONTENT_MAX_WIDTH = 680
STREAM_INTERVAL_SECONDS = 0.05

# Transcript rhythm: turns breathe. A tool run lives inside the merged
# assistant block, so it needs no transcript gap of its own.
GAP_TURN = 26


def _icon_for_tool(name: str) -> ft.IconData:
    if name == "shell":
        return ft.Icons.TERMINAL
    if name in ("read", "list"):
        return ft.Icons.DESCRIPTION
    if name in ("glob", "grep"):
        return ft.Icons.SEARCH
    if name in ("write", "edit"):
        return ft.Icons.EDIT_NOTE
    if name == "skill":
        return ft.Icons.AUTO_AWESOME
    if name == "subagent":
        return ft.Icons.ACCOUNT_TREE
    return ft.Icons.BUILD


def _markdown_control(text: str, palette: Palette) -> ft.Markdown:
    """Render one answer body as themed Markdown."""
    style = ft.MarkdownStyleSheet(
        p_text_style=ft.TextStyle(
            color=palette.text,
            size=14,
            height=1.55,
        ),
        h1_text_style=ft.TextStyle(
            color=palette.text,
            size=24,
            weight=ft.FontWeight.W_700,
        ),
        h2_text_style=ft.TextStyle(
            color=palette.text,
            size=19,
            weight=ft.FontWeight.W_600,
        ),
        h3_text_style=ft.TextStyle(
            color=palette.text,
            size=16,
            weight=ft.FontWeight.W_600,
        ),
        a_text_style=ft.TextStyle(color=palette.accent),
        code_text_style=ft.TextStyle(
            color=palette.text,
            bgcolor=palette.code_bg,
        ),
        blockquote_text_style=ft.TextStyle(
            color=palette.text_secondary,
            italic=True,
        ),
    )
    return ft.Markdown(
        text,
        selectable=True,
        extension_set=ft.MarkdownExtensionSet.GITHUB_FLAVORED,
        code_theme=(
            ft.MarkdownCodeTheme.ATOM_ONE_DARK
            if palette.is_dark
            else ft.MarkdownCodeTheme.ATOM_ONE_LIGHT
        ),
        auto_follow_links=True,
        soft_line_break=True,
        fit_content=True,
        shrink_wrap=True,
        md_style_sheet=style,
    )


# ---------------------------------------------------------------------------
# State model -- passive data only
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, object]
    output: str | None = None  # None = still running


@dataclass
class ToolGroup:
    calls: list[ToolCall]


@dataclass
class Segment:
    id: int
    thinking: str = ""
    answer: str = ""
    done: bool = False  # finalized -> render Markdown instead of plain Text


@dataclass
class UserItem:
    id: int
    text: str


@dataclass
class NoteItem:
    id: int
    text: str


@dataclass
class AssistantItem:
    id: int
    body: list[Segment | ToolGroup]  # committed, in time order
    live: Segment | None  # streaming reply, always rendered last
    loop: bool = False  # owns this turn's tool loop


Item = UserItem | NoteItem | AssistantItem


@dataclass
class Transcript:
    items: list[Item]
    next_id: int = 1


# ---------------------------------------------------------------------------
# Reducers -- one pure function per UIBridge event. Copy-on-write: untouched
# items keep their identity so ft.memo skips them.
# ---------------------------------------------------------------------------


def _turn_start(items: list[Item]) -> int:
    """Index just past the last user/note boundary (the current turn)."""
    for i in range(len(items) - 1, -1, -1):
        if isinstance(items[i], (UserItem, NoteItem)):
            return i + 1
    return 0


def add_user(t: Transcript, text: str) -> Transcript:
    # No loop state to reset: the boundary IS the user item.
    return replace(
        t, items=[*t.items, UserItem(t.next_id, text)], next_id=t.next_id + 1
    )


def add_note(t: Transcript, text: str) -> Transcript:
    return replace(
        t, items=[*t.items, NoteItem(t.next_id, text)], next_id=t.next_id + 1
    )


def _stream(t: Transcript, kind: str, delta: str) -> Transcript:
    """Append a thinking/answer delta to the open reply, or open a new one."""
    if not delta:
        return t
    last = t.items[-1] if t.items else None
    if isinstance(last, AssistantItem) and last.live is not None:
        seg = replace(last.live, **{kind: getattr(last.live, kind) + delta})
        return replace(t, items=[*t.items[:-1], replace(last, live=seg)])
    item = AssistantItem(
        t.next_id,
        body=[],
        live=Segment(
            t.next_id + 1,
            thinking=delta if kind == "thinking" else "",
            answer=delta if kind == "answer" else "",
        ),
    )
    return replace(t, items=[*t.items, item], next_id=t.next_id + 2)


def add_thinking(t: Transcript, delta: str) -> Transcript:
    return _stream(t, "thinking", delta)


def add_answer(t: Transcript, delta: str) -> Transcript:
    return _stream(t, "answer", delta)


def _fold(items: list[Item], start: int) -> tuple[list[Item], int | None]:
    """Fold a pending standalone reply into this turn's loop block.

    Returns (items, loop_index). The merge is a list move and dropping the
    folded card is items.pop() -- no control reparenting.
    """
    loop_i: int | None = None
    for i in range(start, len(items)):
        item = items[i]
        if isinstance(item, AssistantItem) and item.loop:
            loop_i = i
            break
    last = items[-1] if items else None
    if isinstance(last, AssistantItem) and not last.loop:
        segs: list[Segment | ToolGroup] = []
        if last.live and (last.live.thinking.strip() or last.live.answer.strip()):
            segs.append(replace(last.live, done=True))
        if loop_i is None:
            # First tool of the turn: this reply's card becomes the block.
            items[-1] = replace(last, body=[*last.body, *segs], live=None, loop=True)
            loop_i = len(items) - 1
        else:
            loop = items[loop_i]
            assert isinstance(loop, AssistantItem)  # loop blocks are assistant items
            items[loop_i] = replace(loop, body=[*loop.body, *segs])
            items.pop()
    return items, loop_i


def add_tool(
    t: Transcript, name: str, args: dict[str, object], call_id: str
) -> Transcript:
    items = list(t.items)
    next_id = t.next_id
    items, loop_i = _fold(items, _turn_start(items))
    if loop_i is None:
        items.append(AssistantItem(next_id, body=[], live=None, loop=True))
        next_id += 1
        loop_i = len(items) - 1
    loop = items[loop_i]
    assert isinstance(loop, AssistantItem)  # loop blocks are assistant items
    call = ToolCall(call_id, name, args)
    body = list(loop.body)
    if body and isinstance(body[-1], ToolGroup):
        body[-1] = replace(body[-1], calls=[*body[-1].calls, call])
    else:
        body.append(ToolGroup([call]))
    items[loop_i] = replace(loop, body=body, live=None)
    return replace(t, items=items, next_id=next_id)


def set_tool_result(
    t: Transcript, call_id: str, name: str, output: str
) -> Transcript:
    items = list(t.items)
    for i in range(len(items) - 1, _turn_start(items) - 1, -1):
        item = items[i]
        if not isinstance(item, AssistantItem):
            continue
        for gi, group in enumerate(item.body):
            if not isinstance(group, ToolGroup):
                continue
            for ci, call in enumerate(group.calls):
                match = call.id == call_id or (
                    not call_id and call.name == name and call.output is None
                )
                if not match:
                    continue
                calls = list(group.calls)
                calls[ci] = replace(call, output=output.rstrip())
                body = list(item.body)
                body[gi] = replace(group, calls=calls)
                items[i] = replace(item, body=body)
                return replace(t, items=items)
    return t


def end_turn(t: Transcript) -> Transcript:
    """Finalize the open reply; an empty card is dropped, not hidden."""
    items = list(t.items)
    last = items[-1] if items else None
    if isinstance(last, AssistantItem) and last.live is not None:
        live = last.live
        if live.thinking.strip() or live.answer.strip():
            items[-1] = replace(
                last, body=[*last.body, replace(live, done=True)], live=None
            )
        elif not last.body:
            items.pop()
        else:
            items[-1] = replace(last, live=None)
    return replace(t, items=items)


# ---------------------------------------------------------------------------
# Throttled bridge -- active state, so a class (CONVENTIONS convention 1)
# ---------------------------------------------------------------------------


class TranscriptStream:
    """Buffers streaming deltas and applies them as one state update per tick.

    Reasoning and answer share one clock: a single flush carries both, so
    neither can starve the other. Structural events flush first so they never
    overtake buffered text.
    """

    def __init__(
        self,
        set_transcript: Callable[[Callable[[Transcript], Transcript]], None],
    ) -> None:
        self._set = set_transcript
        self._pending: list[tuple[str, str]] = []
        self._flusher: asyncio.Task | None = None

    def emit_text(self, kind: str, delta: str) -> None:
        if not delta:
            return
        self._pending.append((kind, delta))
        if self._flusher is None:

            async def later() -> None:
                await asyncio.sleep(STREAM_INTERVAL_SECONDS)
                self._flush()

            self._flusher = asyncio.create_task(later())

    def emit_event(self, fn: Callable[..., Transcript], *args: object) -> None:
        if self._flusher is not None:
            self._flusher.cancel()
            self._flusher = None
        self._flush()
        self._set(lambda t: fn(t, *args))

    def _flush(self) -> None:
        buf = self._pending
        self._pending = []
        self._flusher = None
        if buf:

            def update(t: Transcript) -> Transcript:
                for kind, delta in buf:
                    t = _stream(t, kind, delta)
                return t

            self._set(update)


# ---------------------------------------------------------------------------
# Components -- pure functions of (state, palette)
# ---------------------------------------------------------------------------


@ft.component
def ReasoningPane(text: str, palette: Palette):
    open_, set_open = ft.use_state(False)
    return ft.Column(
        [
            ft.Container(
                content=ft.Row(
                    [
                        ft.Icon(
                            ft.Icons.PSYCHOLOGY,
                            size=14,
                            color=palette.text_tertiary,
                        ),
                        ft.Text(
                            "Reasoning", size=11, color=palette.text_secondary
                        ),
                        ft.Icon(
                            ft.Icons.EXPAND_LESS
                            if open_
                            else ft.Icons.EXPAND_MORE,
                            size=15,
                            color=palette.text_tertiary,
                        ),
                    ],
                    spacing=5,
                    tight=True,
                ),
                on_click=lambda _e: set_open(not open_),
                padding=ft.Padding.symmetric(vertical=2),
                border_radius=6,
            ),
            ft.Text(
                text,
                size=12,
                color=palette.text_secondary,
                italic=True,
                selectable=True,
                visible=open_,
            ),
        ],
        spacing=6,
        tight=True,
    )


@ft.component
def SegmentView(seg: Segment, palette: Palette, markdown: bool):
    controls: list[ft.Control] = []
    if seg.thinking.strip():
        # key is consumed by @ft.component, absent from the typed signature.
        controls.append(ReasoningPane(seg.thinking, palette, key=seg.id))  # pyright: ignore[reportCallIssue]
    if seg.answer.strip():
        # Streaming stays plain Text; only finalized answers pay for Markdown.
        body = (
            _markdown_control(seg.answer, palette)
            if seg.done and markdown
            else ft.Text(seg.answer, size=14, color=palette.text, selectable=True)
        )
        controls.append(body)
    return ft.Column(controls, spacing=6, tight=True)


@ft.component
def ToolCallView(
    call: ToolCall, palette: Palette, preview_chars: int, divided: bool
):
    expanded, set_expanded = ft.use_state(False)
    details: list[ft.Control] = []
    if expanded:
        details.extend(
            [
                ft.Text("Arguments", size=11, color=palette.text_tertiary),
                ft.Container(
                    content=ft.Text(
                        format_tool_args(call.args),
                        size=11,
                        color=palette.text_secondary,
                        font_family="monospace",
                        selectable=True,
                    ),
                    bgcolor=palette.code_bg,
                    border_radius=8,
                    padding=ft.Padding.all(10),
                ),
            ]
        )
        if call.output is not None:
            details.extend(
                [
                    ft.Text("Result", size=11, color=palette.text_tertiary),
                    ft.Container(
                        content=ft.Text(
                            preview(call.output, preview_chars),
                            size=11,
                            color=palette.text_secondary,
                            font_family="monospace",
                            selectable=True,
                        ),
                        bgcolor=palette.code_bg,
                        border_radius=8,
                        padding=ft.Padding.all(10),
                    ),
                ]
            )
    return ft.Container(
        content=ft.Column(
            [
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Icon(
                                _icon_for_tool(call.name),
                                size=16,
                                color=palette.accent,
                            ),
                            ft.Text(
                                call.name,
                                size=13,
                                weight=ft.FontWeight.W_600,
                                color=palette.text,
                            ),
                            ft.Text(
                                format_args(call.args),
                                size=11,
                                color=palette.text_secondary,
                                font_family="monospace",
                                max_lines=1,
                                overflow=ft.TextOverflow.ELLIPSIS,
                                expand=True,
                            ),
                            ft.Icon(
                                ft.Icons.EXPAND_LESS
                                if expanded
                                else ft.Icons.EXPAND_MORE,
                                size=16,
                                color=palette.text_tertiary,
                            ),
                        ],
                        spacing=10,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    on_click=lambda _e: set_expanded(not expanded),
                    padding=ft.Padding.symmetric(vertical=2),
                    border_radius=8,
                ),
                ft.Column(
                    details,
                    spacing=6,
                    visible=expanded,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
            ],
            spacing=8,
            tight=True,
        ),
        padding=ft.Padding.symmetric(horizontal=14, vertical=6),
        border=(
            ft.Border.only(top=ft.BorderSide(width=1, color=palette.border))
            if divided
            else None
        ),
    )


@ft.component
def ToolGroupView(group: ToolGroup, palette: Palette, preview_chars: int):
    # Runs start expanded so tool activity stays visible while it happens.
    expanded, set_expanded = ft.use_state(True)
    multiple = len(group.calls) > 1
    return ft.Container(
        content=ft.Column(
            [
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Icon(
                                ft.Icons.BUILD,
                                size=14,
                                color=palette.text_tertiary,
                            ),
                            ft.Text(
                                f"{len(group.calls)} tools",
                                size=11,
                                color=palette.text_secondary,
                            ),
                            ft.Container(expand=True),
                            ft.Icon(
                                ft.Icons.EXPAND_LESS
                                if expanded
                                else ft.Icons.EXPAND_MORE,
                                size=15,
                                color=palette.text_tertiary,
                            ),
                        ],
                        spacing=6,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    on_click=lambda _e: set_expanded(not expanded),
                    padding=ft.Padding.symmetric(horizontal=14, vertical=5),
                    visible=multiple,
                ),
                ft.Column(
                    [
                        ToolCallView(
                            call,
                            palette,
                            preview_chars,
                            multiple,
                            key=call.id or f"call{i}",  # pyright: ignore[reportCallIssue]
                        )
                        for i, call in enumerate(group.calls)
                    ],
                    spacing=0,
                    tight=True,
                    visible=expanded,
                ),
            ],
            spacing=0,
            tight=True,
        ),
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=12,
    )


@ft.component
def AssistantView(
    item: AssistantItem,
    palette: Palette,
    markdown: bool,
    preview_chars: int,
    model_name: str,
):
    body: list[ft.Control] = []
    for i, part in enumerate(item.body):
        if isinstance(part, Segment):
            # Keyed by segment id: the live reply keeps its key when it
            # commits, so an open reasoning pane survives finalization.
            body.append(SegmentView(part, palette, markdown, key=part.id))  # pyright: ignore[reportCallIssue]
        else:
            body.append(
                ToolGroupView(part, palette, preview_chars, key=f"grp{i}")  # pyright: ignore[reportCallIssue]
            )
    if item.live is not None:
        body.append(SegmentView(item.live, palette, markdown, key=item.live.id))  # pyright: ignore[reportCallIssue]
    return ft.Row(
        [
            ft.Container(
                width=30,
                height=30,
                bgcolor=palette.accent_soft,
                border_radius=10,
                alignment=ft.Alignment.CENTER,
                content=ft.Icon(
                    ft.Icons.AUTO_AWESOME, size=17, color=palette.accent
                ),
            ),
            ft.Column(
                [
                    ft.Row(
                        [
                            ft.Text(
                                "On Harness",
                                size=13,
                                weight=ft.FontWeight.W_600,
                                color=palette.text,
                            ),
                            ft.Text(
                                model_name, size=11, color=palette.text_tertiary
                            ),
                        ],
                        spacing=8,
                        tight=True,
                    ),
                    *body,
                ],
                spacing=8,
                tight=True,
                expand=True,
            ),
        ],
        spacing=12,
        vertical_alignment=ft.CrossAxisAlignment.START,
    )


@ft.component
def ItemView(
    item: Item,
    palette: Palette,
    markdown: bool,
    preview_chars: int,
    model_name: str,
):
    if isinstance(item, UserItem):
        return ft.Row(
            [
                ft.Container(
                    content=ft.Text(
                        item.text, size=14, color=palette.text, selectable=True
                    ),
                    bgcolor=palette.accent_soft,
                    border=ft.Border.all(1, palette.border),
                    border_radius=18,
                    padding=ft.Padding.symmetric(horizontal=18, vertical=12),
                    max_width=560,
                )
            ],
            alignment=ft.MainAxisAlignment.END,
            vertical_alignment=ft.CrossAxisAlignment.START,
        )
    if isinstance(item, NoteItem):
        # Long or multi-line notices (e.g. a compaction summary) read better as
        # a left-aligned block; short notices stay a small centered pill.
        if "\n" in item.text or len(item.text) > 100:
            return ft.Container(
                content=ft.Text(item.text, size=12, color=palette.text_secondary),
                bgcolor=palette.surface,
                border=ft.Border.all(1, palette.border),
                border_radius=9,
                padding=ft.Padding.all(12),
                margin=ft.Margin.symmetric(vertical=6),
            )
        return ft.Row(
            [
                ft.Container(
                    content=ft.Text(
                        item.text, size=11, color=palette.text_secondary
                    ),
                    bgcolor=palette.surface,
                    border=ft.Border.all(1, palette.border),
                    border_radius=999,
                    padding=ft.Padding.symmetric(horizontal=12, vertical=6),
                )
            ],
            alignment=ft.MainAxisAlignment.CENTER,
        )
    return AssistantView(item, palette, markdown, preview_chars, model_name)


MemoItem = ft.memo(ItemView)


_SUGGESTIONS = (
    (
        ft.Icons.EXPLORE,
        "Explore this codebase",
        "Get a guided tour of the entry points and core modules.",
        "Give me a tour of this codebase: entry points, core modules, "
        "and how they fit together.",
    ),
    (
        ft.Icons.BUG_REPORT,
        "Find and fix a bug",
        "Run the tests, inspect the first failure, and propose a fix.",
        "Run the tests, find the first failure, and propose a fix.",
    ),
    (
        ft.Icons.ADD_BOX,
        "Build a feature",
        "Start from a goal and let the agent plan the changes.",
        "Help me add a feature. Start by asking what I want to build.",
    ),
)


@ft.component
def EmptyStateView(palette: Palette, workspace_name: str, on_prompt):
    cards = []
    for icon, title, subtitle, prompt in _SUGGESTIONS:
        cards.append(
            ft.Container(
                content=ft.Column(
                    [
                        ft.Icon(icon, size=20, color=palette.accent),
                        ft.Container(
                            content=ft.Column(
                                [
                                    ft.Text(
                                        title,
                                        size=13,
                                        weight=ft.FontWeight.W_600,
                                        color=palette.text,
                                    ),
                                    ft.Text(
                                        subtitle,
                                        size=12,
                                        color=palette.text_secondary,
                                    ),
                                ],
                                spacing=3,
                                tight=True,
                            ),
                            margin=ft.Margin.only(top=6),
                        ),
                    ],
                    spacing=0,
                    tight=True,
                ),
                bgcolor=palette.surface,
                border=ft.Border.all(1, palette.border),
                border_radius=14,
                padding=ft.Padding.all(16),
                expand=True,
                on_click=lambda _e, p=prompt: on_prompt(p),
            )
        )
    return ft.Container(
        expand=True,
        content=ft.Column(
            [
                ft.Container(
                    width=58,
                    height=58,
                    bgcolor=palette.accent_soft,
                    border_radius=18,
                    alignment=ft.Alignment.CENTER,
                    content=ft.Icon(
                        ft.Icons.AUTO_AWESOME, size=30, color=palette.accent
                    ),
                ),
                ft.Column(
                    [
                        ft.Text(
                            "What would you like to build?",
                            size=28,
                            weight=ft.FontWeight.W_700,
                            color=palette.text,
                            text_align=ft.TextAlign.CENTER,
                        ),
                        ft.Text(
                            "On Harness can read, edit, and run commands "
                            f"in {workspace_name}.",
                            size=14,
                            color=palette.text_secondary,
                            text_align=ft.TextAlign.CENTER,
                        ),
                    ],
                    spacing=8,
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                ft.Row(
                    cards,
                    spacing=12,
                    width=CONTENT_MAX_WIDTH,
                    alignment=ft.MainAxisAlignment.CENTER,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                ),
            ],
            expand=True,
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=24,
        ),
    )


@ft.component
def TranscriptView(
    items: list[Item],
    palette: Palette,
    *,
    markdown: bool,
    preview_chars: int,
    model_name: str,
    workspace_name: str,
    on_prompt,
):
    if not items:
        return EmptyStateView(palette, workspace_name, on_prompt)
    return ft.ListView(
        [
            ft.Row(
                [
                    ft.Column(
                        [
                            MemoItem(
                                item,
                                palette,
                                markdown,
                                preview_chars,
                                model_name,
                                key=item.id,
                            )
                            for item in items
                        ],
                        width=CONTENT_MAX_WIDTH,
                        spacing=GAP_TURN,
                        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    )
                ],
                alignment=ft.MainAxisAlignment.CENTER,
                vertical_alignment=ft.CrossAxisAlignment.START,
            )
        ],
        expand=True,
        auto_scroll=True,
        padding=ft.Padding.symmetric(horizontal=24, vertical=28),
    )

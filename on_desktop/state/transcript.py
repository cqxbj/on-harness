"""Transcript state: passive data model, pure reducers, and the stream buffer.

The transcript is passive data (``Transcript``); every UIBridge event is a
pure reducer returning a new transcript with copy-on-write identity, so
unchanged turns keep their object identity and ``ft.memo`` skips them. This
module has no Flet dependency -- it is testable as plain state logic.

Turn-loop rules:
  * one assistant block owns a turn's tool loop; intermediate replies fold
    into it as committed segments, tool runs nest inside it in time order;
  * write/edit calls never join a run -- each owns a card so the change
    itself stays readable in the transcript;
  * the final answer keeps its own card;
  * user messages and notes are turn boundaries.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace

STREAM_INTERVAL_SECONDS = 0.05

# Tools that change workspace content get their own card in the transcript so
# the edit itself stays readable; every other tool folds into a run summary.
CONTENT_TOOLS = frozenset({"write", "edit"})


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
    last = body[-1] if body else None
    # A content tool is always its own group, and a run never continues past
    # one: write/edit cards stay standalone and in time order.
    standalone = name in CONTENT_TOOLS
    last_standalone = (
        isinstance(last, ToolGroup)
        and bool(last.calls)
        and last.calls[-1].name in CONTENT_TOOLS
    )
    if isinstance(last, ToolGroup) and not standalone and not last_standalone:
        body[-1] = replace(last, calls=[*last.calls, call])
    else:
        body.append(ToolGroup([call]))
    items[loop_i] = replace(loop, body=body, live=None)
    return replace(t, items=items, next_id=next_id)


def set_tool_result(
    t: Transcript,
    call_id: str,
    name: str,
    output: str,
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

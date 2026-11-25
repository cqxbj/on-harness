"""Context: saved conversation state and compaction policy.

The module has two sections:

1. Context data and the small helpers that read or mutate it.
2. Compaction policy, kept as independent functions that take a Context.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Awaitable, Callable, Literal, NotRequired, TypedDict

# ===========================================================================
# Context data
# ===========================================================================

# Prefix marking the per-turn environment/policy metadata injected by the turn loop.
AGENT_STATUS_HEADER = "<agent status>"
AGENT_STATUS_FOOTER = "</agent status>"


# The message shapes below mirror the OpenAI chat-completions wire format.
# History only ever contains these four roles; anything else is a bug in the
# code that builds the request, so the union keeps the shape checkable.
class ToolCallFunction(TypedDict):
    name: str
    arguments: str


class ToolCall(TypedDict):
    id: str
    type: str
    function: ToolCallFunction


class SystemMessage(TypedDict):
    role: Literal["system"]
    content: str


class UserMessage(TypedDict):
    role: Literal["user"]
    content: str


class AssistantMessage(TypedDict):
    role: Literal["assistant"]
    content: str | None
    tool_calls: NotRequired[list[ToolCall]]
    reasoning_content: NotRequired[str]


class ToolMessage(TypedDict):
    role: Literal["tool"]
    tool_call_id: str | None
    content: str


ChatMessage = SystemMessage | UserMessage | AssistantMessage | ToolMessage


@dataclass
class Context:
    """One conversation's saved state. It owns no policy."""

    messages: list[ChatMessage]
    # Caller-supplied limits; config.py owns their defaults and allowed range.
    context_window: int
    compact_at_percent: int
    context_stop_percent: int
    last_prompt_tokens: int = 0
    last_completion_tokens: int = 0
    last_usage_available: bool = False


def new_context(
    system_prompt: str,
    context_window: int,
    compact_at_percent: int,
    context_stop_percent: int,
) -> Context:
    """Build a context with its initial system prompt and caller-supplied limits."""
    return Context(
        messages=[{"role": "system", "content": system_prompt}],
        context_window=context_window,
        compact_at_percent=compact_at_percent,
        context_stop_percent=context_stop_percent,
    )


def get_context_system_prompt(context: Context) -> str:
    content = context.messages[0].get("content")
    return content if isinstance(content, str) else ""


def set_context_system_prompt(context: Context, prompt: str) -> None:
    """Replace the system prompt while keeping the conversation history."""
    context.messages[0] = {"role": "system", "content": prompt}


def user_message(text: str) -> UserMessage:
    return {"role": "user", "content": text}


def tool_result_message(
    tool_call_id: str | None,
    content: str,
) -> ToolMessage:
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": content,
    }


def agent_status_message(body: str) -> UserMessage:
    return {
        "role": "user",
        "content": f"{AGENT_STATUS_HEADER}\n{body}\n{AGENT_STATUS_FOOTER}",
    }


def is_agent_status_message(message: ChatMessage) -> bool:
    """Whether a message is the per-turn environment/policy metadata."""
    content = message.get("content")
    return (
        message.get("role") == "user"
        and isinstance(content, str)
        and content.startswith(AGENT_STATUS_HEADER)
    )


def has_agent_status(context: Context) -> bool:
    return any(
        is_agent_status_message(message) for message in context.messages
    )


def update_limits(
    context: Context,
    context_window: int,
    compact_at_percent: int,
) -> None:
    """Update context limits without taking a whole settings object.

    The caller owns the allowed range (config validates compact_at_percent
    against its maximum); only positive values are applied here.
    """
    if context_window > 0:
        context.context_window = context_window
    if compact_at_percent >= 1:
        context.compact_at_percent = compact_at_percent


def context_tokens(context: Context) -> int:
    """Tokens the latest measured context occupies: request input + its output."""
    return context.last_prompt_tokens + context.last_completion_tokens


def record_usage(context: Context, usage: dict[str, int] | None) -> None:
    """Record real token usage; stay unavailable when the endpoint omits it."""
    if usage is None:
        clear_usage(context)
        return
    context.last_prompt_tokens = usage["prompt_tokens"]
    context.last_completion_tokens = usage["completion_tokens"]
    context.last_usage_available = True


def clear_usage(context: Context) -> None:
    """Forget the latest measurement (e.g. after a connection change)."""
    context.last_prompt_tokens = 0
    context.last_completion_tokens = 0
    context.last_usage_available = False


class UsageSnapshot(TypedDict):
    """Measured context usage for the UI."""

    prompt_tokens: int
    completion_tokens: int
    context_tokens: int
    window: int
    ratio: float


def usage(context: Context) -> UsageSnapshot | None:
    """Usage snapshot for the UI, or None when the endpoint omits usage."""
    if not context.last_usage_available:
        return None
    used = context_tokens(context)
    ratio = used / context.context_window if context.context_window > 0 else 0.0
    return {
        "prompt_tokens": context.last_prompt_tokens,
        "completion_tokens": context.last_completion_tokens,
        "context_tokens": used,
        "window": context.context_window,
        "ratio": ratio,
    }


# ===========================================================================
# Compaction policy
# ===========================================================================

# Performs one LLM summary request and returns the generated text.
# Context owns no LLM; the host supplies this capability.
LLMSummaryRequest = Callable[[list[ChatMessage]], Awaitable[str]]
# Receives human-readable compaction notices; the caller decides where they go.
NoteSink = Callable[[str], None]
# The summary system prompt is caller-injected as well: this module owns no
# prompt text, only the policy for when and how to compact.

# Prefix marking the synthetic summary message, so it is never re-summarized.
SUMMARY_HEADER = "[Summary of earlier conversation — compacted to save context]"
# Prefix marking a pruned tool result, so it is never pruned twice.
PRUNED_TOOL_HEADER = "[Older tool result omitted to save context"


def _estimate_tokens(text: str) -> int:
    """Rough token count of one string: ASCII ~4 chars/token, the rest ~1 char/token.

    Used only to estimate how much replaced tool result content frees, never to
    estimate a whole prompt: the measurement always stays the provider's usage.
    """
    ascii_chars = sum(1 for char in text if ord(char) < 128)
    return (ascii_chars + 3) // 4 + (len(text) - ascii_chars)


class ContextLimitReached(RuntimeError):
    """The context budget reached its hard stop; no further request can be sent."""


@dataclass
class CompactionResult:
    """What one compaction pass changed."""

    summarized_messages: int = 0
    error: str | None = None

    @property
    def changed(self) -> bool:
        return self.summarized_messages > 0


@dataclass
class PruneResult:
    """What one tool-result pruning pass changed."""

    pruned_messages: int = 0
    saved_estimate: int = 0

    @property
    def changed(self) -> bool:
        return self.pruned_messages > 0


def format_compaction_result(result: CompactionResult) -> str:
    """Human-readable result for the frontend; empty when nothing changed."""
    if result.error:
        return f"Context compaction failed: {result.error}"
    if not result.summarized_messages:
        return ""
    label = "message" if result.summarized_messages == 1 else "messages"
    return f"Context compacted: summarized {result.summarized_messages} earlier {label}"


def format_prune_result(result: PruneResult) -> str:
    """Human-readable result for the frontend; empty when nothing changed."""
    if not result.pruned_messages:
        return ""
    label = "result" if result.pruned_messages == 1 else "results"
    return (
        f"Context pruned: omitted {result.pruned_messages} older tool {label} "
        f"(~{result.saved_estimate:,} tokens)"
    )


def _over(context: Context, tokens: int, percent: int) -> bool:
    """Whether a token count reaches the given percentage of the window."""
    return (
        context.context_window > 0
        and tokens * 100 >= context.context_window * percent
    )


def needs_compaction(context: Context, saved_estimate: int = 0) -> bool:
    """Whether real usage, minus tokens freed by pruning, crossed the threshold."""
    if not context.last_usage_available:
        return False
    return _over(
        context,
        context_tokens(context) - saved_estimate,
        context.compact_at_percent,
    )


async def compact_if_needed(
    context: Context,
    llm_summary_request: LLMSummaryRequest,
    compaction_prompt: str,
    on_note: NoteSink | None = None,
) -> None:
    """Automatic compaction path: prune first, summarize only if still needed."""
    pruned = PruneResult()
    if needs_compaction(context):
        pruned = prune_tool_results(context)
        if pruned.changed and on_note is not None:
            on_note(format_prune_result(pruned))

        if needs_compaction(context, pruned.saved_estimate):
            try:
                result = await summarize_context(
                    context,
                    llm_summary_request,
                    compaction_prompt,
                )
            except Exception as exc:  # defensive: compaction is best-effort
                if on_note is not None:
                    on_note(
                        f"Context compaction failed: {type(exc).__name__}: {exc}"
                    )
            else:
                if on_note is not None:
                    note = format_compaction_result(result)
                    if note:
                        on_note(note)

    ensure_context_limit(context, pruned.saved_estimate)


async def summarize_context(
    context: Context,
    llm_summary_request: LLMSummaryRequest,
    compaction_prompt: str,
) -> CompactionResult:
    """Summarize earlier history and keep the smallest valid tail.

    ``compaction_prompt`` is the system prompt for the summary request; the
    caller owns the text, this module only builds the request around it.

    The tail is the newest message, or the whole newest tool round when the
    newest message is a tool result (splitting a call from its results would
    break the next request). If the newest message is an agent status message,
    the user message immediately before it is kept too. Everything before the
    tail is summarized, including full tool outputs and earlier `<agent status>`
    metadata. The history is replaced only after a successful summary, so a
    failed/empty summary leaves it untouched.
    """
    messages = context.messages
    if len(messages) <= 1:
        return CompactionResult()

    start = len(messages) - 1
    # A status belongs to the user message immediately before it. Keep the
    # pair together so compaction cannot drop the policy metadata.
    if is_agent_status_message(messages[start]) and start > 0:
        previous = messages[start - 1]
        if previous.get("role") == "user" and not is_agent_status_message(previous):
            start -= 1

    if messages[start].get("role") == "tool":
        while start > 0 and messages[start].get("role") == "tool":
            start -= 1
        head = messages[start]
        if not (head["role"] == "assistant" and head.get("tool_calls")):
            # Malformed history: summarize everything rather than orphan results.
            start = len(messages)

    old = messages[1:start]
    if not old or all(is_summary_message(message) for message in old):
        return CompactionResult()

    system = messages[0]
    kept = list(messages[start:])

    try:
        # Utility request: no tools and no thinking. The prompt controls length;
        # a fixed max_tokens could silently truncate the summary.
        summary = (
            await llm_summary_request(
                [
                    {"role": "system", "content": compaction_prompt},
                    {"role": "user", "content": summary_transcript(old)},
                ]
            )
        ).strip()
    except Exception as exc:
        return CompactionResult(error=f"{type(exc).__name__}: {exc}")

    if not summary:
        return CompactionResult(error="the model returned an empty summary")

    messages[:] = [system, summary_message(summary), *kept]
    # The measurement described the old history; discard it until the next request.
    clear_usage(context)
    return CompactionResult(summarized_messages=len(old))


def ensure_context_limit(context: Context, saved_estimate: int = 0) -> None:
    """Refuse the next request once usage reaches the hard stop."""
    if context.last_usage_available and _over(
        context,
        context_tokens(context) - saved_estimate,
        context.context_stop_percent,
    ):
        used = max(0, context_tokens(context) - saved_estimate)
        percent = used * 100 // context.context_window
        raise ContextLimitReached(
            f"Context usage reached its {context.context_stop_percent}% hard stop "
            f"({used}/{context.context_window} tokens, {percent}%); refusing to send "
            "another request. Use Compact in the sidebar, raise context_window "
            "in Settings, or start a new conversation to clear the session."
        )


def _message_tool_calls(message: ChatMessage) -> list[ToolCall]:
    """Tool calls on an assistant message; empty for every other role."""
    if message["role"] != "assistant":
        return []
    return message.get("tool_calls") or []


def prune_tool_results(context: Context) -> PruneResult:
    """Replace older tool results with placeholders, keeping the newest round.

    The newest tool round is left untouched so the model still sees what it
    just did. Pruned content is gone (no external cache yet): the placeholder
    tells the model to re-run the tool if it needs the output again.
    """
    messages = context.messages
    if len(messages) <= 1:
        return PruneResult()

    # Protect the newest tool round: one assistant tool_calls message plus
    # all of its tool results, so the model still sees what it just did.
    # Without a round there is nothing older to prune; leave the history to
    # summarization instead.
    protected = 1
    for index in range(len(messages) - 1, 0, -1):
        message = messages[index]
        if message["role"] == "assistant" and message.get("tool_calls"):
            protected = index
            break
    if protected <= 1:
        return PruneResult()

    # 1. tool_call_id -> tool name, so placeholders read like "read (call_ab12)".
    names: dict[str, str] = {}
    for message in messages:
        for call in _message_tool_calls(message):
            call_id = call.get("id")
            function = call.get("function")
            name = function.get("name") if function else None
            if call_id and name:
                names[call_id] = name

    # 2. Walk oldest first and replace each unprotected tool result.
    pruned = 0
    saved = 0
    for index in range(1, protected):
        message = messages[index]
        if message["role"] != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        # Idempotent: skip placeholders written by an earlier pass.
        if content.startswith(PRUNED_TOOL_HEADER):
            continue
        call_id = message.get("tool_call_id")
        label = (
            f"{names[call_id]} ({call_id})"
            if call_id is not None and call_id in names
            else str(call_id or "unknown")
        )
        placeholder = (
            f"{PRUNED_TOOL_HEADER}: {label}, {len(content):,} chars.\n"
            "Re-run the tool if you need this output again.]"
        )
        # Only count replacements that shrink; short results would get longer.
        delta = _estimate_tokens(content) - _estimate_tokens(placeholder)
        if delta <= 0:
            continue
        message["content"] = placeholder
        pruned += 1
        saved += delta

    return PruneResult(pruned_messages=pruned, saved_estimate=saved)


def summary_transcript(messages: list[ChatMessage]) -> str:
    """Serialize the messages being summarized as JSON."""
    return json.dumps(messages, ensure_ascii=False, indent=2)


def summary_message(summary: str) -> UserMessage:
    return {
        "role": "user",
        "content": f"{SUMMARY_HEADER}\n\n{summary.strip()}",
    }


def is_summary_message(message: ChatMessage) -> bool:
    """Whether a message is the synthetic summary from an earlier compaction."""
    content = message.get("content")
    return (
        message.get("role") == "user"
        and isinstance(content, str)
        and content.startswith(SUMMARY_HEADER)
    )

"""LLM layer: thin AsyncOpenAI wrapper (streaming + tool_call delta assembly)."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any, AsyncIterator
from urllib.parse import urlparse

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk

from ..config import CoreConfig
from ..version import DISPLAY_VERSION
from .context import AssistantMessage, ChatMessage

# The host may pass a versioned label such as "on-harness/preview-v0.1.0".
DEFAULT_USER_AGENT = "on-harness"


def _token_count(value: object) -> int:
    """Coerce a provider-reported token count; unknown shapes count as zero."""
    if isinstance(value, (int, float, str)):
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            # OverflowError covers non-finite floats such as inf.
            return 0
    return 0


async def _consume_stream(
    stream: AsyncIterator[ChatCompletionChunk],
    on_content: Callable[[str], None] | None = None,
    on_thinking: Callable[[str], None] | None = None,
) -> tuple[AssistantMessage, dict[str, int] | None, str | None]:
    """Assemble a chunk stream into (message, usage, finish_reason).

    Rules:
    - accumulate delta.content fragments;
    - delta.reasoning_content (or reasoning) is forwarded to on_thinking for
      display and also kept as the assistant message's reasoning_content, so
      DeepSeek can receive it back when tools are present;
    - group tool_calls by index; arguments is a fragmented string that must be
      appended, never overwritten;
    - id / name normally appear once, so write them only when empty; this also
      tolerates servers that repeat them in every fragment;
    - finish_reason appears on the last chunk that carries a choice (None on
      every earlier chunk); the last non-None value wins. It is returned
      separately, never stored on the message: assistant messages are replayed
      to the provider, and an extra key would be rejected;
    - final chunks without choices carry no content but may carry usage
      (include_usage mode).
    """
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    slots: dict[int, dict[str, str]] = {}
    usage: dict[str, int] | None = None
    finish_reason: str | None = None

    async for chunk in stream:
        raw_usage: object = getattr(chunk, "usage", None)
        if raw_usage is not None:
            usage = {
                "prompt_tokens": _token_count(
                    getattr(raw_usage, "prompt_tokens", 0)
                ),
                "completion_tokens": _token_count(
                    getattr(raw_usage, "completion_tokens", 0)
                ),
            }
            # Prompt-cache statistics are provider extensions. OpenAI-compatible
            # endpoints report them under prompt_tokens_details.cached_tokens;
            # DeepSeek reports prompt_cache_hit_tokens at the top level. Keep
            # the key absent when neither is present, so downstream code can
            # tell "not reported" from "zero tokens cached".
            details: object = getattr(raw_usage, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", None)
            if cached is None:
                cached = getattr(raw_usage, "prompt_cache_hit_tokens", None)
            if cached is not None:
                usage["cached_tokens"] = _token_count(cached)
        if not chunk.choices:  # usage-only chunk: nothing to assemble
            continue
        if chunk.choices[0].finish_reason:
            finish_reason = chunk.choices[0].finish_reason
        delta = chunk.choices[0].delta

        # Reasoning stream (DeepSeek: reasoning_content; some endpoints: reasoning):
        # show it and keep it for the next request. Both keys are extensions
        # outside the OpenAI chunk type, so they are narrowed at this boundary.
        reasoning: object = getattr(delta, "reasoning_content", None)
        if not isinstance(reasoning, str) or not reasoning:
            reasoning = getattr(delta, "reasoning", None)
        if isinstance(reasoning, str) and reasoning:
            reasoning_parts.append(reasoning)
            if on_thinking is not None:
                on_thinking(reasoning)

        if delta.content:
            # Accumulate for history and forward to the UI in real time.
            content_parts.append(delta.content)
            if on_content is not None:
                on_content(delta.content)

        for tc in delta.tool_calls or []:
            # One tool call arrives as multiple fragments; index identifies the slot:
            # setdefault creates it once, and later fragments land in the same slot.
            slot = slots.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
            # Keep the first id/name; arguments is the opposite: append every fragment.
            if tc.id and not slot["id"]:
                slot["id"] = tc.id
            if tc.function is not None:
                if tc.function.name and not slot["name"]:
                    slot["name"] = tc.function.name
                if tc.function.arguments:
                    slot["arguments"] += tc.function.arguments  # append, never overwrite

    message: AssistantMessage = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        message["reasoning_content"] = "".join(reasoning_parts)
    if slots:
        # Sort by index to preserve the order the model emitted the calls.
        message["tool_calls"] = [
            {
                "id": slot["id"],
                "type": "function",
                "function": {"name": slot["name"], "arguments": slot["arguments"]},
            }
            for _, slot in sorted(slots.items())
        ]
        # OpenAI protocol: assistant messages with tool_calls use null content.
        message["content"] = message["content"] or None
    return message, usage, finish_reason


class LLMClient:
    """One provider connection; model and reasoning effort are passed per chat call."""

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
    ):
        host = (urlparse(base_url).hostname or "").lower() if base_url else ""
        # DeepSeek also mirrors the effort into extra_body.thinking; resolve
        # the host once here instead of on every request.
        self._is_deepseek = (
            host == "api.deepseek.com" or host.endswith(".deepseek.com")
        )
        # OpenCode Go requires a session header; other providers get no
        # custom headers.
        headers = None
        if host == "opencode.ai" or host.endswith(".opencode.ai"):
            headers = {
                "x-opencode-session": uuid.uuid4().hex,
                "User-Agent": user_agent,
            }
        # Stay constructible before first-run setup: no key means no client.
        self._client = (
            AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                default_headers=headers,
            )
            if api_key
            else None
        )

    async def close(self) -> None:
        """Release the provider connection; safe to call more than once."""
        client = self._client
        self._client = None
        if client is not None:
            await client.close()

    async def chat(
        self,
        model: str,
        reasoning_effort: str,
        messages: list[ChatMessage],
        tools: list[dict[str, object]] | None = None,
        on_content: Callable[[str], None] | None = None,
        on_thinking: Callable[[str], None] | None = None,
    ) -> tuple[AssistantMessage, dict[str, int] | None, str | None]:
        """Call the LLM once and return (assistant message, usage, finish_reason).

        usage is {"prompt_tokens", "completion_tokens"}, plus "cached_tokens"
        when the provider reports prompt-cache hits; None when the endpoint
        does not return usage at all. finish_reason is the provider's stop reason (``stop``,
        ``tool_calls``, ``length``, ``content_filter``; None when omitted). While
        streaming, content deltas go to on_content and
        reasoning deltas (reasoning_content, e.g. DeepSeek reasoner) go to
        on_thinking. Reasoning is also stored on the assistant message as
        reasoning_content so it can be replayed when tools are present.

        reasoning_effort is sent directly; ``none`` means off, so there is no
        separate thinking toggle. DeepSeek additionally mirrors the same value in
        ``extra_body.thinking``.
        """
        if self._client is None:
            raise RuntimeError(
                "API key is not configured; open Settings and add an API key."
            )
        # The SDK's create() has a large overload set of keyword-only parameters,
        # while this request is assembled incrementally (effort/tools are
        # optional). Keep this one dynamic boundary rather than falsifying types.
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self._is_deepseek:
            kwargs["extra_body"] = {
                "thinking": {
                    "type": "disabled" if reasoning_effort == "none" else "enabled"
                }
            }
        kwargs["reasoning_effort"] = reasoning_effort
        if tools:
            kwargs["tools"] = tools
        stream = await self._client.chat.completions.create(**kwargs)
        try:
            return await _consume_stream(stream, on_content, on_thinking)
        finally:
            # Defensive close. The SDK's AsyncStream already closes the response
            # when iteration ends or raises, cancellation included, so this is
            # normally a no-op; keeping it means cleanup does not depend on the
            # provider stream's internals. A close failure must not mask the
            # CancelledError already propagating.
            try:
                await stream.close()
            except Exception:  # noqa: BLE001 - cleanup must not replace the outcome
                pass


def build_llm_client(core_config: CoreConfig) -> LLMClient:
    """Build an LLMClient from one CoreConfig snapshot."""
    return LLMClient(
        core_config.api_key,
        core_config.base_url,
        user_agent=f"{DEFAULT_USER_AGENT}/{DISPLAY_VERSION}",
    )

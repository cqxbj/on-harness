"""Live status cluster for the composer's control row.

The telemetry belongs to the input box, not the conversation stream: a quiet
cluster after the chips, before Send. Detailed numbers live in its tooltip.
"""

from __future__ import annotations

import flet as ft

from on_core.session import UsageSnapshot

from ..formatting import compact_tokens
from ..state.ui_state import ActivitySnapshot
from .theme import Palette


def _dot(color: str) -> ft.Container:
    return ft.Container(width=7, height=7, bgcolor=color, border_radius=4)


def _clock(seconds: int | None) -> str:
    total = max(0, int(seconds or 0))
    minutes, rest = divmod(total, 60)
    return f"{minutes:02d}:{rest:02d}"


def _activity_text(activity: ActivitySnapshot) -> str:
    if activity.active:
        phase = (
            "Waiting for approval"
            if activity.waiting
            else (activity.phase or "Running")
        )
        return f"{phase} · {_clock(activity.elapsed_seconds)}"
    if activity.elapsed_seconds is None:
        return "Idle"
    return f"Idle · last {_clock(activity.elapsed_seconds)}"


def _ratio(usage: UsageSnapshot) -> float:
    return max(0.0, min(1.0, float(usage.get("ratio", 0.0))))


def _meter_color(ratio: float, palette: Palette) -> str:
    return (
        palette.accent
        if ratio < 0.75
        else palette.yellow
        if ratio < 0.9
        else palette.red
    )


def _percent(ratio: float) -> str:
    return "<1%" if 0 < ratio < 0.01 else f"{ratio * 100:.0f}%"


def _details(
    usage: UsageSnapshot | None,
    activity: ActivitySnapshot,
    shell_backend: str,
) -> str:
    parts: list[str] = []
    if usage is not None:
        used = int(usage.get("context_tokens", 0))
        window = int(usage.get("window", 0))
        parts.append(
            f"Context {compact_tokens(used)} / {compact_tokens(window)} "
            f"tokens ({_percent(_ratio(usage))})"
        )
        hit = usage.get("cache_hit_ratio")
        if hit is not None:
            parts.append(f"Cache hit {hit * 100:.0f}%")
    if activity.active:
        counts: list[str] = []
        if activity.tool_calls:
            counts.append(
                f"{activity.tool_calls} tool"
                f"{'s' if activity.tool_calls != 1 else ''}"
            )
        if activity.agent_calls:
            counts.append(
                f"{activity.agent_calls} agent"
                f"{'s' if activity.agent_calls != 1 else ''}"
            )
        if activity.model_calls:
            counts.append(
                f"{activity.model_calls} step"
                f"{'s' if activity.model_calls != 1 else ''}"
            )
        if counts:
            parts.append(" · ".join(counts))
    if shell_backend:
        parts.append(f"Shell: {shell_backend}")
    return "\n".join(parts)


def status_pill(
    palette: Palette,
    *,
    usage: UsageSnapshot | None,
    activity: ActivitySnapshot,
    shell_backend: str,
    compact: bool = False,
) -> ft.Row:
    """Compose the composer-row status cluster."""
    status_color = (
        (palette.yellow if activity.waiting else palette.green)
        if activity.active
        else palette.text_tertiary
    )
    # One hit target: a single pill with one tooltip. Per-child tooltips made
    # the overlay flicker and stick while the pointer crossed between items.
    details = _details(usage, activity, shell_backend) or None
    controls: list[ft.Control] = [
        _dot(status_color),
        ft.Container(
            content=ft.Text(
                _activity_text(activity),
                size=11,
                color=(
                    palette.text_secondary
                    if activity.active
                    else palette.text_tertiary
                ),
                max_lines=1,
                overflow=ft.TextOverflow.ELLIPSIS,
            ),
            max_width=100 if compact else 190,
        ),
    ]
    if usage is not None:
        ratio = _ratio(usage)
        if compact:
            controls.append(
                ft.Text(
                    f"· {_percent(ratio)}",
                    size=11,
                    color=palette.text_tertiary,
                )
            )
        else:
            controls.extend(
                [
                    ft.Container(
                        width=1, height=12, bgcolor=palette.border
                    ),
                    ft.ProgressBar(
                        value=ratio,
                        width=34,
                        bar_height=4,
                        color=_meter_color(ratio, palette),
                        bgcolor=palette.surface_hover,
                        border_radius=2,
                    ),
                    ft.Text(
                        _percent(ratio),
                        size=11,
                        color=palette.text_secondary,
                    ),
                ]
            )

    return ft.Container(
        content=ft.Row(
            controls,
            spacing=6,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        # Same fill as the composer card: no outline, no visible block, but
        # still one painted hit target for the single tooltip.
        bgcolor=palette.surface,
        border_radius=999,
        padding=ft.Padding.symmetric(horizontal=10, vertical=5),
        tooltip=details,
    )

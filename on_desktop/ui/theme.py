"""App-style palettes: light/dark surfaces plus a small accent palette.

Each palette has a neutral canvas, sidebar, raised surfaces, hairline borders,
and three text levels, so the shell reads like a desktop app rather than a
terminal color scheme.
"""

from __future__ import annotations

from dataclasses import dataclass

APPEARANCE_CHOICES: tuple[str, ...] = ("system", "light", "dark")
DEFAULT_APPEARANCE = "system"
DEFAULT_ACCENT = "violet"

SIDEBAR_WIDTH = 248

# The content column scales with the window: about 80% of the area beside the
# sidebar, clamped so small windows stay usable and very wide windows keep a
# readable line length. The views receive the resolved width as a prop.
CONTENT_WIDTH_RATIO = 0.8
CONTENT_MIN_WIDTH = 640
CONTENT_MAX_WIDTH = 1120
DEFAULT_CONTENT_WIDTH = 800


def content_width_for(viewport_width: float) -> int:
    """Resolve the shared column width from the current window width."""
    main_width = max(0.0, float(viewport_width) - SIDEBAR_WIDTH)
    if main_width <= 0:
        return DEFAULT_CONTENT_WIDTH
    return round(
        min(
            CONTENT_MAX_WIDTH,
            max(CONTENT_MIN_WIDTH, main_width * CONTENT_WIDTH_RATIO),
        )
    )


def input_max_lines_for(viewport_height: float) -> int:
    """Scale the composer's growth budget with the window height."""
    if viewport_height <= 0:
        return 8
    return max(4, min(12, round(viewport_height / 100)))


@dataclass(frozen=True, slots=True)
class Accent:
    """One accent color with light/dark variants and a soft tint."""

    key: str
    label: str
    light: str
    dark: str
    light_soft: str
    dark_soft: str


ACCENTS: dict[str, Accent] = {
    "violet": Accent(
        key="violet",
        label="Violet",
        light="#6d4aff",
        dark="#a78bfa",
        light_soft="#ede9ff",
        dark_soft="#241d3d",
    ),
    "blue": Accent(
        key="blue",
        label="Blue",
        light="#2563eb",
        dark="#60a5fa",
        light_soft="#e8f0fe",
        dark_soft="#16263d",
    ),
    "teal": Accent(
        key="teal",
        label="Teal",
        light="#0d9488",
        dark="#2dd4bf",
        light_soft="#e0f5f2",
        dark_soft="#11302e",
    ),
    "green": Accent(
        key="green",
        label="Green",
        light="#16a34a",
        dark="#4ade80",
        light_soft="#e6f6ea",
        dark_soft="#132b1b",
    ),
    "orange": Accent(
        key="orange",
        label="Orange",
        light="#ea580c",
        dark="#fb923c",
        light_soft="#fff0e5",
        dark_soft="#3a2314",
    ),
    "rose": Accent(
        key="rose",
        label="Rose",
        light="#db2777",
        dark="#f472b6",
        light_soft="#fdebf3",
        dark_soft="#3a1828",
    ),
}

ACCENT_NAMES: tuple[str, ...] = tuple(ACCENTS)


@dataclass(frozen=True, slots=True)
class Palette:
    """Resolved colors for one appearance + accent combination."""

    brightness: str
    bg: str
    sidebar: str
    surface: str
    surface_raised: str
    surface_hover: str
    border: str
    border_strong: str
    text: str
    text_secondary: str
    text_tertiary: str
    accent: str
    accent_text: str
    accent_soft: str
    green: str
    yellow: str
    red: str
    code_bg: str
    shadow: str

    @property
    def is_dark(self) -> bool:
        return self.brightness == "dark"

    @property
    def muted(self) -> str:
        """Backward-compatible alias for secondary text."""
        return self.text_secondary

    @property
    def surface_alt(self) -> str:
        """Backward-compatible alias for the sidebar/chrome surface."""
        return self.sidebar


_LIGHT_BASE = {
    "bg": "#f6f7f9",
    "sidebar": "#eef1f4",
    "surface": "#ffffff",
    "surface_raised": "#ffffff",
    "surface_hover": "#e7ebf0",
    "border": "#dfe3e8",
    "border_strong": "#c9d0d8",
    "text": "#1c2128",
    "text_secondary": "#57606a",
    # Tertiary text carries 11px labels, so it must clear WCAG AA (4.5:1)
    # against bg, surface, and the sidebar alike.
    "text_tertiary": "#636c78",
    "code_bg": "#f3f5f7",
    "green": "#166b2f",
    "yellow": "#855a00",
    "red": "#c01c28",
    "shadow": "#0000001f",
}

_DARK_BASE = {
    "bg": "#0e1116",
    "sidebar": "#13161c",
    "surface": "#171b22",
    "surface_raised": "#1d222b",
    "surface_hover": "#242a34",
    "border": "#272d37",
    "border_strong": "#39414e",
    "text": "#e8ecf2",
    "text_secondary": "#a0aab8",
    "text_tertiary": "#7d8796",
    "code_bg": "#0a0c10",
    "green": "#3fb950",
    "yellow": "#d29922",
    # Doubles as the Stop button fill, so it must read both as text on
    # surface_hover and under accent_text.
    "red": "#ff6b63",
    "shadow": "#00000066",
}


def resolve_brightness(appearance: str, platform_brightness: object = None) -> str:
    """Resolve the configured appearance to ``light`` or ``dark``."""
    if appearance in ("light", "dark"):
        return appearance
    if platform_brightness is None:
        return "dark"
    raw = getattr(platform_brightness, "value", platform_brightness)
    return "dark" if "dark" in str(raw).lower() else "light"


def build_palette(brightness: str, accent_key: str = DEFAULT_ACCENT) -> Palette:
    """Build a resolved palette for one brightness and accent."""
    brightness = "light" if brightness == "light" else "dark"
    base = _LIGHT_BASE if brightness == "light" else _DARK_BASE
    accent = ACCENTS.get(accent_key, ACCENTS[DEFAULT_ACCENT])
    accent_color = accent.light if brightness == "light" else accent.dark
    accent_soft = accent.light_soft if brightness == "light" else accent.dark_soft
    accent_text = "#ffffff" if brightness == "light" else "#0b0d10"
    return Palette(
        brightness=brightness,
        accent=accent_color,
        accent_text=accent_text,
        accent_soft=accent_soft,
        **base,
    )


def resolve_palette(
    appearance: str,
    accent_key: str,
    platform_brightness: object = None,
) -> Palette:
    """Resolve configured appearance/accent against the OS brightness."""
    return build_palette(
        resolve_brightness(appearance, platform_brightness),
        accent_key,
    )


def appearance_label(appearance: str) -> str:
    return {"system": "System", "light": "Light", "dark": "Dark"}.get(
        appearance, "System"
    )


def accent_label(accent_key: str) -> str:
    return ACCENTS.get(accent_key, ACCENTS[DEFAULT_ACCENT]).label


def normalize_appearance(appearance: str) -> str:
    return appearance if appearance in APPEARANCE_CHOICES else DEFAULT_APPEARANCE


def normalize_accent(accent_key: str) -> str:
    return accent_key if accent_key in ACCENTS else DEFAULT_ACCENT

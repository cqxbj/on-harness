"""Skills settings panel: one card per discovered user/project skill."""

from __future__ import annotations

import flet as ft

from on_core.session import SkillInfo

from .theme import Palette


def _section_label(text: str, palette: Palette) -> ft.Text:
    return ft.Text(
        text.upper(),
        size=11,
        weight=ft.FontWeight.W_600,
        color=palette.text_tertiary,
        style=ft.TextStyle(letter_spacing=0.7),
    )


def _skill_card(skill: SkillInfo, palette: Palette) -> ft.Container:
    scope_color = palette.accent
    return ft.Container(
        content=ft.Row(
            [
                ft.Container(
                    width=34,
                    height=34,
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
                                    skill.name,
                                    size=14,
                                    weight=ft.FontWeight.W_600,
                                    color=palette.text,
                                ),
                                ft.Container(
                                    content=ft.Text(
                                        skill.scope,
                                        size=11,
                                        color=scope_color,
                                    ),
                                    bgcolor=palette.accent_soft,
                                    border_radius=999,
                                    padding=ft.Padding.symmetric(
                                        horizontal=7, vertical=2
                                    ),
                                ),
                            ],
                            spacing=8,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                        ft.Text(
                            skill.description,
                            size=12,
                            color=palette.text_secondary,
                            max_lines=4,
                            overflow=ft.TextOverflow.ELLIPSIS,
                        ),
                    ],
                    spacing=5,
                    tight=True,
                    expand=True,
                ),
            ],
            spacing=12,
            vertical_alignment=ft.CrossAxisAlignment.START,
        ),
        bgcolor=palette.surface,
        border=ft.Border.all(1, palette.border),
        border_radius=12,
        padding=ft.Padding.all(14),
    )


def _skill_section(
    title: str,
    skills: list[SkillInfo],
    palette: Palette,
    *,
    empty_text: str,
) -> list[ft.Control]:
    controls: list[ft.Control] = [
        _section_label(f"{title} · {len(skills)}", palette)
    ]
    if skills:
        controls.extend(_skill_card(skill, palette) for skill in skills)
    else:
        controls.append(
            ft.Container(
                content=ft.Text(
                    empty_text,
                    size=12,
                    color=palette.text_tertiary,
                ),
                bgcolor=palette.surface,
                border=ft.Border.all(1, palette.border),
                border_radius=12,
                padding=ft.Padding.all(16),
            )
        )
    return controls


def SkillsPanel(
    palette: Palette,
    *,
    skills: tuple[SkillInfo, ...],
    user_skills_path: str,
) -> ft.Column:
    user_skills = [skill for skill in skills if skill.scope == "user"]
    project_skills = [skill for skill in skills if skill.scope == "project"]

    intro: list[ft.Control] = [
        ft.Text(
            "Skills are reusable instruction packs the agent can load on demand.",
            size=13,
            color=palette.text_secondary,
        ),
        ft.Container(
            content=ft.Row(
                [
                    ft.Icon(
                        ft.Icons.FOLDER_OPEN,
                        size=18,
                        color=palette.accent,
                    ),
                    ft.Column(
                        [
                            ft.Text(
                                "User skills directory",
                                size=11,
                                color=palette.text_tertiary,
                            ),
                            ft.Text(
                                user_skills_path or "~/.config/on-harness/skills",
                                size=11,
                                color=palette.text_secondary,
                                font_family="monospace",
                                selectable=True,
                                max_lines=1,
                                overflow=ft.TextOverflow.ELLIPSIS,
                            ),
                        ],
                        spacing=2,
                        tight=True,
                        expand=True,
                    ),
                ],
                spacing=10,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            bgcolor=palette.surface,
            border=ft.Border.all(1, palette.border),
            border_radius=12,
            padding=ft.Padding.all(14),
        ),
    ]
    body = [
        *intro,
        *_skill_section(
            "User skills",
            user_skills,
            palette,
            empty_text=(
                "No user skills installed yet. Add a SKILL.md under the "
                "directory above, then start a new session."
            ),
        ),
    ]
    if project_skills:
        body.extend(
            _skill_section(
                "Project skills",
                project_skills,
                palette,
                empty_text="",
            )
        )
    body.append(
        ft.Text(
            "Activate a skill from the composer with /skill/<name>.",
            size=11,
            color=palette.text_tertiary,
        )
    )
    return ft.Column(
        body,
        spacing=14,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )

import flet as ft
from config import Theme


def stat_card(icon_text, title, value, unit, color):
    return ft.Container(
        content=ft.Column(
            [
                ft.Row(
                    [
                        ft.Container(
                            content=ft.Text(icon_text, size=28),
                            bgcolor=f"{color}20",
                            border_radius=14,
                            padding=14,
                        ),
                        ft.Text(
                            title,
                            size=13,
                            color=Theme.TEXT_SECONDARY,
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                ),
                ft.Container(height=12),
                ft.Row(
                    [
                        ft.Text(
                            str(value),
                            size=34,
                            weight=ft.FontWeight.BOLD,
                            color=ft.Colors.WHITE,
                        ),
                        ft.Container(width=6),
                        ft.Text(
                            unit,
                            size=15,
                            color=Theme.TEXT_SECONDARY,
                        ),
                    ],
                ),
            ],
        ),
        bgcolor=Theme.BG_CARD,
        border_radius=18,
        padding=22,
        expand=True,
        animate=ft.Animation(200, ft.AnimationCurve.EASE_OUT),
        on_hover=_on_stat_hover,
    )


def _on_stat_hover(e):
    if e.data == "true":
        e.control.scale = 1.03
    else:
        e.control.scale = 1.0
    e.control.update()


def quick_action_card(icon, title, color, on_click_fn):
    return ft.Container(
        content=ft.Column(
            [
                ft.Container(
                    content=ft.Icon(icon, size=36, color=color),
                    bgcolor=f"{color}20",
                    border_radius=18,
                    padding=18,
                    animate=ft.Animation(250, ft.AnimationCurve.EASE_OUT),
                ),
                ft.Container(height=12),
                ft.Text(
                    title,
                    size=15,
                    weight=ft.FontWeight.W_500,
                    color=ft.Colors.WHITE,
                ),
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        bgcolor=Theme.BG_CARD,
        border_radius=18,
        border=ft.border.all(1.5, "transparent"),
        padding=22,
        expand=True,
        on_click=on_click_fn,
        on_hover=lambda e, c=color: _on_quick_hover(e, c),
        animate=ft.Animation(200, ft.AnimationCurve.EASE_OUT),
    )


def _on_quick_hover(e, color):
    if e.data == "true":
        e.control.scale = 1.05
        e.control.bgcolor = f"{color}18"
        e.control.border = ft.border.all(1.5, color)
    else:
        e.control.scale = 1.0
        e.control.bgcolor = Theme.BG_CARD
        e.control.border = ft.border.all(1.5, "transparent")
    e.control.update()

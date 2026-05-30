import flet as ft
from config import Theme


def build_settings(page: ft.Page):
    settings_ui = SettingsUI(page)
    return settings_ui.build()


class SettingsUI:
    def __init__(self, page: ft.Page):
        self.page = page

    def build(self):
        return ft.Column([
            ft.Row([ft.Icon(ft.Icons.SETTINGS_ROUNDED, size=30, color=ft.Colors.BLUE_GREY),
                    ft.Text("系统设置", size=26, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE)]),
            ft.Container(height=24),
            ft.Row([self._build_security_card(), self._build_about_card()],
                   spacing=20, vertical_alignment=ft.CrossAxisAlignment.START),
        ], scroll=ft.ScrollMode.AUTO)

    def _build_security_card(self):
        return ft.Container(
            content=ft.Column([
                ft.Row([ft.Icon(ft.Icons.SECURITY_ROUNDED, size=22, color=Theme.WARNING),
                        ft.Text("安全设置", size=18, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE)]),
                ft.Text("管理账号安全和密码", size=13, color=Theme.TEXT_MUTED),
                ft.Container(height=18),
                ft.ElevatedButton("修改密码", icon=ft.Icons.LOCK_RESET_ROUNDED,
                                  style=ft.ButtonStyle(bgcolor=Theme.BG_INPUT, color=ft.Colors.WHITE,
                                                       shape=ft.RoundedRectangleBorder(radius=10))),
                ft.Container(height=10),
                ft.Row([ft.Icon(ft.Icons.VERIFIED_USER, size=18, color=Theme.SUCCESS),
                        ft.Text("系统运行正常", size=13, color=Theme.TEXT_SECONDARY)]),
            ]),
            bgcolor=Theme.BG_CARD, border_radius=18, padding=22, expand=True,
        )

    def _build_about_card(self):
        return ft.Container(
            content=ft.Column([
                ft.Row([ft.Icon(ft.Icons.INFO_ROUNDED, size=22, color=Theme.SECONDARY),
                        ft.Text("关于系统", size=18, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE)]),
                ft.Container(height=14),
                ft.Row([ft.Text("系统版本", size=14, color=Theme.TEXT_SECONDARY, width=120),
                        ft.Text("v2.0.0", size=14, color=ft.Colors.WHITE)]),
                ft.Row([ft.Text("人脸检测", size=14, color=Theme.TEXT_SECONDARY, width=120),
                        ft.Text("YOLOv11", size=14, color=ft.Colors.WHITE)]),
                ft.Row([ft.Text("人脸识别", size=14, color=Theme.TEXT_SECONDARY, width=120),
                        ft.Text("InsightFace ArcFace 512D", size=14, color=ft.Colors.WHITE)]),
                ft.Row([ft.Text("关键点检测", size=14, color=Theme.TEXT_SECONDARY, width=120),
                        ft.Text("SCRFD", size=14, color=ft.Colors.WHITE)]),
                ft.Row([ft.Text("推理加速", size=14, color=Theme.TEXT_SECONDARY, width=120),
                        ft.Text("onnxruntime-gpu CUDA", size=14, color=ft.Colors.WHITE)]),
                ft.Row([ft.Text("UI框架", size=14, color=Theme.TEXT_SECONDARY, width=120),
                        ft.Text("Flet 0.28.3", size=14, color=ft.Colors.WHITE)]),
                ft.Row([ft.Text("数据库", size=14, color=Theme.TEXT_SECONDARY, width=120),
                        ft.Text("MySQL 8.0", size=14, color=ft.Colors.WHITE)]),
            ]),
            bgcolor=Theme.BG_CARD, border_radius=18, padding=22, expand=True,
        )

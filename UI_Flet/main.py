import flet as ft
import sys
import os
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import WINDOW_CONFIG, Theme
from services.auth import AuthState


def _preload_models_async():
    """后台线程预加载所有 AI 模型，避免首次打开摄像头时卡顿 3-10 秒。"""
    print('[Preload] Starting model preload in background...')
    try:
        # 1. YOLO 人脸检测（加载 best.pt）
        from services.face_service import get_yolo
        get_yolo()
        print('[Preload] YOLO ready')
    except Exception as e:
        print(f'[Preload] YOLO failed: {e}')

    try:
        # 2. InsightFace ArcFace + SCRFD（约 2-5 秒）
        from mysql.faceDB import _get_insightface
        _get_insightface()
        print('[Preload] InsightFace ready')
    except Exception as e:
        print(f'[Preload] InsightFace failed: {e}')

    try:
        # 3. 人脸特征缓存
        from services.face_service import refresh_features
        refresh_features()
        print('[Preload] Feature cache ready')
    except Exception as e:
        print(f'[Preload] Feature cache failed: {e}')

    print('[Preload] All models loaded')


def main(page: ft.Page):
    page.title = WINDOW_CONFIG["title"]
    page.window.width = WINDOW_CONFIG["width"]
    page.window.height = WINDOW_CONFIG["height"]
    page.window.min_width = WINDOW_CONFIG["min_width"]
    page.window.min_height = WINDOW_CONFIG["min_height"]
    page.padding = 0

    page.theme_mode = ft.ThemeMode.DARK
    page.theme = ft.Theme(
        color_scheme=ft.ColorScheme(
            primary=Theme.PRIMARY,
            on_primary=ft.Colors.WHITE,
            primary_container=Theme.PRIMARY_DARK,
            secondary=Theme.SECONDARY,
            surface=Theme.BG_SECONDARY,
            background=Theme.BG_PRIMARY,
        ),
        scaffold_bgcolor=Theme.BG_PRIMARY,
        appbar_theme=ft.AppBarTheme(
            bgcolor=Theme.BG_SECONDARY,
            color=ft.Colors.WHITE,
        ),
        card_theme=ft.CardTheme(
            color=Theme.BG_CARD,
            elevation=8,
            shape=ft.RoundedRectangleBorder(radius=20),
        ),
        elevated_button_theme=ft.ElevatedButtonTheme(
            shape=ft.RoundedRectangleBorder(radius=12),
        ),
    )

    # 保存回调到 page.data，让所有组件都能访问
    def show_login():
        from app.login_page import build_login_page
        root_container.content = build_login_page(page, on_login_success=show_main)
        page.update()

    def show_main():
        root_container.content = MainPageContent(page, on_logout=show_login)
        page.update()

    page.data = {"show_login": show_login, "show_main": show_main}

    root_container = ft.Container(expand=True)
    page.add(root_container)

    auth = AuthState()
    if auth.is_logged_in:
        show_main()
    else:
        show_login()

    # 后台预加载 AI 模型（YOLO + InsightFace），用户看到登录页时模型已在加载
    threading.Thread(target=_preload_models_async, daemon=True).start()


class MainPageContent(ft.Container):
    def __init__(self, page: ft.Page, on_logout=None):
        super().__init__(expand=True)
        self.page = page
        self.current_route = "/"

        self.sidebar = SideBar(page, on_nav_change=self._on_nav_change, on_logout=on_logout)

        # 暴露导航方法给子组件（如 dashboard 快捷卡片）
        page.data["navigate"] = self.navigate_to

        self.content_area = ft.Container(
            content=self._get_page_content("/"),
            expand=True,
            padding=28,
            animate=ft.Animation(300, ft.AnimationCurve.EASE_OUT),
        )

        # 暴露内容区引用给子组件（如考勤页面翻页刷新）
        page.data["content_area"] = self.content_area

        self.content = ft.Row(
            [
                self.sidebar,
                ft.VerticalDivider(width=1, color=Theme.TEXT_MUTED),
                ft.Column(
                    [
                        self._build_app_bar(),
                        self.content_area,
                    ],
                    expand=True,
                    spacing=0,
                ),
            ],
            expand=True,
            spacing=0,
        )

    def _build_app_bar(self):
        return ft.Container(
            content=ft.Row(
                [
                    ft.Row(
                        [
                            ft.Icon(ft.Icons.SEARCH, color=Theme.TEXT_SECONDARY, size=20),
                            ft.TextField(
                                hint_text="搜索...",
                                border=ft.InputBorder.NONE,
                                text_size=15,
                                width=260,
                                height=40,
                            ),
                        ],
                    ),
                    ft.Row(
                        [
                            ft.IconButton(
                                ft.Icons.NOTIFICATIONS_ROUNDED,
                                icon_color=Theme.TEXT_SECONDARY,
                                icon_size=22,
                            ),
                            ft.Container(
                                content=ft.CircleAvatar(
                                    content=ft.Icon(ft.Icons.PERSON, color=ft.Colors.WHITE, size=18),
                                    bgcolor=Theme.PRIMARY,
                                    radius=18,
                                ),
                            ),
                        ],
                        spacing=8,
                    ),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            ),
            bgcolor=Theme.BG_SECONDARY,
            padding=ft.padding.only(left=28, right=28, top=12, bottom=12),
        )

    def _get_page_content(self, route):
        if route == "/":
            from app.dashboard_page import build_dashboard
            return build_dashboard(self.page)
        elif route == "/detect":
            from app.face_detect import build_face_detect
            return build_face_detect(self.page)
        elif route == "/enroll":
            from app.face_enroll import build_face_enroll
            return build_face_enroll(self.page)
        elif route == "/attendance":
            from app.attendance import build_attendance
            return build_attendance(self.page)
        elif route == "/settings":
            from app.settings import build_settings
            return build_settings(self.page)
        elif route == "/admin":
            from app.admin_page import build_admin_page
            return build_admin_page(self.page)
        else:
            from app.dashboard_page import build_dashboard
            return build_dashboard(self.page)

    def navigate_to(self, route):
        """供子组件调用的路由导航方法（如 dashboard 快捷卡片）"""
        route_to_index = {"/": 0, "/detect": 1, "/enroll": 2, "/attendance": 3, "/settings": 4, "/admin": 5}
        index = route_to_index.get(route, 0)
        if route == self.current_route:
            return
        self.current_route = route
        self.sidebar.set_selected(index)
        self.content_area.content = self._get_page_content(route)
        self.content_area.update()
        self.page.update()

    def _on_nav_change(self, index):
        route_map = {0: "/", 1: "/detect", 2: "/enroll", 3: "/attendance", 4: "/settings", 5: "/admin"}
        new_route = route_map.get(index, "/")
        if new_route == self.current_route:
            return
        self.current_route = new_route
        self.sidebar.set_selected(index)
        self.content_area.content = self._get_page_content(new_route)
        self.content_area.update()
        self.page.update()


class SideBar(ft.Container):
    def __init__(self, page: ft.Page, on_nav_change=None, on_logout=None):
        super().__init__(
            width=280,
            bgcolor=Theme.BG_SECONDARY,
            padding=20,
            animate=ft.Animation(300, ft.AnimationCurve.EASE_OUT),
        )
        self.page = page
        self.on_nav_change = on_nav_change
        self.on_logout = on_logout
        self.selected_index = 0
        self.content = self._build()

    def _build(self):
        return ft.Column(
            [
                self._build_logo(),
                ft.Divider(color=Theme.TEXT_MUTED, height=1),
                self._build_nav_menu(),
                ft.Container(expand=True),
                self._build_user_card(),
            ],
            spacing=0,
            expand=True,
        )

    def _build_logo(self):
        return ft.Container(
            content=ft.Row(
                [
                    ft.Container(
                        content=ft.Icon(ft.Icons.TAG_FACES, size=36, color=Theme.PRIMARY),
                        bgcolor=f"{Theme.PRIMARY}20",
                        border_radius=12,
                        padding=10,
                    ),
                    ft.Column(
                        [
                            ft.Text("智能考勤", size=20, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
                            ft.Text("v1.0.0", size=11, color=Theme.TEXT_MUTED),
                        ],
                        spacing=2,
                    ),
                ],
                spacing=12,
            ),
            padding=ft.padding.only(bottom=20, top=10),
        )

    def _build_nav_menu(self):
        from config import NAV_ITEMS, ADMIN_NAV_ITEM
        from services.auth import AuthState
        items = []
        for i, item in enumerate(NAV_ITEMS):
            items.append(self._nav_item(item, i))
        # 管理员才显示系统管理菜单
        if AuthState().is_admin:
            admin_idx = len(NAV_ITEMS)
            items.append(self._nav_item(ADMIN_NAV_ITEM, admin_idx))
        return ft.Container(
            content=ft.Column(items, spacing=4),
            padding=ft.padding.only(top=20),
            expand=True,
        )

    def _nav_item(self, item, index):
        is_selected = index == self.selected_index
        return ft.Container(
            content=ft.Row(
                [
                    ft.Icon(
                        item["icon"],
                        color=ft.Colors.WHITE if is_selected else Theme.TEXT_SECONDARY,
                        size=22,
                    ),
                    ft.Text(
                        item["label"],
                        size=15,
                        color=ft.Colors.WHITE if is_selected else Theme.TEXT_SECONDARY,
                        weight=ft.FontWeight.W_600 if is_selected else ft.FontWeight.NORMAL,
                    ),
                ],
                spacing=12,
            ),
            bgcolor=Theme.PRIMARY if is_selected else "transparent",
            border_radius=12,
            padding=ft.padding.only(left=16, right=16, top=12, bottom=12),
            on_click=lambda e, idx=index: self._on_nav_click(idx),
            on_hover=lambda e, idx=index, sel=is_selected: self._on_hover(e, idx, sel),
            animate=ft.Animation(200, ft.AnimationCurve.EASE_OUT),
        )

    def _on_nav_click(self, index):
        if self.on_nav_change:
            self.on_nav_change(index)

    def _on_hover(self, e, index, is_selected):
        if not is_selected:
            if e.data == "true":
                e.control.bgcolor = f"{Theme.PRIMARY}20"
            else:
                e.control.bgcolor = "transparent"
            e.control.update()

    def _build_user_card(self):
        auth = AuthState()
        nickname = auth.nickname or "未登录"
        is_admin = auth.is_admin

        return ft.Container(
            content=ft.Row(
                [
                    ft.Container(
                        content=ft.Icon(ft.Icons.PERSON, color=ft.Colors.WHITE, size=20),
                        bgcolor=Theme.PRIMARY,
                        border_radius=20,
                        width=40,
                        height=40,
                        alignment=ft.alignment.center,
                    ),
                    ft.Column(
                        [
                            ft.Text(nickname, size=14, weight=ft.FontWeight.W_600, color=ft.Colors.WHITE),
                            ft.Container(
                                content=ft.Text(
                                    "管理员" if is_admin else "在线",
                                    size=11,
                                    color=Theme.SUCCESS,
                                ),
                                bgcolor=f"{Theme.SUCCESS}20",
                                border_radius=8,
                                padding=ft.padding.only(left=8, right=8, top=2, bottom=2),
                            ),
                        ],
                        spacing=4,
                    ),
                    ft.IconButton(
                        ft.Icons.LOGOUT_ROUNDED,
                        icon_color=Theme.TEXT_SECONDARY,
                        icon_size=20,
                        on_click=self._on_logout,
                    ),
                ],
                spacing=12,
            ),
            bgcolor=Theme.BG_CARD,
            border_radius=14,
            padding=14,
            margin=ft.margin.only(top=20),
        )

    def _on_logout(self, e):
        AuthState().logout()
        if self.on_logout:
            self.on_logout()

    def set_selected(self, index):
        self.selected_index = index
        self.content = self._build()
        self.update()


if __name__ == "__main__":
    ft.app(target=main)

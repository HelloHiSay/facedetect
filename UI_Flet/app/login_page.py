import flet as ft
from config import Theme


def build_login_page(page: ft.Page, on_login_success=None):
    login_ui = {
        "error_text": None,
        "phone_field": None,
        "password_field": None,
    }

    def do_login(username, password):
        from services.db import verify_user
        from services.auth import AuthState

        user = verify_user(username, password)
        if user is None:
            login_ui["error_text"].value = "用户名或密码错误"
            login_ui["error_text"].visible = True
            page.update()
            return

        AuthState().login(
            username=user.get('username', username),
            nickname=user.get('nick_name', username),
            avatar_path=user.get('avatar', ''),
            register_time=user.get('register_time', ''),
            is_admin=user.get('is_admin', 0) == 1,
        )

        if on_login_success:
            on_login_success()

    def on_login_click(e):
        username = login_ui["phone_field"].value.strip()
        password = login_ui["password_field"].value.strip()

        if not username or not password:
            login_ui["error_text"].value = "用户名和密码不能为空"
            login_ui["error_text"].visible = True
            page.update()
            return

        do_login(username, password)

    error_text = ft.Text("", size=15, color=Theme.ERROR, visible=False, weight=ft.FontWeight.BOLD)
    login_ui["error_text"] = error_text

    phone_field = ft.TextField(
        label="用户名",
        prefix_icon=ft.Icons.PERSON_ROUNDED,
        keyboard_type=ft.KeyboardType.TEXT,
        border_radius=12,
        text_size=15,
        height=55,
        on_submit=on_login_click,
    )
    login_ui["phone_field"] = phone_field

    password_field = ft.TextField(
        label="密码",
        prefix_icon=ft.Icons.LOCK_ROUNDED,
        password=True,
        can_reveal_password=True,
        border_radius=12,
        text_size=15,
        height=55,
        on_submit=on_login_click,
    )
    login_ui["password_field"] = password_field

    left_panel = ft.Container(
        content=ft.Column(
            [
                ft.Container(
                    content=ft.Icon(ft.Icons.TAG_FACES, size=100, color=Theme.PRIMARY),
                    bgcolor=f"{Theme.PRIMARY}15",
                    border_radius=30,
                    padding=30,
                    animate=ft.Animation(2000, ft.AnimationCurve.EASE_OUT),
                ),
                ft.Container(height=30),
                ft.Text(
                    "智能人脸考勤系统",
                    size=34,
                    weight=ft.FontWeight.BOLD,
                    color=ft.Colors.WHITE,
                    text_align=ft.TextAlign.CENTER,
                ),
                ft.Container(height=8),
                ft.Text(
                    "基于AI的人脸识别解决方案",
                    size=17,
                    color=Theme.TEXT_SECONDARY,
                    text_align=ft.TextAlign.CENTER,
                ),
                ft.Container(height=20),
                ft.Row(
                    [
                        ft.Container(
                            content=ft.Text("安全可靠", size=13, color=Theme.TEXT_MUTED),
                            bgcolor=f"{Theme.SUCCESS}20",
                            border_radius=10,
                            padding=ft.padding.only(left=12, right=12, top=6, bottom=6),
                        ),
                        ft.Container(
                            content=ft.Text("快速识别", size=13, color=Theme.TEXT_MUTED),
                            bgcolor=f"{Theme.WARNING}20",
                            border_radius=10,
                            padding=ft.padding.only(left=12, right=12, top=6, bottom=6),
                        ),
                        ft.Container(
                            content=ft.Text("数据统计", size=13, color=Theme.TEXT_MUTED),
                            bgcolor=f"{Theme.PRIMARY}20",
                            border_radius=10,
                            padding=ft.padding.only(left=12, right=12, top=6, bottom=6),
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.CENTER,
                    spacing=12,
                ),
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        expand=1,
        padding=50,
        border_radius=ft.border_radius.only(top_right=40, bottom_right=40),
        bgcolor=Theme.BG_SECONDARY,
    )

    right_panel = ft.Container(
        content=ft.Column(
            [
                ft.Column(
                    [
                        ft.Text(
                            "欢迎回来",
                            size=30,
                            weight=ft.FontWeight.BOLD,
                            color=ft.Colors.WHITE,
                        ),
                        ft.Text(
                            "请登录您的账号继续使用",
                            size=15,
                            color=Theme.TEXT_SECONDARY,
                        ),
                    ],
                    spacing=4,
                ),
                ft.Container(height=30),
                phone_field,
                password_field,
                error_text,
                ft.Container(height=4),
                ft.Row(
                    [
                        ft.Checkbox(
                            label="记住密码",
                            fill_color=Theme.PRIMARY,
                            check_color=ft.Colors.WHITE,
                        ),
                        ft.TextButton(
                            "忘记密码？",
                            style=ft.ButtonStyle(color=Theme.PRIMARY),
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                ),
                ft.Container(height=12),
                ft.Container(
                    content=ft.ElevatedButton(
                        "登  录",
                        width=420,
                        height=52,
                        style=ft.ButtonStyle(
                            bgcolor=Theme.PRIMARY,
                            color=ft.Colors.WHITE,
                            text_style=ft.TextStyle(size=17, weight=ft.FontWeight.BOLD),
                            shape=ft.RoundedRectangleBorder(radius=12),
                        ),
                        on_click=on_login_click,
                    ),
                    animate=ft.Animation(300, ft.AnimationCurve.EASE_OUT),
                ),
                ft.Container(height=24),
                ft.Row(
                    [
                        ft.Text("还没有账号？", color=Theme.TEXT_SECONDARY, size=14),
                        ft.TextButton(
                            "立即注册",
                            style=ft.ButtonStyle(color=Theme.ACCENT),
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.CENTER,
                ),
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=6,
            width=420,
        ),
        expand=1,
        padding=60,
    )

    return ft.Container(
        content=ft.Row(
            [left_panel, right_panel],
            expand=True,
        ),
        expand=True,
        gradient=ft.LinearGradient(
            begin=ft.alignment.top_left,
            end=ft.alignment.bottom_right,
            colors=[Theme.BG_PRIMARY, Theme.BG_SECONDARY, Theme.BG_CARD],
        ),
    )

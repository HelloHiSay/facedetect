import flet as ft
import datetime
from config import Theme
from components.cards import stat_card, quick_action_card


def build_dashboard(page: ft.Page):
    from services.db import get_dashboard_stats
    from services.auth import AuthState

    auth = AuthState()
    nav = page.data.get("navigate", lambda r: None)
    stats = get_dashboard_stats(admin_username=auth.username)
    today = datetime.date.today()
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    weekday_str = weekdays[today.weekday()]
    date_str = f"{today.year}年{today.month}月{today.day}日"

    greeting = "早上好" if datetime.datetime.now().hour < 12 else ("下午好" if datetime.datetime.now().hour < 18 else "晚上好")

    return ft.Column(
        [
            ft.Row(
                [
                    ft.Column(
                        [
                            ft.Text(
                                f"{greeting}，{auth.nickname}",
                                size=26,
                                weight=ft.FontWeight.BOLD,
                                color=ft.Colors.WHITE,
                            ),
                            ft.Text(
                                f"今天是 {date_str}，{weekday_str}",
                                size=15,
                                color=Theme.TEXT_SECONDARY,
                            ),
                        ],
                        spacing=4,
                    ),
                ],
            ),
            ft.Container(height=25),

            ft.Row(
                [
                    stat_card("📊", "今日出勤", stats["today_attendance"], "人", Theme.PRIMARY),
                    stat_card("✅", "打卡成功", stats["punch_success"], "人", Theme.SUCCESS),
                    stat_card("⏰", "迟到人数", stats["late_count"], "人", Theme.WARNING),
                    stat_card("❌", "未打卡", stats["miss_count"], "人", Theme.ERROR),
                ],
                spacing=16,
            ),

            ft.Container(height=30),

            ft.Text(
                "快捷操作",
                size=19,
                weight=ft.FontWeight.BOLD,
                color=ft.Colors.WHITE,
            ),

            ft.Container(height=14),

            ft.Row(
                [
                    quick_action_card(
                        ft.Icons.TAG_FACES,
                        "人脸识别",
                        Theme.PRIMARY,
                        lambda e: nav("/detect"),
                    ),
                    quick_action_card(
                        ft.Icons.CAMERA_ALT_ROUNDED,
                        "人脸录入",
                        Theme.SECONDARY,
                        lambda e: nav("/enroll"),
                    ),
                    quick_action_card(
                        ft.Icons.CALENDAR_MONTH_ROUNDED,
                        "考勤记录",
                        Theme.ACCENT,
                        lambda e: nav("/attendance"),
                    ),
                    quick_action_card(
                        ft.Icons.SETTINGS_ROUNDED,
                        "系统设置",
                        ft.Colors.BLUE_GREY,
                        lambda e: nav("/settings"),
                    ),
                ],
                spacing=16,
            ),

            ft.Container(height=30),

            ft.Text(
                "最近动态",
                size=19,
                weight=ft.FontWeight.BOLD,
                color=ft.Colors.WHITE,
            ),
            ft.Container(height=14),
            _build_recent_activity(),
        ],
        scroll=ft.ScrollMode.AUTO,
    )


def _build_recent_activity():
    from services.db import get_attendance_records
    records = get_attendance_records(page=1, page_size=10)
    activities = []
    for r in records:
        name = r.get('real_name', '未知')
        status = r.get('status', 1)
        if status == 1:
            action = "人脸识别打卡成功"
            color = Theme.SUCCESS
        elif status == 2:
            action = "迟到打卡"
            color = Theme.WARNING
        else:
            action = "异常打卡"
            color = Theme.ERROR
        clock_time = str(r.get('clock_time', '-'))
        activities.append({"name": name, "action": action, "time": clock_time, "color": color})
    if not activities:
        activities = [{"name": "系统", "action": "暂无打卡记录", "time": "-", "color": Theme.TEXT_MUTED}]

    return ft.Container(
        content=ft.Column(
            [
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Container(
                                content=ft.Container(
                                    width=8,
                                    height=8,
                                    bgcolor=act["color"],
                                    border_radius=4,
                                ),
                                margin=ft.margin.only(right=12),
                            ),
                            ft.Text(act["name"], size=15, weight=ft.FontWeight.W_600, color=ft.Colors.WHITE, width=80),
                            ft.Text(act["action"], size=14, color=Theme.TEXT_SECONDARY, expand=True),
                            ft.Text(act["time"], size=13, color=Theme.TEXT_MUTED),
                        ],
                    ),
                    padding=ft.padding.only(top=12, bottom=12),
                )
                for act in activities
            ],
        ),
        bgcolor=Theme.BG_CARD,
        border_radius=18,
        padding=20,
    )

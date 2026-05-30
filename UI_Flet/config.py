import flet as ft

class Theme:
    PRIMARY = "#6366f1"
    PRIMARY_DARK = "#4f46e5"
    SECONDARY = "#8b5cf6"
    ACCENT = "#ec4899"
    SUCCESS = "#10b981"
    WARNING = "#f59e0b"
    ERROR = "#ef4444"

    BG_PRIMARY = "#0f0f23"
    BG_SECONDARY = "#1a1a2e"
    BG_CARD = "#16213e"
    BG_INPUT = "#1e1e3f"

    TEXT_PRIMARY = "#ffffff"
    TEXT_SECONDARY = "#a1a1aa"
    TEXT_MUTED = "#71717a"

WINDOW_CONFIG = {
    "title": "人脸识别考勤系统",
    "width": 1400,
    "height": 900,
    "min_width": 1200,
    "min_height": 700,
}

NAV_ITEMS = [
    {"icon": ft.Icons.HOME_ROUNDED, "label": "首页", "route": "/"},
    {"icon": ft.Icons.TAG_FACES, "label": "人脸识别", "route": "/detect"},
    {"icon": ft.Icons.PERSON_ADD_ROUNDED, "label": "人脸录入", "route": "/enroll"},
    {"icon": ft.Icons.CALENDAR_MONTH_ROUNDED, "label": "考勤记录", "route": "/attendance"},
    {"icon": ft.Icons.SETTINGS_ROUNDED, "label": "设置", "route": "/settings"},
]

ADMIN_NAV_ITEM = {"icon": ft.Icons.ADMIN_PANEL_SETTINGS, "label": "系统管理", "route": "/admin"}

import flet as ft
import os
from config import Theme


def build_attendance(page: ft.Page):
    attendance_ui = AttendanceUI(page)
    return attendance_ui.build()


class AttendanceUI:
    def __init__(self, page: ft.Page):
        self.page = page
        self.current_page = 1
        self.page_size = 20
        self.date_from = ""
        self.date_to = ""
        self._save_path = ""

        # 文件保存选择器
        self.save_picker = ft.FilePicker(on_result=self._on_save_path)
        page.overlay.append(self.save_picker)

    def build(self):
        from services.db import get_attendance_records, get_attendance_count
        from services.auth import AuthState

        auth = AuthState()
        records = get_attendance_records(
            self.current_page, self.page_size,
            admin_username=auth.username,
            date_from=self.date_from or None,
            date_to=self.date_to or None,
        )
        total_count = get_attendance_count(
            admin_username=auth.username,
            date_from=self.date_from or None,
            date_to=self.date_to or None,
        )

        # 筛选控件
        self.date_from_field = ft.TextField(
            width=150, height=42, border_radius=10,
            hint_text="开始日期", value=self.date_from,
            text_size=14,
        )
        self.date_to_field = ft.TextField(
            width=150, height=42, border_radius=10,
            hint_text="结束日期", value=self.date_to,
            text_size=14,
        )

        filter_btn = ft.ElevatedButton(
            "筛选",
            icon=ft.Icons.SEARCH,
            style=ft.ButtonStyle(
                bgcolor=Theme.PRIMARY, color=ft.Colors.WHITE,
                shape=ft.RoundedRectangleBorder(radius=10),
            ),
            on_click=lambda e: self._apply_filter(),
        )
        export_btn = ft.ElevatedButton(
            "导出 CSV",
            icon=ft.Icons.FILE_DOWNLOAD_ROUNDED,
            style=ft.ButtonStyle(
                bgcolor=Theme.ACCENT, color=ft.Colors.WHITE,
                shape=ft.RoundedRectangleBorder(radius=10),
            ),
            on_click=lambda e: self._export_csv(),
        )

        # 状态文字
        self.status_text = ft.Text("", size=13, color=Theme.TEXT_SECONDARY)

        return ft.Column(
            [
                ft.Row(
                    [
                        ft.Icon(ft.Icons.CALENDAR_MONTH_ROUNDED, size=30, color=Theme.ACCENT),
                        ft.Text("考勤记录", size=26, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
                        ft.Container(expand=True),
                        ft.Container(
                            content=ft.Text(f"共 {total_count} 条记录", size=14, color=Theme.TEXT_SECONDARY),
                            bgcolor=Theme.BG_CARD,
                            border_radius=10,
                            padding=ft.padding.only(left=14, right=14, top=8, bottom=8),
                        ),
                    ],
                ),
                ft.Container(height=14),

                # 筛选与导出栏
                ft.Row([
                    ft.Text("日期:", size=14, color=Theme.TEXT_SECONDARY),
                    self.date_from_field,
                    ft.Text("~", size=14, color=Theme.TEXT_MUTED),
                    self.date_to_field,
                    filter_btn,
                    ft.Container(width=20),
                    export_btn,
                    self.status_text,
                ]),
                ft.Container(height=16),

                ft.Container(
                    content=ft.Column(
                        [
                            self._build_table_header(),
                            ft.Divider(color=Theme.TEXT_MUTED, height=1),
                            *[self._build_table_row(r) for r in records],
                        ],
                    ),
                    bgcolor=Theme.BG_CARD,
                    border_radius=18,
                    padding=20,
                ),

                ft.Container(height=16),
                self._build_pagination(total_count),
            ],
            scroll=ft.ScrollMode.AUTO,
        )

    def _build_table_header(self):
        return ft.Row(
            [
                ft.Text("ID", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=40),
                ft.Text("姓名", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=80),
                ft.Text("部门", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=70),
                ft.Text("打卡时间", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, expand=True),
                ft.Text("管理员", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=80),
                ft.Text("状态", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=60),
            ],
        )

    def _build_table_row(self, record):
        record_id = record.get('id', '-')
        name = record.get('real_name', '-')
        dept = record.get('department', '-')
        admin_user = record.get('admin_username', '-')
        punch_time = str(record.get('clock_time', '-'))
        status = record.get('status', 1)

        status_color = Theme.SUCCESS if status == 1 else (Theme.WARNING if status == 2 else Theme.ERROR)
        status_text = "正常" if status == 1 else ("迟到" if status == 2 else "异常")
        status_bg = f"{status_color}20"

        return ft.Container(
            content=ft.Row(
                [
                    ft.Text(str(record_id), size=14, color=Theme.TEXT_SECONDARY, width=40),
                    ft.Text(name, size=14, color=ft.Colors.WHITE, width=80),
                    ft.Text(dept, size=13, color=Theme.TEXT_SECONDARY, width=70),
                    ft.Text(str(punch_time), size=13, color=Theme.TEXT_SECONDARY, expand=True),
                    ft.Text(admin_user, size=13, color=Theme.TEXT_MUTED, width=80),
                    ft.Container(
                        content=ft.Text(status_text, size=12, color=status_color),
                        bgcolor=status_bg,
                        border_radius=8,
                        padding=ft.padding.only(left=8, right=8, top=4, bottom=4),
                        width=60,
                        alignment=ft.alignment.center,
                    ),
                ],
            ),
            padding=ft.padding.only(top=10, bottom=10),
            border_radius=8,
            on_hover=self._on_row_hover,
            animate=ft.Animation(150, ft.AnimationCurve.EASE_OUT),
        )

    def _on_row_hover(self, e):
        if e.data == "true":
            e.control.bgcolor = f"{Theme.PRIMARY}15"
        else:
            e.control.bgcolor = "transparent"
        e.control.update()

    def _build_pagination(self, total_count):
        total_pages = max(1, (total_count + self.page_size - 1) // self.page_size)
        return ft.Container(
            content=ft.Row(
                [
                    ft.IconButton(
                        ft.Icons.CHEVRON_LEFT,
                        icon_color=Theme.TEXT_SECONDARY,
                        on_click=lambda e: self._change_page(-1),
                        disabled=self.current_page <= 1,
                    ),
                    ft.Text(
                        f"第 {self.current_page} / {total_pages} 页",
                        size=14,
                        color=Theme.TEXT_SECONDARY,
                    ),
                    ft.IconButton(
                        ft.Icons.CHEVRON_RIGHT,
                        icon_color=Theme.TEXT_SECONDARY,
                        on_click=lambda e: self._change_page(1),
                        disabled=self.current_page >= total_pages,
                    ),
                ],
                alignment=ft.MainAxisAlignment.CENTER,
            ),
            padding=ft.padding.only(top=8),
        )

    def _apply_filter(self):
        self.date_from = self.date_from_field.value.strip()
        self.date_to = self.date_to_field.value.strip()
        self.current_page = 1
        self._rebuild()

    def _change_page(self, delta):
        from services.db import get_attendance_count
        from services.auth import AuthState
        auth = AuthState()
        total_count = get_attendance_count(
            admin_username=auth.username,
            date_from=self.date_from or None,
            date_to=self.date_to or None,
        )
        total_pages = max(1, (total_count + self.page_size - 1) // self.page_size)
        new_page = self.current_page + delta
        if 1 <= new_page <= total_pages:
            self.current_page = new_page
            self._rebuild()

    def _rebuild(self):
        content_area = self.page.data.get("content_area")
        if content_area:
            content_area.content = build_attendance(self.page)
            content_area.update()
            self.page.update()

    def _export_csv(self):
        """打开导出选项对话框"""
        from services.db import get_departments
        depts = get_departments()

        self._exp_date_from = ft.TextField(width=130, height=38, border_radius=8, hint_text="开始日期", text_size=13)
        self._exp_date_to = ft.TextField(width=130, height=38, border_radius=8, hint_text="结束日期", text_size=13)
        self._exp_dept = ft.Dropdown(
            width=150, border_radius=8,
            options=[ft.dropdown.Option("全部","全部")] + [ft.dropdown.Option(d,d) for d in depts],
            value="全部",
        )
        self._exp_status = ft.Dropdown(
            width=130, border_radius=8,
            options=[ft.dropdown.Option(k, v) for k, v in
                     [("全部", "全部状态"), ("1", "正常"), ("2", "迟到"), ("3", "早退"), ("4", "缺勤"), ("5", "请假")]],
            value="全部",
        )
        self._exp_name = ft.TextField(width=200, height=38, border_radius=8, hint_text="文件名前缀(可选)", text_size=13)

        def do_export(e):
            dlg.open = False
            self.page.update()
            import datetime
            dept = self._exp_dept.value if self._exp_dept.value != "全部" else None
            status = int(self._exp_status.value) if self._exp_status.value != "全部" else None
            prefix = self._exp_name.value.strip() or "attendance"
            dept_str = dept or "all"
            today = datetime.date.today().strftime('%Y-%m')
            fname = f"{prefix}_{dept_str}_{today}.csv"
            self.save_picker.save_file(
                dialog_title="选择导出位置",
                file_name=fname,
                allowed_extensions=["csv"],
            )
            self._export_filters = (dept, self._exp_date_from.value.strip() or None,
                                     self._exp_date_to.value.strip() or None, status)

        dlg = ft.AlertDialog(
            title=ft.Text("导出考勤 CSV", weight=ft.FontWeight.BOLD),
            content=ft.Column([
                ft.Text("选择导出范围（留空则导出全部）", size=13, color=Theme.TEXT_SECONDARY),
                ft.Row([ft.Text("部门:", size=13, color=Theme.TEXT_SECONDARY), self._exp_dept]),
                ft.Row([ft.Text("日期:", size=13, color=Theme.TEXT_SECONDARY),
                        self._exp_date_from, ft.Text("~", size=13), self._exp_date_to]),
                ft.Row([ft.Text("状态:", size=13, color=Theme.TEXT_SECONDARY), self._exp_status]),
                ft.Row([ft.Text("文件名:", size=13, color=Theme.TEXT_SECONDARY), self._exp_name]),
            ], width=380, height=260),
            actions=[
                ft.TextButton("取消", on_click=lambda e: self._close_dlg(dlg)),
                ft.ElevatedButton("选择保存位置", style=ft.ButtonStyle(bgcolor=Theme.ACCENT, color=ft.Colors.WHITE), on_click=do_export),
            ],
        )
        self.page.open(dlg)

    def _close_dlg(self, dlg):
        dlg.open = False; self.page.update()

    def _on_save_path(self, r):
        if not r.path: return
        import os
        from services.db import export_attendance_csv
        from services.auth import AuthState

        auth = AuthState()
        path = r.path
        if not path.endswith('.csv'): path += '.csv'

        dept, df, dt, status = getattr(self, '_export_filters', (None, None, None, None))
        try:
            export_attendance_csv(path, admin_username=auth.username,
                                  date_from=df, date_to=dt,
                                  department=dept, status=status)
            self.status_text.value = f"已导出: {os.path.basename(path)}"
            self.status_text.color = Theme.SUCCESS
        except Exception as ex:
            self.status_text.value = f"导出失败: {ex}"
            self.status_text.color = Theme.ERROR
        self.page.update()

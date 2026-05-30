import flet as ft
from config import Theme


def build_admin_page(page: ft.Page):
    admin_ui = AdminUI(page)
    return admin_ui.build()


class AdminUI:
    def __init__(self, page: ft.Page):
        self.page = page
        self.active_tab = "users"
        self.content_container = ft.Container(expand=True)
        self._tab_buttons = ft.Row([], spacing=12)

    def build(self):
        self._refresh_tab_buttons()
        self._build_tab_content()
        return ft.Column(
            [
                ft.Row([
                    ft.Icon(ft.Icons.ADMIN_PANEL_SETTINGS, size=30, color=Theme.PRIMARY),
                    ft.Text("系统管理", size=26, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
                ]),
                ft.Container(height=20),
                self._tab_buttons,
                ft.Container(height=16),
                self.content_container,
            ],
            scroll=ft.ScrollMode.AUTO,
        )

    # ==================== 标签按钮 ====================

    def _refresh_tab_buttons(self):
        from services.auth import AuthState
        is_admin = AuthState().username == 'admin'
        tabs = [
            ("用户管理", "users"),
            ("员工管理", "employees"),
            ("考勤记录", "attendance"),
        ]
        if is_admin:
            tabs.append(("部门管理", "departments"))
        buttons = []
        for label, key in tabs:
            is_active = self.active_tab == key
            buttons.append(
                ft.ElevatedButton(
                    label,
                    style=ft.ButtonStyle(
                        bgcolor=Theme.PRIMARY if is_active else "transparent",
                        color=ft.Colors.WHITE if is_active else Theme.TEXT_SECONDARY,
                        shape=ft.RoundedRectangleBorder(radius=10),
                    ),
                    on_click=lambda e, k=key: self._switch_tab(k),
                )
            )
        self._tab_buttons.controls = buttons

    def _switch_tab(self, tab_key):
        if self.active_tab == tab_key:
            return
        self.active_tab = tab_key
        self._refresh_tab_buttons()
        self._build_tab_content()
        self.page.update()

    def _build_tab_content(self):
        if self.active_tab == "users":
            self._build_users_tab()
        elif self.active_tab == "employees":
            self._build_employees_tab()
        elif self.active_tab == "departments":
            self._build_departments_tab()
        else:
            self._build_attendance_tab()

    # ==================== 对话框工具方法 ====================

    def _show_dialog(self, dlg):
        self._dlg = dlg
        self.page.open(dlg)

    def _close_dialog(self):
        if hasattr(self, '_dlg') and self._dlg:
            self._dlg.open = False
        self.page.update()

    # ==================== 用户管理 ====================

    def _build_users_tab(self):
        from services.db import get_all_users
        from services.auth import AuthState
        auth = AuthState()
        users = get_all_users()
        # 部门管理员只能看到自己的用户
        if auth.username != 'admin':
            users = [u for u in users if str(u.get('username', '')) == auth.username]

        is_super = auth.username == 'admin'
        header = ft.Row([
            ft.Text("用户名", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=85),
            ft.Text("昵称", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=70),
            ft.Text("部门", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=95),
            ft.Text("创建时间", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=145),
            ft.Text("操作", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED),
        ])

        rows = []
        for u in users:
            rows.append(self._build_user_row(u, is_super))

        add_label = "添加管理员" if is_super else "我的信息"
        add_action = self._add_user_dialog if is_super else self._edit_self_dialog
        add_btn = ft.ElevatedButton(
            add_label, icon=ft.Icons.PERSON_ADD,
            style=ft.ButtonStyle(bgcolor=Theme.SUCCESS, color=ft.Colors.WHITE, shape=ft.RoundedRectangleBorder(radius=10)),
            on_click=lambda e: add_action(),
        )

        self.content_container.content = ft.Container(
            content=ft.Column([add_btn, ft.Container(height=12),
                               header, ft.Divider(color=Theme.TEXT_MUTED, height=1)] + rows),
            bgcolor=Theme.BG_CARD, border_radius=18, padding=20,
        )

    def _build_user_row(self, u, is_super=False):
        uid = u.get('id'); uname = u.get('username', '')
        dept = u.get('department', '') or '未分配'

        def mkedit(user): return lambda e, u=user: self._edit_user(u)
        def mkdept(user): return lambda e, u=user: self._assign_dept(u)
        def mkdel(uid_val): return lambda e, uid=uid_val: self._delete_user_dialog(uid)

        btns = [ft.IconButton(ft.Icons.EDIT, icon_size=16, icon_color=Theme.PRIMARY,
                               on_click=mkedit(u))]
        if is_super and uname != 'admin':
            btns.append(ft.IconButton(ft.Icons.BUSINESS, icon_size=16, icon_color=Theme.SECONDARY,
                                       on_click=mkdept(u)))
            btns.append(ft.IconButton(ft.Icons.DELETE, icon_size=16, icon_color=Theme.ERROR,
                                       on_click=mkdel(uid)))

        # 部门标签样式：已分配深蓝灰+浅蓝字 / 未分配深灰+浅灰字
        is_assigned = dept != '未分配'
        dept_bg = "#263554" if is_assigned else "#2F3545"
        dept_color = "#8FB3FF" if is_assigned else "#AEB6C7"

        return ft.Container(
            content=ft.Row([
                ft.Text(uname, width=85, size=14, color=ft.Colors.WHITE),
                ft.Text(u.get('nick_name', ''), width=70, size=14, color=ft.Colors.WHITE),
                ft.Container(
                    content=ft.Text(dept, size=12, color=dept_color, weight=ft.FontWeight.W_500),
                    bgcolor=dept_bg, border_radius=8,
                    padding=ft.padding.only(left=10, right=10, top=4, bottom=4),
                ),
                ft.Text(str(u.get('register_time', ''))[:16], width=145, size=12, color=Theme.TEXT_SECONDARY),
                ft.Row(btns, spacing=2),
            ]),
            padding=ft.padding.only(top=7, bottom=7), border_radius=8,
        )

    def _edit_self_dialog(self):
        from services.auth import AuthState
        a = AuthState()
        from services.db import get_all_users
        users = get_all_users(); u = next((x for x in users if x.get('username') == a.username), {})
        self._edit_user(u)

    def _assign_dept(self, user):
        from services.db import update_user_admin, get_departments, add_department
        uid = user.get('id'); cur_dept = user.get('department', '') or ''
        depts = get_departments()

        # 部门下拉（支持搜索和输入）
        dd = ft.Dropdown(
            width=280, border_radius=10,
            hint_text="搜索或选择部门",
            options=[ft.dropdown.Option(d, d) for d in depts],
            value=cur_dept if cur_dept in depts else None,
            enable_filter=True, enable_search=True,
            autofocus=True,
        )

        def refresh_dropdown():
            new_depts = get_departments()
            dd.options = [ft.dropdown.Option(d, d) for d in new_depts]
            dd.update()

        er = ft.Text("", color=Theme.ERROR, visible=False)
        success_text = ft.Text("", color=Theme.SUCCESS, visible=False)

        # 新建部门
        new_field = ft.TextField(label="新部门名称", width=280, height=40, border_radius=10, visible=False)
        def show_new_field(e):
            new_field.visible = True; new_field.value = ''; new_field.update()
        def create_dept(e):
            name = new_field.value.strip()
            if not name: return
            add_department(name)
            refresh_dropdown()
            dd.value = name
            new_field.visible = False
            dd.update(); new_field.update()

        def save(e):
            d = dd.value
            if not d: er.value = "请选择或创建部门"; er.visible = True; self.page.update(); return
            update_user_admin(uid, department=d)
            success_text.value = f"部门分配成功: {d}"; success_text.color = Theme.SUCCESS; success_text.visible = True
            self.page.update()
            import time; time.sleep(0.8)
            self._dlg.open = False; self._build_users_tab(); self.page.update()

        # 管理部门按钮
        def open_mgmt(e):
            self._dept_mgmt_dialog(dd, refresh_dropdown)

        new_btn = ft.TextButton("+ 新建部门", style=ft.ButtonStyle(color=Theme.ACCENT), on_click=show_new_field)
        create_btn = ft.TextButton("创建", style=ft.ButtonStyle(color=Theme.SUCCESS),
                                    on_click=create_dept, visible=False)
        mgmt_btn = ft.TextButton("管理部门", style=ft.ButtonStyle(color=Theme.WARNING), on_click=open_mgmt)

        dlg = ft.AlertDialog(
            title=ft.Text(f"分配部门: {user.get('username')}", weight=ft.FontWeight.BOLD),
            content=ft.Column([
                ft.Text("选择部门、创建或管理", size=13, color=Theme.TEXT_SECONDARY),
                ft.Container(height=8), dd,
                ft.Row([new_btn, mgmt_btn], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Row([create_btn], visible=False),
                new_field, er, success_text,
            ], width=300, height=200),
            actions=[
                ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                ft.ElevatedButton("保存", style=ft.ButtonStyle(bgcolor=Theme.PRIMARY, color=ft.Colors.WHITE), on_click=save),
            ],
        )
        self._show_dialog(dlg)

    def _dept_mgmt_dialog(self, parent_dd, refresh_fn):
        """部门管理弹窗（查看/删除）"""
        from services.db import get_departments, delete_department
        depts = get_departments()
        msg = ft.Text("", size=13, color=Theme.TEXT_SECONDARY)

        rows = []
        for d in depts:
            def mkdel(name): return lambda e, n=name: self._confirm_delete_dept(n, rows_container, parent_dd, refresh_fn)
            rows.append(ft.Container(
                content=ft.Row([
                    ft.Text(d, size=14, color=ft.Colors.WHITE, expand=True),
                    ft.IconButton(ft.Icons.DELETE, icon_size=18, icon_color=Theme.ERROR, on_click=mkdel(d)),
                ]),
                padding=ft.padding.only(top=5, bottom=5),
                border_radius=6,
            ))

        rows_container = ft.Column(rows, scroll=ft.ScrollMode.AUTO, height=250)
        content = ft.Column([
            ft.Text(f"共 {len(depts)} 个部门", size=13, color=Theme.TEXT_SECONDARY),
            ft.Container(height=8),
            ft.Divider(color=Theme.TEXT_MUTED, height=1),
            rows_container,
            ft.Container(height=8),
            msg,
        ], width=300)

        def close(e):
            dlg.open = False; self.page.update()

        dlg = ft.AlertDialog(
            title=ft.Text("部门管理", weight=ft.FontWeight.BOLD),
            content=content,
            actions=[ft.TextButton("关闭", on_click=close)],
        )
        self.page.open(dlg)

    def _confirm_delete_dept(self, dept_name, rows_container, parent_dd, refresh_fn):
        """确认删除部门"""
        from services.db import delete_department

        def do_delete(e):
            ok, reason = delete_department(dept_name)
            if ok:
                refresh_fn()
                dlg.open = False
                # 重建管理部门列表
                self._dept_mgmt_rebuild(rows_container, parent_dd, refresh_fn)
            else:
                err_dlg = ft.AlertDialog(
                    title=ft.Text("无法删除", weight=ft.FontWeight.BOLD),
                    content=ft.Text(reason),
                    actions=[ft.TextButton("确定", on_click=lambda e: (setattr(err_dlg, 'open', False), self.page.update()))],
                )
                dlg.open = False
                self.page.open(err_dlg)
            self.page.update()

        dlg = ft.AlertDialog(
            title=ft.Text("确认删除", weight=ft.FontWeight.BOLD),
            content=ft.Text(f"确定要删除部门「{dept_name}」吗？\n\n如果该部门有关联的管理员、员工或考勤数据，将无法删除。"),
            actions=[
                ft.TextButton("取消", on_click=lambda e: (setattr(dlg, 'open', False), self.page.update())),
                ft.ElevatedButton("确认删除", style=ft.ButtonStyle(bgcolor=Theme.ERROR, color=ft.Colors.WHITE), on_click=do_delete),
            ],
        )
        self.page.open(dlg)

    def _dept_mgmt_rebuild(self, rows_container, parent_dd, refresh_fn):
        """重建部门管理列表"""
        from services.db import get_departments
        depts = get_departments()
        new_rows = []
        for d in depts:
            def mkdel(name): return lambda e, n=name: self._confirm_delete_dept(n, rows_container, parent_dd, refresh_fn)
            new_rows.append(ft.Container(
                content=ft.Row([
                    ft.Text(d, size=14, color=ft.Colors.WHITE, expand=True),
                    ft.IconButton(ft.Icons.DELETE, icon_size=18, icon_color=Theme.ERROR, on_click=mkdel(d)),
                ]),
                padding=ft.padding.only(top=5, bottom=5), border_radius=6,
            ))
        rows_container.controls = new_rows
        rows_container.update()

    def _delete_user_dialog(self, user_id):
        def confirm(e):
            from services.db import delete_user
            delete_user(user_id); self._dlg.open = False; self._build_users_tab(); self.page.update()
        dlg = ft.AlertDialog(title=ft.Text("确认删除", weight=ft.FontWeight.BOLD),
            content=ft.Text("确定要删除这个管理员账号吗？此操作不可撤销。"),
            actions=[ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                     ft.ElevatedButton("确认删除", style=ft.ButtonStyle(bgcolor=Theme.ERROR, color=ft.Colors.WHITE), on_click=confirm)])
        self._show_dialog(dlg)

    def _add_user_dialog(self):
        uf = ft.TextField(label="用户名", width=260, height=42, border_radius=10)
        pf = ft.TextField(label="密码", password=True, width=260, height=42, border_radius=10)
        nf = ft.TextField(label="昵称", width=260, height=42, border_radius=10)
        er = ft.Text("", color=Theme.ERROR, visible=False)
        def save(e):
            from services.db import insert_user
            un = uf.value.strip(); pw = pf.value.strip(); nn = nf.value.strip()
            if not un or not pw: er.value = "用户名和密码不能为空"; er.visible = True; self.page.update(); return
            if insert_user(un, pw, nn, is_admin=1): self._dlg.open = False; self._build_users_tab()
            else: er.value = "添加失败"; er.visible = True
            self.page.update()
        dlg = ft.AlertDialog(title=ft.Text("添加管理员", weight=ft.FontWeight.BOLD),
            content=ft.Column([uf, pf, nf, er], width=280, height=200),
            actions=[ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                     ft.ElevatedButton("保存", style=ft.ButtonStyle(bgcolor=Theme.PRIMARY, color=ft.Colors.WHITE), on_click=save)])
        self._show_dialog(dlg)

    def _edit_user(self, user):
        from services.db import update_user
        from services.auth import AuthState
        uid = user.get('id'); is_super = AuthState().username == 'admin'
        nf = ft.TextField(label="昵称", value=user.get('nick_name', ''), width=260, height=42, border_radius=10)
        pf = ft.TextField(label="新密码（留空不修改）", password=True, width=260, height=42, border_radius=10)
        fields = [nf, pf]
        if is_super:
            ac = ft.Checkbox(label="管理员", value=(user.get('is_admin', 0) == 1), fill_color=Theme.PRIMARY)
            fields.append(ac)
        def save(e):
            nn = nf.value.strip(); npw = pf.value.strip()
            update_user(uid, password=npw if npw else None, nick_name=nn if nn else None,
                        is_admin=1 if (is_super and ac.value) else None)
            self._dlg.open = False; self._build_users_tab(); self.page.update()
        dlg = ft.AlertDialog(title=ft.Text(f"编辑: {user.get('username', '')}", weight=ft.FontWeight.BOLD),
            content=ft.Column(fields, width=280, height=150 + (30 if is_super else 0)),
            actions=[ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                     ft.ElevatedButton("保存", style=ft.ButtonStyle(bgcolor=Theme.PRIMARY, color=ft.Colors.WHITE), on_click=save)])
        self._show_dialog(dlg)

    def _delete_user_dialog(self, user_id):
        def confirm(e):
            from services.db import delete_user
            delete_user(user_id)
            self._dlg.open = False
            self._build_users_tab()
            self.page.update()

        dlg = ft.AlertDialog(
            title=ft.Text("确认删除", weight=ft.FontWeight.BOLD),
            content=ft.Text("确定要删除这个用户吗？此操作不可撤销。"),
            actions=[
                ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                ft.ElevatedButton("确认删除", style=ft.ButtonStyle(bgcolor=Theme.ERROR, color=ft.Colors.WHITE), on_click=confirm),
            ],
        )
        self._show_dialog(dlg)

    # ==================== 员工管理 ====================

    def _build_employees_tab(self):
        from services.db import get_all_employees, get_departments
        employees = get_all_employees()
        departments = get_departments()

        dept_options = [ft.dropdown.Option("全部", "全部")] + [ft.dropdown.Option(d, d) for d in departments]
        filter_val = getattr(self, '_emp_filter_val', '全部')
        filter_dd = ft.Dropdown(
            width=180, border_radius=10,
            hint_text="按部门筛选",
            options=dept_options,
            value=filter_val,
            on_change=lambda e: self._on_employee_filter(e.control.value),
        )
        add_btn = ft.ElevatedButton(
            "添加员工",
            icon=ft.Icons.PERSON_ADD,
            style=ft.ButtonStyle(bgcolor=Theme.SUCCESS, color=ft.Colors.WHITE, shape=ft.RoundedRectangleBorder(radius=10)),
            on_click=lambda e: self._add_employee_dialog(),
        )

        # 过滤
        if filter_val != '全部':
            employees = [e for e in employees if e.get('department', '') == filter_val]

        header = ft.Row([
            ft.Text("ID", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=35),
            ft.Text("UID", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=95),
            ft.Text("姓名", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=70),
            ft.Text("部门", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=85),
            ft.Text("所属管理员", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=90),
            ft.Text("操作", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=80),
        ])

        rows = []
        for e in employees:
            rows.append(self._build_employee_row(e))

        self.content_container.content = ft.Container(
            content=ft.Column([
                ft.Row([add_btn, filter_dd], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Container(height=12),
                header, ft.Divider(color=Theme.TEXT_MUTED, height=1)
            ] + rows),
            bgcolor=Theme.BG_CARD, border_radius=18, padding=20,
        )

    def _on_employee_filter(self, val):
        self._emp_filter_val = val
        self._build_employees_tab()
        self.page.update()

    def _build_employee_row(self, e):
        eid = e.get('id')

        def make_edit(emp):
            return lambda _: self._edit_employee(emp)
        def make_del(emp_id):
            return lambda _: self._delete_employee_dialog(emp_id)

        return ft.Container(
            content=ft.Row([
                ft.Text(str(eid), width=35, size=14, color=Theme.TEXT_SECONDARY),
                ft.Text(e.get('uid', ''), width=95, size=13, color=ft.Colors.WHITE),
                ft.Text(e.get('real_name', ''), width=70, size=14, color=ft.Colors.WHITE),
                ft.Container(
                    content=ft.Text(e.get('department', '-'), size=12, color="#8FB3FF"),
                    bgcolor="#263554", border_radius=8,
                    padding=ft.padding.only(left=10, right=10, top=4, bottom=4),
                ),
                ft.Text(e.get('admin_username', ''), width=90, size=13, color=Theme.TEXT_SECONDARY),
                ft.Row([
                    ft.IconButton(ft.Icons.EDIT, icon_size=18, icon_color=Theme.PRIMARY,
                                  on_click=make_edit(e)),
                    ft.IconButton(ft.Icons.DELETE, icon_size=18, icon_color=Theme.ERROR,
                                  on_click=make_del(eid)),
                ], spacing=0, width=80),
            ]),
            padding=ft.padding.only(top=6, bottom=6),
            border_radius=8,
        )

    def _add_employee_dialog(self):
        from services.db import get_departments
        depts = get_departments()
        real_field = ft.TextField(label="真实姓名*", width=300, height=45, border_radius=10)
        dept_dd = ft.Dropdown(width=300, border_radius=10, hint_text="选择部门",
                               options=[ft.dropdown.Option(d, d) for d in depts])
        uname_field = ft.TextField(label="用户名（关联登录账号）", width=300, height=45, border_radius=10)
        nick_field = ft.TextField(label="昵称", width=300, height=45, border_radius=10)
        error_text = ft.Text("", color=Theme.ERROR, visible=False)

        def save(e):
            from services.db import insert_employee, get_next_uid
            real = real_field.value.strip()
            dept = dept_dd.value or ''
            uname = uname_field.value.strip()
            nick = nick_field.value.strip()

            if not real:
                error_text.value = "姓名不能为空"
                error_text.visible = True
                self.page.update()
                return

            from services.auth import AuthState
            uid = get_next_uid()
            if insert_employee(uid, nick or real, uname or "user", real, dept, admin_username=AuthState().username):
                self._dlg.open = False
                self._build_employees_tab()
            else:
                error_text.value = "添加失败"
                error_text.visible = True
            self.page.update()

        dlg = ft.AlertDialog(
            title=ft.Text("添加员工", weight=ft.FontWeight.BOLD),
            content=ft.Column([
                real_field, dept_dd, uname_field, nick_field, error_text,
            ], width=320, height=280),
            actions=[
                ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                ft.ElevatedButton("保存", style=ft.ButtonStyle(bgcolor=Theme.PRIMARY, color=ft.Colors.WHITE), on_click=save),
            ],
        )
        self._show_dialog(dlg)

    def _edit_employee(self, emp):
        from services.db import update_employee
        eid = emp.get('id')

        from services.db import get_departments
        depts = get_departments()
        cur_dept = emp.get('department', '') or ''
        real_field = ft.TextField(label="真实姓名", value=emp.get('real_name', ''), width=300, height=45, border_radius=10)
        dept_dd = ft.Dropdown(width=300, border_radius=10, hint_text="选择部门",
                               options=[ft.dropdown.Option(d, d) for d in depts],
                               value=cur_dept if cur_dept in depts else None)
        uname_field = ft.TextField(label="用户名", value=emp.get('username', ''), width=300, height=45, border_radius=10)
        nick_field = ft.TextField(label="昵称", value=emp.get('nick_name', ''), width=300, height=45, border_radius=10)
        admin_field = ft.TextField(label="所属管理员", value=emp.get('admin_username', ''), width=300, height=45, border_radius=10)

        def save(e):
            update_employee(
                eid,
                real_name=real_field.value.strip(),
                department=dept_dd.value or '',
                username=uname_field.value.strip(),
                nick_name=nick_field.value.strip(),
                admin_username=admin_field.value.strip(),
            )
            self._dlg.open = False
            self._build_employees_tab()
            self.page.update()

        dlg = ft.AlertDialog(
            title=ft.Text(f"编辑员工: {emp.get('real_name', '')}", weight=ft.FontWeight.BOLD),
            content=ft.Column([real_field, dept_dd, uname_field, nick_field, admin_field], width=320, height=300),
            actions=[
                ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                ft.ElevatedButton("保存", style=ft.ButtonStyle(bgcolor=Theme.PRIMARY, color=ft.Colors.WHITE), on_click=save),
            ],
        )
        self._show_dialog(dlg)

    def _delete_employee_dialog(self, eid):
        def confirm(e):
            from services.db import delete_employee
            delete_employee(eid)
            self._dlg.open = False
            self._build_employees_tab()
            self.page.update()

        dlg = ft.AlertDialog(
            title=ft.Text("确认删除", weight=ft.FontWeight.BOLD),
            content=ft.Text("确定要删除这个员工吗？此操作不可撤销。"),
            actions=[
                ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                ft.ElevatedButton("确认删除", style=ft.ButtonStyle(bgcolor=Theme.ERROR, color=ft.Colors.WHITE), on_click=confirm),
            ],
        )
        self._show_dialog(dlg)

    # ==================== 考勤记录 ====================

    STATUS_NAMES = {1: '正常', 2: '迟到', 3: '早退', 4: '缺勤', 5: '请假'}

    def _load_attendance(self):
        from services.db import get_filtered_attendance
        from services.auth import AuthState
        auth = AuthState()
        df = getattr(self, '_att_df', None)
        dt = getattr(self, '_att_dt', None)
        dept = getattr(self, '_att_dept', None) if getattr(self, '_att_dept', '全部') != '全部' else None
        status = getattr(self, '_att_stat', None) if getattr(self, '_att_stat_val', '全部') != '全部' else None
        keyword = getattr(self, '_att_kw', None)
        self._att_records = get_filtered_attendance(
            date_from=df, date_to=dt, department=dept,
            admin_username=auth.username if auth.username != 'admin' else None,
        )
        # 状态筛选和关键词筛选在客户端完成
        if status is not None:
            self._att_records = [r for r in self._att_records if r.get('status') == status]
        if keyword:
            kw = keyword.lower()
            self._att_records = [r for r in self._att_records if kw in str(r.get('real_name', '')).lower()]

    def _build_attendance_tab(self):
        from services.db import get_departments
        from services.auth import AuthState
        auth = AuthState(); is_admin = auth.username == 'admin'
        depts = get_departments()

        if not hasattr(self, '_att_records'): self._load_attendance()

        # 快捷日期按钮
        import datetime
        today = datetime.date.today()
        def date_btn(label, df, dt):
            return ft.ElevatedButton(label, style=ft.ButtonStyle(
                bgcolor=Theme.PRIMARY if getattr(self,'_att_quick','')==label else Theme.BG_INPUT,
                color=ft.Colors.WHITE, shape=ft.RoundedRectangleBorder(radius=8), padding=ft.padding.only(left=10,right=10,top=6,bottom=6)),
                on_click=lambda e, l=label, d1=df, d2=dt: self._quick_date(l, d1, d2))
        qrow = ft.Row([
            date_btn("今天", today, today),
            date_btn("昨天", today-datetime.timedelta(1), today-datetime.timedelta(1)),
            date_btn("本周", today-datetime.timedelta(today.weekday()), today),
            date_btn("本月", today.replace(day=1), today),
            date_btn("自定义", None, None),
        ], spacing=6, wrap=True)

        # 部门/状态/搜索
        dd = ft.Dropdown(width=140, border_radius=8, hint_text="部门",
                         options=[ft.dropdown.Option("全部","全部")]+[ft.dropdown.Option(d,d) for d in depts],
                         value=getattr(self,'_att_dept','全部'), on_change=lambda e: self._on_att_filter_chg('_att_dept',e.control.value))
        sd = ft.Dropdown(width=120, border_radius=8, hint_text="状态",
                         options=[ft.dropdown.Option(k,v) for k,v in [("全部","全部状态")]+[(str(k),v) for k,v in self.STATUS_NAMES.items()]],
                         value=getattr(self,'_att_stat_val','全部'), on_change=lambda e: self._on_att_filter_chg('_att_stat_val',e.control.value))
        kw = ft.TextField(width=130, height=36, border_radius=8, hint_text="搜索姓名", text_size=13,
                          value=getattr(self,'_att_kw',''), on_submit=lambda e: self._on_att_kw(e.control.value))

        # 新增按钮
        add_btn = ft.ElevatedButton("新增记录", icon=ft.Icons.ADD, style=ft.ButtonStyle(
            bgcolor=Theme.SUCCESS, color=ft.Colors.WHITE, shape=ft.RoundedRectangleBorder(radius=10)),
            on_click=lambda e: self._att_add_dialog())

        # 表头
        hdr = ft.Row([
            ft.Text("姓名", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=65),
            ft.Text("部门", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=70),
            ft.Text("打卡时间", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, expand=True),
            ft.Text("状态", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=55),
            ft.Text("备注", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=80),
            ft.Text("操作", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=65),
        ])

        rows = []
        for r in self._att_records:
            st = r.get('status', 1); sc = {1:Theme.SUCCESS,2:Theme.WARNING,3:Theme.WARNING,4:Theme.ERROR,5:Theme.TEXT_MUTED}.get(st,Theme.ERROR)
            stx = self.STATUS_NAMES.get(st, '异常')
            def mkedit(rec): return lambda e: self._att_edit_dialog(rec)
            def mkdel(rid): return lambda e: self._att_delete_dialog(rid)
            rows.append(ft.Container(content=ft.Row([
                ft.Text(r.get('real_name',''), width=65, size=14, color=ft.Colors.WHITE),
                ft.Text(r.get('department','-'), width=70, size=13, color=Theme.TEXT_SECONDARY),
                ft.Text(str(r.get('clock_time','')), expand=True, size=13, color=Theme.TEXT_SECONDARY),
                ft.Container(content=ft.Text(stx, size=11, color=sc), bgcolor=f"{sc}20", border_radius=6,
                             padding=ft.padding.only(left=6,right=6,top=2,bottom=2), width=55),
                ft.Text(str(r.get('remark',''))[:8], width=80, size=12, color=Theme.TEXT_MUTED),
                ft.Row([ft.IconButton(ft.Icons.EDIT, icon_size=16, icon_color=Theme.PRIMARY, on_click=mkedit(r)),
                        ft.IconButton(ft.Icons.DELETE, icon_size=16, icon_color=Theme.ERROR, on_click=mkdel(r.get('id')))],
                       spacing=0, width=65),
            ]), padding=ft.padding.only(top=5, bottom=5), border_radius=8))

        self.content_container.content = ft.Container(content=ft.Column([
            qrow, ft.Container(height=8),
            ft.Row([dd, sd, kw, add_btn], spacing=8),
            ft.Container(height=8),
            ft.Text(f"共 {len(self._att_records)} 条", size=13, color=Theme.TEXT_SECONDARY),
            ft.Container(height=6), hdr, ft.Divider(color=Theme.TEXT_MUTED, height=1)] + rows),
            bgcolor=Theme.BG_CARD, border_radius=18, padding=20)

    def _quick_date(self, label, df, dt):
        self._att_quick = label
        if label == '自定义':
            self._att_df = self._att_dt = None
            self._att_custom = True
        else:
            self._att_df = str(df); self._att_dt = str(dt); self._att_custom = False
        self._load_attendance(); self._build_attendance_tab(); self.page.update()

    def _on_att_filter_chg(self, attr, val):
        setattr(self, attr, val)
        self._load_attendance(); self._build_attendance_tab(); self.page.update()

    def _on_att_kw(self, val):
        self._att_kw = val.strip() or None
        self._load_attendance(); self._build_attendance_tab(); self.page.update()

    # ==================== 新增/编辑/删除考勤 ====================

    def _att_add_dialog(self):
        from services.db import get_departments
        depts = get_departments()
        nf = ft.TextField(label="员工姓名", width=260, height=40, border_radius=10)
        df = ft.Dropdown(width=260, border_radius=10, hint_text="部门",
                         options=[ft.dropdown.Option(d, d) for d in depts])
        dtf = ft.TextField(label="打卡日期", width=260, height=40, border_radius=10, hint_text="2026-05-14")
        tmf = ft.TextField(label="打卡时间", width=260, height=40, border_radius=10, hint_text="08:30:00")
        sf = ft.Dropdown(width=260, border_radius=10, value="1",
                         options=[ft.dropdown.Option(str(k), v) for k, v in self.STATUS_NAMES.items()])
        rf = ft.TextField(label="备注", width=260, height=40, border_radius=10)
        er = ft.Text("", color=Theme.ERROR, visible=False)

        def save(e):
            from services.db import insert_attendance_record
            nn = nf.value.strip(); dd = df.value or ''; dtt = dtf.value.strip(); tm = tmf.value.strip()
            st = int(sf.value); rm = rf.value.strip()
            if not nn: er.value = "姓名不能为空"; er.visible = True; self.page.update(); return
            ct = f"{dtt} {tm}" if dtt else None
            from services.auth import AuthState
            insert_attendance_record(uid='manual', real_name=nn, status=st, department=dd,
                                      admin_username=AuthState().username, remark=rm, clock_time=ct)
            self._dlg.open = False; self._load_attendance(); self._build_attendance_tab(); self.page.update()
        dlg = ft.AlertDialog(title=ft.Text("新增考勤记录", weight=ft.FontWeight.BOLD),
            content=ft.Column([nf, df, dtf, tmf, sf, rf, er], width=280, height=360),
            actions=[ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                     ft.ElevatedButton("保存", style=ft.ButtonStyle(bgcolor=Theme.SUCCESS, color=ft.Colors.WHITE), on_click=save)])
        self._show_dialog(dlg)

    def _att_edit_dialog(self, rec):
        rid = rec.get('id')
        nf = ft.TextField(label="员工姓名", value=rec.get('real_name',''), width=260, height=40, border_radius=10)
        dtf = ft.TextField(label="打卡日期", value=str(rec.get('clock_time',''))[:10], width=260, height=40, border_radius=10)
        tmf = ft.TextField(label="打卡时间", value=str(rec.get('clock_time',''))[11:19] if len(str(rec.get('clock_time','')))>11 else '', width=260, height=40, border_radius=10)
        sf = ft.Dropdown(width=260, border_radius=10, value=str(rec.get('status',1)),
                         options=[ft.dropdown.Option(str(k), v) for k, v in self.STATUS_NAMES.items()])
        rf = ft.TextField(label="备注", value=rec.get('remark',''), width=260, height=40, border_radius=10)

        def save(e):
            from services.db import update_attendance_record
            nn = nf.value.strip(); dtv = dtf.value.strip(); tm = tmf.value.strip()
            st = int(sf.value); rm = rf.value.strip()
            ct = f"{dtv} {tm}" if dtv else None
            update_attendance_record(rid, status=st, clock_time=ct, remark=rm, real_name=nn if nn else None)
            self._dlg.open = False; self._load_attendance(); self._build_attendance_tab(); self.page.update()
        dlg = ft.AlertDialog(title=ft.Text("编辑考勤记录", weight=ft.FontWeight.BOLD),
            content=ft.Column([nf, dtf, tmf, sf, rf], width=280, height=300),
            actions=[ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                     ft.ElevatedButton("保存", style=ft.ButtonStyle(bgcolor=Theme.PRIMARY, color=ft.Colors.WHITE), on_click=save)])
        self._show_dialog(dlg)

    def _att_delete_dialog(self, rid):
        def confirm(e):
            from services.db import delete_attendance_record
            delete_attendance_record(rid)
            self._dlg.open = False; self._load_attendance(); self._build_attendance_tab(); self.page.update()
        dlg = ft.AlertDialog(title=ft.Text("确认删除", weight=ft.FontWeight.BOLD),
            content=ft.Text("确定要删除这条考勤记录吗？此操作不可撤销。"),
            actions=[ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                     ft.ElevatedButton("确认删除", style=ft.ButtonStyle(bgcolor=Theme.ERROR, color=ft.Colors.WHITE), on_click=confirm)])
        self._show_dialog(dlg)

    # ==================== 部门管理 ====================

    def _build_departments_tab(self):
        from services.db import get_departments_with_stats
        depts = get_departments_with_stats()

        add_btn = ft.ElevatedButton("新增部门", icon=ft.Icons.ADD, style=ft.ButtonStyle(
            bgcolor=Theme.SUCCESS, color=ft.Colors.WHITE, shape=ft.RoundedRectangleBorder(radius=10)),
            on_click=lambda e: self._dept_add_dialog())

        hdr = ft.Row([
            ft.Text("部门名称", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=120),
            ft.Text("管理员", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=65),
            ft.Text("员工", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=55),
            ft.Text("考勤", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=55),
            ft.Text("创建时间", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=140),
            ft.Text("操作", size=13, weight=ft.FontWeight.BOLD, color=Theme.TEXT_MUTED, width=80),
        ])

        rows = []
        for d in depts:
            name = d['department_name']
            def mkedit(dept): return lambda e, d2=dept: self._dept_rename_dialog(d2)
            def mkdel(dept_name): return lambda e, dn=dept_name: self._dept_delete_dialog(dn)
            rows.append(ft.Container(content=ft.Row([
                ft.Text(name, width=120, size=14, color=ft.Colors.WHITE),
                ft.Text(str(d['admin_count']), width=65, size=14, color=Theme.TEXT_SECONDARY),
                ft.Text(str(d['employee_count']), width=55, size=14, color=Theme.TEXT_SECONDARY),
                ft.Text(str(d['attendance_count']), width=55, size=14, color=Theme.TEXT_SECONDARY),
                ft.Text(str(d['created_at']), width=140, size=12, color=Theme.TEXT_SECONDARY),
                ft.Row([
                    ft.IconButton(ft.Icons.EDIT, icon_size=16, icon_color=Theme.PRIMARY, on_click=mkedit(d)),
                    ft.IconButton(ft.Icons.DELETE, icon_size=16, icon_color=Theme.ERROR, on_click=mkdel(name)),
                ], spacing=0, width=80),
            ]), padding=ft.padding.only(top=5, bottom=5), border_radius=8))

        self.content_container.content = ft.Container(
            content=ft.Column([add_btn, ft.Container(height=12),
                               hdr, ft.Divider(color=Theme.TEXT_MUTED, height=1)] + rows),
            bgcolor=Theme.BG_CARD, border_radius=18, padding=20)

    def _dept_add_dialog(self):
        nf = ft.TextField(label="部门名称", width=280, height=42, border_radius=10, autofocus=True)
        er = ft.Text("", color=Theme.ERROR, visible=False)
        def save(e):
            from services.db import add_department
            n = nf.value.strip()
            if not n: er.value = "请输入名称"; er.visible = True; self.page.update(); return
            add_department(n); self._dlg.open = False; self._build_departments_tab(); self.page.update()
        dlg = ft.AlertDialog(title=ft.Text("新增部门", weight=ft.FontWeight.BOLD),
            content=ft.Column([nf, er], width=300, height=100),
            actions=[ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                     ft.ElevatedButton("保存", style=ft.ButtonStyle(bgcolor=Theme.SUCCESS, color=ft.Colors.WHITE), on_click=save)])
        self._show_dialog(dlg)

    def _dept_rename_dialog(self, dept):
        old = dept['department_name']
        nf = ft.TextField(label="新部门名称", value=old, width=280, height=42, border_radius=10, autofocus=True)
        er = ft.Text("", color=Theme.ERROR, visible=False)
        def save(e):
            from services.db import rename_department
            n = nf.value.strip()
            if not n: er.value = "请输入名称"; er.visible = True; self.page.update(); return
            if rename_department(old, n):
                self._dlg.open = False; self._build_departments_tab(); self.page.update()
            else: er.value = "名称已存在"; er.visible = True; self.page.update()
        dlg = ft.AlertDialog(title=ft.Text(f"重命名: {old}", weight=ft.FontWeight.BOLD),
            content=ft.Column([ft.Text("修改后全系统同步更新", size=13, color=Theme.TEXT_MUTED), nf, er], width=300, height=130),
            actions=[ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                     ft.ElevatedButton("保存", style=ft.ButtonStyle(bgcolor=Theme.PRIMARY, color=ft.Colors.WHITE), on_click=save)])
        self._show_dialog(dlg)

    def _dept_delete_dialog(self, dept_name):
        from services.db import delete_department
        ok, reason = delete_department(dept_name)
        if not ok:
            edlg = ft.AlertDialog(title=ft.Text("无法删除", weight=ft.FontWeight.BOLD),
                content=ft.Text(reason),
                actions=[ft.TextButton("确定", on_click=lambda e: (setattr(edlg,'open',False),self.page.update()))])
            self.page.open(edlg)
            return
        def confirm(e):
            delete_department(dept_name); self._dlg.open = False; self._build_departments_tab(); self.page.update()
        dlg = ft.AlertDialog(title=ft.Text("确认删除", weight=ft.FontWeight.BOLD),
            content=ft.Text(f"确定要删除部门「{dept_name}」吗？"),
            actions=[ft.TextButton("取消", on_click=lambda e: self._close_dialog()),
                     ft.ElevatedButton("确认删除", style=ft.ButtonStyle(bgcolor=Theme.ERROR, color=ft.Colors.WHITE), on_click=confirm)])
        self._show_dialog(dlg)

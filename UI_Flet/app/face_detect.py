import os
os.environ['OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS'] = '0'
import flet as ft
import base64
import threading
import time
import traceback
from io import BytesIO
from config import Theme


def build_face_detect(page: ft.Page):
    detector = FaceDetectUI(page)
    return detector.build()


class FaceDetectUI:
    COOLDOWN_SECONDS = 60  # 同一员工两次打卡的最小间隔

    # InsightFace ArcFace cosine similarity 阈值（0~1，越高越相似）
    SIM_HIGH = 0.55    # > 0.55: 高可信，允许自动打卡
    SIM_MEDIUM = 0.40  # 0.40~0.55: 中可信，需人工确认
    SIM_MIN = 0.30     # < 0.30: 拒绝识别

    def __init__(self, page: ft.Page):
        self.page = page
        self.cap = None
        self.is_detecting = False
        self.video_thread = None
        self.recognized_uid = None
        self.recognized_name = ""
        self.recognized_box = None
        self.recognized_distance = None
        self._features_loaded = False
        self._cooldown = {}  # {uid: last_punch_timestamp}

        self.video_image = ft.Image(
            src_base64="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOQk7MHAADZAHw9zmrkAAAAAElFTkSuQmCC",
            width=800, height=500, fit=ft.ImageFit.CONTAIN,
            border_radius=ft.border_radius.all(16),
        )
        self.video_placeholder = ft.Column(
            [ft.Icon(ft.Icons.VIDEOCAM_ROUNDED, size=60, color=Theme.TEXT_MUTED),
             ft.Text("摄像头未开启", size=14, color=Theme.TEXT_MUTED)],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.CENTER,
        )
        self.video_display = ft.Container(
            content=self.video_placeholder, bgcolor=Theme.BG_INPUT,
            border_radius=20, padding=4, width=808, height=508,
            alignment=ft.alignment.center,
        )

        self.result_text = ft.Text("等待识别...", size=20, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE)
        self.name_text = ft.Text("", size=16, color=Theme.TEXT_SECONDARY)
        self.confidence_text = ft.Text("", size=12, color=Theme.TEXT_MUTED)
        self.status_text = ft.Text("", size=12, color=Theme.TEXT_SECONDARY)

        self.time_field = ft.TextField(label="打卡时间", width=260, height=42, border_radius=10, text_size=14)
        self.status_dd = ft.Dropdown(
            width=260, border_radius=10,
            options=[ft.dropdown.Option(k, v) for k, v in
                     [("1", "正常"), ("2", "迟到"), ("3", "早退"), ("4", "缺勤"), ("5", "请假")]],
            value="1",
        )
        self.remark_field = ft.TextField(label="备注", width=260, height=42, border_radius=10, text_size=14)
        self.dept_text = ft.Text("", size=13, color=Theme.TEXT_MUTED)
        self.save_status = ft.Text("", size=12, color=Theme.SUCCESS)
        self.cooldown_status = ft.Text("", size=13, color=Theme.WARNING, weight=ft.FontWeight.W_600, visible=False)

        self.save_btn = ft.ElevatedButton(
            "保存考勤记录", icon=ft.Icons.SAVE_ROUNDED, width=260, height=42,
            style=ft.ButtonStyle(bgcolor=Theme.SUCCESS, color=ft.Colors.WHITE,
                                 shape=ft.RoundedRectangleBorder(radius=12),
                                 text_style=ft.TextStyle(size=15, weight=ft.FontWeight.BOLD)),
            on_click=self._save_attendance, disabled=True,
        )

        self.camera_idx = 0
        self.camera_dd = ft.Dropdown(
            width=138, border_radius=10, text_size=14,
            options=[ft.dropdown.Option(str(i), f"摄像头 {i}") for i in range(5)],
            value="0",
            on_change=self._on_camera_change,
        )

        self.camera_btn = ft.ElevatedButton(
            "打开摄像头", icon=ft.Icons.CAMERA_ALT,
            style=ft.ButtonStyle(bgcolor=Theme.PRIMARY, color=ft.Colors.WHITE,
                                 shape=ft.RoundedRectangleBorder(radius=12),
                                 padding=ft.padding.only(left=20, right=20, top=12, bottom=12)),
            on_click=self._toggle_camera,
        )

        self.face_placeholder = ft.Container(
            content=ft.Column([ft.Icon(ft.Icons.PERSON, size=60, color=Theme.TEXT_MUTED),
                               ft.Text("未识别", size=13, color=Theme.TEXT_MUTED)],
                              horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                              alignment=ft.MainAxisAlignment.CENTER),
            bgcolor=Theme.BG_INPUT, border_radius=16, width=150, height=150,
            alignment=ft.alignment.center,
        )

        self.file_picker = ft.FilePicker(on_result=self._on_file_picked)
        page.overlay.append(self.file_picker)

    def build(self):
        threading.Thread(target=self._preload_features, daemon=True).start()
        return ft.Column([
            ft.Row([ft.Icon(ft.Icons.TAG_FACES, size=28, color=Theme.PRIMARY),
                    ft.Text("人脸识别考勤", size=24, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE)]),
            ft.Container(height=16),
            ft.Row([self._build_video_panel(), self._build_result_panel()],
                   spacing=16, vertical_alignment=ft.CrossAxisAlignment.START),
        ], scroll=ft.ScrollMode.AUTO)

    def _preload_features(self):
        try:
            from services.face_service import refresh_features
            refresh_features()
            self._features_loaded = True
        except Exception:
            pass

    def _build_video_panel(self):
        return ft.Container(
            content=ft.Column([
                self.video_display, ft.Container(height=12),
                ft.Row([
                    self.camera_btn,
                    ft.Row([ft.Icon(ft.Icons.VIDEOCAM, size=16, color=Theme.TEXT_SECONDARY), self.camera_dd], spacing=4),
                    ft.ElevatedButton("照片导入", icon=ft.Icons.UPLOAD_FILE,
                                      style=ft.ButtonStyle(bgcolor=Theme.SECONDARY, color=ft.Colors.WHITE,
                                                           shape=ft.RoundedRectangleBorder(radius=12),
                                                           padding=ft.padding.only(left=20, right=20, top=12, bottom=12)),
                                      on_click=self._import_photo),
                ], alignment=ft.MainAxisAlignment.CENTER, spacing=12),
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            bgcolor=Theme.BG_CARD, border_radius=22, padding=20, expand=True,
        )

    def _build_result_panel(self):
        return ft.Container(
            content=ft.Column([
                ft.Text("识别结果", size=17, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
                ft.Container(height=12), self.face_placeholder, ft.Container(height=10),
                self.result_text, self.name_text, self.confidence_text,
                ft.Container(height=4), self.status_text,
                ft.Container(height=8), ft.Divider(color=Theme.TEXT_MUTED),
                ft.Container(height=8),
                ft.Text("考勤信息", size=15, weight=ft.FontWeight.W_600, color=Theme.TEXT_SECONDARY),
                ft.Container(height=8), self.dept_text,
                ft.Container(height=6), self.time_field,
                ft.Container(height=6), self.status_dd,
                ft.Container(height=6), self.remark_field,
                ft.Container(height=10), self.save_btn,
                ft.Container(height=4), self.save_status,
                ft.Container(height=2), self.cooldown_status,
                ft.Container(height=8), ft.Divider(color=Theme.TEXT_MUTED),
                ft.Container(height=8),
                ft.Text("考勤时段", size=13, weight=ft.FontWeight.W_600, color=Theme.TEXT_SECONDARY),
                self._build_time_info(),
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            bgcolor=Theme.BG_CARD, border_radius=22, padding=20, width=300,
        )

    def _build_time_info(self):
        from services.db import get_attendance_time_from_db
        tc = get_attendance_time_from_db()
        self._time_label = ft.Text(
            f"{tc.get('start_time','09:00')} - {tc.get('end_time','18:00')}",
            size=13, color=Theme.TEXT_MUTED)
        return ft.Row([
            ft.Icon(ft.Icons.ACCESS_TIME, size=16, color=Theme.TEXT_MUTED),
            self._time_label,
            ft.IconButton(ft.Icons.EDIT, icon_size=16, icon_color=Theme.PRIMARY,
                          on_click=lambda e: self._edit_time_dialog()),
        ])

    def _edit_time_dialog(self):
        from services.db import get_attendance_time_from_db
        tc = get_attendance_time_from_db()
        sf = ft.TextField(label="上班时间", value=tc.get('start_time', '09:00'), width=200, height=42, border_radius=10)
        ef = ft.TextField(label="下班时间", value=tc.get('end_time', '18:00'), width=200, height=42, border_radius=10)
        def save(e):
            from services.db import save_attendance_time
            save_attendance_time(sf.value.strip(), ef.value.strip())
            self._time_label.value = f"{sf.value.strip()} - {ef.value.strip()}"
            dlg.open = False; self.page.update()
        dlg = ft.AlertDialog(title=ft.Text("修改考勤时间", weight=ft.FontWeight.BOLD),
            content=ft.Column([sf, ef], width=220, height=120),
            actions=[ft.TextButton("取消", on_click=lambda e: (setattr(dlg,'open',False), self.page.update())),
                     ft.ElevatedButton("保存", style=ft.ButtonStyle(bgcolor=Theme.PRIMARY, color=ft.Colors.WHITE), on_click=save)])
        self.page.open(dlg)

    # ==================== 摄像头 ====================

    def _try_open_camera(self, idx):
        """尝试打开摄像头，返回 VideoCapture 或 None"""
        import cv2
        for backend, name in [(None, "MSMF"), (cv2.CAP_DSHOW, "DSHOW")]:
            try:
                if backend is None:
                    cap = cv2.VideoCapture(idx)
                else:
                    cap = cv2.VideoCapture(idx, backend)
                if cap is not None and cap.isOpened():
                    # 降低分辨率提高帧率（部分摄像头不支持 set，忽略异常）
                    try: cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    except: pass
                    try: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    except: pass
                    try: cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    except: pass
                    try: cap.set(cv2.CAP_PROP_FPS, 60)
                    except: pass
                    for _ in range(5):
                        ret, _ = cap.read()
                        if ret:
                            return cap, name
                    cap.release()
            except Exception:
                if cap is not None:
                    try: cap.release()
                    except Exception: pass
                continue
        return None, None

    def _start_camera(self):
        import cv2
        self.cap, backend_name = self._try_open_camera(self.camera_idx)
        if self.cap is None:
            self.result_text.value = f"无法打开摄像头 {self.camera_idx}"
            self.result_text.color = Theme.ERROR
            self.page.update()
            return False

        self.is_detecting = True
        self.result_text.value = "摄像头已打开，识别中..."
        self.result_text.color = Theme.SUCCESS
        self.video_display.content = self.video_image
        self.video_display.update()
        self.page.update()

        self.video_thread = threading.Thread(target=self._video_loop, daemon=True)
        self.video_thread.start()
        return True

    def _stop_camera(self):
        self.is_detecting = False
        if self.video_thread and self.video_thread.is_alive():
            self.video_thread.join(timeout=1.5)
        if self.cap is not None:
            try: self.cap.release()
            except Exception: pass
        self.cap = None
        self.video_image.src_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOQk7MHAADZAHw9zmrkAAAAAElFTkSuQmCC"
        self.video_display.content = self.video_placeholder
        self.video_display.update()
        self.result_text.value = "等待识别..."
        self.result_text.color = ft.Colors.WHITE
        self.recognized_uid = None
        self.recognized_name = ""
        self.cooldown_status.visible = False
        self.save_status.value = ""
        self.save_btn.text = "保存考勤记录"

    def _toggle_camera(self, e):
        if not self.is_detecting:
            e.control.text = "启动中..."
            e.control.style.bgcolor = Theme.WARNING
            e.control.disabled = True
            e.control.update()
            self.page.run_thread(self._open_camera_async, e.control)
        else:
            self._stop_camera()
            e.control.text = "打开摄像头"
            e.control.style.bgcolor = Theme.PRIMARY
            e.control.update()

    def _open_camera_async(self, btn):
        """后台线程打开摄像头，避免阻塞UI"""
        ok = self._start_camera()
        btn.disabled = False
        if ok:
            btn.text = "关闭摄像头"
            btn.style.bgcolor = Theme.ERROR
        else:
            btn.text = "打开摄像头"
            btn.style.bgcolor = Theme.PRIMARY
        btn.update()

    def _on_camera_change(self, e):
        new_idx = int(e.control.value or 0)
        if new_idx == self.camera_idx:
            return
        was_open = self.is_detecting
        if was_open:
            self._stop_camera()
        self.camera_idx = new_idx
        if was_open:
            self._start_camera()
            self.page.update()

    def _video_loop(self):
        fc = 0; t0 = time.time(); bad_frames = 0
        while self.is_detecting:
            try:
                import cv2 as cv
                if self.cap is None:
                    time.sleep(0.1); continue
                ret, frame = self.cap.read()
                if not ret:
                    bad_frames += 1
                    if bad_frames > 60:
                        print("Camera reset: too many bad frames, re-opening...")
                        try: self.cap.release()
                        except Exception: pass
                        self.cap, _ = self._try_open_camera(self.camera_idx)
                        bad_frames = 0
                        if self.cap is None:
                            print("Camera reset failed")
                            break
                        continue
                    time.sleep(0.005)
                    continue
                bad_frames = 0
                fc += 1

                if fc % 60 == 0:
                    self._detect_and_recognize(frame.copy())

                df = getattr(self, '_annotated_frame', frame)
                if fc % 20 == 0:
                    el = time.time() - t0
                    self._fps_val = fc / el if el > 0 else 0
                fps = getattr(self, '_fps_val', 0)
                cv.putText(df, f'FPS:{fps:.0f}', (6, 20), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                if fc % 4 == 0:
                    h, w = df.shape[:2]; nw = 560; nh = int(h * (nw / w))
                    _, buf = cv.imencode('.jpg', cv.resize(df, (nw, nh)), [cv.IMWRITE_JPEG_QUALITY, 55])
                    self.video_image.src_base64 = base64.b64encode(buf).decode()
                    self.video_image.update()
            except AssertionError:
                self.is_detecting = False; break
            except Exception as ex:
                print(f"Video error: {ex}"); break
        if self.cap is not None:
            try: self.cap.release()
            except Exception: pass
        self.cap = None

    def _detect_and_recognize(self, frame_bgr):
        try:
            import cv2
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            ih, iw = frame_rgb.shape[:2]
            from services.face_service import yolo_detect, get_scrfd_kps, get_cached_features
            from mysql.faceDB import arcface_embedding, cosine_similarity
            from services.db import get_employee_by_uid

            features, uids, names = get_cached_features()
            yolo_faces = yolo_detect(frame_rgb)
            annotated = frame_bgr.copy()

            if not yolo_faces:
                self._annotated_frame = annotated; return

            x, y, w, h = max(yolo_faces, key=lambda b: b[2]*b[3])
            x = max(0, x); y = max(0, y)
            w = min(w, iw - x); h = min(h, ih - y)
            if w < 30 or h < 30:
                self._annotated_frame = annotated; return

            self.recognized_box = (x, y, x+w, y+h)

            # SCRFD 关键点（有则用真，无则估测）
            kps = get_scrfd_kps(frame_rgb, (x, y, w, h))
            emb = arcface_embedding(frame_rgb, x, y, w, h, kps=kps)

            best_uid, best_name, best_sim = None, None, 0.0
            if features:
                for i, feat in enumerate(features):
                    try:
                        sim = cosine_similarity(emb, feat)
                        if sim > best_sim:
                            best_sim = sim
                            if i < len(uids): best_uid = uids[i]; best_name = names[i]
                    except: continue
            self.recognized_distance = 1.0 - best_sim  # 兼容旧属性名
            display_name = best_name or best_uid or ""

            if display_name and best_sim >= self.SIM_MIN:
                conf = max(0, min(100, best_sim * 100))
                self.recognized_uid = best_uid; self.recognized_name = display_name
                self.name_text.value = f"姓名: {display_name}"
                self.confidence_text.value = f"匹配度: {conf:.0f}% (相似度: {best_sim:.4f})"
                self.recognized_distance = best_sim

                import datetime; emp = get_employee_by_uid(best_uid)
                dept = emp.get('department','') if emp else ''
                admin = emp.get('admin_username','') if emp else ''
                self.dept_text.value = f"部门: {dept or '未分配'} | 管理员: {admin or '-'}"
                now = datetime.datetime.now()
                self.time_field.value = now.strftime("%Y-%m-%d %H:%M:%S")
                from services.db import get_attendance_time_from_db
                tc = get_attendance_time_from_db()
                try:
                    sd = datetime.datetime.strptime(tc.get('start_time','09:00'),"%H:%M")
                    ed = datetime.datetime.strptime(tc.get('end_time','10:00'),"%H:%M")
                    cd = datetime.datetime.strptime(now.strftime("%H:%M:%S"),"%H:%M:%S")
                    if cd > ed:
                        self.status_dd.value = "2"  # 迟到：超过考勤结束时间
                    else:
                        self.status_dd.value = "1"  # 正常：在考勤时间范围内
                except: self.status_dd.value = "1"

                # 三级判定 + 视觉颜色方案
                if best_sim >= self.SIM_HIGH:
                    box_color = (0, 200, 60)        # 深绿色框
                    label_bg   = (0, 90, 15)        # 暗绿色标签背景（AA对比度）
                    text_color = (255, 255, 255)    # 白色粗体文字
                    label = f"{display_name} {conf:.0f}%"
                    self.result_text.value = "✓ 识别成功"
                    self.result_text.color = Theme.SUCCESS
                    self.save_btn.disabled = False
                    self.cooldown_status.visible = False
                    self._try_auto_punch(emp, dept, admin, now)
                elif best_sim >= self.SIM_MEDIUM:
                    box_color = (0, 215, 255)       # 琥珀色框
                    label_bg   = (0, 235, 255)      # 浅金色标签背景
                    text_color = (0, 0, 0)          # 黑色粗体文字（黄色底上必须用深色）
                    label = f"{display_name} ?{conf:.0f}%"
                    self.result_text.value = "⚠ 疑似人员，请确认"
                    self.result_text.color = Theme.WARNING
                    self.save_btn.disabled = False
                    self.cooldown_status.visible = True
                    self.cooldown_status.value = "匹配度不足，请人工确认后手动打卡"
                    self.cooldown_status.color = Theme.WARNING
                else:
                    box_color = (50, 50, 255)       # 深红色框
                    label_bg   = (30, 30, 200)      # 暗红色标签背景
                    text_color = (255, 255, 255)    # 白色粗体文字
                    label = f"未知 {best_sim:.2f}"
                    self.result_text.value = "✗ 未识别"
                    self.result_text.color = Theme.ERROR
                    self.save_btn.disabled = True
                    self.cooldown_status.visible = False
            else:
                self.recognized_uid = None; self.recognized_name = ""
                self.name_text.value = ""; self.dept_text.value = ""
                self.result_text.value = "未识别到已知人脸" if display_name else "未检测到匹配"
                self.result_text.color = Theme.WARNING
                self.confidence_text.value = f"最高相似度: {best_sim:.4f}" if best_sim > 0 else ""
                self.save_btn.disabled = True
                self.cooldown_status.visible = False
                box_color = (200, 120, 50)          # 暖橙色框
                label_bg   = (80, 35, 5)           # 深暗橙标签背景（AA对比度）
                text_color = (255, 255, 255)        # 白色文字
                label = "Stranger"
                self.recognized_distance = best_sim

            from services.face_service import draw_face_label
            self._annotated_frame = draw_face_label(
                annotated, x, y, w, h, label, box_color, label_bg, text_color)
        except Exception as ex:
            print(f"Recognition error: {ex}")
            traceback.print_exc()
            self._annotated_frame = frame_bgr

    # ==================== 防重复打卡 + 自动保存 ====================

    def _check_cooldown(self, uid):
        """检查 uid 是否在冷却期内。返回 (bool: 是否冷却中, int: 剩余秒数)"""
        if uid in self._cooldown:
            elapsed = time.time() - self._cooldown[uid]
            if elapsed < self.COOLDOWN_SECONDS:
                return True, int(self.COOLDOWN_SECONDS - elapsed)
        return False, 0

    def _try_auto_punch(self, emp, dept, admin, now):
        """识别成功后尝试自动打卡（带冷却检查 + 距离二次验证）"""
        uid = self.recognized_uid
        if not uid:
            return
        # 二次验证：similarity 必须 >= SIM_HIGH 才允许自动打卡
        if getattr(self, 'recognized_distance', 0.0) < self.SIM_HIGH:
            return

        in_cooldown, remaining = self._check_cooldown(uid)
        if in_cooldown:
            self.result_text.value = f"已打卡，请勿重复 ({remaining}s)"
            self.result_text.color = Theme.WARNING
            self.cooldown_status.value = f"冷却中 · 剩余 {remaining} 秒"
            self.cooldown_status.color = Theme.WARNING
            self.cooldown_status.visible = True
            self.save_btn.disabled = True
            self.save_btn.text = "冷却中..."
            self.page.update()
            return

        # 通过冷却检查，自动写入考勤记录
        try:
            from services.db import insert_attendance_record
            status = int(self.status_dd.value)
            ok = insert_attendance_record(
                uid=uid, real_name=self.recognized_name,
                status=status, department=dept or '',
                admin_username=admin or '',
                remark="自动打卡" if status == 1 else "",
            )
            if ok:
                self._cooldown[uid] = time.time()
                self.result_text.value = "识别成功 ✓ 已自动打卡"
                self.result_text.color = Theme.SUCCESS
                self.cooldown_status.value = "已打卡 · 60s 冷却中"
                self.cooldown_status.color = Theme.SUCCESS
                self.cooldown_status.visible = True
                self.save_status.value = "自动保存成功"
                self.save_status.color = Theme.SUCCESS
                self.save_btn.disabled = True
                self.save_btn.text = "已自动保存"
            else:
                self.save_status.value = "保存失败"
                self.save_status.color = Theme.ERROR
                self.save_btn.disabled = False
            self.page.update()
        except Exception as ex:
            print(f"Auto punch error: {ex}")
            self.save_status.value = f"保存失败: {ex}"
            self.save_status.color = Theme.ERROR
            self.save_btn.disabled = False
            self.page.update()

    def _save_attendance(self, e):
        """手动保存按钮回调（冷却检查 + 距离验证）"""
        if not self.recognized_uid:
            self.save_status.value = "请先识别人脸"; self.save_status.color = Theme.ERROR
            self.page.update(); return

        # 相似度验证：< SIM_MEDIUM 不允许手动保存
        if getattr(self, 'recognized_distance', 0.0) < self.SIM_MEDIUM:
            self.save_status.value = "匹配度过低，无法保存"
            self.save_status.color = Theme.ERROR
            self.page.update(); return

        in_cooldown, remaining = self._check_cooldown(self.recognized_uid)
        if in_cooldown:
            self.save_status.value = f"冷却中，请等待 {remaining} 秒"
            self.save_status.color = Theme.WARNING
            self.page.update(); return

        from services.db import insert_attendance_record, get_employee_by_uid
        emp = get_employee_by_uid(self.recognized_uid)
        if not emp:
            self.save_status.value = "未找到员工信息"; self.save_status.color = Theme.ERROR
            self.page.update(); return
        try:
            status = int(self.status_dd.value)
            ok = insert_attendance_record(
                uid=self.recognized_uid, real_name=self.recognized_name,
                status=status, department=emp.get('department',''),
                admin_username=emp.get('admin_username',''),
                remark="手动打卡" if status == 1 else "",
            )
            if ok:
                self._cooldown[self.recognized_uid] = time.time()
                self.save_status.value = "已保存"; self.save_status.color = Theme.SUCCESS
                self.save_btn.disabled = True; self.save_btn.text = "已保存"
                self.cooldown_status.value = "已打卡 · 60s 冷却中"
                self.cooldown_status.color = Theme.SUCCESS
                self.cooldown_status.visible = True
            else:
                self.save_status.value = "保存失败"; self.save_status.color = Theme.ERROR
        except Exception as ex:
            self.save_status.value = f"保存失败: {ex}"; self.save_status.color = Theme.ERROR
        self.page.update()

    # ==================== 照片导入（异步+状态） ====================

    def _import_photo(self, e):
        if self.is_detecting:
            self.is_detecting = False
            if self.cap: self.cap.release(); self.cap = None
        self.status_text.value = "正在打开文件选择器..."; self.status_text.color = Theme.PRIMARY
        self.page.update()
        self.file_picker.pick_files(allow_multiple=False, file_type=ft.FilePickerFileType.IMAGE)

    def _on_file_picked(self, r):
        if not r.files or len(r.files) == 0: return
        fp = r.files[0].path
        self.status_text.value = "正在加载图片..."; self.status_text.color = Theme.PRIMARY
        self.page.update()
        # 后台线程执行识别，不阻塞 UI
        threading.Thread(target=self._async_recognize, args=(fp,), daemon=True).start()

    def _async_recognize(self, fp):
        try:
            import cv2
            self.status_text.value = "正在人脸检测..."; self.status_text.color = Theme.PRIMARY
            self.page.update()

            img = cv2.imread(fp)
            if img is None:
                self.result_text.value = "无法读取图片"; self.result_text.color = Theme.ERROR
                self.status_text.value = ""; self.page.update(); return

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]; nw = 640; nh = int(h*(nw/w))
            from PIL import Image; buf = BytesIO()
            Image.fromarray(cv2.resize(img_rgb, (nw,nh))).save(buf, format="PNG")
            self.video_image.src_base64 = base64.b64encode(buf.getvalue()).decode()
            self.video_display.content = self.video_image; self.video_display.update()

            self.status_text.value = "正在提取特征..."; self.status_text.color = Theme.PRIMARY
            self.page.update()

            self._detect_and_recognize(img_rgb)

            self.status_text.value = "正在匹配数据库..."; self.status_text.color = Theme.PRIMARY
            self.page.update()

            df = getattr(self, '_annotated_frame', img_rgb)
            h2, w2 = df.shape[:2]; nw2 = 640; nh2 = int(h2*(nw2/w2))
            from PIL import Image as PILImg; buf2 = BytesIO()
            PILImg.fromarray(cv2.resize(df, (nw2,nh2))).save(buf2, format="PNG")
            self.video_image.src_base64 = base64.b64encode(buf2.getvalue()).decode()
            self.video_image.update()

            if self.recognized_box:
                l, t, r, b = self.recognized_box
                fc = img_rgb[t:b, l:r]
                if fc.size > 0:
                    fh2, fw2 = fc.shape[:2]
                    nw3 = 150; nh3 = int(fh2*(nw3/fw2)) if fw2>0 else 150
                    from PIL import Image as PILImg2; buf3 = BytesIO()
                    PILImg2.fromarray(cv2.resize(fc, (nw3,nh3))).save(buf3, format="PNG")
                    self.face_placeholder.content = ft.Image(
                        src_base64=base64.b64encode(buf3.getvalue()).decode(),
                        width=150, height=150, fit=ft.ImageFit.CONTAIN,
                        border_radius=ft.border_radius.all(12))
                    self.face_placeholder.bgcolor = "transparent"; self.face_placeholder.update()

            self.status_text.value = ""
            self.page.update()
        except Exception as ex:
            self.result_text.value = f"导入失败: {ex}"; self.result_text.color = Theme.ERROR
            self.status_text.value = ""; self.page.update()

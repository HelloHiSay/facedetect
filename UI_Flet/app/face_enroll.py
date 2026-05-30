import os
os.environ['OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS'] = '0'
import flet as ft
import base64
import os
import threading
import time
import traceback
from io import BytesIO
from config import Theme


def build_face_enroll(page: ft.Page):
    enroll = FaceEnrollUI(page)
    return enroll.build()


class FaceEnrollUI:
    def __init__(self, page: ft.Page):
        self.page = page
        self.cap = None
        self.is_capturing = False
        self.captured_frame = None
        self.video_thread = None
        self.camera_idx = 0

        self.video_image = ft.Image(
            src_base64="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOQk7MHAADZAHw9zmrkAAAAAElFTkSuQmCC",
            width=620,
            height=440,
            fit=ft.ImageFit.CONTAIN,
            border_radius=ft.border_radius.all(16),
        )
        self.video_placeholder = ft.Column(
            [
                ft.Icon(ft.Icons.VIDEOCAM_ROUNDED, size=60, color=Theme.TEXT_MUTED),
                ft.Text("摄像头未开启", size=14, color=Theme.TEXT_MUTED),
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.CENTER,
        )
        self.video_display = ft.Container(
            content=self.video_placeholder,
            bgcolor=Theme.BG_INPUT,
            border_radius=20,
            padding=4,
            width=628,
            height=448,
            alignment=ft.alignment.center,
        )

        self.status_text = ft.Text(
            "请打开摄像头并拍照录入人脸",
            size=15,
            color=Theme.TEXT_SECONDARY,
        )
        self.status_icon = ft.Icon(
            ft.Icons.INFO_ROUNDED,
            size=20,
            color=Theme.PRIMARY,
        )

        self.name_field = ft.TextField(
            label="姓名",
            prefix_icon=ft.Icons.PERSON_ROUNDED,
            border_radius=12,
            text_size=15,
            height=50,
            width=280,
        )
        from services.db import get_departments
        depts = get_departments()
        self.dept_field = ft.Dropdown(
            width=280,
            border_radius=12,
            hint_text="选择部门",
            options=[ft.dropdown.Option(d, d) for d in depts],
        )

        self.preview_container = ft.Container(
            content=ft.Icon(ft.Icons.PHOTO_CAMERA, size=50, color=Theme.TEXT_MUTED),
            bgcolor=Theme.BG_INPUT,
            border_radius=16,
            width=220,
            height=160,
            alignment=ft.alignment.center,
        )

        self.file_picker = ft.FilePicker(on_result=self._on_file_picked)
        page.overlay.append(self.file_picker)

        self.folder_picker = ft.FilePicker(on_result=self._on_folder_picked)
        page.overlay.append(self.folder_picker)

    def build(self):
        # 刷新部门下拉选项
        from services.db import get_departments
        depts = get_departments()
        self.dept_field.options = [ft.dropdown.Option(d, d) for d in depts]

        return ft.Column(
            [
                ft.Row(
                    [
                        ft.Icon(ft.Icons.PERSON_ADD_ROUNDED, size=30, color=Theme.SECONDARY),
                        ft.Text("人脸录入", size=26, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
                    ],
                ),
                ft.Container(height=20),
                ft.Row(
                    [
                        self._build_camera_panel(),
                        self._build_form_panel(),
                    ],
                    spacing=20,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                ),
            ],
            scroll=ft.ScrollMode.AUTO,
        )

    def _build_camera_panel(self):
        # 统一按钮样式
        btn_style = lambda bg: ft.ButtonStyle(
            bgcolor=bg, color=ft.Colors.WHITE,
            shape=ft.RoundedRectangleBorder(radius=12),
            padding=ft.padding.only(left=18, right=18, top=11, bottom=11),
        )

        camera_dd = ft.Dropdown(
            width=138, border_radius=10, text_size=14,
            options=[ft.dropdown.Option(str(i), f"摄像头 {i}") for i in range(5)],
            value="0",
            on_change=self._on_camera_change,
        )

        button_row = ft.Row(
            [
                ft.ElevatedButton("打开摄像头", icon=ft.Icons.VIDEOCAM_ROUNDED,
                                  style=btn_style(Theme.PRIMARY),
                                  on_click=self._toggle_camera),
                ft.Container(width=4),
                ft.Row([ft.Icon(ft.Icons.VIDEOCAM, size=16, color=Theme.TEXT_SECONDARY), camera_dd], spacing=4),
                ft.Container(width=4),
                ft.ElevatedButton("拍照", icon=ft.Icons.CAMERA,
                                  style=btn_style(Theme.SECONDARY),
                                  on_click=self._capture_photo),
                ft.ElevatedButton("照片导入", icon=ft.Icons.UPLOAD_FILE,
                                  style=btn_style(Theme.ACCENT),
                                  on_click=self._import_photo),
                ft.ElevatedButton("批量导入", icon=ft.Icons.FOLDER_OPEN_ROUNDED,
                                  style=btn_style(Theme.WARNING),
                                  on_click=self._batch_import),
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=8,
            wrap=True,
        )

        return ft.Container(
            content=ft.Column(
                [
                    self.video_display,
                    ft.Container(height=14),
                    button_row,
                    ft.Container(height=8),
                    ft.Row([self.status_icon, self.status_text],
                           alignment=ft.MainAxisAlignment.CENTER),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            bgcolor=Theme.BG_CARD,
            border_radius=22,
            padding=22,
            expand=True,
        )

    def _build_form_panel(self):
        return ft.Container(
            content=ft.Column(
                [
                    ft.Text("员工信息", size=18, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
                    ft.Container(height=20),
                    self.name_field,
                    ft.Container(height=14),
                    self.dept_field,
                    ft.Container(height=14),

                    ft.Text("人脸照片预览", size=14, weight=ft.FontWeight.W_600, color=Theme.TEXT_SECONDARY),
                    ft.Container(height=10),
                    self.preview_container,

                    ft.Container(height=20),
                    ft.ElevatedButton(
                        "提交录入",
                        icon=ft.Icons.CLOUD_UPLOAD_ROUNDED,
                        width=240,
                        height=48,
                        style=ft.ButtonStyle(
                            bgcolor=Theme.SUCCESS,
                            color=ft.Colors.WHITE,
                            text_style=ft.TextStyle(size=16, weight=ft.FontWeight.BOLD),
                            shape=ft.RoundedRectangleBorder(radius=12),
                        ),
                        on_click=self._submit_enroll,
                    ),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            bgcolor=Theme.BG_CARD,
            border_radius=22,
            padding=22,
            width=300,
        )

    # ==================== 摄像头控制 ====================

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
        self.cap, _ = self._try_open_camera(self.camera_idx)
        if self.cap is None:
            self.status_text.value = f"无法打开摄像头 {self.camera_idx}"
            self.status_icon.color = Theme.ERROR
            self.page.update()
            return False

        self.is_capturing = True
        self.status_text.value = "摄像头已打开，请拍照"
        self.status_icon.color = Theme.SUCCESS
        self.video_display.content = self.video_image
        self.video_display.update()
        self.page.update()

        self.video_thread = threading.Thread(target=self._video_loop, daemon=True)
        self.video_thread.start()
        return True

    def _stop_camera(self):
        self.is_capturing = False
        if self.video_thread and self.video_thread.is_alive():
            self.video_thread.join(timeout=1.5)
        if self.cap is not None:
            try: self.cap.release()
            except Exception: pass
        self.cap = None
        self.video_display.content = self.video_placeholder
        self.video_display.update()
        self.video_image.src_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOQk7MHAADZAHw9zmrkAAAAAElFTkSuQmCC"
        self.status_text.value = "请打开摄像头并拍照录入人脸"
        self.status_icon.color = Theme.PRIMARY
        self.status_icon.name = ft.Icons.INFO_ROUNDED

    def _toggle_camera(self, e):
        if not self.is_capturing:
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
        was_open = self.is_capturing
        if was_open:
            self._stop_camera()
        self.camera_idx = new_idx
        if was_open:
            self._start_camera()
            self.page.update()

    def _video_loop(self):
        fc = 0; t0 = time.time(); bad_frames = 0
        while self.is_capturing:
            try:
                import cv2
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
                self.captured_frame = frame.copy()
                fc += 1

                if fc % 60 == 0:
                    self._detect_and_annotate(frame)
                display = getattr(self, '_enroll_annotated', frame)

                if fc % 20 == 0:
                    el = time.time() - t0
                    self._fps_val = fc / el if el > 0 else 0
                fps = getattr(self, '_fps_val', 0)
                if fps > 0:
                    cv2.putText(display, f'FPS: {fps:.0f}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

                if fc % 4 == 0:
                    h2, w2 = display.shape[:2]
                    nw2 = 480; nh2 = int(h2 * (nw2 / w2))
                    _, buf2 = cv2.imencode('.jpg', cv2.resize(display, (nw2, nh2)), [cv2.IMWRITE_JPEG_QUALITY, 55])
                    self.video_image.src_base64 = base64.b64encode(buf2).decode()
                    self.video_image.update()
            except AssertionError:
                self.is_capturing = False; break
            except Exception as ex:
                print(f"Video error: {ex}"); break
        if self.cap is not None:
            try: self.cap.release()
            except Exception: pass
        self.cap = None

    def _detect_and_annotate(self, frame_bgr):
        """检测人脸并与特征库比对，绘制框和标签（录入页实时预览）"""
        try:
            import cv2
            from services.face_service import yolo_detect, get_scrfd_kps, get_cached_features
            from mysql.faceDB import arcface_embedding, cosine_similarity

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            ih, iw = frame_rgb.shape[:2]
            yolo_faces = yolo_detect(frame_rgb)
            annotated = frame_bgr.copy()
            if not yolo_faces:
                self._enroll_annotated = annotated
                self.status_text.value = "摄像头已打开，请拍照"
                self.status_icon.color = Theme.PRIMARY
                return

            x, y, w, h = max(yolo_faces, key=lambda b: b[2]*b[3])
            x = max(0, x); y = max(0, y)
            w = min(w, iw - x); h = min(h, ih - y)
            if w < 30 or h < 30:
                self._enroll_annotated = annotated; return

            kps = get_scrfd_kps(frame_rgb, (x, y, w, h))
            emb = arcface_embedding(frame_rgb, x, y, w, h, kps=kps)
            features, uids, names = get_cached_features()
            best_name, best_sim = None, 0.0
            if features:
                for i, feat in enumerate(features):
                    try:
                        sim = cosine_similarity(emb, feat)
                        if sim > best_sim:
                            best_sim = sim
                            if i < len(names): best_name = names[i]
                    except: continue

            SIM_H, SIM_M, SIM_MIN = 0.55, 0.40, 0.30
            if best_name and best_sim >= SIM_MIN:
                conf = max(0, min(100, best_sim * 100))
                if best_sim >= SIM_H:
                    box_color = (0, 200, 60); label_bg = (0, 90, 15)
                    text_color = (255, 255, 255)
                    label = f"{best_name} {conf:.0f}%"
                    self.status_text.value = f"已识别: {best_name}"
                    self.status_icon.color = Theme.SUCCESS
                elif best_sim >= SIM_M:
                    box_color = (0, 215, 255); label_bg = (0, 235, 255)
                    text_color = (0, 0, 0)
                    label = f"{best_name} ?{conf:.0f}%"
                    self.status_text.value = f"疑似: {best_name}，建议重新拍照"
                    self.status_icon.color = Theme.WARNING
                else:
                    box_color = (200, 120, 50); label_bg = (80, 35, 5)
                    text_color = (255, 255, 255)
                    label = "Stranger"
                    self.status_text.value = "匹配度过低，请重新拍照"
                    self.status_icon.color = Theme.ERROR
            else:
                box_color = (200, 120, 50); label_bg = (80, 35, 5)
                text_color = (255, 255, 255)
                label = "Stranger"
                self.status_text.value = "陌生人 - 请拍照录入"
                self.status_icon.color = Theme.WARNING

            from services.face_service import draw_face_label
            self._enroll_annotated = draw_face_label(
                annotated, x, y, w, h, label, box_color, label_bg, text_color)
        except Exception as ex:
            print(f"Enroll detect error: {ex}")
            traceback.print_exc()
            self._enroll_annotated = frame_bgr

    def _capture_photo(self, e):
        if self.captured_frame is not None:
            # ★ 保存拍照瞬间的帧副本，防止提交时使用已变化的实时帧
            self.captured_photo = self.captured_frame.copy()
            try:
                import cv2
                frame_rgb = cv2.cvtColor(self.captured_photo, cv2.COLOR_BGR2RGB)
                h, w = frame_rgb.shape[:2]
                new_w = 220
                new_h = int(h * (new_w / w))
                frame_resized = cv2.resize(frame_rgb, (new_w, new_h))

                from PIL import Image
                buffer = BytesIO()
                Image.fromarray(frame_resized).save(buffer, format="PNG")
                img_base64 = base64.b64encode(buffer.getvalue()).decode()

                preview = ft.Image(
                    src_base64=img_base64,
                    width=220,
                    height=160,
                    fit=ft.ImageFit.CONTAIN,
                    border_radius=ft.border_radius.all(12),
                )
                self.preview_container.content = preview
                self.preview_container.bgcolor = "transparent"
                self.preview_container.update()

                self.status_text.value = "拍照成功！请填写信息后提交"
                self.status_icon.color = Theme.SUCCESS
                self.status_icon.name = ft.Icons.CHECK_CIRCLE_ROUNDED
                self.page.update()
            except Exception as ex:
                self.status_text.value = f"拍照失败: {ex}"
                self.status_icon.color = Theme.ERROR
                self.page.update()
        else:
            self.status_text.value = "请先打开摄像头"
            self.status_icon.color = Theme.WARNING
            self.page.update()

    def _import_photo(self, e):
        self.status_text.value = "正在打开文件选择器..."
        self.status_icon.color = Theme.PRIMARY
        self.page.update()
        self.file_picker.pick_files(
            allow_multiple=False,
            file_type=ft.FilePickerFileType.IMAGE,
        )

    def _on_file_picked(self, r):
        if not r.files or len(r.files) == 0:
            return
        file_path = r.files[0].path
        try:
            import cv2
            img = cv2.imread(file_path)
            if img is None:
                self.status_text.value = "无法读取图片文件"
                self.status_icon.color = Theme.ERROR
                self.page.update()
                return

            # 使用 Haar 级联检测人脸
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)

            if len(faces) > 0:
                # 取最大的人脸用于预览
                x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
                face_crop = img[y:y+h, x:x+w]
                face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                # 保存完整图片用于 dlib 特征提取（避免裁剪导致坐标偏移）
                self.captured_frame = img
            else:
                # 没有检测到人脸，使用整张图片
                self.captured_frame = img
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                face_rgb = img_rgb

            # 调整预览尺寸
            fh, fw = face_rgb.shape[:2]
            new_w = 220
            new_h = int(fh * (new_w / fw))
            face_resized = cv2.resize(face_rgb, (new_w, new_h))

            from PIL import Image
            buffer = BytesIO()
            Image.fromarray(face_resized).save(buffer, format="PNG")
            img_base64 = base64.b64encode(buffer.getvalue()).decode()

            preview = ft.Image(
                src_base64=img_base64,
                width=220,
                height=160,
                fit=ft.ImageFit.CONTAIN,
                border_radius=ft.border_radius.all(12),
            )
            self.preview_container.content = preview
            self.preview_container.bgcolor = "transparent"
            self.preview_container.update()

            if len(faces) > 0:
                self.status_text.value = f"检测到 {len(faces)} 个人脸，已选取最大人脸"
                self.status_icon.color = Theme.SUCCESS
                self.status_icon.name = ft.Icons.CHECK_CIRCLE_ROUNDED
            else:
                self.status_text.value = "未检测到人脸，已导入整张图片"
                self.status_icon.color = Theme.WARNING
                self.status_icon.name = ft.Icons.WARNING_ROUNDED

            # 同时显示导入的图片到视频区域
            ih, iw = img.shape[:2]
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            new_w2 = 620
            new_h2 = int(ih * (new_w2 / iw))
            img_resized = cv2.resize(img_rgb, (new_w2, new_h2))
            buffer2 = BytesIO()
            Image.fromarray(img_resized).save(buffer2, format="PNG")
            self.video_image.src_base64 = base64.b64encode(buffer2.getvalue()).decode()
            self.video_display.content = self.video_image
            self.video_display.update()

            self.page.update()
        except Exception as ex:
            self.status_text.value = f"导入照片失败: {ex}"
            self.status_icon.color = Theme.ERROR
            self.page.update()

    def _submit_enroll(self, e):
        name = self.name_field.value.strip()
        dept = self.dept_field.value or ''

        if not name:
            self.status_text.value = "请输入姓名"
            self.status_icon.color = Theme.ERROR
            self.page.update()
            return

        if getattr(self, 'captured_photo', None) is None and self.captured_frame is None:
            self.status_text.value = "请先拍照或导入照片"
            self.status_icon.color = Theme.ERROR
            self.page.update()
            return

        try:
            import cv2, numpy as np, json
            from mysql.faceDB import arcface_embedding
            from services.db import insert_employee, insert_face_embedding, get_next_uid
            from services.auth import AuthState
            from services.face_service import yolo_detect, get_scrfd_kps

            # 1. 使用拍照时保存的快照，优先；否则用实时帧
            cp = getattr(self, 'captured_photo', None)
            img = cp if cp is not None else self.captured_frame
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            faces = yolo_detect(img_rgb)
            if not faces:
                self.status_text.value = "未检测到人脸，请重新拍照"
                self.status_icon.color = Theme.ERROR
                self.page.update()
                return

            # 2. 提取 ArcFace embedding
            x, y, w, h = max(faces, key=lambda b: b[2]*b[3])
            kps = get_scrfd_kps(img_rgb, (x, y, w, h))
            embedding = arcface_embedding(img_rgb, x, y, w, h, kps=kps)

            # 镜像特征
            mirrored = cv2.flip(img_rgb, 1)
            embedding_m = None
            faces_m = yolo_detect(mirrored)
            if faces_m:
                xm, ym, wm, hm = max(faces_m, key=lambda b: b[2]*b[3])
                kps_m = get_scrfd_kps(mirrored, (xm, ym, wm, hm))
                embedding_m = arcface_embedding(mirrored, xm, ym, wm, hm, kps=kps_m)

            # 3. 特征成功提取后，再创建员工记录
            auth = AuthState()
            admin_username = auth.username
            uid = get_next_uid()

            emp_ok = insert_employee(
                uid=uid, nick_name=name, username=admin_username,
                real_name=name, department=dept, admin_username=admin_username,
            )
            if not emp_ok:
                self.status_text.value = f"录入失败（数据库错误）"
                self.status_icon.color = Theme.ERROR
                self.page.update()
                return

            # 4. 写入人脸特征
            ok1 = insert_face_embedding(uid, mirror=0, mask=0, face_embedding=embedding.tolist())
            ok2 = True
            if embedding_m is not None:
                ok2 = insert_face_embedding(uid, mirror=1, mask=0, face_embedding=embedding_m.tolist())

            if ok1 and ok2:
                self.status_text.value = f"录入成功！{name} (UID: {uid})"
                self.status_icon.color = Theme.SUCCESS
                from services.face_service import refresh_features
                refresh_features()
            else:
                self.status_text.value = "人脸特征写入失败，请重试"
                self.status_icon.color = Theme.ERROR
        except Exception as ex:
            self.status_text.value = f"录入失败: {ex}"
            self.status_icon.color = Theme.ERROR

        self.status_icon.name = ft.Icons.CHECK_CIRCLE_ROUNDED
        self.name_field.value = ""
        self.dept_field.value = None
        self.page.update()

    # ==================== 批量导入 ====================

    def _batch_import(self, e):
        self.status_text.value = "正在打开文件夹选择器..."
        self.status_icon.color = Theme.PRIMARY
        self.page.update()
        self.folder_picker.get_directory_path(dialog_title="选择员工照片根目录")

    def _on_folder_picked(self, r):
        path = r.path if r.path else None
        if not path:
            return
        self.page.run_thread(self._batch_process, path)

    def _extract_name(self, fname):
        """从文件名提取员工姓名：去掉扩展名后，如果是'编号_名字'格式取后半部分"""
        name = os.path.splitext(fname)[0]
        parts = name.split('_', 1)
        if len(parts) == 2 and parts[0].isdigit():
            return parts[1]
        return name

    def _batch_process(self, root_dir):
        import os, cv2, numpy as np
        from mysql.faceDB import arcface_embedding
        from services.db import insert_employee, insert_face_embedding, get_next_uid, add_department, get_departments
        from services.auth import AuthState

        current_admin = AuthState().username
        results = []; total_files = 0; processed = 0

        subdirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        all_files = []
        flat_mode = False

        if subdirs:
            # 模式A：根目录 → 部门子文件夹 → 图片
            for dept_name in subdirs:
                dept_path = os.path.join(root_dir, dept_name)
                for fname in os.listdir(dept_path):
                    if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                        all_files.append((dept_name, dept_path, fname))
        else:
            # 模式B：根目录直接放图片 → 文件夹名作为部门
            dept_name = os.path.basename(root_dir)
            for fname in os.listdir(root_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                    all_files.append((dept_name, root_dir, fname))
            flat_mode = True

        total_files = len(all_files)

        if total_files == 0:
            self.status_text.value = "未找到图片文件（支持jpg/jpeg/png/webp）"
            self.status_icon.color = Theme.ERROR
            self.page.update()
            return

        self._batch_pb = ft.ProgressBar(width=300, value=0)
        self._batch_pt = ft.Text(f"0 / {total_files}", size=14, color=Theme.TEXT_SECONDARY)
        self._batch_st = ft.Text("准备导入...", size=13, color=Theme.TEXT_SECONDARY)

        pdlg = ft.AlertDialog(
            title=ft.Text("批量导入人脸", weight=ft.FontWeight.BOLD),
            content=ft.Column([
                ft.Text(f"共 {total_files} 个文件", size=14, color=Theme.TEXT_SECONDARY),
                ft.Container(height=12), self._batch_pb, ft.Container(height=8),
                self._batch_pt, ft.Container(height=4), self._batch_st,
            ], width=320, height=160),
        )
        self.page.open(pdlg); self.page.update()

        existing_depts = set(get_departments())
        dept_names = {d for d, _, _ in all_files}
        for dept_name in dept_names:
            if dept_name not in existing_depts:
                add_department(dept_name); existing_depts.add(dept_name)

        for dept_name, dept_path, fname in all_files:
            processed += 1
            name = self._extract_name(fname); fp = os.path.join(dept_path, fname)
            self._batch_pb.value = processed / total_files
            self._batch_pt.value = f"{processed} / {total_files}"
            self._batch_st.value = f"处理中: {dept_name}/{fname}"
            self.page.update()

            try:
                img = cv2.imread(fp)
                if img is None: results.append((fname, dept_name, "无法读取")); continue
                from services.face_service import yolo_detect, get_scrfd_kps
                faces = yolo_detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if not faces: results.append((fname, dept_name, "未检测到人脸")); continue

                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                kps = get_scrfd_kps(img_rgb, (x, y, w, h))
                embedding = arcface_embedding(img_rgb, x, y, w, h, kps=kps)
                uid = get_next_uid()
                if not insert_employee(uid=uid, nick_name=name, username=uid, real_name=name,
                                       department=dept_name, admin_username=current_admin):
                    results.append((fname, dept_name, "DB写入失败")); continue
                insert_face_embedding(uid, mirror=0, mask=0, face_embedding=embedding.tolist())

                mirrored = cv2.flip(img_rgb, 1)
                faces_m = yolo_detect(mirrored)
                if faces_m:
                    xm, ym, wm, hm = max(faces_m, key=lambda b: b[2] * b[3])
                    kps_m = get_scrfd_kps(mirrored, (xm, ym, wm, hm))
                    embedding_m = arcface_embedding(mirrored, xm, ym, wm, hm, kps=kps_m)
                    insert_face_embedding(uid, mirror=1, mask=0, face_embedding=embedding_m.tolist())
                results.append((fname, dept_name, "成功"))
            except Exception as ex:
                results.append((fname, dept_name, f"错误: {ex}"))

        pdlg.open = False; self.page.update()
        ok = sum(1 for r in results if r[2] == "成功")
        ng = sum(1 for r in results if r[2] != "成功")
        summary = f"总: {total_files} | 成功: {ok} | 失败: {ng}"
        detail_rows = []
        for r in results[:15]:
            c = Theme.SUCCESS if r[2] == "成功" else Theme.ERROR
            detail_rows.append(ft.Text(f"{r[0]} | {r[1]} | {r[2]}", size=12, color=c))
        if len(results) > 15:
            detail_rows.append(ft.Text(f"... 及其他 {len(results)-15} 条", size=12, color=Theme.TEXT_MUTED))

        rdlg = ft.AlertDialog(
            title=ft.Text("导入完成", weight=ft.FontWeight.BOLD),
            content=ft.Column([
                ft.Text(summary, size=15, color=Theme.SUCCESS if ng == 0 else Theme.WARNING),
                ft.Container(height=8), ft.Divider(color=Theme.TEXT_MUTED), ft.Container(height=8),
                ft.Text("详情:", size=13, color=Theme.TEXT_SECONDARY), *detail_rows,
            ], width=450, height=360, scroll=ft.ScrollMode.AUTO),
            actions=[ft.TextButton("关闭", on_click=lambda e, d=rdlg: (setattr(d, 'open', False), self.page.update()))],
        )
        self.page.open(rdlg); self.page.update()


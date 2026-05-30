"""人脸识别服务层——YOLO检测 + SCRFD关键点 + ArcFace识别 + 特征缓存"""
import os, threading

_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_yolo_model = None
_lock = threading.Lock()

# 全局人脸特征缓存
_cached_features = None  # (features_list, uids_list, names_list)
_cache_lock = threading.Lock()


def get_yolo():
    """全局 YOLO 单例（线程安全）"""
    global _yolo_model
    if _yolo_model is None:
        with _lock:
            if _yolo_model is None:
                from ultralytics import YOLO
                model_path = os.path.join(_project_root, 'runs', 'train', 'exp2', 'weights', 'best.pt')
                _yolo_model = YOLO(model_path)
    return _yolo_model


def yolo_detect(frame_rgb):
    """YOLO 检测人脸，返回 [(x, y, w, h), ...]"""
    model = get_yolo()
    results = model(frame_rgb, verbose=False, conf=0.25)
    faces = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            faces.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
    return faces


def get_scrfd_kps(frame_rgb, yolo_bbox):
    """
    YOLO检测到人脸后，用SCRFD在同一帧上找到匹配人脸，返回真实5点关键点。
    如果SCRFD没有匹配到（IoU<0.3），返回None，调用方回退到bbox估测。
    返回: np.ndarray shape (5,2) 或 None
    """
    from mysql.faceDB import _get_insightface
    app = _get_insightface()
    scrfd_faces = app.get(frame_rgb, max_num=0)
    if not scrfd_faces:
        return None

    x, y, w, h = yolo_bbox
    yolo_area = w * h
    best_iou, best_face = 0.0, None
    for f in scrfd_faces:
        fx1, fy1, fx2, fy2 = f.bbox
        ix1 = max(x, fx1); iy1 = max(y, fy1)
        ix2 = min(x + w, fx2); iy2 = min(y + h, fy2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        inter = (ix2 - ix1) * (iy2 - iy1)
        union = yolo_area + (fx2 - fx1) * (fy2 - fy1) - inter
        iou = inter / union if union > 0 else 0
        if iou > best_iou:
            best_iou = iou
            best_face = f

    if best_iou > 0.3 and best_face is not None:
        return best_face.kps
    return None


def get_cached_features():
    """获取缓存的全部人脸特征"""
    global _cached_features
    with _cache_lock:
        if _cached_features is not None:
            return _cached_features
    refresh_features()
    return _cached_features


def draw_face_label(img, x, y, w, h, label, box_color, label_bg, text_color):
    """
    统一人脸标注渲染——严格视觉规范。
    - 框线 thickness 跟随图像宽（2~4px），不随人脸大小变化
    - 字体 0.55~0.75 区间，基于 bbox_w/220，长名字自动缩小
    - 标签宽度 ≤ bbox 宽度，超出逐步缩字至 0.45，仍超出则截断
    - 固定小 padding，标签高度自然跟随文字
    """
    import cv2

    ih, iw = img.shape[:2]
    FONT = cv2.FONT_HERSHEY_DUPLEX
    PAD_X, PAD_Y = 8, 6

    # ---- 1. 框线厚度：基于图像宽（500px=2px, 1500px=3px, 2000px+=4px）----
    bbox_thickness = max(2, min(4, int(iw / 500)))

    # ---- 2. 字体基准：基于 bbox 宽 / 220，钳位 0.55~0.75 ----
    font_scale = max(0.55, min(0.75, w / 220.0))

    # ---- 3. 长名字自动缩小 ----
    name_raw = str(label).split()[0]
    nlen = len(name_raw)
    if nlen > 12:
        font_scale *= 0.75
    elif nlen > 8:
        font_scale *= 0.85
    font_scale = max(0.45, font_scale)

    font_thickness = 2 if font_scale >= 0.65 else 1
    display_label = str(label)

    # ---- 4. 标签宽度 ≤ bbox 宽度：逐步缩字，再截断 ----
    (tw, th), _ = cv2.getTextSize(display_label, FONT, font_scale, font_thickness)
    while tw > w and font_scale > 0.45:
        font_scale -= 0.05
        if font_scale < 0.55:
            font_thickness = 1
        (tw, th), _ = cv2.getTextSize(display_label, FONT, font_scale, font_thickness)
    if tw > w and len(display_label) > 5:
        display_label = display_label[:5] + "..."
        (tw, th), _ = cv2.getTextSize(display_label, FONT, font_scale, font_thickness)

    # ---- 5. 标签尺寸 ----
    bw = tw + PAD_X * 2
    bh = th + PAD_Y * 2

    # ---- 6. 标签位置：优先框上方，无空间则放框下方 ----
    label_y1 = y - bh - 4
    if label_y1 < 0:
        label_y1 = y + h + 4

    label_x1 = x
    label_x2 = x + bw
    if label_x2 > iw:
        label_x1 = max(0, iw - bw)
        label_x2 = iw

    label_y2 = label_y1 + bh

    # ---- 7. 绘制 ----
    cv2.rectangle(img, (x, y), (x + w, y + h), box_color, bbox_thickness)
    cv2.rectangle(img, (label_x1, label_y1), (label_x2, label_y2), label_bg, -1)
    cv2.rectangle(img, (label_x1, label_y1), (label_x2, label_y1 + 2), box_color, -1)

    text_x = label_x1 + PAD_X
    text_y = label_y1 + (bh + th) // 2
    cv2.putText(img, display_label, (text_x, text_y), FONT,
                font_scale, text_color, font_thickness, cv2.LINE_AA)

    return img


def refresh_features():
    """刷新特征缓存"""
    global _cached_features
    try:
        from services.db import get_all_face_features
        feats = get_all_face_features()
        with _cache_lock:
            _cached_features = feats
    except Exception as e:
        print(f"Feature cache refresh error: {e}")

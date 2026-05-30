import os, sys, ctypes, json, threading

# 预加载 CUDA/cuDNN DLL（onnxruntime-gpu 必须在 import 前完成此步骤）
_torch_lib = os.path.join(sys.prefix, 'lib', 'site-packages', 'torch', 'lib')
_nvidia_cublas = os.path.join(sys.prefix, 'lib', 'site-packages', 'nvidia', 'cublas', 'bin')
_nvidia_cudnn = os.path.join(sys.prefix, 'lib', 'site-packages', 'nvidia', 'cudnn', 'bin')

# 添加 CUDA DLL 搜索路径
for _dll_dir in [_torch_lib, _nvidia_cublas, _nvidia_cudnn]:
    if os.path.isdir(_dll_dir):
        os.add_dll_directory(_dll_dir)

# ★ 关键：先 import torch，让其初始化 CUDA 运行时。
# torch 加载后 cuDNN/cuBLAS/cuDART 等 DLL 已在内存中，
# 之后 onnxruntime-gpu 导入时就能复用这些 DLL 并成功加载 CUDA provider。
try:
    import torch
except Exception:
    pass

from mysql.dataDB import *
import dlib
import numpy as np
import cv2

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- dlib 模块（已迁移至 InsightFace，仅保留接口兼容，文件缺失时静默跳过）----
detector = None
predictor = None
face_reco_model = None
try:
    detector = dlib.get_frontal_face_detector()
    _dlib_shape_path = os.path.join(_PROJECT_ROOT, 'data/dlib/shape_predictor_68_face_landmarks.dat')
    if os.path.exists(_dlib_shape_path):
        predictor = dlib.shape_predictor(_dlib_shape_path)
        face_reco_model = dlib.face_recognition_model_v1(
            os.path.join(_PROJECT_ROOT, 'data/dlib/dlib_face_recognition_resnet_model_v1.dat'))
except Exception:
    pass
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ---- InsightFace ArcFace 主引擎 ----
_insightface = None
_insightface_lock = threading.Lock()

def _get_insightface():
    """InsightFace SCRFD+ArcFace 全局单例（线程安全）。首次调用加载所有模型，约 2-5 秒。"""
    global _insightface
    if _insightface is None:
        with _insightface_lock:
            if _insightface is None:
                os.environ.setdefault('INSIGHTFACE_DISABLE_LOGGING', '1')
                from insightface.app import FaceAnalysis
                root = os.path.expanduser('~/.insightface')
                _insightface = FaceAnalysis(name='buffalo_l', root=root)
                _insightface.prepare(ctx_id=0, det_size=(640, 640))
    return _insightface


def arcface_embedding(img_rgb, x, y, w, h, kps=None):
    """
    ArcFace 512D L2 归一化 embedding。
    kps 为 (5,2) ndarray 时使用真实关键点（SCRFD 提供）；为 None 时从 bbox 估测。
    返回: np.ndarray shape (512,) float32, L2 norm = 1.0
    """
    app = _get_insightface()
    rec = app.models['recognition']

    if kps is None:
        # bbox 估测关键点
        kps = np.array([
            [x + 0.30*w, y + 0.30*h],
            [x + 0.70*w, y + 0.30*h],
            [x + 0.50*w, y + 0.55*h],
            [x + 0.35*w, y + 0.70*h],
            [x + 0.65*w, y + 0.70*h],
        ], dtype=np.float32)

    class _Face: pass
    face = _Face(); face.kps = kps
    emb = rec.get(img_rgb, face)
    emb = emb / (np.linalg.norm(emb) + 1e-10)
    return emb.astype(np.float32)


def cosine_similarity(emb1, emb2):
    """余弦相似度 ∈ [0, 1]；embedding 已 L2 归一化时直接用点积"""
    e1 = np.asarray(emb1, dtype=np.float32)
    e2 = np.asarray(emb2, dtype=np.float32)
    e1 = e1 / (np.linalg.norm(e1) + 1e-10)
    e2 = e2 / (np.linalg.norm(e2) + 1e-10)
    return float(np.dot(e1, e2))


# ======== dlib 向后兼容接口 ========

def return_face_recognition_result(img, face):
    """[兼容] dlib 128D 特征提取（dlib 模型不可用时抛出 RuntimeError）"""
    if predictor is None or face_reco_model is None:
        raise RuntimeError('dlib models not available (migrated to InsightFace ArcFace)')
    shape = predictor(img, face)
    featureX = face_reco_model.compute_face_descriptor(img, shape)
    return [featureX[i] for i in range(len(featureX))]

def return_euclidean_distance(feature_1, feature_2):
    """[兼容] dlib 欧氏距离"""
    f1 = np.array(feature_1); f2 = np.array(feature_2)
    return float(np.sqrt(np.sum(np.square(f1 - f2))))

def to_dlib_rectangle(face):
    return dlib.rectangle(face[0], face[1], face[0] + face[2], face[1] + face[3])

def cut_pic(img, face):
    img_h, img_w = img.shape[:2]
    d = face
    h, w = d.bottom() - d.top(), d.right() - d.left()
    blank = np.zeros((h, w, 3), np.uint8)
    for i in range(h):
        if d.top() + i >= img_h: continue
        for j in range(w):
            if d.left() + j >= img_w: continue
            blank[i][j] = img[d.top() + i][d.left() + j]
    return cv2.resize(blank, (200, 200), interpolation=cv2.INTER_CUBIC)


# ======== 特征数据库加载（ArcFace 优先） ========

def get_all_features():
    """加载全部 ArcFace embedding（512D），过滤旧 dlib 128D 数据"""
    features, names, uids = [], [], []
    try:
        sql = ("SELECT ef.uid, ef.face_embedding, e.real_name "
               "FROM employee_faces ef LEFT JOIN employees e ON ef.uid = e.uid")
        for row in selectDB(sql):
            emb_str = row.get('face_embedding')
            if not emb_str: continue
            try:
                emb = json.loads(emb_str)
            except Exception:
                try: emb = eval(emb_str)
                except Exception: continue
            emb = np.array(emb, dtype=np.float32)
            if emb.shape[0] != 512:  # 跳过旧的 dlib 128D 数据
                continue
            features.append(emb)
            uids.append(row.get('uid', ''))
            names.append(row.get('real_name', row.get('uid', '')))
    except Exception as e:
        print(f"get_all_features error: {e}")
    return features, names, uids

def get_features_by_uid(uid):
    features, names = [], []
    try:
        sql = ("SELECT ef.*, e.real_name FROM employee_faces ef "
               "LEFT JOIN employees e ON ef.uid = e.uid WHERE ef.uid = %s")
        for row in selectDB(sql, (uid,)):
            emb_str = row.get('face_embedding')
            if not emb_str: continue
            try: emb = json.loads(emb_str)
            except Exception:
                try: emb = eval(emb_str)
                except Exception: continue
            emb = np.array(emb, dtype=np.float32)
            if emb.shape[0] != 512: continue
            features.append(emb)
            names.append(row.get('real_name', ''))
        print(f"找到用户uid为： {uid} 的 {len(features)} 个人脸特征(ArcFace)")
    except Exception as e:
        print(f"查询用户 {uid} 人脸特征失败: {e}")
    return features, names


class FaceContext:
    USER = None
    mainWin = None; loginWin = None; Ui_registerWindow = None
    projectPath = None; AIWindow = None
    features, f_uid, _ = get_all_features()




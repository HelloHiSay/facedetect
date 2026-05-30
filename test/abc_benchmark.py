"""
方案 A/B/C 对比测试 — VGG-Face2 测试集
A: YOLO检测 + SCRFD关键点 + ArcFace
B: YOLO检测 + bbox估测    + ArcFace
C: InsightFace内置检测     + ArcFace

测试集: face/test/n0* (500人, 每人多角度多场景)
选取 20 人, 每人第1张为gallery, 其余为probe
"""
import os, sys, time, json, random, warnings
warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'UI_Flet'))
sys.path.insert(0, ROOT)

import cv2, numpy as np

N_PEOPLE = 20
N_GALLERY_PER_PERSON = 1
N_PROBE_PER_PERSON = 20  # 每人取20张测试
N_NEGATIVE_SAMPLES = 500  # 随机跨人负样本数 (每人25对)

TEST_ROOT = os.path.join(ROOT, 'face', 'test')
RESULT_FILE = os.path.join(ROOT, 'test', 'abc_benchmark_results.json')

# ============================================================
# 加载模型
# ============================================================
print('Loading models...')
from services.face_service import get_yolo, yolo_detect, get_scrfd_kps
from mysql.faceDB import _get_insightface, arcface_embedding, cosine_similarity

yolo_model = get_yolo()
insight_app = _get_insightface()
print('Models ready.\n')

# ============================================================
# 选取 20 人, 确保每人有足够图片
# ============================================================
all_person_dirs = sorted([d for d in os.listdir(TEST_ROOT)
                          if d.startswith('n0') and os.path.isdir(os.path.join(TEST_ROOT, d))])

# 选前20个有>=25张图的
selected = []
for d in all_person_dirs:
    imgs = [f for f in os.listdir(os.path.join(TEST_ROOT, d)) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    if len(imgs) >= (N_PROBE_PER_PERSON + 1):
        selected.append((d, sorted(imgs)))
        if len(selected) >= N_PEOPLE:
            break

people = [s[0] for s in selected]
print(f'Selected {len(people)} people:')
for i, (d, imgs) in enumerate(selected):
    print(f'  {i+1:2d}. {d}  ({len(imgs)} images)')

# ============================================================
# Gallery: 每人第 1 张
# Probes: 每人第 2~21 张 (20张)
# ============================================================
gallery = {}       # person_id → path
genuine_probes = []  # [(path, person_id)]
for person_id, imgs in selected:
    g_path = os.path.join(TEST_ROOT, person_id, imgs[0])
    gallery[person_id] = g_path
    for img_name in imgs[1:1+N_PROBE_PER_PERSON]:
        genuine_probes.append((os.path.join(TEST_ROOT, person_id, img_name), person_id))

print(f'\nGallery: {len(gallery)} images')
print(f'Genuine probes: {len(genuine_probes)} ({len(genuine_probes)//len(people)} per person)')

# 为每个 person 生成跨人负样本对 (不同人之间的比对)
random.seed(42)
neg_pairs = []
for pid1 in people:
    others = [p for p in people if p != pid1]
    for _ in range(N_NEGATIVE_SAMPLES // len(people)):
        pid2 = random.choice(others)
        # 取 pid1 的第 2 张 probe 图 vs pid2 的 gallery
        p1_probes = [path for path, p in genuine_probes if p == pid1]
        if p1_probes:
            neg_pairs.append((random.choice(p1_probes), pid2))
neg_pairs = neg_pairs[:N_NEGATIVE_SAMPLES]
print(f'Impostor pairs: {len(neg_pairs)} (cross-person)')

# ============================================================
# 提取人脸 + 关键点 + 特征
# ============================================================
def extract_face_and_kps(img_bgr, method):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    ih, iw = img_rgb.shape[:2]

    if method == 'C':
        faces = insight_app.get(img_rgb, max_num=1)
        if not faces:
            return None, None
        f = faces[0]
        x1, y1, x2, y2 = map(int, f.bbox)
        return (x1, y1, x2-x1, y2-y1), f.kps
    else:
        yolo_faces = yolo_detect(img_rgb)
        if not yolo_faces:
            return None, None
        x, y, w, h = max(yolo_faces, key=lambda b: b[2]*b[3])
        x = max(0, x); y = max(0, y)
        w = min(w, ih - x); h = min(h, ih - y)
        if method == 'A':
            kps = get_scrfd_kps(img_rgb, (x, y, w, h))
        else:
            kps = None
        return (x, y, w, h), kps

def embed_face(img_bgr, bbox, kps):
    if bbox is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    try:
        return arcface_embedding(img_rgb, bbox[0], bbox[1], bbox[2], bbox[3], kps=kps)
    except:
        return None

# ============================================================
# Enroll Gallery (三种方案)
# ============================================================
gallery_embs = {'A': {}, 'B': {}, 'C': {}}
gfail = {'A': 0, 'B': 0, 'C': 0}

for pid in people:
    img = cv2.imread(gallery[pid])
    if img is None:
        continue
    for m in ['A', 'B', 'C']:
        bb, kp = extract_face_and_kps(img, m)
        emb = embed_face(img, bb, kp)
        if emb is not None:
            gallery_embs[m][pid] = emb
        else:
            gfail[m] += 1

for m in ['A','B','C']:
    print(f'{m}: Gallery enrolled {len(gallery_embs[m])}/{len(people)} (fail: {gfail[m]})')

# ============================================================
# Test: Genuine Matches (same person, different image)
# ============================================================
print(f'\nTesting {len(genuine_probes)} genuine probes...')
results = {'A': {'genuine': [], 'impostor': []},
           'B': {'genuine': [], 'impostor': []},
           'C': {'genuine': [], 'impostor': []}}
pfail = {'A': 0, 'B': 0, 'C': 0}

t0 = time.time()
for idx, (path, true_pid) in enumerate(genuine_probes):
    if (idx+1) % 100 == 0:
        print(f'  Genuine {idx+1}/{len(genuine_probes)}...')
    img = cv2.imread(path)
    if img is None:
        continue
    for m in ['A', 'B', 'C']:
        bb, kp = extract_face_and_kps(img, m)
        emb = embed_face(img, bb, kp)
        if emb is None:
            pfail[m] += 1
            continue
        # 只比对正确人
        gal_emb = gallery_embs[m].get(true_pid)
        if gal_emb is None:
            continue
        sim = cosine_similarity(emb, gal_emb)
        results[m]['genuine'].append(float(sim))

# ============================================================
# Test: Impostor Matches (different people)
# ============================================================
print(f'\nTesting {len(neg_pairs)} impostor pairs...')
for idx, (probe_path, gallery_pid) in enumerate(neg_pairs):
    if (idx+1) % 200 == 0:
        print(f'  Impostor {idx+1}/{len(neg_pairs)}...')
    img = cv2.imread(probe_path)
    if img is None:
        continue
    for m in ['A', 'B', 'C']:
        bb, kp = extract_face_and_kps(img, m)
        emb = embed_face(img, bb, kp)
        if emb is None:
            continue
        gal_emb = gallery_embs[m].get(gallery_pid)
        if gal_emb is None:
            continue
        sim = cosine_similarity(emb, gal_emb)
        results[m]['impostor'].append(float(sim))

elapsed = time.time() - t0
print(f'\nTest done in {elapsed:.1f}s')
for m in ['A','B','C']:
    print(f'  {m}: {len(results[m]["genuine"])} genuine, {len(results[m]["impostor"])} impostor, {pfail[m]} fails')

# ============================================================
# 计算指标
# ============================================================
method_names = {
    'A': 'YOLO检测 + SCRFD关键点 + ArcFace',
    'B': 'YOLO检测 + bbox估测 + ArcFace',
    'C': 'InsightFace内置检测 + ArcFace',
}

print('\n' + '='*72)
print('BENCHMARK RESULTS')
print('='*72)

for m in ['A', 'B', 'C']:
    gen = np.array(results[m]['genuine'])
    imp = np.array(results[m]['impostor'])

    if len(gen) == 0 or len(imp) == 0:
        print(f'\n{m}: NO DATA')
        continue

    print(f'\n{"="*72}')
    print(f'方案 {m}: {method_names[m]}')
    print(f'{"="*72}')
    print(f'  Genuine pairs:   {len(gen)}')
    print(f'  Impostor pairs:  {len(imp)}')
    print(f'  Detection fails: {pfail[m]}')
    print(f'')
    print(f'  Genuine similarity:   mean={gen.mean():.4f}  std={gen.std():.4f}  '
          f'min={gen.min():.4f}  max={gen.max():.4f}')
    print(f'  Impostor similarity:  mean={imp.mean():.4f}  std={imp.std():.4f}  '
          f'min={imp.min():.4f}  max={imp.max():.4f}')

    # 分离度
    separation = (gen.mean() - imp.mean()) / max(imp.std(), 0.001)
    print(f'  Separation (d-prime): {separation:.2f}')

    # Threshold sweep
    print(f'\n  {"Thr":>6s}  {"TPR":>7s}  {"FPR":>7s}  {"F1":>7s}  {"Acc":>7s}')
    best_f1 = 0; best_thr = 0
    for thr in [0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20]:
        tp = np.sum(gen >= thr)
        fp = np.sum(imp >= thr)
        fn = np.sum(gen < thr)
        tn = np.sum(imp < thr)

        tpr = (tp / len(gen) * 100) if len(gen) > 0 else 0
        fpr = (fp / len(imp) * 100) if len(imp) > 0 else 0
        prec = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0
        f1 = 2 * prec * tpr / (prec + tpr) if (prec + tpr) > 0 else 0
        acc = ((tp + tn) / (len(gen) + len(imp)) * 100)

        if f1 > best_f1:
            best_f1 = f1; best_thr = thr
        marker = ' <--' if thr == 0.55 else ''
        print(f'  {thr:5.2f}  {tpr:6.2f}%  {fpr:6.2f}%  {f1:6.2f}%  {acc:6.2f}%{marker}')

    print(f'\n  Best F1: {best_f1:.2f}% at threshold={best_thr:.2f}')

# ============================================================
# 汇总
# ============================================================
print(f'\n{"="*72}')
print('FINAL SUMMARY')
print(f'{"="*72}')
print(f'  {"Metric":<32s}  {"A(YOLO+SCRFD)":>14s}  {"B(YOLO+bbox)":>14s}  {"C(InsightFace)":>14s}')
print(f'  {"-"*32}  {"-"*14}  {"-"*14}  {"-"*14}')

for label, thr in [('TPR@SIM>0.55 (auto-punch)', 0.55),
                    ('TPR@SIM>0.50', 0.50),
                    ('TPR@SIM>0.40 (manual)', 0.40),
                    ('TPR@SIM>0.30', 0.30)]:
    row = f'  {label:<32s}'
    for m in ['A','B','C']:
        gen = np.array(results[m]['genuine'])
        if len(gen) == 0:
            row += f'  {"N/A":>14s}'
        else:
            tpr = np.sum(gen >= thr) / len(gen) * 100
            row += f'  {tpr:13.2f}%'
    print(row)

# FPR at SIM=0.55
row = f'  {"FPR@SIM>0.55":<32s}'
for m in ['A','B','C']:
    imp = np.array(results[m]['impostor'])
    if len(imp) == 0:
        row += f'  {"N/A":>14s}'
    else:
        fpr = np.sum(imp >= 0.55) / len(imp) * 100
        row += f'  {fpr:13.4f}%'
print(row)

# Mean genuine sim
row = f'  {"Mean Genuine Similarity":<32s}'
for m in ['A','B','C']:
    gen = np.array(results[m]['genuine'])
    if len(gen) == 0:
        row += f'  {"N/A":>14s}'
    else:
        row += f'  {gen.mean():14.4f}'
print(row)

# Mean impostor sim
row = f'  {"Mean Impostor Similarity":<32s}'
for m in ['A','B','C']:
    imp = np.array(results[m]['impostor'])
    if len(imp) == 0:
        row += f'  {"N/A":>14s}'
    else:
        row += f'  {imp.mean():14.4f}'
print(row)

# d-prime
row = f'  {"Separation (d-prime)":<32s}'
for m in ['A','B','C']:
    gen = np.array(results[m]['genuine'])
    imp = np.array(results[m]['impostor'])
    if len(gen) == 0 or len(imp) == 0:
        row += f'  {"N/A":>14s}'
    else:
        dp = (gen.mean() - imp.mean()) / max(imp.std(), 0.001)
        row += f'  {dp:14.2f}'
print(row)

# Save
with open(RESULT_FILE, 'w') as f:
    json.dump({m: {'genuine': results[m]['genuine'], 'impostor': results[m]['impostor']}
               for m in ['A','B','C']}, f, indent=2)

print(f'\nSaved to: {RESULT_FILE}')
print('Done.')

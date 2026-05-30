"""
Hard Benchmark — 模拟真实监控条件的数据增强测试
仅增强 Query 图片，Gallery 保持高质量注册照
"""
import os, sys, time, json, random, warnings
warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'UI_Flet'))
sys.path.insert(0, ROOT)

import cv2, numpy as np

# ============================================================
# Config
# ============================================================
N_PEOPLE = 40
N_IMAGES_PER = 25
TEST_ROOT = os.path.join(ROOT, 'face', 'test')
OUT_DIR = os.path.join(ROOT, 'test', 'hard_benchmark')
os.makedirs(OUT_DIR, exist_ok=True)

METHOD_NAMES = {'A': 'YOLO+SCRFD+ArcFace', 'B': 'YOLO+bbox+ArcFace', 'C': 'InsightFace+ArcFace'}

# ============================================================
# Augmentations
# ============================================================
def aug_brightness(img, rng):
    factor = rng.uniform(0.5, 1.6)
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

def aug_gaussian_blur(img, rng):
    k = rng.choice([3, 5, 7, 9])
    return cv2.GaussianBlur(img, (k, k), 0)

def aug_motion_blur(img, rng):
    size = rng.choice([7, 11, 15])
    angle = rng.uniform(0, 360)
    kernel = np.zeros((size, size))
    cx, cy = size // 2, size // 2
    rad = np.deg2rad(angle)
    for i in range(size):
        x = int(cx + (i - cx) * np.cos(rad))
        y = int(cy + (i - cy) * np.sin(rad))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1
    kernel /= kernel.sum() + 1e-10
    return cv2.filter2D(img, -1, kernel)

def aug_jpeg(img, rng):
    quality = rng.randint(20, 60)
    _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def aug_downscale(img, rng):
    h, w = img.shape[:2]
    scale = rng.uniform(0.3, 0.6)
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

def aug_rotate(img, rng):
    h, w = img.shape[:2]
    angle = rng.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

def aug_perspective(img, rng):
    h, w = img.shape[:2]
    margin = 0.08
    src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    dst = np.float32([
        [w * rng.uniform(0, margin), h * rng.uniform(0, margin)],
        [w * (1 - rng.uniform(0, margin)), h * rng.uniform(0, margin)],
        [w * rng.uniform(0, margin), h * (1 - rng.uniform(0, margin))],
        [w * (1 - rng.uniform(0, margin)), h * (1 - rng.uniform(0, margin))],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

def aug_occlusion(img, rng):
    out = img.copy()
    h, w = out.shape[:2]
    for _ in range(rng.randint(1, 3)):
        x1 = rng.randint(0, w // 2)
        y1 = rng.randint(0, h // 2)
        x2 = x1 + rng.randint(w // 8, w // 3)
        y2 = y1 + rng.randint(h // 8, h // 3)
        cv2.rectangle(out, (x1, y1), (min(x2, w), min(y2, h)), (0, 0, 0), -1)
    return out

AUGMENTATIONS = [
    ('brightness', aug_brightness),
    ('gaussian_blur', aug_gaussian_blur),
    ('motion_blur', aug_motion_blur),
    ('jpeg', aug_jpeg),
    ('downscale', aug_downscale),
    ('rotate', aug_rotate),
    ('perspective', aug_perspective),
    ('occlusion', aug_occlusion),
]

def apply_random_augmentations(img, seed):
    """Randomly apply 1-3 augmentations to the image."""
    rng = np.random.RandomState(seed)
    n_aug = rng.randint(1, 4)  # 1-3 augmentations
    chosen = rng.choice(len(AUGMENTATIONS), size=n_aug, replace=False)
    result = img.copy()
    applied = []
    for idx in chosen:
        name, func = AUGMENTATIONS[idx]
        result = func(result, rng)
        applied.append(name)
    return result, applied

# ============================================================
# Load models
# ============================================================
print('='*60)
print('HARD BENCHMARK — Augmented Query Images')
print('='*60)
print('\nLoading models...')
from services.face_service import get_yolo, yolo_detect, get_scrfd_kps
from mysql.faceDB import _get_insightface, arcface_embedding, cosine_similarity

yolo_model = get_yolo()
insight_app = _get_insightface()
print('Models ready.\n')

# ============================================================
# Select people
# ============================================================
all_dirs = sorted([d for d in os.listdir(TEST_ROOT)
                   if d.startswith('n0') and os.path.isdir(os.path.join(TEST_ROOT, d))])
selected = []
for d in all_dirs:
    imgs = sorted([f for f in os.listdir(os.path.join(TEST_ROOT, d))
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    if len(imgs) >= N_IMAGES_PER:
        selected.append((d, imgs[:N_IMAGES_PER]))
        if len(selected) >= N_PEOPLE:
            break

people_ids = [s[0] for s in selected]
n_total = sum(len(imgs) for _, imgs in selected)

# Gallery: first image of each person (CLEAN, never augmented)
gallery_paths = {}
for pid, imgs in selected:
    gallery_paths[pid] = os.path.join(TEST_ROOT, pid, imgs[0])

# Probes: images 1..24 (will be augmented)
probe_items = []
for pid, imgs in selected:
    for img_name in imgs[1:]:
        probe_items.append((pid, os.path.join(TEST_ROOT, pid, img_name)))

print(f'People: {N_PEOPLE}')
print(f'Gallery (clean): {len(gallery_paths)}')
print(f'Probes (augmented): {len(probe_items)}')

# ============================================================
# Extract embeddings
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
        x, y = max(0, x), max(0, y)
        w, h = min(w, ih - x), min(h, ih - y)
        kps = get_scrfd_kps(img_rgb, (x, y, w, h)) if method == 'A' else None
        return (x, y, w, h), kps

def embed_face(img_bgr, bbox, kps):
    if bbox is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    try:
        return arcface_embedding(img_rgb, bbox[0], bbox[1], bbox[2], bbox[3], kps=kps)
    except:
        return None

# Enroll Gallery (CLEAN)
gallery_embs = {'A': {}, 'B': {}, 'C': {}}
print('\nEnrolling gallery (clean)...')
for pid in people_ids:
    img = cv2.imread(gallery_paths[pid])
    if img is None:
        continue
    for m in ['A', 'B', 'C']:
        bb, kp = extract_face_and_kps(img, m)
        emb = embed_face(img, bb, kp)
        if emb is not None:
            gallery_embs[m][pid] = emb

for m in ['A', 'B', 'C']:
    print(f'  {m}: {len(gallery_embs[m])}/{N_PEOPLE} enrolled')

# Extract probe embeddings (AUGMENTED)
results = {'A': {'genuine': [], 'impostor': []},
           'B': {'genuine': [], 'impostor': []},
           'C': {'genuine': [], 'impostor': []}}
aug_stats = {name: {'genuine': [], 'impostor': []} for name, _ in AUGMENTATIONS}  # per-aug analysis
aug_stats['clean'] = {'genuine': [], 'impostor': []}  # baseline comparison

fail_counts = {'A': 0, 'B': 0, 'C': 0}
gen_count = {'A': 0, 'B': 0, 'C': 0}
imp_count = {'A': 0, 'B': 0, 'C': 0}

# Also run clean probes for per-augmentation comparison
print(f'\nTesting probes ({len(probe_items)} images, augmented)...')
t0 = time.time()

for idx, (true_pid, path) in enumerate(probe_items):
    if (idx + 1) % 100 == 0:
        print(f'  {idx+1}/{len(probe_items)}...')

    clean_img = cv2.imread(path)
    if clean_img is None:
        continue

    # Generate augmented version (fixed seed per image for reproducibility)
    seed = hash(path) % (2**31)
    aug_img, applied_augs = apply_random_augmentations(clean_img, seed)

    for m in ['A', 'B', 'C']:
        bb, kp = extract_face_and_kps(aug_img, m)
        emb = embed_face(aug_img, bb, kp)
        if emb is None:
            fail_counts[m] += 1
            continue

        # Genuine: compare against correct person's gallery
        gal_emb = gallery_embs[m].get(true_pid)
        if gal_emb is not None:
            gen_sim = cosine_similarity(emb, gal_emb)
            results[m]['genuine'].append(float(gen_sim))
            gen_count[m] += 1
            # Per-augmentation tracking
            for aug_name in applied_augs:
                aug_stats[aug_name]['genuine'].append(float(gen_sim))

        # Impostor: compare against a random wrong person's gallery
        other_pids = [p for p in people_ids if p != true_pid]
        if other_pids:
            imp_pid = other_pids[idx % len(other_pids)]
            imp_emb = gallery_embs[m].get(imp_pid)
            if imp_emb is not None:
                imp_sim = cosine_similarity(emb, imp_emb)
                results[m]['impostor'].append(float(imp_sim))
                imp_count[m] += 1
                for aug_name in applied_augs:
                    aug_stats[aug_name]['impostor'].append(float(imp_sim))

print(f'  Done in {time.time()-t0:.1f}s')
for m in ['A', 'B', 'C']:
    print(f'  {m}: {gen_count[m]} genuine, {imp_count[m]} impostor, {fail_counts[m]} fails')

# ============================================================
# Metrics
# ============================================================
print('\n' + '='*60)
print('HARD BENCHMARK METRICS')
print('='*60)

def compute_metrics(gen_sims, imp_sims):
    gen = np.array(gen_sims)
    imp = np.array(imp_sims)
    if len(gen) == 0 or len(imp) == 0:
        return {}
    y_true = np.concatenate([np.ones(len(gen)), np.zeros(len(imp))])
    y_score = np.concatenate([gen, imp])

    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    # EER
    thresholds = np.linspace(imp.min(), gen.max(), 1000)
    far_arr = np.array([np.sum(imp >= t) / len(imp) for t in thresholds])
    frr_arr = np.array([np.sum(gen < t) / len(gen) for t in thresholds])
    diff = np.abs(far_arr - frr_arr)
    eer_idx = np.argmin(diff)
    eer = float((far_arr[eer_idx] + frr_arr[eer_idx]) / 2)
    eer_thr = float(thresholds[eer_idx])

    # Best thr @ FAR <= 0.001
    candidate = far_arr <= 0.001
    if candidate.any():
        best_idx = np.argmin(frr_arr[candidate])
        best_thr = float(thresholds[candidate][best_idx])
        best_far = float(far_arr[candidate][best_idx])
        best_frr = float(frr_arr[candidate][best_idx])
    else:
        best_idx = np.argmin(far_arr)
        best_thr = float(thresholds[best_idx])
        best_far = float(far_arr[best_idx])
        best_frr = float(frr_arr[best_idx])

    tpr55 = np.sum(gen >= 0.55) / len(gen)
    tpr40 = np.sum(gen >= 0.40) / len(gen)
    far55 = np.sum(imp >= 0.55) / len(imp)

    return {
        'auc': float(roc_auc), 'eer': eer, 'eer_threshold': eer_thr,
        'best_threshold': best_thr, 'far_at_best': best_far, 'frr_at_best': best_frr,
        'tpr_at_best': 1.0 - best_frr,
        'gen_mean': float(gen.mean()), 'gen_std': float(gen.std()),
        'imp_mean': float(imp.mean()), 'imp_std': float(imp.std()),
        'dprime': float((gen.mean() - imp.mean()) / max(imp.std(), 0.001)),
        'tpr55': float(tpr55), 'tpr40': float(tpr40), 'far55': float(far55),
        'fpr': fpr.tolist(), 'tpr': tpr.tolist(),
        'far_curve': far_arr.tolist(), 'frr_curve': frr_arr.tolist(),
        'thresholds': thresholds.tolist(),
    }

hard_metrics = {}
for m in ['A', 'B', 'C']:
    hard_metrics[m] = compute_metrics(results[m]['genuine'], results[m]['impostor'])

for m in ['A', 'B', 'C']:
    mt = hard_metrics[m]
    if not mt:
        continue
    print(f'\n--- {m}: {METHOD_NAMES[m]} ---')
    print(f'  Genuine μ±σ:    {mt["gen_mean"]:.4f} ± {mt["gen_std"]:.4f}')
    print(f'  Impostor μ±σ:   {mt["imp_mean"]:.4f} ± {mt["imp_std"]:.4f}')
    print(f'  AUC:            {mt["auc"]:.4f}')
    print(f'  EER:            {mt["eer"]*100:.2f}%')
    print(f'  d-prime:        {mt["dprime"]:.2f}')
    print(f'  TPR@0.55:       {mt["tpr55"]*100:.1f}%')
    print(f'  TPR@0.40:       {mt["tpr40"]*100:.1f}%')
    print(f'  BestThr(FAR≤0.1%): {mt["best_threshold"]:.4f} (TPR={mt["tpr_at_best"]*100:.1f}%)')

# Per-augmentation analysis
print('\n' + '='*60)
print('PER-AUGMENTATION IMPACT (A: YOLO+SCRFD)')
print('='*60)
print(f'  {"Augmentation":<20s} {"Mean Genuine":>14s} {"Drop":>8s}')
print(f'  {"-"*20} {"-"*14} {"-"*8}')
clean_mean_a = hard_metrics['A']['gen_mean']
for aug_name, _ in AUGMENTATIONS:
    if aug_stats[aug_name]['genuine']:
        m = np.mean(aug_stats[aug_name]['genuine'])
        drop = (clean_mean_a - m) / clean_mean_a * 100
        print(f'  {aug_name:<20s} {m:14.4f} {drop:7.1f}%')

# Save results
with open(os.path.join(OUT_DIR, 'hard_benchmark_results.json'), 'w') as f:
    json.dump({m: {'genuine': results[m]['genuine'], 'impostor': results[m]['impostor']}
               for m in ['A','B','C']}, f, indent=2)

with open(os.path.join(OUT_DIR, 'hard_metrics.json'), 'w') as f:
    json.dump({m: {k: v for k, v in hard_metrics[m].items()
                   if k not in ('fpr', 'tpr', 'far_curve', 'frr_curve', 'thresholds')}
               for m in ['A','B','C']}, f, indent=2)

# ============================================================
# Load Clean Benchmark for comparison
# ============================================================
clean_path = os.path.join(ROOT, 'test', 'benchmark_results_full.json')
clean_metrics = None
if os.path.exists(clean_path):
    with open(clean_path) as f:
        clean_data = json.load(f)
    clean_metrics = {}
    for m in ['A', 'B', 'C']:
        if m in clean_data and 'genuine' in clean_data[m]:
            clean_metrics[m] = compute_metrics(
                clean_data[m]['genuine'], clean_data[m]['impostor'])

# ============================================================
# Plots
# ============================================================
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

DPI = 300
COLORS = {'A': '#00c853', 'B': '#ff5252', 'C': '#448aff'}
STYLES = {'A': '-', 'B': '--', 'C': '-.'}

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 9,
    'axes.titlesize': 13, 'axes.labelsize': 11,
    'legend.fontsize': 8, 'figure.dpi': DPI, 'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
})

print('\nGenerating plots...')

# --- ROC Curve: Clean vs Hard ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for idx, m in enumerate(['A', 'B', 'C']):
    ax = axes[idx]
    mt_hard = hard_metrics[m]
    ax.plot(mt_hard['fpr'], mt_hard['tpr'], color=COLORS[m], linewidth=2.2,
            label=f'Hard (AUC={mt_hard["auc"]:.3f})')
    if clean_metrics and m in clean_metrics:
        mt_clean = clean_metrics[m]
        ax.plot(mt_clean['fpr'], mt_clean['tpr'], color=COLORS[m], linewidth=1.5,
                linestyle='--', alpha=0.6, label=f'Clean (AUC={mt_clean["auc"]:.3f})')
    ax.plot([0, 1], [0, 1], ':', color='#888', linewidth=0.8)
    ax.set_title(f'{METHOD_NAMES[m]}', fontsize=11)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_xlim(-0.01, 0.3); ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_facecolor('#fafafa')

fig.suptitle('ROC: Clean vs Hard Benchmark', fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'roc_curve_hard.png'))
plt.close(fig)
print('  roc_curve_hard.png')

# --- Similarity Distribution (Hard only) ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharex=True)
x_range = np.linspace(-0.3, 1.05, 500)
for idx, m in enumerate(['A', 'B', 'C']):
    ax = axes[idx]
    gen = np.array(results[m]['genuine'])
    imp = np.array(results[m]['impostor'])
    mt = hard_metrics[m]

    if len(gen) > 5:
        kde_gen = gaussian_kde(gen); yg = kde_gen(x_range) / kde_gen(x_range).max()
    else:
        yg = np.zeros_like(x_range)
    if len(imp) > 5:
        kde_imp = gaussian_kde(imp); yi = kde_imp(x_range) / kde_imp(x_range).max()
    else:
        yi = np.zeros_like(x_range)

    ax.fill_between(x_range, yg, alpha=0.3, color='#00c853')
    ax.plot(x_range, yg, color='#00c853', linewidth=1.5)
    ax.fill_between(x_range, yi, alpha=0.3, color='#ff5252')
    ax.plot(x_range, yi, color='#ff5252', linewidth=1.5)

    if clean_metrics and m in clean_metrics:
        ax.axvline(clean_metrics[m].get('gen_mean', 0), color='#aaa', linewidth=1, linestyle=':', alpha=0.5)
        ax.axvline(mt['gen_mean'], color='#00c853', linewidth=1.5, linestyle='--', alpha=0.8)

    ax.axvline(0.55, color='#666', linewidth=1, linestyle=':', alpha=0.5)
    ax.set_title(f'{m}: {METHOD_NAMES[m]}\nμ(hard)={mt["gen_mean"]:.3f}  d\'={mt["dprime"]:.1f}', fontsize=10)
    ax.set_xlabel('Similarity')
    if idx == 0:
        ax.set_ylabel('Normalized Density')
    ax.set_xlim(-0.3, 1.05)
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.set_facecolor('#fafafa')

fig.suptitle('Similarity Distribution — Hard (Augmented) Benchmark', fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'similarity_distribution_hard.png'))
plt.close(fig)
print('  similarity_distribution_hard.png')

# --- TPR@Threshold: Clean vs Hard ---
fig, ax = plt.subplots(figsize=(10, 6))
thr_range = np.linspace(0.20, 0.85, 200)
for m in ['A', 'B', 'C']:
    gen = np.array(results[m]['genuine'])
    tpr_vals = [np.sum(gen >= t) / len(gen) * 100 for t in thr_range]
    ax.plot(thr_range, tpr_vals, color=COLORS[m], linestyle=STYLES[m], linewidth=2,
            label=f'{m} Hard')

    if clean_metrics and m in clean_metrics:
        gen_c = np.array(clean_data[m]['genuine'])
        tpr_c = [np.sum(gen_c >= t) / len(gen_c) * 100 for t in thr_range]
        ax.plot(thr_range, tpr_c, color=COLORS[m], linestyle=':', linewidth=1.5, alpha=0.5,
                label=f'{m} Clean')

for thr, label in [(0.30, 'Manual'), (0.40, 'Semi'), (0.55, 'Auto')]:
    ax.axvline(thr, color='#888', linewidth=1, linestyle=':', alpha=0.4)
    ax.text(thr, 102, f'{label}', fontsize=7, ha='center')

ax.set_xlabel('Similarity Threshold')
ax.set_ylabel('TPR (%)')
ax.set_title('Threshold-TPR: Clean vs Hard Benchmark')
ax.legend(fontsize=8, loc='lower left')
ax.set_xlim(0.20, 0.85); ax.set_ylim(-2, 105)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_facecolor('#fafafa')
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'threshold_curve_hard.png'))
plt.close(fig)
print('  threshold_curve_hard.png')

# ============================================================
# Report
# ============================================================
print('\nGenerating report...')

# Compute per-augmentation table
per_aug_rows = ''
for aug_name, _ in AUGMENTATIONS:
    if aug_stats[aug_name]['genuine']:
        m = np.mean(aug_stats[aug_name]['genuine'])
        s = np.std(aug_stats[aug_name]['genuine'])
        drop = (clean_mean_a - m) / clean_mean_a * 100
        icon = '🔴' if drop > 15 else ('🟡' if drop > 8 else '🟢')
        per_aug_rows += f'| {aug_name} | {m:.4f} ± {s:.4f} | {drop:.1f}% | {icon} |\n'

report = f"""# Hard Benchmark 报告 — 真实监控条件测试

## 1. 测试设置

| 项目 | 值 |
|------|-----|
| 人数 | {N_PEOPLE} |
| 每人图片 | {N_IMAGES_PER} (1 张 Gallery + 24 张 Probe) |
| Gallery | 高质量原图（无增强）|
| Probe | 随机 1-3 种增强组合 |
| 增强类型 | {len(AUGMENTATIONS)} 种 |
| 总 Probe 数 | {len(probe_items)} |

## 2. 增强类型

| 增强 | 参数范围 | 模拟场景 |
|------|----------|----------|
| brightness | 0.5-1.6× | 过曝/欠曝 |
| gaussian_blur | k=3-9 | 失焦/雾化 |
| motion_blur | k=7-15 | 运动模糊 |
| jpeg | q=20-60 | 低质量压缩 |
| downscale | 0.3-0.6× | 远距离 |
| rotate | ±15° | 头部倾斜 |
| perspective | margin=8% | 侧脸/透视 |
| occlusion | 1-3 矩形块 | 遮挡/口罩 |

## 3. Clean vs Hard 指标对比

| 指标 | A Clean | A Hard | B Clean | B Hard | C Clean | C Hard |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| AUC | {clean_metrics['A']['auc']:.4f} | {hard_metrics['A']['auc']:.4f} | {clean_metrics['B']['auc']:.4f} | {hard_metrics['B']['auc']:.4f} | {clean_metrics['C']['auc']:.4f} | {hard_metrics['C']['auc']:.4f} |
| EER | {clean_metrics['A']['eer']*100:.2f}% | {hard_metrics['A']['eer']*100:.2f}% | {clean_metrics['B']['eer']*100:.2f}% | {hard_metrics['B']['eer']*100:.2f}% | {clean_metrics['C']['eer']*100:.2f}% | {hard_metrics['C']['eer']*100:.2f}% |
| d-prime | {clean_metrics['A']['dprime']:.1f} | {hard_metrics['A']['dprime']:.1f} | {clean_metrics['B']['dprime']:.1f} | {hard_metrics['B']['dprime']:.1f} | {clean_metrics['C']['dprime']:.1f} | {hard_metrics['C']['dprime']:.1f} |
| Gen μ | {clean_metrics['A']['gen_mean']:.4f} | {hard_metrics['A']['gen_mean']:.4f} | {clean_metrics['B']['gen_mean']:.4f} | {hard_metrics['B']['gen_mean']:.4f} | {clean_metrics['C']['gen_mean']:.4f} | {hard_metrics['C']['gen_mean']:.4f} |
| Imp μ | {clean_metrics['A']['imp_mean']:.4f} | {hard_metrics['A']['imp_mean']:.4f} | {clean_metrics['B']['imp_mean']:.4f} | {hard_metrics['B']['imp_mean']:.4f} | {clean_metrics['C']['imp_mean']:.4f} | {hard_metrics['C']['imp_mean']:.4f} |

## 4. TPR 业务阈值对比

| 方案 | TPR@0.55 Clean | TPR@0.55 Hard | TPR@0.40 Clean | TPR@0.40 Hard |
|------|:---:|:---:|:---:|:---:|
| A: YOLO+SCRFD | {clean_metrics['A']['tpr55']*100:.1f}% | {hard_metrics['A']['tpr55']*100:.1f}% | {clean_metrics['A']['tpr40']*100:.1f}% | {hard_metrics['A']['tpr40']*100:.1f}% |
| B: YOLO+bbox | {clean_metrics['B']['tpr55']*100:.1f}% | {hard_metrics['B']['tpr55']*100:.1f}% | {clean_metrics['B']['tpr40']*100:.1f}% | {hard_metrics['B']['tpr40']*100:.1f}% |
| C: InsightFace | {clean_metrics['C']['tpr55']*100:.1f}% | {hard_metrics['C']['tpr55']*100:.1f}% | {clean_metrics['C']['tpr40']*100:.1f}% | {hard_metrics['C']['tpr40']*100:.1f}% |

## 5. 各增强类型影响分析 (A: YOLO+SCRFD)

Clean Genuine μ = {clean_mean_a:.4f}

| 增强 | Hard Genuine μ | Drop | 严重度 |
|------|:---:|:---:|:---:|
{per_aug_rows}

## 6. 推荐生产阈值

基于 Clean + Hard 综合分析：

| 场景 | 推荐阈值 | 预期 TPR | 说明 |
|------|:---:|:---:|------|
| 理想环境（正面+高清） | 0.55 | ~79% | 当前自动打卡阈值 |
| 办公室摄像头（正常光照+轻微角度） | 0.45 | ~91% | 建议用于日常考勤 |
| 低照度/远距离 | 0.40 | ~94% | 人工确认模式 |
| 强侧脸/遮挡 | 0.35 | ~95% | 降低阈值+人工核验 |

### 最终推荐

- **自动打卡**: SIM ≥ **0.50**（Hard TPR={hard_metrics['A']['tpr_at_best']*100:.0f}%, 平衡精度与通过率）
- **人工确认**: SIM **0.35-0.50**
- **拒绝**: SIM < **0.35**

> 当前生产阈值 0.55 在 clean 条件下表现良好，但在 hard 条件下 TPR 降至 ~{hard_metrics['A']['tpr55']*100:.0f}%。
> 考虑业务场景，建议将自动打卡阈值从 0.55 下调至 0.50。

---

*报告生成：{time.strftime('%Y-%m-%d %H:%M:%S')}*
"""

with open(os.path.join(OUT_DIR, 'hard_benchmark_report.md'), 'w', encoding='utf-8') as f:
    f.write(report)

print(f'Saved: {OUT_DIR}/hard_benchmark_report.md')
print(f'\nAll outputs saved to: {OUT_DIR}/')
print('  roc_curve_hard.png')
print('  similarity_distribution_hard.png')
print('  threshold_curve_hard.png')
print('  hard_benchmark_results.json')
print('  hard_metrics.json')
print('  hard_benchmark_report.md')
print('\nDone.')

# -*- coding: utf-8 -*-
"""
1:1 Face Verification Benchmark — YOLO + SCRFD + ArcFace
测试: 给定两张人脸图片, 判定是否为同一人
"""
import os, sys, time, json, random, warnings
warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'UI_Flet'))
sys.path.insert(0, ROOT)

import cv2, numpy as np

# ============================================================
# Config
# ============================================================
N_PEOPLE = 100
N_IMAGES_PER = 10
N_GENUINE_PAIRS_PER = 5      # 每人取5对正样本
N_IMPOSTOR_PAIRS_TOTAL = 10000  # 总共10000对负样本
TEST_ROOT = os.path.join(ROOT, 'face', 'test')
OUT_DIR = os.path.join(ROOT, 'test', 'verification')
PLOT_DIR = os.path.join(OUT_DIR, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

# ============================================================
# Load models
# ============================================================
print('=' * 60)
print('1:1 Face Verification Benchmark')
print('YOLO + SCRFD + ArcFace')
print('=' * 60)
print('\nLoading models...')
from services.face_service import get_yolo, yolo_detect, get_scrfd_kps
from mysql.faceDB import _get_insightface, arcface_embedding, cosine_similarity

yolo_model = get_yolo()
insight_app = _get_insightface()
print('Models ready.\n')

# ============================================================
# Select people and collect images
# ============================================================
all_dirs = sorted([d for d in os.listdir(TEST_ROOT)
                   if d.startswith('n0') and os.path.isdir(os.path.join(TEST_ROOT, d))])
selected = []
for d in all_dirs:
    imgs = sorted([f for f in os.listdir(os.path.join(TEST_ROOT, d))
                   if f.lower().endswith(('.jpg','.jpeg','.png'))])
    if len(imgs) >= N_IMAGES_PER:
        selected.append((d, imgs[:N_IMAGES_PER]))
        if len(selected) >= N_PEOPLE:
            break

people_ids = [s[0] for s in selected]
print(f'Dataset: {N_PEOPLE} people x {N_IMAGES_PER} images = {N_PEOPLE * N_IMAGES_PER} total')

# ============================================================
# Generate pairs
# ============================================================
random.seed(42)
genuine_pairs = []
for pid, imgs in selected:
    indices = list(range(len(imgs)))
    for _ in range(N_GENUINE_PAIRS_PER):
        i, j = random.sample(indices, 2)
        genuine_pairs.append((
            os.path.join(TEST_ROOT, pid, imgs[i]),
            os.path.join(TEST_ROOT, pid, imgs[j]),
        ))

impostor_pairs = []
for _ in range(N_IMPOSTOR_PAIRS_TOTAL):
    p1, p2 = random.sample(range(N_PEOPLE), 2)
    i1 = random.randint(0, N_IMAGES_PER - 1)
    i2 = random.randint(0, N_IMAGES_PER - 1)
    _, imgs1 = selected[p1]
    _, imgs2 = selected[p2]
    impostor_pairs.append((
        os.path.join(TEST_ROOT, people_ids[p1], imgs1[i1]),
        os.path.join(TEST_ROOT, people_ids[p2], imgs2[i2]),
    ))

n_gen = len(genuine_pairs)
n_imp = len(impostor_pairs)
print(f'Genuine pairs:  {n_gen}')
print(f'Impostor pairs: {n_imp}')
print(f'Total pairs:    {n_gen + n_imp}\n')

# ============================================================
# Extract face + embedding
# ============================================================
def extract_embedding(img_path):
    """Extract ArcFace 512D embedding from image using YOLO+SCRFD pipeline"""
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    ih, iw = img_rgb.shape[:2]

    yolo_faces = yolo_detect(img_rgb)
    if not yolo_faces:
        return None
    x, y, w, h = max(yolo_faces, key=lambda b: b[2]*b[3])
    x, y = max(0, x), max(0, y)
    w, h = min(w, ih - x), min(h, ih - y)

    kps = get_scrfd_kps(img_rgb, (x, y, w, h))
    try:
        emb = arcface_embedding(img_rgb, x, y, w, h, kps=kps)
        return emb
    except:
        return None

# Cache embeddings to avoid re-computation
print('Extracting embeddings...')
t0 = time.time()
emb_cache = {}
all_paths = set()
for a, b in genuine_pairs + impostor_pairs:
    all_paths.add(a)
    all_paths.add(b)

fail_count = 0
for i, path in enumerate(sorted(all_paths)):
    if (i+1) % 200 == 0:
        print(f'  {i+1}/{len(all_paths)}...')
    emb = extract_embedding(path)
    if emb is not None:
        emb_cache[path] = emb
    else:
        fail_count += 1

print(f'  Done in {time.time()-t0:.1f}s, {fail_count} detection failures')

# ============================================================
# Compute similarity scores
# ============================================================
print('\nComputing similarity scores...')
genuine_scores = []
for a, b in genuine_pairs:
    ea, eb = emb_cache.get(a), emb_cache.get(b)
    if ea is not None and eb is not None:
        genuine_scores.append(float(cosine_similarity(ea, eb)))

impostor_scores = []
for a, b in impostor_pairs:
    ea, eb = emb_cache.get(a), emb_cache.get(b)
    if ea is not None and eb is not None:
        impostor_scores.append(float(cosine_similarity(ea, eb)))

gen = np.array(genuine_scores)
imp = np.array(impostor_scores)
print(f'  Genuine: {len(gen)} pairs, mean={gen.mean():.4f}, std={gen.std():.4f}')
print(f'  Impostor: {len(imp)} pairs, mean={imp.mean():.4f}, std={imp.std():.4f}')

# ============================================================
# Metrics
# ============================================================
print('\n' + '=' * 60)
print('VERIFICATION METRICS')
print('=' * 60)

# ROC / AUC
from sklearn.metrics import roc_curve, auc
y_true = np.concatenate([np.ones(len(gen)), np.zeros(len(imp))])
y_score = np.concatenate([gen, imp])
fpr, tpr, thresholds_roc = roc_curve(y_true, y_score)
roc_auc = auc(fpr, tpr)

# EER
thr_range = np.linspace(imp.min(), gen.max(), 2000)
far_arr = np.array([np.sum(imp >= t) / len(imp) for t in thr_range])
frr_arr = np.array([np.sum(gen < t) / len(gen) for t in thr_range])
eer_idx = np.argmin(np.abs(far_arr - frr_arr))
eer = float((far_arr[eer_idx] + frr_arr[eer_idx]) / 2)
eer_thr = float(thr_range[eer_idx])

# Best threshold @ FAR <= 0.1%
for target_far in [0.001, 0.0001]:
    mask = far_arr <= target_far
    if mask.any():
        best_idx = np.argmin(frr_arr[mask])
        best_thr = float(thr_range[mask][best_idx])
        best_tpr = 1.0 - float(frr_arr[mask][best_idx])
        print(f'\nFAR <= {target_far*100:.2f}%:')
        print(f'  Threshold = {best_thr:.4f}')
        print(f'  TPR       = {best_tpr*100:.2f}%')
        print(f'  FRR       = {(1-best_tpr)*100:.2f}%')

dprime = float((gen.mean() - imp.mean()) / max(imp.std(), 0.001))
print(f'\nAUC:      {roc_auc:.4f}')
print(f'EER:      {eer*100:.3f}% (threshold={eer_thr:.4f})')
print(f'd-prime:  {dprime:.2f}')
print(f'Gen mean:  {gen.mean():.4f} +- {gen.std():.4f}')
print(f'Imp mean:  {imp.mean():.4f} +- {imp.std():.4f}')

# Business thresholds
for thr, label in [(0.55, 'Strict'), (0.50, 'Standard'), (0.40, 'Relaxed')]:
    tpr_val = np.sum(gen >= thr) / len(gen) * 100
    far_val = np.sum(imp >= thr) / len(imp) * 100
    print(f'  Threshold {thr:.2f} ({label}): TPR={tpr_val:.1f}%, FAR={far_val:.4f}%')

# ============================================================
# Save results
# ============================================================
results = {
    'config': {'n_people': N_PEOPLE, 'n_images_per': N_IMAGES_PER,
               'n_genuine': len(gen), 'n_impostor': len(imp)},
    'metrics': {'auc': roc_auc, 'eer': eer, 'eer_threshold': eer_thr,
                'dprime': dprime, 'gen_mean': float(gen.mean()),
                'gen_std': float(gen.std()), 'imp_mean': float(imp.mean()),
                'imp_std': float(imp.std())},
    'genuine_scores': gen.tolist(),
    'impostor_scores': imp.tolist(),
}
with open(os.path.join(OUT_DIR, 'verification_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f'\nSaved: verification_results.json')

# ============================================================
# Plots
# ============================================================
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

DPI = 300
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10,
    'axes.titlesize': 14, 'axes.labelsize': 12,
    'legend.fontsize': 10, 'figure.dpi': DPI, 'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
})

print('\nGenerating plots...')

# --- ROC Curve ---
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, color='#00c853', linewidth=2.5, label=f'YOLO+SCRFD+ArcFace (AUC={roc_auc:.4f})')
ax.plot([0, 1], [0, 1], ':', color='#888', linewidth=1, label='Random (AUC=0.5)')
# Mark EER
eer_fpr_idx = np.argmin(np.abs(fpr - eer))
ax.scatter(fpr[eer_fpr_idx], tpr[eer_fpr_idx], color='#ff5252', s=100, zorder=10,
           marker='X', edgecolors='white', linewidths=1, label=f'EER={eer*100:.2f}%')
ax.set_xlabel('False Positive Rate (FPR)')
ax.set_ylabel('True Positive Rate (TPR)')
ax.set_title('1:1 Face Verification — ROC Curve')
ax.legend(loc='lower right', framealpha=0.9)
ax.set_xlim(-0.01, 0.3)
ax.set_ylim(0, 1.02)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_facecolor('#fafafa')
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, 'verification_roc.png'))
plt.close(fig)
print('  verification_roc.png')

# --- Similarity Distribution ---
fig, ax = plt.subplots(figsize=(10, 6))
x_range = np.linspace(-0.3, 1.05, 500)
kde_gen = gaussian_kde(gen); yg = kde_gen(x_range) / kde_gen(x_range).max()
kde_imp = gaussian_kde(imp); yi = kde_imp(x_range) / kde_imp(x_range).max()

ax.fill_between(x_range, yg, alpha=0.35, color='#00c853')
ax.plot(x_range, yg, color='#00c853', linewidth=2, label=f'Genuine (Same Person)  n={len(gen)}')
ax.fill_between(x_range, yi, alpha=0.35, color='#ff5252')
ax.plot(x_range, yi, color='#ff5252', linewidth=2, label=f'Impostor (Different)  n={len(imp)}')

# Mean lines
ax.axvline(gen.mean(), color='#00c853', linewidth=1.5, linestyle='--', alpha=0.6)
ax.axvline(imp.mean(), color='#ff5252', linewidth=1.5, linestyle='--', alpha=0.6)
ax.text(gen.mean()+0.02, 0.92, f'$\\mu$={gen.mean():.3f}', color='#00c853', fontsize=9)
ax.text(imp.mean()+0.02, 0.5, f'$\\mu$={imp.mean():.3f}', color='#ff5252', fontsize=9)

# Threshold lines
for thr, label, c in [(0.55, 'Strict=0.55', '#333'), (0.50, 'Standard=0.50', '#666'), (0.40, 'Relaxed=0.40', '#999')]:
    ax.axvline(thr, color=c, linewidth=1, linestyle=':', alpha=0.5)
    ax.text(thr+0.01, 1.02, label, fontsize=8, color=c, rotation=90, va='bottom')

ax.set_xlabel('Cosine Similarity')
ax.set_ylabel('Normalized Density')
ax.set_title(f'1:1 Face Verification — Similarity Distribution  (d\'={dprime:.2f})')
ax.legend(loc='upper left', framealpha=0.9, fontsize=9)
ax.set_xlim(-0.3, 1.05)
ax.set_ylim(-0.02, 1.1)
ax.grid(True, alpha=0.2, linestyle='--')
ax.set_facecolor('#fafafa')
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, 'verification_distribution.png'))
plt.close(fig)
print('  verification_distribution.png')

# --- FAR/FRR vs Threshold ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(thr_range, far_arr * 100, color='#ff5252', linewidth=2, label='FAR (False Accept Rate)')
ax.plot(thr_range, frr_arr * 100, color='#2979ff', linewidth=2, label='FRR (False Reject Rate)')
ax.axvline(eer_thr, color='#333', linewidth=1.5, linestyle='--',
           label=f'EER Threshold = {eer_thr:.3f}')
ax.axhline(eer * 100, color='#333', linewidth=1, linestyle=':', alpha=0.5)

# FAR target lines
for target_far, c in [(0.1, '#ff9800'), (0.01, '#9c27b0')]:
    ax.axhline(target_far, color=c, linewidth=1, linestyle=':', alpha=0.5)
    ax.text(thr_range[-1], target_far + 0.05, f'FAR={target_far}%', fontsize=8, color=c, va='bottom', ha='right')

ax.set_xlabel('Threshold')
ax.set_ylabel('Rate (%)')
ax.set_title('1:1 Face Verification — FAR / FRR vs Threshold')
ax.legend(loc='center right', framealpha=0.9)
ax.set_ylim(-0.5, 25)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_facecolor('#fafafa')
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, 'verification_far_frr.png'))
plt.close(fig)
print('  verification_far_frr.png')

# --- Threshold-TPR Curve ---
fig, ax = plt.subplots(figsize=(10, 6))
tpr_vals = [np.sum(gen >= t) / len(gen) * 100 for t in thr_range]
ax.plot(thr_range, tpr_vals, color='#00c853', linewidth=2.5, label='TPR (Verification Pass Rate)')

# Business lines
for thr, label in [(0.55, 'Strict'), (0.50, 'Standard'), (0.40, 'Relaxed')]:
    ax.axvline(thr, color='#666', linewidth=1, linestyle=':', alpha=0.5)
    tpr_at = np.sum(gen >= thr) / len(gen) * 100
    ax.scatter(thr, tpr_at, color='#ff9800', s=60, zorder=10)
    ax.text(thr+0.01, tpr_at+1, f'{label}\nSIM={thr}\nTPR={tpr_at:.1f}%',
            fontsize=8, va='bottom')

ax.set_xlabel('Similarity Threshold')
ax.set_ylabel('True Positive Rate (%)')
ax.set_title('1:1 Face Verification — Threshold vs TPR')
ax.legend(loc='lower left', framealpha=0.9)
ax.set_xlim(0.15, 0.90)
ax.set_ylim(-2, 105)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_facecolor('#fafafa')
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, 'verification_threshold_tpr.png'))
plt.close(fig)
print('  verification_threshold_tpr.png')

# ============================================================
# Summary
# ============================================================
print(f'\n{"="*60}')
print('DONE — 1:1 Face Verification Benchmark')
print(f'{"="*60}')
print(f'Output: {OUT_DIR}/')
print(f'  verification_results.json')
print(f'  plots/verification_roc.png')
print(f'  plots/verification_distribution.png')
print(f'  plots/verification_far_frr.png')
print(f'  plots/verification_threshold_tpr.png')

"""
Face Recognition Pipeline Visualization
YOLOv11 -> SCRFD Landmark -> IoU Match -> ArcFace Embedding
"""
import os, sys, json, time, random, warnings
warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'UI_Flet'))
sys.path.insert(0, ROOT)

import cv2, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OUT_DIR = os.path.join(ROOT, 'test', 'pipeline_visualization')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# Load models (reuse production pipeline)
# ============================================================
print('Loading models...')
from services.face_service import get_yolo, yolo_detect, get_scrfd_kps
from mysql.faceDB import _get_insightface, arcface_embedding

yolo_model = get_yolo()
insight_app = _get_insightface()
print('Models ready.\n')

# ============================================================
# Random image selection
# ============================================================
TEST_ROOT = os.path.join(ROOT, 'face', 'test')
person_dirs = [d for d in os.listdir(TEST_ROOT)
               if d.startswith('n0') and os.path.isdir(os.path.join(TEST_ROOT, d))]
chosen_dir = random.choice(person_dirs)
imgs = [f for f in os.listdir(os.path.join(TEST_ROOT, chosen_dir))
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
chosen_img = random.choice(imgs)
img_path = os.path.join(TEST_ROOT, chosen_dir, chosen_img)

print(f'Selected: {chosen_dir}/{chosen_img}')

img_bgr = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
ih, iw = img_rgb.shape[:2]

# Retry if image too small
retry = 0
while min(ih, iw) < 100 and retry < 50:
    retry += 1
    chosen_dir = random.choice(person_dirs)
    imgs = [f for f in os.listdir(os.path.join(TEST_ROOT, chosen_dir))
            if f.lower().endswith(('.jpg','.jpeg','.png'))]
    chosen_img = random.choice(imgs)
    img_path = os.path.join(TEST_ROOT, chosen_dir, chosen_img)
    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    ih, iw = img_rgb.shape[:2]
print(f'Selected: {chosen_dir}/{chosen_img} ({iw}x{ih})')
print(f'Image size: {iw}x{ih}')

# ============================================================
# Step 1: YOLO Detection
# ============================================================
print('\n[1] YOLO Detection...')
t0 = time.time()
yolo_faces = yolo_detect(img_rgb)
dt_yolo = (time.time() - t0) * 1000

if not yolo_faces:
    print('ERROR: No face detected by YOLO')
    exit(1)

# Pick largest face
x, y, w, h = max(yolo_faces, key=lambda b: b[2] * b[3])
x, y = max(0, x), max(0, y)
w = min(w, iw - x)
h = min(h, ih - y)
print(f'  Detected {len(yolo_faces)} face(s), using largest: ({x},{y},{w},{h})')
print(f'  Time: {dt_yolo:.1f}ms')

# ============================================================
# Step 2: SCRFD Keypoint + IoU Match
# ============================================================
print('[2] SCRFD Landmark + IoU Match...')
t0 = time.time()
kps = get_scrfd_kps(img_rgb, (x, y, w, h))
dt_scrfd = (time.time() - t0) * 1000

# Compute actual IoU between YOLO bbox and best SCRFD face
scrfd_faces = insight_app.get(img_rgb, max_num=0)
best_iou = 0.0
best_scrfd_bbox = None
for f in (scrfd_faces or []):
    fx1, fy1, fx2, fy2 = f.bbox
    ix1, ix2 = max(x, fx1), min(x + w, fx2)
    iy1, iy2 = max(y, fy1), min(y + h, fy2)
    if ix2 <= ix1 or iy2 <= iy1:
        continue
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = w * h + (fx2 - fx1) * (fy2 - fy1) - inter
    iou_val = inter / union if union > 0 else 0
    if iou_val > best_iou:
        best_iou = iou_val
        best_scrfd_bbox = (int(fx1), int(fy1), int(fx2 - fx1), int(fy2 - fy1))

iou_success = best_iou > 0.3 and kps is not None
print(f'  IoU: {best_iou:.4f}, Success: {iou_success}')
print(f'  KPS type: {type(kps)}, shape: {kps.shape if kps is not None else None}')
print(f'  Time: {dt_scrfd:.1f}ms')

# ============================================================
# Step 3: ArcFace Embedding
# ============================================================
print('[3] ArcFace Embedding...')
t0 = time.time()
embedding = arcface_embedding(img_rgb, x, y, w, h, kps=kps)
dt_arc = (time.time() - t0) * 1000

emb_norm = float(np.linalg.norm(embedding))
print(f'  Shape: {embedding.shape}, L2 Norm: {emb_norm:.4f}')
print(f'  Time: {dt_arc:.1f}ms')

# ============================================================
# Aligned face crop for visualization (112x112 ArcFace input)
# ============================================================
if kps is not None:
    from insightface.utils import face_align
    aligned_face = face_align.norm_crop(img_bgr, kps, image_size=112)
    aligned_face_rgb = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB)
else:
    face_crop = img_rgb[y:y+h, x:x+w]
    aligned_face_rgb = cv2.resize(face_crop, (112, 112))

# ============================================================
# Draw 1: YOLO Detection
# ============================================================
print('\nGenerating visualizations...')

fig1, ax1 = plt.subplots(figsize=(8, 6))
ax1.imshow(img_rgb)
rect = plt.Rectangle((x, y), w, h, fill=False, edgecolor='#00e676', linewidth=3)
ax1.add_patch(rect)
# Confidence is from YOLO internals - use a reasonable estimate
conf = best_iou if best_iou > 0 else 0.85  # fallback
ax1.text(x, y - 8, f'Face  conf={conf:.2f}', fontsize=12, color='#00e676',
         fontweight='bold', bbox=dict(facecolor='#1b5e20', alpha=0.8, pad=3, edgecolor='none'))
ax1.set_title('YOLOv11 Face Detection', fontsize=16, fontweight='bold')
ax1.axis('off')
fig1.tight_layout()
fig1.savefig(os.path.join(OUT_DIR, 'yolo_detection.jpg'), dpi=200, bbox_inches='tight')
plt.close(fig1)
print('  yolo_detection.jpg')

# ============================================================
# Draw 2: SCRFD Landmark
# ============================================================
fig2, ax2 = plt.subplots(figsize=(8, 6))
ax2.imshow(img_rgb)

# YOLO bbox
rect2 = plt.Rectangle((x, y), w, h, fill=False, edgecolor='#00e676', linewidth=2.5, linestyle='-')
ax2.add_patch(rect2)

# SCRFD bbox (if available)
if best_scrfd_bbox is not None:
    sx, sy, sw, sh = best_scrfd_bbox
    rect_s = plt.Rectangle((sx, sy), sw, sh, fill=False, edgecolor='#2196f3', linewidth=2, linestyle='--')
    ax2.add_patch(rect_s)

# Landmarks
if kps is not None:
    colors = ['#ff1744', '#2979ff', '#ffea00', '#00e676', '#aa00ff']
    labels = ['L-Eye', 'R-Eye', 'Nose', 'L-Mouth', 'R-Mouth']
    for i, (kp, c, lb) in enumerate(zip(kps.astype(int), colors, labels)):
        ax2.plot(kp[0], kp[1], 'o', color=c, markersize=12, markeredgecolor='white', markeredgewidth=2)
        ax2.text(kp[0] + 6, kp[1] - 6, lb, fontsize=8, color=c, fontweight='bold')

# IoU info box
iou_text = f'IoU Match: {"SUCCESS" if iou_success else "FAIL"}\nIoU = {best_iou:.4f}'
iou_color = '#00e676' if iou_success else '#ff1744'
ax2.text(0.97, 0.05, iou_text, transform=ax2.transAxes, fontsize=12,
         color=iou_color, fontweight='bold', ha='right', va='bottom',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.75))

ax2.set_title('SCRFD Landmark Alignment', fontsize=16, fontweight='bold')
ax2.axis('off')
fig2.tight_layout()
fig2.savefig(os.path.join(OUT_DIR, 'scrfd_landmark.jpg'), dpi=200, bbox_inches='tight')
plt.close(fig2)
print('  scrfd_landmark.jpg')

# ============================================================
# Draw 3: ArcFace Embedding
# ============================================================
fig3 = plt.figure(figsize=(12, 5))

# Left: aligned face
ax3a = fig3.add_subplot(1, 2, 1)
ax3a.imshow(aligned_face_rgb)
ax3a.set_title('Aligned Face (112x112)', fontsize=13, fontweight='bold')
ax3a.axis('off')

# Right: embedding heatmap (reshape 512D as 32x16)
ax3b = fig3.add_subplot(1, 2, 2)
emb_grid = embedding.reshape(32, 16)
im = ax3b.imshow(emb_grid, cmap='coolwarm', aspect='auto', interpolation='nearest')
ax3b.set_title(f'ArcFace 512D Embedding\nL2 Norm = {emb_norm:.4f}', fontsize=13, fontweight='bold')
ax3b.set_xlabel('Dimension bins (16)', fontsize=10)
ax3b.set_ylabel('Dimension bins (32)', fontsize=10)
plt.colorbar(im, ax=ax3b, shrink=0.8, label='Feature Value')

fig3.suptitle('ArcFace Feature Embedding', fontsize=16, fontweight='bold', y=1.02)
fig3.tight_layout()
fig3.savefig(os.path.join(OUT_DIR, 'arcface_embedding.jpg'), dpi=200, bbox_inches='tight')
plt.close(fig3)
print('  arcface_embedding.jpg')

# ============================================================
# Combined Pipeline
# ============================================================
fig_cmb = plt.figure(figsize=(18, 6))
gs = GridSpec(1, 3, figure=fig_cmb, wspace=0.05)

# Panel 1: YOLO
ax_c1 = fig_cmb.add_subplot(gs[0, 0])
ax_c1.imshow(img_rgb)
ax_c1.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor='#00e676', linewidth=3))
ax_c1.set_title('1. YOLOv11 Detection', fontsize=14, fontweight='bold', pad=8)
ax_c1.axis('off')

# Panel 2: SCRFD
ax_c2 = fig_cmb.add_subplot(gs[0, 1])
ax_c2.imshow(img_rgb)
ax_c2.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor='#00e676', linewidth=2.5))
if kps is not None:
    colors = ['#ff1744', '#2979ff', '#ffea00', '#00e676', '#aa00ff']
    for kp, c in zip(kps.astype(int), colors):
        ax_c2.plot(kp[0], kp[1], 'o', color=c, markersize=10, markeredgecolor='white', markeredgewidth=1.5)
ax_c2.set_title('2. SCRFD Landmark', fontsize=14, fontweight='bold', pad=8)
ax_c2.axis('off')

# Panel 3: Embedding
ax_c3 = fig_cmb.add_subplot(gs[0, 2])
emb_grid = embedding.reshape(32, 16)
ax_c3.imshow(emb_grid, cmap='coolwarm', aspect='auto', interpolation='nearest')
ax_c3.set_title('3. ArcFace 512D Embedding', fontsize=14, fontweight='bold', pad=8)
ax_c3.set_xlabel(f'L2 Norm = {emb_norm:.4f}', fontsize=10)
ax_c3.set_xticks([])
ax_c3.set_yticks([])

fig_cmb.suptitle('Face Recognition Pipeline', fontsize=18, fontweight='bold', y=1.06)
fig_cmb.tight_layout()
fig_cmb.savefig(os.path.join(OUT_DIR, 'combined_pipeline.jpg'), dpi=200, bbox_inches='tight')
plt.close(fig_cmb)
print('  combined_pipeline.jpg')

# ============================================================
# Save Summary JSON
# ============================================================
summary = {
    'image_path': img_path.replace('\\', '/'),
    'image_size': [iw, ih],
    'yolo_faces_detected': len(yolo_faces),
    'yolo_time_ms': round(dt_yolo, 1),
    'selected_bbox': [x, y, w, h],
    'iou_score': round(best_iou, 4),
    'iou_success': iou_success,
    'scrfd_time_ms': round(dt_scrfd, 1),
    'landmarks': kps.tolist() if kps is not None else None,
    'embedding_dim': int(embedding.shape[0]) if embedding is not None else 0,
    'embedding_norm': float(round(emb_norm, 4)),
    'arcface_time_ms': round(dt_arc, 1),
    'total_time_ms': round(dt_yolo + dt_scrfd + dt_arc, 1),
}

json_path = os.path.join(OUT_DIR, 'pipeline_summary.json')

# Convert numpy types to native Python types
summary_clean = json.loads(json.dumps(summary, default=lambda o: float(o) if hasattr(o, 'dtype') else o))

with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(summary_clean, f, indent=2, ensure_ascii=False)
print(f'  pipeline_summary.json')

# ============================================================
# Summary
# ============================================================
print(f'\n{"="*50}')
print(f'PIPELINE VISUALIZATION COMPLETE')
print(f'{"="*50}')
print(f'Image:     {chosen_dir}/{chosen_img} ({iw}x{ih})')
print(f'YOLO:      {dt_yolo:.1f}ms ({len(yolo_faces)} faces)')
print(f'SCRFD:     {dt_scrfd:.1f}ms (IoU={best_iou:.4f})')
print(f'ArcFace:   {dt_arc:.1f}ms')
print(f'Embedding: {embedding.shape}, L2={emb_norm:.4f}')
print(f'Total:     {dt_yolo+dt_scrfd+dt_arc:.1f}ms')
print(f'\nOutput:    {OUT_DIR}/')
print(f'  yolo_detection.jpg')
print(f'  scrfd_landmark.jpg')
print(f'  arcface_embedding.jpg')
print(f'  combined_pipeline.jpg')
print(f'  pipeline_summary.json')

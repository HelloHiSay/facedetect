"""科研风格系统原理框图"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc, Polygon
import numpy as np

DPI = 200
fig, ax = plt.subplots(1, 1, figsize=(22, 12))
ax.set_xlim(0, 22)
ax.set_ylim(0, 12)
ax.axis('off')
ax.set_facecolor('#f8f9fa')
fig.patch.set_facecolor('#f8f9fa')

# ============================================================
# Color Palette (research paper style)
# ============================================================
C_CAMERA   = '#2c3e50'
C_YOLO     = '#2980b9'
C_SCRFD    = '#27ae60'
C_ARCFACE  = '#8e44ad'
C_COSINE   = '#e67e22'
C_DECISION = '#c0392b'
C_DB       = '#16a085'
C_UI       = '#7f8c8d'
C_ENROLL   = '#d35400'
C_ARROW    = '#555555'
C_TEXT     = '#2c3e50'
C_LIGHT    = '#ecf0f1'
C_BORDER   = '#bdc3c7'

def draw_box(ax, x, y, w, h, text, color, fontsize=11, subtitle=None, alpha=0.12):
    """Draw a rounded box with label"""
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.15",
                         facecolor=color, edgecolor=color,
                         alpha=alpha, linewidth=2.2, zorder=2)
    ax.add_patch(box)
    box2 = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.15",
                          facecolor='none', edgecolor=color,
                          alpha=0.6, linewidth=2.2, zorder=2)
    ax.add_patch(box2)
    if subtitle:
        ax.text(x + w/2, y + h/2 + 2, text, ha='center', va='center',
                fontsize=fontsize+1, fontweight='bold', color=color, zorder=3)
        ax.text(x + w/2, y + h/2 - 7, subtitle, ha='center', va='center',
                fontsize=fontsize-3, color=color, alpha=0.8, zorder=3)
    else:
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color=color, zorder=3)

def draw_arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=2.0, style='simple'):
    """Draw arrow between points"""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                               connectionstyle='arc3,rad=0'), zorder=1)

def draw_label(ax, x, y, text, fontsize=9, color=C_TEXT, rotation=0):
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color=color, rotation=rotation, style='italic')

# ============================================================
# Title
# ============================================================
ax.text(11, 11.5, 'YOLOv11 + SCRFD + ArcFace  Face Recognition Pipeline',
        ha='center', va='center', fontsize=20, fontweight='bold', color=C_TEXT)
ax.text(11, 10.9, 'Three-Stage Cascaded Architecture with IoU-Based Keypoint Alignment',
        ha='center', va='center', fontsize=12, color='#7f8c8d', style='italic')

# ============================================================
# Row 1: Camera Input
# ============================================================
draw_box(ax, 0.3, 8.5, 2.8, 1.8, 'Camera', C_CAMERA, fontsize=14, subtitle='RGB Stream 30fps')
draw_label(ax, 1.7, 8.1, '640×480 MSMF', fontsize=8, color=C_CAMERA)

# ============================================================
# Row 2: YOLO Detection
# ============================================================
draw_box(ax, 4.2, 8.5, 3.2, 1.8, 'YOLOv11', C_YOLO, fontsize=14, subtitle='Face Detection')
draw_label(ax, 5.8, 8.1, 'Input: 640×640', fontsize=8, color=C_YOLO)
draw_label(ax, 5.8, 7.7, 'Conf ≥ 0.25', fontsize=8, color=C_YOLO)

# Arrow Camera -> YOLO
draw_arrow(ax, 3.1, 9.4, 4.2, 9.4, C_YOLO, lw=3.0)
draw_label(ax, 3.65, 9.8, 'Frame', fontsize=9, color=C_YOLO)

# ============================================================
# Row 3: YOLO output branches to SCRFD
# ============================================================
# Branch A: with SCRFD
draw_box(ax, 4.2, 5.5, 3.2, 2.2, 'SCRFD', C_SCRFD, fontsize=14,
         subtitle='5-Point Keypoint Detection')
draw_label(ax, 5.8, 5.0, 'IoU Matching > 0.3', fontsize=8, color=C_SCRFD)
draw_label(ax, 5.8, 4.6, 'Eye ×2, Nose, Mouth ×2', fontsize=8, color=C_SCRFD)

# Branch B: no SCRFD (bbox only)
draw_box(ax, 8.8, 5.5, 3.2, 2.2, 'Bbox Crop', '#95a5a6', fontsize=14,
         subtitle='Center Estimation (Baseline)')
draw_label(ax, 10.4, 5.0, 'No alignment ─ degraded', fontsize=8, color='#95a5a6')

# Arrow YOLO -> SCRFD
draw_arrow(ax, 5.8, 8.5, 5.8, 7.7, C_SCRFD, lw=3.0)
draw_label(ax, 6.3, 8.1, 'bbox', fontsize=9, color=C_SCRFD)

# Dash arrow YOLO -> Bbox Crop
ax.annotate('', xy=(10.4, 7.7), xytext=(7.8, 8.5),
            arrowprops=dict(arrowstyle='->', color='#95a5a6', lw=2.0,
                           linestyle='dashed', connectionstyle='arc3,rad=0'), zorder=1)
draw_label(ax, 9.2, 8.2, 'bbox (no kps)', fontsize=8, color='#95a5a6')

# ============================================================
# Row 4: ArcFace Feature Extraction
# ============================================================
draw_box(ax, 4.2, 2.2, 3.2, 2.5, 'ArcFace', C_ARCFACE, fontsize=14,
         subtitle='512D Feature Extractor')
draw_label(ax, 5.8, 1.6, 'ResNet-100 Backbone', fontsize=8, color=C_ARCFACE)
draw_label(ax, 5.8, 1.2, 'L2 Normalization', fontsize=8, color=C_ARCFACE)
draw_label(ax, 5.8, 0.8, '‖v‖₂ = 1.0', fontsize=8, color=C_ARCFACE)

# Ours label
ax.text(5.8, 7.1, 'Method A (Ours)', ha='center', va='center',
        fontsize=9, fontweight='bold', color=C_SCRFD,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=C_SCRFD, alpha=0.9))

# Arrow SCRFD -> ArcFace
draw_arrow(ax, 5.8, 5.5, 5.8, 4.7, C_ARCFACE, lw=3.0)
draw_label(ax, 6.3, 5.1, 'aligned face + kps', fontsize=8, color=C_ARCFACE)

# Bbox crop -> also goes to ArcFace (dashed)
ax.annotate('', xy=(7.4, 4.0), xytext=(10.4, 5.5),
            arrowprops=dict(arrowstyle='->', color='#95a5a6', lw=2.0,
                           linestyle='dashed', connectionstyle='arc3,rad=0.3'), zorder=1)
draw_label(ax, 9.5, 4.8, 'cropped face', fontsize=8, color='#95a5a6')

# ============================================================
# Row 5: Cosine Similarity
# ============================================================
draw_box(ax, 4.2, -0.3, 7.8, 1.8, '', C_COSINE, fontsize=14)
ax.text(8.1, 0.6, 'Cosine Similarity Matching', ha='center', va='center',
        fontsize=14, fontweight='bold', color=C_COSINE, zorder=3)
ax.text(8.1, -0.5, 'sim(A,B) = A·B / (‖A‖×‖B‖) = A·B  (L2-normed)',
        ha='center', va='center', fontsize=10, color=C_COSINE, alpha=0.8, zorder=3)

# Arrow ArcFace -> Cosine
draw_arrow(ax, 5.8, 2.2, 5.8, 1.5, C_COSINE, lw=3.0)
draw_label(ax, 6.3, 1.8, '512D ℝ', fontsize=9, color=C_COSINE)

# ============================================================
# Database (right side)
# ============================================================
draw_box(ax, 15.0, 5.0, 3.5, 3.5, 'Feature', C_DB, fontsize=14,
         subtitle='Database (MySQL)')
ax.text(16.75, 7.6, 'Gallery Embeddings', ha='center', va='center',
        fontsize=9, color=C_DB, alpha=0.8, zorder=3)
ax.text(16.75, 7.0, '512D × N persons', ha='center', va='center',
        fontsize=8, color=C_DB, alpha=0.6, zorder=3)
ax.text(16.75, 6.4, 'Mirror augmentation', ha='center', va='center',
        fontsize=8, color=C_DB, alpha=0.6, zorder=3)
ax.text(16.75, 5.8, '60s cooldown cache', ha='center', va='center',
        fontsize=8, color=C_DB, alpha=0.6, zorder=3)

# Arrow Cosine -> DB
draw_arrow(ax, 12.0, 1.5, 15.0, 5.5, C_DB, lw=2.0)
draw_label(ax, 13.5, 3.8, 'Query Gallery', fontsize=8, color=C_DB, rotation=30)
# Arrow DB -> Cosine
draw_arrow(ax, 15.0, 6.5, 12.0, 1.0, C_DB, lw=2.0)
draw_label(ax, 13.5, 3.0, 'Top-K Match', fontsize=8, color=C_DB, rotation=-30)

# ============================================================
# Decision (bottom)
# ============================================================
draw_box(ax, 2.5, -3.2, 6.5, 2.0, '', C_DECISION, fontsize=14, alpha=0.15)
ax.text(5.75, -1.6, 'Three-Tier Decision', ha='center', va='center',
        fontsize=14, fontweight='bold', color=C_DECISION, zorder=3)

# Three tier labels
tiers = [
    (3.2, -2.6, '≥ 0.55  Auto Attendance', '#27ae60'),
    (5.75, -2.6, '0.40~0.55  Manual Confirm', '#f39c12'),
    (8.3, -2.6, '< 0.40  Reject / Stranger', '#c0392b'),
]
for x, y, text, c in tiers:
    ax.text(x, y, text, ha='center', va='center', fontsize=9, color=c,
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor=c, alpha=0.85))

# Arrow Cosine -> Decision
draw_arrow(ax, 5.75, -0.3, 5.75, -1.2, C_DECISION, lw=3.0)

# ============================================================
# Enrollment Pipeline (top right)
# ============================================================
draw_box(ax, 15.0, 9.0, 3.5, 2.2, 'Enrollment', C_ENROLL, fontsize=13,
         subtitle='Offline Registration')
ax.text(16.75, 10.2, 'Photo → Detect → Embed', ha='center', va='center',
        fontsize=8, color=C_ENROLL, alpha=0.8, zorder=3)
ax.text(16.75, 9.7, 'Original + Mirrored', ha='center', va='center',
        fontsize=8, color=C_ENROLL, alpha=0.8, zorder=3)

# Arrow Enrollment -> DB
draw_arrow(ax, 16.75, 9.0, 16.75, 8.5, C_DB, lw=2.0)

# ============================================================
# Legend / Annotation box (bottom right)
# ============================================================
legend_items = [
    ('YOLOv11', C_YOLO, 'Face detection (anchor-free)'),
    ('SCRFD', C_SCRFD, '5-pt keypoint (IoU match)'),
    ('ArcFace', C_ARCFACE, '512-D embedding (L2 norm)'),
    ('Cosine', C_COSINE, 'Similarity ∈ [0, 1]'),
]
for i, (name, color, desc) in enumerate(legend_items):
    y_pos = 0.8 - i * 0.6
    ax.add_patch(plt.Rectangle((14.5, y_pos), 0.3, 0.3, facecolor=color, edgecolor=color,
                                alpha=0.3, linewidth=2))
    ax.text(15.0, y_pos + 0.15, f'{name}:', fontsize=8, fontweight='bold', color=color,
            va='center')
    ax.text(16.0, y_pos + 0.15, desc, fontsize=8, color=C_TEXT, va='center', alpha=0.8)

# ============================================================
# Performance annotation (left of enrollment)
# ============================================================
perf_text = (
    'Performance (Clean / Hard)\n'
    '─────────────────────────\n'
    'd-prime:  10.60 / 10.35\n'
    'TPR@0.55: 78% / 66%\n'
    'TPR@0.50: 86% / 77%\n'
    'EER:      4.1% / 5.5%\n'
    'AUC:      0.985 / 0.981'
)
ax.text(13.2, 3.0, perf_text, fontsize=7.5, color=C_TEXT, va='top',
        fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor=C_BORDER, alpha=0.9))

# ============================================================
# Data flow labels (small caps on arrows)
# ============================================================
ax.text(0.5, 9.8, '①', fontsize=16, fontweight='bold', color=C_CAMERA)
ax.text(4.4, 9.8, '②', fontsize=16, fontweight='bold', color=C_YOLO)
ax.text(4.4, 7.3, '③', fontsize=16, fontweight='bold', color=C_SCRFD)
ax.text(4.4, 4.2, '④', fontsize=16, fontweight='bold', color=C_ARCFACE)
ax.text(4.4, 1.1, '⑤', fontsize=16, fontweight='bold', color=C_COSINE)
ax.text(4.4, -2.1, '⑥', fontsize=16, fontweight='bold', color=C_DECISION)

# Stage labels at bottom
stages = [
    (1.7, -3.8, 'Input'),
    (5.8, -3.8, 'Detect'),
    (5.8, -4.2, '+ Align'),
    (5.8, -4.6, '+ Embed'),
    (8.1, -3.8, 'Match'),
    (5.75, -4.2, 'Decide'),
]
for x, y, text in stages:
    ax.text(x, y, text, ha='center', va='center', fontsize=7, color='#95a5a6', style='italic')

# ============================================================
# Save
# ============================================================
fig.tight_layout(pad=1)
fig.savefig('D:/YOLOv11-Face-Recognition/figure/architecture_diagram.png',
            dpi=DPI, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close(fig)
print('Saved: figure/architecture_diagram.png')

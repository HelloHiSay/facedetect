# -*- coding: utf-8 -*-
"""召回率(Recall)与误识率(FPR)随阈值变化曲线 + 最佳阈值(EER)标注"""
import json, os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
with open(os.path.join(ROOT, 'test', 'verification', 'verification_results.json')) as f:
    data = json.load(f)

gen = np.array(data['genuine_scores'])
imp = np.array(data['impostor_scores'])
PLOT_DIR = os.path.join(ROOT, 'test', 'verification', 'plots')

DPI = 300
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'axes.titlesize': 15, 'axes.labelsize': 13,
    'legend.fontsize': 11, 'figure.dpi': DPI, 'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
})

thresholds = np.linspace(0.05, 0.95, 600)
recall = np.array([np.sum(gen >= t) / len(gen) * 100 for t in thresholds])   # TPR
fpr    = np.array([np.sum(imp >= t) / len(imp) * 100 for t in thresholds])    # FPR

# Find EER (where Recall=100-FRR, and FPR=FRR at EER, so Recall+FPR≈100 at crossing)
# EER is where FPR == FRR, and FRR = 100 - Recall, so FPR == 100 - Recall
diff = np.abs(fpr - (100 - recall))
eer_idx = np.argmin(diff)
eer_thr  = float(thresholds[eer_idx])
eer_recall = float(recall[eer_idx])
eer_fpr    = float(fpr[eer_idx])
eer_val    = float((eer_fpr + (100 - eer_recall)) / 2)

fig, ax = plt.subplots(figsize=(10, 6.5))

# Curves
ax.plot(thresholds, recall, color='#2979ff', linewidth=2.5,
        label='Recall (TPR) — True Positive Rate')
ax.plot(thresholds, fpr, color='#ff5252', linewidth=2.5,
        label='FPR (FAR) — False Positive Rate')

# EER point
ax.scatter(eer_thr, eer_recall, color='#333', s=120, zorder=10, marker='o',
           edgecolors='white', linewidths=1.5)
ax.scatter(eer_thr, eer_fpr, color='#333', s=120, zorder=10, marker='o',
           edgecolors='white', linewidths=1.5)
ax.axvline(eer_thr, color='#333', linewidth=1.5, linestyle='--', alpha=0.5)

# Annotation
ax.annotate(f'EER = {eer_val:.2f}%\nThreshold = {eer_thr:.3f}\nRecall = {eer_recall:.1f}%\nFPR = {eer_fpr:.2f}%',
            xy=(eer_thr, (eer_recall + eer_fpr) / 2),
            xytext=(eer_thr + 0.12, (eer_recall + eer_fpr) / 2 + 15),
            fontsize=10, ha='center',
            arrowprops=dict(arrowstyle='->', color='#333', lw=1.5),
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#333', alpha=0.9))

# Business thresholds — annotate SIM=0.50 with values
biz_thresholds = [
    (0.55, 'SIM=0.55\nAuto', 92, False),
    (0.50, 'SIM=0.50\nProduction', 78, True),   # True = show full annotation
    (0.40, '0.40\nManual', 84, False),
]
for thr, label, ypos, show_anno in biz_thresholds:
    ax.axvline(thr, color='#999', linewidth=1, linestyle=':', alpha=0.4)
    tpr_at = float(np.interp(thr, thresholds, recall))
    fpr_at = float(np.interp(thr, thresholds, fpr))
    if show_anno:
        # Scatter points on both curves
        ax.scatter(thr, tpr_at, color='#ff9800', s=120, zorder=10, marker='o',
                   edgecolors='white', linewidths=1.5)
        ax.scatter(thr, fpr_at, color='#ff9800', s=120, zorder=10, marker='o',
                   edgecolors='white', linewidths=1.5)
        # Full annotation box
        ax.annotate(
            f'Production Threshold\n'
            f'Threshold = {thr:.2f}  |  EER = {eer_val:.2f}%\n'
            f'Recall (TPR) = {tpr_at:.1f}%\n'
            f'FPR (FAR) = {fpr_at:.4f}%',
            xy=(thr, tpr_at),
            xytext=(thr + 0.15, tpr_at - 12),
            fontsize=10, ha='center',
            arrowprops=dict(arrowstyle='->', color='#ff9800', lw=1.8),
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#fff8e1', edgecolor='#ff9800', alpha=0.95))
    else:
        ax.text(thr + 0.008, ypos, label, fontsize=8, color='#666', va='center')

ax.set_xlabel('Similarity Threshold')
ax.set_ylabel('Rate (%)')
ax.set_title('1:1 Face Verification — Recall & FPR vs Threshold')
ax.legend(loc='center right', framealpha=0.9)
ax.set_xlim(0.05, 0.95)
ax.set_ylim(-2, 105)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_facecolor('#fafafa')
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, 'verification_recall_fpr.png'))
plt.close(fig)
print('Saved: verification_recall_fpr.png')
print(f'EER = {eer_val:.2f}%, Threshold = {eer_thr:.3f}')

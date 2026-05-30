# -*- coding: utf-8 -*-
"""召回率与误识率随阈值变化曲线"""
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
    'font.family': 'serif', 'font.size': 10,
    'axes.titlesize': 14, 'axes.labelsize': 12,
    'legend.fontsize': 10, 'figure.dpi': DPI, 'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
})

thresholds = np.linspace(0.10, 0.90, 500)
tpr_vals = np.array([np.sum(gen >= t) / len(gen) * 100 for t in thresholds])
far_vals = np.array([np.sum(imp >= t) / len(imp) * 100 for t in thresholds])

fig, ax1 = plt.subplots(figsize=(10, 6))

color_tpr = '#00c853'
color_far = '#ff5252'

ax1.plot(thresholds, tpr_vals, color=color_tpr, linewidth=2.5, label='Recall (TPR)')
ax1.set_xlabel('Similarity Threshold')
ax1.set_ylabel('Recall / TPR (%)', color=color_tpr)
ax1.tick_params(axis='y', labelcolor=color_tpr)
ax1.set_ylim(-2, 105)

ax2 = ax1.twinx()
ax2.plot(thresholds, far_vals, color=color_far, linewidth=2.5, label='False Accept Rate (FAR)')
ax2.set_ylabel('False Accept Rate (%)', color=color_far)
ax2.tick_params(axis='y', labelcolor=color_far)
ax2.set_yscale('log')
ax2.set_ylim(1e-4, 100)

# Key threshold lines
for thr, label in [(0.55, 'Auto'), (0.50, 'Standard'), (0.40, 'Manual')]:
    ax1.axvline(thr, color='#666', linewidth=1, linestyle=':', alpha=0.5)
    tpr_at = np.interp(thr, thresholds, tpr_vals)
    far_at = np.interp(thr, thresholds, far_vals)
    ax1.annotate(f'{label}\nTPR={tpr_at:.1f}%\nFAR={far_at:.4f}%',
                 xy=(thr, tpr_at), fontsize=8, ha='center', va='bottom',
                 xytext=(thr, tpr_at + 8),
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85, edgecolor='#ccc'))

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', framealpha=0.9)

ax1.set_title('1:1 Face Verification — Recall & FAR vs Threshold')
ax1.set_xlim(0.10, 0.90)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_facecolor('#fafafa')

fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, 'verification_recall_far.png'))
plt.close(fig)
print('Saved: verification_recall_far.png')

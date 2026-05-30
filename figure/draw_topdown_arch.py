"""科研论文风格自上而下系统结构流程图"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

DPI = 300
FIG_W, FIG_H = 14, 16

# 字体设置 - 宋体优先
for font_name in ['SimSun', 'STSong', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']:
    try:
        matplotlib.font_manager.findfont(font_name, fallback_to_default=False)
        plt.rcParams['font.family'] = font_name
        break
    except:
        continue

# Fallback: register any available CJK font
from matplotlib.font_manager import FontProperties, findfont
try:
    fp = FontProperties(family='SimSun')
except:
    fp = FontProperties()

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 11,
    'figure.dpi': DPI,
    'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.15,
})

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis('off')
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# ============================================================
# Color Palette (light academic)
# ============================================================
C1 = '#E8F0FE'  # 浅蓝 - 采集
C2 = '#E3F2FD'  # 蓝 - 检测
C3 = '#E8F5E9'  # 浅绿 - 对齐
C4 = '#F3E5F5'  # 浅紫 - 特征
C5 = '#FFF3E0'  # 浅橙 - 比对
C6 = '#FFEBEE'  # 浅红 - 决策
C7 = '#F5F5F5'  # 浅灰 - 数据库

B1 = '#4285F4'  # 蓝边框
B2 = '#1E88E5'
B3 = '#43A047'  # 绿边框
B4 = '#8E24AA'  # 紫边框
B5 = '#EF6C00'  # 橙边框
B6 = '#E53935'  # 红边框
B7 = '#616161'  # 灰边框

# ============================================================
# Box dimensions
# ============================================================
BOX_X = 1.5
BOX_W = 11.0
BOX_H = 1.8
GAP = 0.55

# ============================================================
# Helper
# ============================================================
def draw_layer(ax, x, y, w, h, title, subtitle, tech_lines, facecolor, edgecolor, lw=2.5):
    """Draw a layer box with title bar and tech details"""
    # Main box
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.12",
                         facecolor=facecolor, edgecolor=edgecolor,
                         linewidth=lw, zorder=3)
    ax.add_patch(box)

    # Title (left-aligned inside box)
    ax.text(x + 0.35, y + h - 0.42, title, fontsize=16, fontweight='bold',
            color=edgecolor, va='top', ha='left', zorder=4)

    # Subtitle (small, right side of title)
    ax.text(x + 0.35, y + h - 0.85, subtitle, fontsize=9,
            color='#666666', va='top', ha='left', zorder=4)

    # Tech description lines (2 lines max)
    for i, line in enumerate(tech_lines):
        ax.text(x + 0.35, y + 0.38 - i * 0.36, line, fontsize=9.5,
                color='#444444', va='center', ha='left', zorder=4)

def draw_arrow_down(ax, x, y, h=0.35, color='#999999', lw=2.0):
    """Downward arrow"""
    ax.annotate('', xy=(x, y - 0.05), xytext=(x, y + h),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                               connectionstyle='arc3,rad=0'), zorder=3)

# ============================================================
# Title
# ============================================================
ax.text(FIG_W/2, FIG_H - 0.4, '智能人脸考勤系统 — 技术架构流程图',
        ha='center', va='center', fontsize=22, fontweight='bold', color='#222222')
ax.text(FIG_W/2, FIG_H - 0.95, '基于 YOLOv11 + SCRFD + ArcFace 的三阶段级联识别架构',
        ha='center', va='center', fontsize=11, color='#888888', style='italic')

# ============================================================
# Layers (top to bottom)
# ============================================================
CX = FIG_W / 2  # center X for arrows
LY = FIG_H - 1.6  # starting Y

# Layer 1: Camera
draw_layer(ax, BOX_X, LY - BOX_H, BOX_W, BOX_H,
           '摄像头采集层', 'Camera Input Layer',
           ['视频流采集: OpenCV VideoCapture, MSMF 后端, 640x480 @ 30fps',
            '后台异步线程持续读取帧, 坏帧超过 60 帧自动重置摄像头'],
           C1, B1)
CY = LY - BOX_H
draw_arrow_down(ax, CX, CY)

# Layer 2: YOLOv11
LY2 = CY - GAP
draw_layer(ax, BOX_X, LY2 - BOX_H, BOX_W, BOX_H,
           '人脸检测层', 'YOLOv11 Face Detection',
           ['YOLOv11 单阶段目标检测器, 输入尺寸 640x640, 置信度阈值 >= 0.25',
            '输出: 人脸边界框 bbox (x, y, w, h), 全局单例模型避免重复加载'],
           C2, B2)
CY = LY2 - BOX_H
draw_arrow_down(ax, CX, CY)

# Layer 3: SCRFD
LY3 = CY - GAP
draw_layer(ax, BOX_X, LY3 - BOX_H, BOX_W, BOX_H,
           '关键点对齐层', 'SCRFD Keypoint Alignment',
           ['SCRFD 轻量级人脸关键点检测器, 5点定位: 左眼/右眼/鼻尖/左嘴角/右嘴角',
            '通过 IoU > 0.3 匹配 YOLO 检测框, 获取精确面部关键点用于后续对齐'],
           C3, B3)
CY = LY3 - BOX_H
draw_arrow_down(ax, CX, CY)

# Layer 4: ArcFace
LY4 = CY - GAP
draw_layer(ax, BOX_X, LY4 - BOX_H, BOX_W, BOX_H,
           '特征提取层', 'ArcFace 512D Feature Extraction',
           ['InsightFace ResNet-100 骨干网络, 输出 512 维 L2 归一化特征向量 (||v|| = 1.0)',
            '利用 SCRFD 关键点进行仿射变换人脸对齐, 输入尺寸 112x112'],
           C4, B4)
CY = LY4 - BOX_H
draw_arrow_down(ax, CX, CY)

# Layer 5: Cosine
LY5 = CY - GAP
draw_layer(ax, BOX_X, LY5 - BOX_H, BOX_W, BOX_H,
           '特征比对层', 'Cosine Similarity Matching',
           ['余弦相似度: sim(A, B) = A·B (L2 归一化后等价于点积运算)',
            '与 MySQL 数据库全量特征库比对 (512D x N), 取 Top-1 匹配结果'],
           C5, B5)
CY = LY5 - BOX_H
draw_arrow_down(ax, CX, CY)

# Layer 6: Decision
LY6 = CY - GAP
draw_layer(ax, BOX_X, LY6 - BOX_H, BOX_W, BOX_H,
           '决策输出层', 'Three-Tier Confidence Decision',
           ['SIM >= 0.55 绿 ─ 高置信度自动识别, 自动写入考勤记录 (正常/迟到)',
            '0.40 <= SIM < 0.55 黄 ─ 疑似人员, 需人工确认后手动打卡',
            'SIM < 0.40 红 ─ 匹配度过低, 标记为 Stranger 拒绝识别'],
           C6, B6)

# ============================================================
# Right side: Database + Enrollment
# ============================================================
RX = BOX_X + BOX_W + 0.6
RW = 3.5
RH = 2.8

# Database box
db_y = LY4 - BOX_H * 1.2
box_db = FancyBboxPatch((RX, db_y), RW, RH,
                         boxstyle="round,pad=0.12",
                         facecolor=C7, edgecolor=B7,
                         linewidth=2.2, zorder=3)
ax.add_patch(box_db)
ax.text(RX + RW/2, db_y + RH - 0.35, 'MySQL 特征数据库', fontsize=13,
        fontweight='bold', color=B7, ha='center', va='top', zorder=4)
db_lines = ['Gallery Embeddings', '512D x N 条记录',
            '镜像特征增强 (mirror=0,1)', '60s 防重复打卡冷却缓存']
for i, line in enumerate(db_lines):
    ax.text(RX + 0.25, db_y + RH - 0.9 - i * 0.35, '· ' + line, fontsize=9,
            color='#555555', va='top', ha='left', zorder=4)

# Enrollment box (below DB)
en_y = db_y - 1.4
box_en = FancyBboxPatch((RX, en_y), RW, 1.1,
                         boxstyle="round,pad=0.12",
                         facecolor=C5, edgecolor=B5,
                         linewidth=2.0, zorder=3)
ax.add_patch(box_en)
ax.text(RX + RW/2, en_y + 0.85, '录入管线 Enrollment', fontsize=12,
        fontweight='bold', color=B5, ha='center', zorder=4)
ax.text(RX + RW/2, en_y + 0.32, '拍照/YOLO检测/ArcFace提取/写入DB', fontsize=8.5,
        color='#666666', ha='center', zorder=4)
ax.text(RX + RW/2, en_y + 0.08, '同时存储原始 + 镜像特征向量', fontsize=8.5,
        color='#666666', ha='center', zorder=4)

# Arrow: Cosine -> DB (bidirectional)
ax.annotate('', xy=(RX, db_y + RH/2), xytext=(BOX_X + BOX_W, LY5 - BOX_H * 0.3),
            arrowprops=dict(arrowstyle='->', color='#999999', lw=2.0,
                           connectionstyle='arc3,rad=0.1'), zorder=2)
ax.text(RX - 0.35, db_y + RH - 0.8, 'Query', fontsize=8, color='#999999', rotation=20,
        ha='center', zorder=2)
ax.annotate('', xy=(BOX_X + BOX_W + 0.1, LY5 - BOX_H * 0.1), xytext=(RX + 0.3, db_y + RH/2 + 0.1),
            arrowprops=dict(arrowstyle='->', color='#999999', lw=2.0,
                           connectionstyle='arc3,rad=-0.1'), zorder=2)
ax.text(RX - 0.35, db_y + 1.5, 'Result', fontsize=8, color='#999999', rotation=20,
        ha='center', zorder=2)

# Arrow: Enrollment -> DB
ax.annotate('', xy=(RX + RW/2, db_y), xytext=(RX + RW/2, en_y + 1.1),
            arrowprops=dict(arrowstyle='->', color=B5, lw=2.0,
                           connectionstyle='arc3,rad=0'), zorder=2)

# ============================================================
# Bottom: Performance
# ============================================================
perf_y = 0.2
perf_text = ('Performance (Clean / Hard):  d-prime = 10.60 / 10.35  |  TPR@0.55 = 78.3% / 66.2%  '
             '|  EER = 4.14% / 5.52%  |  AUC = 0.985 / 0.981')
ax.text(FIG_W/2, perf_y, perf_text, ha='center', va='center', fontsize=9,
        color='#888888', style='italic')

# ============================================================
# Save
# ============================================================
fig.tight_layout(pad=0.5)
fig.savefig('D:/YOLOv11-Face-Recognition/figure/topdown_architecture.png',
            dpi=DPI, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close(fig)
print('Saved: figure/topdown_architecture.png')

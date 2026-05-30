"""生成系统架构图 .excalidraw 文件"""
import json, time, random

def rid(): return f'{int(time.time()*1000) % 1000000:06d}{random.randint(0,9999):04d}'

def mk_box(id, x, y, w, h, text, bg, stroke=None, fs=16, sub=None):
    stroke = stroke or bg
    el = {
        "id": id, "type": "rectangle", "x": x, "y": y, "width": w, "height": h,
        "angle": 0, "strokeColor": stroke, "backgroundColor": bg,
        "fillStyle": "solid", "strokeWidth": 2.5, "strokeStyle": "solid",
        "roughness": 0, "opacity": 100, "groupIds": [], "frameId": None,
        "index": rid(), "roundness": {"type": 3}, "seed": random.randint(1, 2**31),
        "version": 1, "versionNonce": random.randint(1, 2**31),
        "isDeleted": False, "boundElements": None, "updated": int(time.time()*1000),
        "link": None, "locked": False,
        "fontSize": fs, "fontFamily": 5, "textAlign": "center", "verticalAlign": "middle",
    }
    if sub:
        el["text"] = f"{text}\n{sub}"
    else:
        el["text"] = text
    return el

def mk_arrow(id, x1, y1, x2, y2, color="#555", lw=2.5, label=None, dash=False):
    el = {
        "id": id, "type": "arrow", "x": x1, "y": y1,
        "width": x2 - x1 if x2 > x1 else x1 - x2,
        "height": y2 - y1 if y2 > y1 else y1 - y2,
        "angle": 0, "strokeColor": color, "backgroundColor": "transparent",
        "fillStyle": "solid", "strokeWidth": lw,
        "strokeStyle": "dashed" if dash else "solid",
        "roughness": 0, "opacity": 100, "groupIds": [], "frameId": None,
        "index": rid(), "roundness": {"type": 2},
        "seed": random.randint(1, 2**31), "version": 1,
        "versionNonce": random.randint(1, 2**31),
        "isDeleted": False, "boundElements": None, "updated": int(time.time()*1000),
        "link": None, "locked": False,
        "points": [[0, 0], [x2-x1 if x2>x1 else x1-x2, y2-y1 if y2>y1 else y1-y2]],
        "startBinding": None, "endBinding": None, "lastCommittedPoint": None,
        "startArrowhead": None, "endArrowhead": "arrow",
    }
    if label:
        el["text"] = label
        el["fontSize"] = 11
        el["fontFamily"] = 5
    return el

def mk_text(id, x, y, text, fs=14, color="#333", bold=False, w=200, align="center"):
    return {
        "id": id, "type": "text", "x": x, "y": y, "width": w, "height": fs*2,
        "angle": 0, "strokeColor": "transparent", "backgroundColor": "transparent",
        "fillStyle": "solid", "strokeWidth": 1, "strokeStyle": "solid",
        "roughness": 0, "opacity": 100, "groupIds": [], "frameId": None,
        "index": rid(), "roundness": None, "seed": random.randint(1, 2**31),
        "version": 1, "versionNonce": random.randint(1, 2**31),
        "isDeleted": False, "boundElements": None, "updated": int(time.time()*1000),
        "link": None, "locked": False,
        "text": text, "fontSize": fs, "fontFamily": 5,
        "textAlign": align, "verticalAlign": "top",
    }

elements = []

# ============================================================
# Title
# ============================================================
elements.append(mk_text("t0", 200, 10, "YOLOv11 + SCRFD + ArcFace  Face Recognition System Architecture", fs=24, color="#1a1a2e", w=1400))

# ============================================================
# Row 0: Camera Input
# ============================================================
BOX_W, BOX_H = 200, 80
GAP_X, GAP_Y = 260, 120
START_X, START_Y = 100, 80

elements.append(mk_box("cam", START_X, START_Y, BOX_W, BOX_H, "Camera Input", "#2c3e50", sub="RGB 640×480 30fps", fs=16))

# ============================================================
# Row 1: YOLOv11
# ============================================================
y1 = START_Y + BOX_H + 60
elements.append(mk_box("yolo", START_X, y1, BOX_W, BOX_H, "YOLOv11 Detection", "#2980b9", sub="640×640, conf≥0.25", fs=16))
elements.append(mk_arrow("a1", START_X + BOX_W//2, START_Y + BOX_H, START_X + BOX_W//2, y1, "#2980b9", lw=3, label="Frame"))

# ============================================================
# Row 2: SCRFD (left) + Bbox Crop (right, faded)
# ============================================================
y2 = y1 + BOX_H + 60
elements.append(mk_box("scrfd", START_X - 50, y2, BOX_W + 30, BOX_H + 20, "SCRFD Keypoint", "#27ae60", sub="5-pt landmark, IoU>0.3", fs=16))
elements.append(mk_arrow("a2", START_X + BOX_W//2, y1 + BOX_H, START_X + BOX_W//2 - 25, y2, "#27ae60", lw=3, label="bbox"))

# Bbox fallback (dashed, right side)
bx = START_X + BOX_W + 180
elements.append(mk_box("bbox", bx, y2 + 10, BOX_W - 20, BOX_H, "Bbox Crop", "#95a5a6", sub="Center est. (baseline)", fs=14))
elements.append(mk_arrow("a2b", START_X + BOX_W, y1 + BOX_H//2, bx, y2 + BOX_H//2, "#95a5a6", lw=2, dash=True, label="no kps"))

# "Ours" badge
elements.append(mk_text("badge", START_X + BOX_W//2 - 30, y2 - 12, "★ Method A (Ours)", fs=12, color="#27ae60", bold=True))

# ============================================================
# Row 3: ArcFace
# ============================================================
y3 = y2 + BOX_H + 80
elements.append(mk_box("arc", START_X - 50, y3, BOX_W + 30, BOX_H + 30, "ArcFace 512D", "#8e44ad", sub="ResNet-100, L2 ‖v‖=1.0", fs=16))
elements.append(mk_arrow("a3", START_X + BOX_W//2 - 25, y2 + BOX_H + 20, START_X + BOX_W//2 - 25, y3, "#8e44ad", lw=3, label="aligned face"))

# Bbox also feeds to ArcFace
elements.append(mk_arrow("a3b", bx + BOX_W//2 - 10, y2 + BOX_H + 10, bx + BOX_W//2 - 10, y3 + 40, "#95a5a6", lw=1.5, dash=True, label="cropped"))

# ============================================================
# Row 4: Cosine + Decision
# ============================================================
y4 = y3 + BOX_H + 90
elements.append(mk_box("cos", START_X - 80, y4, BOX_W + 100, BOX_H + 10, "Cosine Similarity", "#e67e22", sub="sim = A·B  (L2-normed)", fs=16))
elements.append(mk_arrow("a4", START_X + BOX_W//2 - 25, y3 + BOX_H + 30, START_X + BOX_W//2 - 25, y4, "#e67e22", lw=3, label="512D vector"))

# ============================================================
# Row 5: Decision (bottom)
# ============================================================
y5 = y4 + BOX_H + 60
elements.append(mk_box("dec", START_X - 80, y5, BOX_W + 100, BOX_H - 10, "Three-Tier Decision", "#c0392b", fs=16))

# Three tier small labels
tier_data = [
    (START_X - 40, y5 + BOX_H + 10, "≥ 0.55  Auto Attendance", "#27ae60"),
    (START_X + BOX_W//2 - 50, y5 + BOX_H + 10, "0.40~0.55  Manual Confirm", "#f39c12"),
    (START_X + BOX_W + 20, y5 + BOX_H + 10, "< 0.40  Reject / Stranger", "#c0392b"),
]
for tx, ty, txt, tc in tier_data:
    elements.append(mk_text(f"tier_{txt[:6]}", tx, ty, txt, fs=12, color=tc, w=180))

elements.append(mk_arrow("a5", START_X + BOX_W//2 - 25, y4 + BOX_H + 10, START_X + BOX_W//2 - 25, y5, "#c0392b", lw=3))

# ============================================================
# Right side: MySQL Database
# ============================================================
db_x = 1050
db_y = y2 - 20
elements.append(mk_box("db", db_x, db_y, 240, 200, "MySQL Database", "#16a085", sub="", fs=18))
elements.append(mk_text("db1", db_x + 20, db_y + 50, "• Gallery Embeddings", fs=14, color="#0d5c4a", w=200, align="left"))
elements.append(mk_text("db2", db_x + 20, db_y + 80, "• 512D × N persons", fs=14, color="#0d5c4a", w=200, align="left"))
elements.append(mk_text("db3", db_x + 20, db_y + 110, "• Mirror augmentation", fs=14, color="#0d5c4a", w=200, align="left"))
elements.append(mk_text("db4", db_x + 20, db_y + 140, "• 60s cooldown cache", fs=14, color="#0d5c4a", w=200, align="left"))

# Arrows: Cosine ↔ DB
elements.append(mk_arrow("a_db1", START_X + BOX_W + 30, y4 + BOX_H//2, db_x, db_y + 80, "#16a085", lw=2, label="Query"))
elements.append(mk_arrow("a_db2", db_x, db_y + 120, START_X + BOX_W + 20, y4 + BOX_H//2 + 20, "#16a085", lw=2, label="Top-K"))

# ============================================================
# Right side: Enrollment Pipeline
# ============================================================
enroll_x = db_x
enroll_y = db_y + 240
elements.append(mk_box("enroll", enroll_x, enroll_y, 240, 120, "Enrollment Pipeline", "#d35400", sub="", fs=16))
elements.append(mk_text("en1", enroll_x + 15, enroll_y + 40, "Photo → Detect → Embed", fs=13, color="#a04000", w=200, align="left"))
elements.append(mk_text("en2", enroll_x + 15, enroll_y + 70, "Original + Mirrored", fs=13, color="#a04000", w=200, align="left"))
elements.append(mk_arrow("a_enroll", enroll_x + 120, enroll_y, db_x + 120, db_y + 200, "#d35400", lw=2, label="Store"))

# ============================================================
# Bottom right: Performance metrics
# ============================================================
perf_x = db_x - 80
perf_y = y5 + 60
perf_lines = [
    "Performance (Clean / Hard)",
    "─────────────────────",
    "d-prime    10.60 / 10.35",
    "TPR@0.55   78.3% / 66.2%",
    "TPR@0.50   86.3% / 76.5%",
    "EER        4.14% / 5.52%",
    "AUC        0.985 / 0.981",
]
elements.append(mk_text("perf_title", perf_x, perf_y, "\n".join(perf_lines), fs=12, color="#333", w=300, align="left"))

# ============================================================
# Bottom: Legend
# ============================================================
legend_y = perf_y + 180
legend_items = [
    ("■  YOLOv11", "#2980b9"),
    ("■  SCRFD", "#27ae60"),
    ("■  ArcFace", "#8e44ad"),
    ("■  Cosine", "#e67e22"),
    ("■  Database", "#16a085"),
    ("■  Camera", "#2c3e50"),
    ("■  Decision", "#c0392b"),
]
lx = 150
for i, (label, color) in enumerate(legend_items):
    elements.append(mk_text(f"leg{i}", lx + i * 150, legend_y, label, fs=14, color=color, w=140))

# ============================================================
# Flow step numbers
# ============================================================
steps = [
    (START_X - 30, START_Y + BOX_H//2, "①", "#2c3e50"),
    (START_X - 30, y1 + BOX_H//2, "②", "#2980b9"),
    (START_X - 60, y2 + BOX_H//2, "③", "#27ae60"),
    (START_X - 60, y3 + BOX_H//2, "④", "#8e44ad"),
    (START_X - 90, y4 + BOX_H//2, "⑤", "#e67e22"),
    (START_X - 90, y5 + BOX_H//2, "⑥", "#c0392b"),
]
for sx, sy, txt, col in steps:
    elements.append(mk_text(f"step{txt}", sx, sy - 8, txt, fs=22, color=col, w=30))

# ============================================================
# Save
# ============================================================
doc = {
    "type": "excalidraw",
    "version": 2,
    "source": "https://excalidraw.com",
    "elements": elements,
    "appState": {
        "viewBackgroundColor": "#f8f9fa",
        "gridSize": 20
    },
    "files": {}
}

out_path = "D:/YOLOv11-Face-Recognition/figure/system_architecture.excalidraw"
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(doc, f, indent=2, ensure_ascii=False)

print(f"Generated {len(elements)} elements")
print(f"Saved: {out_path}")
print("Open at: https://excalidraw.com")

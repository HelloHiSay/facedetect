# 智能人脸考勤系统 (YOLOv11 + InsightFace ArcFace)

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Flet](https://img.shields.io/badge/Flet-0.28.3-6366f1)
![YOLO](https://img.shields.io/badge/YOLO-v11-00bcd4)
![InsightFace](https://img.shields.io/badge/InsightFace-ArcFace_512D-green)
![CUDA](https://img.shields.io/badge/CUDA-12.x-76b900)
![MySQL](https://img.shields.io/badge/MySQL-8.0-orange)

基于深度学习的实时人脸识别考勤系统。YOLOv11 负责检测、SCRFD 负责关键点、InsightFace ArcFace 512D 负责识别，三级置信度策略自动判定考勤状态。

## 特性

- **三模型协作架构**：YOLOv11（检测）→ SCRFD（关键点）→ ArcFace 512D（特征提取）
- **三级置信度识别**：高(≥0.55)自动打卡 / 中(0.40-0.55)人工确认 / 低(<0.40)Stranger
- **60秒防重复打卡**：基于 UID+日期的冷却缓存
- **自动状态判定**：打卡时间与考勤截止时间比对，自动标记正常/迟到
- **镜像特征增强**：录入时自动生成镜像特征，提升多角度识别率
- **CUDA 加速**：onnxruntime-gpu，推理速度提升约 4.4 倍
- **模型预加载**：启动时后台加载所有 AI 模型，首次打开摄像头无卡顿
- **批量人脸导入**：支持多部门子目录和单部门平铺两种目录结构
- **自适应摄像头后端**：MSMF（30fps）优先，DSHOW 自动回退
- **桌面客户端**：Flet 暗色主题 UI，路由导航，响应式布局

## 系统架构

```
摄像头 → YOLOv11 检测人脸 bbox
       ↓
SCRFD 关键点检测（IoU 匹配 YOLO 框，获取 5 点 landmark）
       ↓
ArcFace 特征提取（512D L2 归一化向量）
       ↓
与 MySQL 特征库余弦相似度匹配
       ↓
三级置信度判定 → 自动 / 人工考勤记录
```

### 方案 A 架构定义（当前生产方案）

| 阶段 | 模型 | 输入 | 输出 | 说明 |
|------|------|------|------|------|
| 1. 检测 | **YOLOv11** | 640×640 RGB | bbox (x,y,w,h) | best.pt，conf=0.25 |
| 2. 对齐 | **SCRFD** | 整帧+YOLO bbox | 5 点 (x,y) | IoU>0.3 匹配 |
| 3. 特征 | **ArcFace** | 裁剪人脸+5点 | 512D 归一化 | ResNet-100，L2 归一化 |
| 4. 比对 | **余弦相似度** | 两个 512D 向量 | sim∈[0,1] | 归一化后等价点积 |

### 完整 Benchmark 结果

**数据集**：VGG-Face2 测试集，40 人 × 25 图，Clean 499,500 对 + Hard 960 增强图

#### 理想条件 (Clean)

| 指标 | A: YOLO+SCRFD | B: YOLO+bbox | C: InsightFace |
|------|:---:|:---:|:---:|
| d-prime (分离度) | **10.60** | 8.36 | 10.57 |
| AUC | 0.985 | 0.983 | 0.984 |
| EER | 4.14% | 4.94% | 4.40% |
| TPR@0.55 | 78.3% | 49.7% | 78.2% |
| TPR@0.40 | 90.1% | 74.6% | 90.0% |

#### 困难条件 (Hard — 8 种增强模拟真实监控)

| 指标 | A: YOLO+SCRFD | B: YOLO+bbox | C: InsightFace |
|------|:---:|:---:|:---:|
| d-prime | **10.35** | 8.31 | 9.89 |
| TPR@0.55 | 66.2% | 41.7% | 60.0% |
| TPR@0.50 | 76.5% | 52.3% | 72.8% |
| TPR@0.40 | 85.0% | 68.2% | 80.9% |

#### 增强影响排名（方案 A）

| 增强 | Genuine μ 下降 | 严重度 |
|------|:---:|:---:|
| motion_blur (运动模糊) | **-23.7%** | 🔴 |
| occlusion (遮挡) | **-14.5%** | 🟡 |
| perspective/侧脸 | -7.4% | 🟢 |
| rotate/倾斜 (±15°) | -3.7% | 🟢 |

### 推荐生产阈值

| 场景 | 阈值 | TPR (Clean/Hard) | FAR |
|------|:---:|:---:|:---:|
| 🔒 严格安全 | 0.55 | 78% / 66% | <0.01% |
| ⭐ **日常考勤 (推荐)** | **0.50** | 86% / 77% | <0.01% |
| ⚠️ 人工确认 | 0.35-0.50 | 91% / 85% | <0.01% |

### 核心结论

1. **SCRFD 关键点不可省略**：去掉关键点对齐 (A→B)，d-prime 从 10.60 降至 8.36，TPR@0.55 从 78% 降至 50%
2. **A ≈ C**：YOLO+SCRFD 与 InsightFace 全内置精度等价，A 保留了 YOLO 检测器的可替换性
3. **运动模糊是最大杀手**：导致 Genuine 相似度下降 24%，建议摄像头帧率设 ≥30fps 以减少模糊
4. **阈值建议**：当前 0.55 在困难条件下通过率仅 66%，推荐日常考勤用 **0.50**

## 快速开始

### 环境要求

- Windows 10/11 (x64)
- Python 3.9+
- NVIDIA GPU + CUDA 12.x (可选，CPU 亦可运行)
- MySQL 8.0

### 安装

```bash
# 1. 创建 conda 环境
conda create -n facedetect python=3.9 -y
conda activate facedetect

# 2. 安装依赖
conda install -c conda-forge opencv numpy pillow -y
pip install -r requirements.txt

# 3. 初始化数据库
mysql -u root -p < ty_face.sql
```

### 配置

编辑 `UI_Flet/services/db.py` 中的数据库连接信息：

```python
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "your_password",
    "database": "ty_face",
}
```

### 启动

```bash
cd UI_Flet
python main.py
```

默认管理员账号：`admin` / `1`

## 项目结构

```
├── UI_Flet/                    # Flet 桌面客户端（主应用）
│   ├── main.py                 # 入口 + 路由 + 模型预加载
│   ├── config.py               # 主题配色 / 窗口配置 / 导航项
│   ├── app/
│   │   ├── login_page.py       # 登录页
│   │   ├── dashboard_page.py   # 首页仪表盘
│   │   ├── face_detect.py      # 人脸识别考勤（核心）
│   │   ├── face_enroll.py      # 人脸录入（拍照 + 批量导入）
│   │   ├── attendance.py       # 考勤记录浏览
│   │   ├── admin_page.py       # 系统管理（员工/用户/部门/考勤）
│   │   └── settings.py         # 系统设置
│   ├── services/
│   │   ├── face_service.py     # YOLO 检测 / SCRFD 关键点 / 统一渲染
│   │   ├── db.py               # 数据库 CRUD 服务层
│   │   └── auth.py             # 登录状态管理（单例）
│   └── components/
│       └── cards.py            # 首页快捷卡片组件
├── mysql/
│   ├── faceDB.py               # ArcFace 引擎 + dlib 兼容接口
│   └── dataDB.py               # 底层 MySQL 连接池
├── ultralytics/                # YOLOv11 框架
├── runs/train/exp2/weights/    # 训练好的 YOLO 权重
│   └── best.pt
├── yolo11n.pt                  # YOLOv11 基础模型
├── ty_face.sql                 # 数据库建表脚本
├── requirements.txt            # Python 依赖
├── README.md                   # 本文件
└── docs/
    ├── batch_import_guide.md   # 批量导入使用指南
    └── log/
        └── CHANGELOG.md        # 开发日志
```

## 核心模块说明

### face_detect.py — 人脸识别考勤

- 实时摄像头采集（MSMF 30fps / DSHOW 10fps）
- YOLOv11 检测人脸 → SCRFD 5点关键点匹配 → ArcFace 512D 特征提取
- 与数据库特征库余弦相似度比对
- 三级置信度自动/人工判定
- 60秒防重复冷却机制

### face_enroll.py — 人脸录入

- 摄像头拍照录入 / 照片导入 / 批量文件夹导入
- 自动提取原始 + 镜像两份特征
- 实时预览已录入人员的识别结果
- 支持"编号_名字"格式智能姓名提取

### admin_page.py — 系统管理

- 用户管理：多管理员 CRUD + 部门分配
- 员工管理：增删改查 + 部门筛选 + 所属管理员自动记录
- 考勤管理：按日期/部门/状态筛选，支持手动新增编辑删除
- 部门管理：增删改名 + 关联数据检查

### face_service.py — 核心服务

- YOLO 全局单例（线程安全）
- SCRFD IoU 关键点匹配
- 人脸特征缓存（全局，减少 DB 查询）
- 统一人脸标签渲染（固定视觉规范）

## 识别阈值说明

| 阈值 | 判定 | 行为 | 标签颜色 |
|------|------|------|----------|
| ≥ 0.55 | 高置信度 | 自动写入考勤 | 绿色 |
| 0.40 ~ 0.54 | 中置信度 | 人工确认后打卡 | 琥珀色 |
| < 0.40 | 拒绝 | 不记录，显示 Stranger | 橙色/红色 |

## 性能指标

| 指标 | 数值 |
|------|------|
| 人脸检测帧率 | 30fps (MSMF, 640×480) |
| ArcFace 特征提取 | ~41ms (CUDA) / ~180ms (CPU) |
| CUDA 加速比 | ~4.4× |
| 10人召回率 (SIM>0.55) | 88% |
| 误识别率 | 0% |
| 批量导入速度 | ~2.5秒/人 |

## 技术栈

- **目标检测**：YOLOv11 (ultralytics)
- **人脸识别**：InsightFace ArcFace (ResNet-100, 512D)
- **关键点**：SCRFD (buffalo_l)
- **推理加速**：onnxruntime-gpu + CUDA 12.x
- **UI 框架**：Flet 0.28.3 (基于 Flutter)
- **图像处理**：OpenCV 4.x
- **数据库**：MySQL 8.0 + PyMySQL

## License

本项目仅用于学习和研究目的。

## 致谢

- [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics)
- [InsightFace](https://github.com/deepinsight/insightface)
- [Flet](https://github.com/flet-dev/flet)

# 水果成熟度 YOLOv8 检测系统

课程大作业交付材料，见 Releases。指标基于合成数据，不代表真实场景精度。


---

> 以下为项目源代码随包 README：

# 基于 YOLOv8 的水果成熟度检测系统

> **检测 + 分级一体化**：把「水果定位」和「成熟度分级（未熟 / 成熟 / 过熟）」合并为一个 YOLOv8 检测任务。
> 默认 9 类：苹果、香蕉、橙子 × 未熟、成熟、过熟；支持图片、视频文件、浏览器摄像头、手机 IP Webcam / RTSP 实时视频流；中文 Gradio 界面；纯 CPU 可训练、可运行。

> **重要声明（请写入报告/答辩）**
> 当前默认数据集为 **真实公开数据集 `dataset_real2`**（Fruit Ripeness，Roboflow Universe `fruitectives-team/fruit-ripeness-unjex` v2 / Kaggle 镜像 `killa92/fruit-ripeness-object-detection-dataset`，CC BY 4.0，署名 Fruitectives Team），共 5,415 图 / 6,562 框，9 类（苹果/香蕉/橙子 × 未熟/成熟/过熟）。默认权重 `weights/best.pt` 已切换为新版真实数据模型（val mAP50 0.8932 / mAP50-95 0.6481；test mAP50 0.8709 / mAP50-95 0.6446）。
> 仓库仍保留程序化合成演示数据集与旧版结果，但**合成数据版指标仅作对照**，不代表真实场景精度；真实项目请以 `dataset_real2` 与 `reports_real2/` 为准。

---

## 1. 功能总览

| 模块 | 实现内容 |
|---|---|
| 检测与分级一体化 | 单一 YOLOv8 检测任务，9 类（`apple_unripe` … `orange_overripe`），类别由 `data.yaml` 配置 |
| 训练链路 | YOLOv8n 小模型，CPU 训练；Mosaic / Mixup / HSV / 水平垂直翻转 / 旋转 / 平移缩放 / 剪切 / 随机擦除；早停；输出 `best.pt`、`last.pt`、`results.csv`、训练曲线 |
| 数据集工具链 | 采集与 labelImg 标注规范；标注检查（类别越界、坐标越界、空标注、重复框、格式/文件问题）；train/val/test 分层划分；类别统计与可视化；**合成演示数据集生成器** |
| 评估 | mAP50、mAP50-95、每类 P/R/AP、混淆矩阵、PR/P/R/F1 曲线、预测可视化；输出 `reports/metrics.json`、`per_class_metrics.csv` 与图片 |
| 演示 | Gradio 中文界面：图片上传检测、视频文件检测、浏览器摄像头、手机 IP Webcam / RTSP 视频流；按成熟度用不同颜色画框；中文标签 + 置信度；实时统计各类数量；conf / IoU 阈值可调 |
| 工程交付 | README、`requirements.txt`、一键脚本（准备数据 / 训练 / 评估 / 演示 / 冒烟）、训练好的 `best.pt`、数据集与 `data.yaml`、最小测试、冒烟检查、截图与演示视频素材 |
| 演示视频支持 | 2~3 分钟分镜/旁白/操作脚本 `docs/demo_video_script.md`；截图全图、检测前后对比图、带标注视频、界面截图序列合成的录屏片段（`docs/demo_assets/`） |

---

## 2. 实际训练与评估结果（真实数据集 dataset_real2）

> 以下数字来自本仓库在沙盒中的真实训练与评估输出（`reports_real2/metrics.json`、`reports_real2/metrics_test.json`、`reports_real2/training_summary.json`），不是示例占位数字。
> 默认权重 `weights/best.pt` / `weights/last.pt` 已由 `weights/best_real2.pt` / `last_real2.pt` 覆盖；旧版合成数据版指标仅作对照（见 2.5）。

### 2.1 数据规模、来源与许可

| 项目 | 内容 |
|---|---|
| 数据来源 | Fruit Ripeness（Roboflow Universe：`fruitectives-team/fruit-ripeness-unjex`，version 2；Kaggle 镜像：`killa92/fruit-ripeness-object-detection-dataset`） |
| 许可与署名 | **CC BY 4.0**；署名：Fruitectives Team（Roboflow Universe）；Kaggle 镜像页面标注 Apache-2.0，本数据集按更严格的 CC BY 4.0 保留声明；详见 `dataset_real2/ATTRIBUTION.txt` |
| 类别 | 9 类（苹果/香蕉/橙子 × 未熟/成熟/过熟；`Rotten` 并入 `Overripe`） |
| 原始 / 过滤后 / 去重后 | 原始图 15,239 张 → 过滤含目标类别 9,018 张 → MD5 + 64 位 pHash 去重后 5,119 组（剔除 3,899 张重复/增强副本） |
| 最终规模 | **5,415 张图 / 6,562 个框** |
| 划分（按来源图分组 7:2:1） | train **3,879** 图 / 4,725 框；val **1,023** 图 / 1,248 框；test **513** 图 / 589 框 |
| 过采样 | 仅 train：`orange_unripe` 52→208 框（4.0x，复制 156 张）、`orange_ripe` 138→300 框（2.174x，复制 140 张）；val/test 无过采样副本 |

### 2.2 总体指标（默认权重 weights/best.pt）

| 指标 | val | test |
|---|---:|---:|
| mAP50 | **0.8932** | **0.8709** |
| mAP50-95 | **0.6481** | **0.6446** |
| Precision（总体） | 0.8994 | 0.8775 |
| Recall（总体） | 0.7688 | 0.7647 |
| F1（总体） | 0.8290 | 0.8173 |
| 图片 / 实例数 | 1023 / 1248 | 513 / 589 |
| 训练轮数 | 20 / 20（早停：否，patience=8） | - |
| 最优轮次 | epoch 20 | - |
| 训练耗时 | 4926.2 秒（约 82.1 分钟；总耗时 4972.9 秒） | - |
| 模型 / 输入尺寸 / batch | YOLOv8n / 416×416 / 16 / CPU（无 GPU） | - |
| 预训练权重 | `weights/pretrained/yolov8n.pt`（COCO） | - |
| 训练配置 | 20 epochs、imgsz=416、batch=16、device=cpu、seed=42、patience=8、AdamW、余弦学习率；增强沿用 `configs/train_cpu.yaml` | - |
| 评估命令 | `python scripts/evaluate.py --model weights/best.pt --data data.yaml --split val --reports reports_real2` | `... --split test`（另存 `metrics_test.json`） |

### 2.3 每类 P / R / AP（验证集 val）

| 类别 | 中文 | Precision | Recall | F1 | AP50 | AP50-95 | 实例数 |
|---|---|---:|---:|---:|---:|---:|---:|
| apple_unripe | 苹果·未熟 | 0.8848 | 0.6897 | 0.7751 | 0.8139 | 0.7086 | 29 |
| apple_ripe | 苹果·成熟 | 0.8306 | 0.6832 | 0.7497 | 0.8256 | 0.5780 | 122 |
| apple_overripe | 苹果·过熟 | 0.8903 | 0.9244 | 0.9070 | 0.9254 | 0.7539 | 79 |
| banana_unripe | 香蕉·未熟 | 0.9162 | 0.7229 | 0.8081 | 0.9028 | 0.6629 | 121 |
| banana_ripe | 香蕉·成熟 | 0.9484 | 0.5759 | 0.7167 | 0.8983 | 0.5347 | 415 |
| banana_overripe | 香蕉·过熟 | 0.9721 | 0.8348 | 0.8982 | 0.9487 | 0.5730 | 125 |
| orange_unripe | 橙子·未熟 | 0.8044 | 0.6000 | 0.6873 | 0.7824 | 0.5124 | 15 |
| orange_ripe | 橙子·成熟 | 0.8887 | 0.9500 | 0.9183 | 0.9638 | 0.7431 | 40 |
| orange_overripe | 橙子·过熟 | 0.9594 | 0.9387 | 0.9489 | 0.9783 | 0.7663 | 302 |

> 混淆矩阵、PR 曲线、每类指标 CSV、预测网格与训练曲线见 `reports_real2/`；`metrics.json` 中 `per_class` 含每类 P/R/AP，`confusion_matrix` 含 10×10 原始与归一化矩阵（最后一行/列 background）。
> 业务阈值（`conf=0.25, IoU=0.45, match IoU=0.5`）可读混淆矩阵见 `reports_real2/confusion_matrix_conf25.png`。

### 2.4 新旧版本对比摘要

| 指标 | 旧版 val（2,650 子集 / 15 轮） | 新版 val（5,415 全量 / 20 轮） | 旧版 test | 新版 test |
|---|---:|---:|---:|---:|
| mAP50 | 0.8409 | 0.8932 | 0.8399 | 0.8709 |
| mAP50-95 | 0.6001 | 0.6481 | 0.5864 | 0.6446 |

> 完整逐类 AP50 差异与 Δ 见 `reports_real2/comparison.md` / `comparison.csv`。新旧版 val/test 为各自去重全量重新划分，规模不同，非严格同集对比。

### 2.5 对照：旧合成数据版指标（仅作对照）

> **合成数据版指标仅作对照**，合成图像与真实照片存在域差异，不代表真实场景检测精度。
- 合成演示数据（synthetic，600 张）：train 421 图 / 1,003 框，val 120 图 / 296 框，test 59 图 / 149 框。
- 旧合成权重指标：val mAP50 0.9948 / mAP50-95 0.8956，test mAP50 0.9925 / mAP50-95 0.9033。
- 旧真实子集（2,650 张、15 轮）指标：val mAP50 0.8409 / mAP50-95 0.6001，test mAP50 0.8399 / mAP50-95 0.5864。

### 2.6 运行环境

| 组件 | 版本 |
|---|---|
| Python | 3.13.5 |
| PyTorch / torchvision | 2.16.0+cpu / 0.29.2+cpu（CPU，CUDA 不可用） |
| Ultralytics | 8.4.106 |
| OpenCV | 4.13.0 |
| Gradio | 6.9.0 |
| NumPy / pandas / Pillow | 2.5.5 / 3.0.5 / 12.3.0 |
| Matplotlib / seaborn | 3.11.0 / 0.13.2 |
| 硬件 | 5 核 CPU（Intel Xeon Platinum 8582C），约 9.8 GB 内存，无 GPU |

---

## 3. 目录结构

```text
fruit-ripeness-yolov8/                 # 交付 zip 中目录名为「项目源代码」
├── README.md                          # 本文件
├── requirements.txt                   # 依赖（含 CPU 版 PyTorch 安装说明）
├── data.yaml                          # 9 类配置，指向 dataset_real2；synthetic: false；含 data_source 与 CC BY 4.0 署名
├── .gitignore
├── run_prepare_data.sh                # 一键：生成合成数据 → 划分 → 标注检查 → 统计可视化
├── run_train.sh                       # 一键：训练（缺数据时自动准备）并同步权重/曲线/摘要
├── run_eval.sh                        # 一键：验证集评估 + 生成演示素材
├── run_demo.sh                        # 一键：启动 Gradio 中文界面
├── run_smoke.sh                       # 一键：pytest + 端到端冒烟
├── configs/
│   └── train_cpu.yaml                 # CPU 小模型训练配置（增强、早停、优化器）
├── src/
│   ├── classes.py                     # 9 类定义、中文名、成熟度配色、data.yaml 读取
│   ├── fonts.py                       # 中文字体查找（Noto CJK / 微软雅黑 / 苹方等）
│   ├── drawing.py                     # 按成熟度着色画框、中文标签、统计面板、HTML 卡片、DataFrame
│   ├── dataset_utils.py               # 标注校验、YOLO 坐标转换、分层划分、清单
│   ├── synthetic.py                   # 程序化合成水果渲染器（synthetic）
│   ├── inference.py                   # FruitDetector、图片/视频/视频流处理、H.264 转码
│   └── utils.py                       # 路径、JSON、环境信息、随机种子
├── scripts/
│   ├── generate_synthetic_dataset.py  # 生成合成演示数据
│   ├── split_dataset.py               # train/val/test 分层划分
│   ├── check_labels.py                # 标注检查（类别越界/坐标越界/空标注/重复框/格式/缺失）
│   ├── dataset_stats.py               # 类别统计与可视化
│   ├── train.py                       # 训练 + 同步产物
│   ├── evaluate.py                    # 评估 + metrics.json + 图表 + 预测可视化
│   ├── predict.py                     # 命令行推理（图片/视频/摄像头/URL）
│   ├── app.py                         # Gradio 中文演示界面
│   ├── make_demo_assets.py            # 演示素材：示例图片/视频、前后对比、带标注视频、录屏合成
│   ├── capture_screenshots.py         # Playwright 真实交互截图（可选，需 playwright + Chrome）
│   └── smoke_test.py                  # 端到端冒烟（图片/视频/本地模拟 MJPEG 视频流）
├── tests/
│   └── test_pipeline.py               # 最小回归测试（pytest）
├── dataset_real2/                     # 默认真实数据集（5,415 图 / 6,562 框，含 dataset_stats.json、ATTRIBUTION.txt、manifest.json）
├── dataset_real/                      # 旧版真实子集（2,650 张，保留作对照）
├── dataset/                           # 旧合成演示数据集（仅作对照）
│   ├── DATASET_CARD.md
│   ├── SYNTHETIC_DATASET.txt
│   ├── manifest.json / summary.json
│   ├── images/{train,val,test}/synthetic_*.jpg
│   └── labels/{train,val,test}/synthetic_*.txt
├── weights/
│   ├── best.pt                        # 默认权重 = best_real2.pt（真实全量 20 轮最优）
│   ├── last.pt                        # 默认权重 = last_real2.pt
│   ├── best_real2.pt / last_real2.pt  # 新版真实全量训练权重
│   └── pretrained/yolov8n.pt          # COCO 预训练初始化权重（离线重训用）
├── backup_synthetic/                  # 旧默认权重备份目录
├── reports_real2/                     # 新版真实全量评估报告（metrics、逐类 CSV、混淆矩阵、PR、预测网格、训练曲线、comparison、gradio_smoke.png）
├── reports/
│   ├── metrics.json                   # 真实评估指标（总体/每类/混淆矩阵/训练信息）
│   ├── per_class_metrics.csv
│   ├── results.csv / results.png / training_curves.png
│   ├── training_summary.json          # 轮数、耗时、配置、环境
│   ├── confusion_matrix.png / confusion_matrix_normalized.png / confusion_matrix_conf25.png
│   ├── PR_curve.png / P_curve.png / R_curve.png / F1_curve.png
│   ├── val_batch*_labels.jpg / val_batch*_pred.jpg
│   ├── prediction_grid.jpg + predictions/*.jpg
│   ├── dataset_stats.json / dataset_class_distribution.png / dataset_samples.jpg
│   └── label_check.json
├── docs/
│   ├── annotation_guide.md            # 实拍采集 + labelImg 标注规范（类别表/框选规则/边界情况）
│   ├── demo_video_script.md           # 2~3 分钟演示视频分镜/旁白/操作脚本
│   ├── screenshots/                   # Gradio 界面全图、检测结果图、录屏帧
│   └── demo_assets/                   # 前后对比图、示例输入/带标注视频、界面录屏片段
├── examples/                          # 示例图片 demo_01.jpg… 与示例视频 demo_video.mp4
├── outputs/                           # 运行时生成（Gradio 结果视频等，不随 zip 提交）
└── runs/train/fruit_yolov8n/          # Ultralytics 原始训练目录（权重/曲线/批次图）
```

---

## 4. 环境要求与安装

- 推荐：Linux / Windows / macOS，Python **3.10 ~ 3.13**（本机验证 3.13.5），纯 CPU 可运行；GPU 可选（`--device 0`）。
- 磁盘：项目 + 数据 + 依赖约 2~3 GB（含虚拟环境与 PyTorch）；内存 ≥ 4 GB（本机 9.8 GB）。

```bash
cd fruit-ripeness-yolov8        # 或解压后的「项目源代码」
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# 1) 先装 CPU 版 PyTorch（避免下载数 GB 的 CUDA 依赖）
pip install --upgrade pip
pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu

# 2) 安装其余依赖
pip install -r requirements.txt
```

> `requirements.txt` 已包含 `--extra-index-url https://download.pytorch.org/whl/cpu` 与固定版本，网络可访问 PyTorch 源时也可以直接 `pip install -r requirements.txt`。
> 若仅需 CPU 服务器且无显示器，可将 `opencv-python` 换成 `opencv-python-headless`。
> 人工标注需另装 `labelImg`（`pip install labelImg`）；重新抓取界面截图需 `pip install playwright` 并准备 Chrome/Chromium（可用环境变量 `CHROME_PATH` 指定）。

---

## 5. 快速开始（一键脚本）

```bash
# 0) 可选：一键重建旧版合成数据集（仅作对照；默认数据已是 dataset_real2）
bash run_prepare_data.sh            # 加 --force 可重新生成

# 1) 训练（默认读取 data.yaml → dataset_real2；20 epochs，CPU 实测量级约 82 分钟）
bash run_train.sh                   # 可追加：--epochs 20 --imgsz 416 --batch 16 --device cpu

# 2) 评估（生成 reports/metrics.json、每类 P/R、混淆矩阵、PR 曲线、预测图；并更新演示素材）
bash run_eval.sh                    # 可追加：--split test 等

# 3) 启动 Gradio 中文演示
bash run_demo.sh                    # 打开 http://127.0.0.1:7860

# 4) 最小测试 + 端到端冒烟（图片/视频/本地模拟 IP Webcam MJPEG 视频流）
bash run_smoke.sh
```

脚本会自动优先使用项目内 `.venv/bin/python`，否则使用 `python3`。

> 仓库已包含新版真实数据训练的默认权重 `weights/best.pt`（来自 `best_real2.pt`）、`dataset_real2`、`reports_real2/` 与旧合成数据对照产物；**仅验收演示**可直接执行 `bash run_demo.sh`，无需重新训练。

---

## 6. 数据集：合成演示数据与真实数据替换

### 6.1 默认真实数据集 dataset_real2

- 来源：Fruit Ripeness（Roboflow Universe `fruitectives-team/fruit-ripeness-unjex` v2；Kaggle 镜像 `killa92/fruit-ripeness-object-detection-dataset`）。
- 许可/署名：**CC BY 4.0**，Fruitectives Team（Roboflow Universe）；详见 `dataset_real2/ATTRIBUTION.txt`。
- 处理流程：仅保留 Apple / Banana / Orange 三类水果，`Rotten` 并入 `Overripe`，输出 9 类；MD5 + 64 位 pHash（Hamming ≤ 5）去重并按来源图分组；分组 7:2:1 划分 train/val/test；val/test 不放任何过采样副本。
- 规模：原始 15,239 张 → 过滤后 9,018 张 → 去重后 5,119 组 → 最终 **5,415 张图 / 6,562 个框**；train **3,879** 图 / 4,725 框，val 1,023 图 / 1,248 框，test 513 图 / 589 框。
- 过采样（仅 train）：`orange_unripe` 52→208 框（4.0x，复制 156 张）、`orange_ripe` 138→300 框（2.174x，复制 140 张）。
- 统计与配置：`dataset_real2/dataset_stats.json`、`data.yaml`（`synthetic: false`，含 `data_source` 与 CC BY 4.0 署名）、`data_real2.yaml`。
- 复现准备命令：
```bash
python scripts/prepare_real_data.py --raw-dir /workspace/real_data/extracted \
  --output dataset_real2 --data-yaml data_real2.yaml --target-images 0 --seed 42
```

> 旧版合成数据集（600 张）与旧版真实子集（2,650 张）仅保留作对照；**合成数据版指标仅作对照**，不代表真实场景精度。

### 6.2 换成实拍数据（完整规范见 `docs/annotation_guide.md`）

1. 手机/相机拍摄，按规范覆盖 9 类、多角度/光照/背景/遮挡；图片放 `data_raw/images/`。
2. 安装并打开 labelImg：`labelImg` → Open Dir 选 `data_raw/images/` → Change Save Dir 选 `data_raw/labels/` → 格式切 **YOLO** → 类别文件按 `data.yaml` 的 9 个名字逐行写好并加载。
3. 框选规则：紧贴果实主体外缘；多果分别框；遮挡 > 70% 不标；边缘截断 ≥ 50% 可见才标；类别判定与边界情况（青红各半、黄中带青、过熟/霉变、青苹果 vs 未熟橙子等）见规范文档。
4. 划分、检查、统计：

```bash
python scripts/split_dataset.py --source data_raw --output dataset --train 0.7 --val 0.2 --test 0.1 --seed 42
python scripts/check_labels.py --dataset dataset --data data.yaml --json-out reports/label_check.json
python scripts/dataset_stats.py --dataset dataset --data data.yaml --reports reports
```

> 注意：`split_dataset.py` 会清理并重写 `dataset/images|labels/{train,val,test}`。替换前建议备份合成数据（`run_prepare_data.sh --force` 可随时重建）。负样本（空标注）检查时加 `--allow-empty`。

5. 把 `data.yaml` 的 `synthetic` 改为 `false`（类别不变则 `names` 不动），再运行 `bash run_train.sh` 重训；实拍数据可把 `--epochs` 提到 50~100。评估后重新运行 `python scripts/make_demo_assets.py` 更新素材。

### 6.3 `data.yaml` 说明

- 不写 `path`，Ultralytics 自动以 `data.yaml` 所在目录解析 `train/val/test`，项目整体移动/解压后仍可用。
- `names` 顺序即类别 id：`0 apple_unripe, 1 apple_ripe, 2 apple_overripe, 3 banana_unripe, 4 banana_ripe, 5 banana_overripe, 6 orange_unripe, 7 orange_ripe, 8 orange_overripe`。
- 增删类别需同步修改 `data.yaml`、`src/classes.py` 与文档，并从头训练。

---

## 7. 训练

```bash
python scripts/train.py --data data.yaml --epochs 20 --imgsz 416 --batch 16 --device cpu --patience 8 --seed 42
```

- 新版真实全量训练配置：`data.yaml` → `dataset_real2`；YOLOv8n 从 COCO 预训练 `weights/pretrained/yolov8n.pt` 起步；`imgsz=416`、`batch=16`、`device=cpu`、`seed=42`、`epochs=20`、`patience=8`；实测 20/20 轮、最优 epoch 20、耗时 4,926.2s（约 82 分钟）。
- 默认配置：`configs/train_cpu.yaml`（命令行参数覆盖）。模型默认 `weights/pretrained/yolov8n.pt`（不存在时尝试自动下载 `yolov8n.pt`，失败退回 `yolov8n.yaml` 从头训练）。
- 数据增强：`mosaic=1.0`、`mixup=0.15`、`hsv_h=0.015 / hsv_s=0.70 / hsv_v=0.40`、`fliplr=0.50`、`flipud=0.10`、`degrees=15`、`translate=0.10`、`scale=0.50`、`shear=2.0`、`erasing=0.20`、`close_mosaic=3`。
- 早停：`patience=8`（验证集 fitness 连续 8 轮不提升则停止）。
- 优化器：AdamW，`lr0=0.0015`，余弦学习率，`warmup_epochs=1`，`workers=0`，`amp=false`，`deterministic=true`，`seed=42`。
- 训练结束自动同步：`weights/best.pt`、`weights/last.pt`、`reports/results.csv`、`reports/results.png`、`reports/training_curves.png`、`reports/training_summary.json`（轮数、耗时、最优轮、配置、环境）。新版真实全量产物位于 `reports_real2/` 与 `weights/best_real2.pt` / `last_real2.pt`。
- 原始训练目录保留在 `runs/train/fruit_yolov8n/`（含 `args.yaml`、批次图、`labels.jpg` 等）。
- 恢复训练：`python scripts/train.py --resume runs/train/fruit_yolov8n/weights/last.pt`。

---

## 8. 评估

```bash
python scripts/evaluate.py --model weights/best.pt --data data.yaml --split val --reports reports_real2 --output reports_real2/metrics.json
# 测试集评估（另存，不覆盖 val 指标）
python scripts/evaluate.py --model weights/best.pt --data data.yaml --split test --reports /tmp/reports_real2_test --output /tmp/reports_real2_test/metrics_test.json
```

- 采用 Ultralytics `YOLO.val()`：`conf=0.001`（mAP 计算标准低阈值）、`iou=0.6`、`imgsz=416`、`plots=True`；总体 mAP50/mAP50-95 直接来自验证器，每类 P/R/AP 来自 `metrics.box` 与 `ap_class_index` 映射。
- `reports/metrics.json` 主要字段：
  - `dataset`：`synthetic`、split、图片/实例数、类别列表、声明；
  - `overall`：`mAP50`、`mAP50_95`、`mAP75`、`precision`、`recall`、`f1`；
  - `per_class`：每类 `precision/recall/f1/ap50/ap50_95/instances`；
  - `confusion_matrix`：`labels`（9 类 + background）、`matrix`、`matrix_normalized`、`rows="predicted"`、`cols="ground_truth"`；**最后一行 background = 漏检（FN），最后一列 background = 误检（FP）**；
  - `confusion_matrix_operating_point`：业务阈值（默认 conf=0.25、NMS IoU=0.45、匹配 IoU=0.5）下的混淆矩阵与 `operating_point` 参数；
  - `training`：轮数、耗时、最优轮、配置、环境（来自 `training_summary.json`）；
  - `artifacts`：所有图表路径。
- 图片输出：`confusion_matrix.png`、`confusion_matrix_normalized.png`、`confusion_matrix_conf25.png`（业务阈值可读版）、`PR_curve.png`、`P_curve.png`、`R_curve.png`、`F1_curve.png`、`val_batch*_labels/pred.jpg`、`prediction_grid.jpg`、`predictions/*.jpg`（按成熟度着色的预测可视化）、`per_class_metrics.csv`。
- 默认真实数据集指标见 `reports_real2/`（val mAP50 0.8932 / mAP50-95 0.6481，test 0.8709 / 0.6446）；**合成数据版指标仅作对照**，不能代表真实场景精度。

---

## 9. Gradio 演示界面

```bash
bash run_demo.sh
# 浏览器打开 http://127.0.0.1:7860
# 自定义：bash run_demo.sh --port 7861 --host 127.0.0.1 --model weights/best.pt
```

界面为中文，顶部为全局 **置信度阈值（conf，默认 0.25）** 与 **IoU 阈值（NMS，默认 0.45）**，三个标签页：

1. **图片检测**：上传图片（或点击示例）→ 点击「开始检测」→ 右侧显示按成熟度着色的检测框（未熟绿 `#16A34A`、成熟琥珀 `#F59E0B`、过熟红 `#DC2626`）、中文标签（如 `苹果·成熟 0.93`）；下方统计卡片显示总数/未熟/成熟/过熟、9 类数量表、检测明细表。
2. **视频检测**：上传视频（或使用预置 `examples/demo_video.mp4`）→ 点击「开始视频检测」→ 输出带框、带实时统计面板的 H.264 视频；下方显示末帧统计与处理信息。按 12 FPS 抽帧检测，未检测帧复用上一帧标注，输出保持原时长与原帧率；最长处理 60 秒。
3. **摄像头 / 手机视频流**：
   - **浏览器摄像头（本地）**：先点击画面摄像机图标并授权，再点击画面下方的「录制」按钮开始实时检测（约 5~10 FPS）；需在 `localhost` 或 HTTPS 页面使用。
   - **手机 IP Webcam / RTSP**：填写视频流地址（或本地摄像头编号 `0`）→「开始拉流检测」→ 实时显示画面、统计卡片与 9 类数量；「停止拉流」可中止。界面内附操作步骤折叠面板。

命令行推理（不经过界面）：

```bash
python scripts/predict.py --source examples/demo_01.jpg --output outputs/demo_01_pred.jpg
python scripts/predict.py --source examples/demo_video.mp4 --output outputs/demo_video_pred.mp4
python scripts/predict.py --source 0 --max-seconds 10
python scripts/predict.py --source http://192.168.1.100:8080/video --max-seconds 15
```

### 界面截图

| 文件 | 内容 |
|---|---|
| `docs/screenshots/01_gradio_home.png` | 首页全图 |
| `docs/screenshots/02_gradio_image_result.png` | 上传图片 → 检测结果全图（框 + 中文标签 + 统计） |
| `docs/screenshots/03_gradio_video_result.png` | 视频文件检测结果全图 |
| `docs/screenshots/04_gradio_stream_result.png` | 手机 IP Webcam / RTSP 视频流实时检测全图（本地 MJPEG 模拟） |
| `docs/screenshots/05_image_result_closeup.png` | 图片检测结果区域特写 |
| `docs/screenshots/walkthrough_frames/` | 录屏帧序列（含 `captions.json`） |

截图由 `scripts/capture_screenshots.py` 使用 Playwright 驱动真实 Chrome 对运行中的 Gradio 界面进行上传/点击/拉流后截取，并记录 `capture_log.json`。

---

## 10. 手机当摄像头步骤（IP Webcam / RTSP）

**Android（IP Webcam）**

1. 手机安装 **IP Webcam**（Pavel Khlebovich），手机与电脑连接**同一个 Wi-Fi**。
2. 打开 App，滑到底部点击 **Start server**，记下地址（如 `http://192.168.1.23:8080`）。
3. 在 Gradio「摄像头 / 手机视频流」→「手机 IP Webcam / RTSP」的地址框填入 **`http://192.168.1.23:8080/video`**（必须带 `/video`，这是 MJPEG 流地址）。
4. 点击「开始拉流检测」；画面与统计实时刷新。若失败：
   - 用电脑浏览器打开 `http://192.168.1.23:8080/video` 确认能出画面；
   - 检查手机与电脑是否同网段、路由器是否开启 AP 隔离；
   - 检查电脑防火墙是否放行 8080 端口、手机是否锁屏/省电限制；
   - 仍不行可用 USB：`adb forward tcp:8080 tcp:8080`，地址改填 `http://127.0.0.1:8080/video`。
5. 若只需测试链路，可运行 `python scripts/smoke_test.py`（本机启动模拟 MJPEG 服务）或直接看 `docs/screenshots/04_gradio_stream_result.png`。

**iPhone / 网络摄像头（RTSP）**

- 手机安装支持 RTSP 的 App（如 Larix Broadcaster、RTSP Camera Server），把显示的 RTSP 地址填入，如 `rtsp://user:pass@192.168.1.50:554/stream1`。
- 程序对 `rtsp://` 自动设置 `rtsp_transport=tcp` 与 8 秒超时，减少丢包花屏。

**本地摄像头**

- 地址框直接填编号 `0`（或 `1`）可打开**运行 Gradio 的服务器本机**摄像头；若浏览器和服务器是同一台电脑，直接用「浏览器摄像头（本地）」标签页更简单。
- 浏览器摄像头只允许 `localhost` 或 HTTPS；通过局域网 IP 的 HTTP 页面访问时浏览器可能拒绝授权，此时请用 IP Webcam/RTSP 或本机 `localhost`。授权后需点击画面下方的「录制」按钮才会开始推送实时帧。

---

## 11. 测试与冒烟

```bash
bash run_smoke.sh
# 等价于：
python -m pytest -q tests/test_pipeline.py
python scripts/smoke_test.py
```

- `tests/test_pipeline.py`：data.yaml 9 类顺序、标注检查器能捕获 7 类问题、合成图与框合法、统计/绘制/表格、模型推理、`metrics.json` 字段完整性。
- `scripts/smoke_test.py`：关键交付文件齐全；旧合成数据链路回归；加载 `best.pt` 对测试图推理并保存；视频走完 `process_video`（校验 H.264 与帧数）；启动本地 MJPEG HTTP 服务模拟 IP Webcam `/video`，用 `stream_frames` 拉流 3 帧并检测。
- 新版默认真实数据 Gradio 冒烟：使用 `weights/best.pt` 上传 test 图片与示例视频，截图见 `reports_real2/gradio_smoke.png`。

---

## 12. 演示视频素材与录制脚本

- 脚本：[`docs/demo_video_script.md`](docs/demo_video_script.md)（分镜、逐字旁白、操作步骤、素材对应、配音/字幕/导出规范，成片 2~3 分钟）。
- 素材（`docs/demo_assets/`）：
  - `gradio_walkthrough.mp4`：真实 Gradio 界面交互截图序列 + 推近 + 字幕合成的界面录屏片段；
  - `before_after_01.jpg` ~ `03.jpg`、`before_after_grid.jpg`：检测前后对比图；
  - `demo_input.mp4`：无标注示例输入视频；`demo_detected.mp4`：带标注演示视频；
  - `contact_sheet.jpg`：界面截图联系表；`assets.json`：素材清单。
- 视频成品由视频线负责；本仓库只提供脚本与可剪辑素材。`/workspace/项目演示视频/` 中另有同一套脚本与素材副本。

重新生成：

```bash
python scripts/make_demo_assets.py                 # 示例图片/视频、前后对比、带标注视频
python scripts/capture_screenshots.py              # 重新抓 Gradio 截图与录屏帧（需 playwright）
python scripts/make_demo_assets.py --skip-detected-video   # 重新合成界面录屏片段
```

---

## 13. 已知限制与注意事项

1. **默认已切真实数据**：默认模型与 `data.yaml` 指向 `dataset_real2`（真实公开数据，CC BY 4.0）；仓库保留的合成数据版指标仅作对照，合成与真实照片存在域差异，不能代表真实场景精度。
2. **类别范围固定**：仅 3 种水果 × 3 个成熟度；不识别其他水果、切开的果盘、腐烂细分类型；过熟/霉变统一归为 `*_overripe`。
3. **遮挡与密集场景**：严重遮挡（>70%）未标注；密集堆叠、极小目标、强反光/逆光下真实场景可能漏检/误检；训练增强的旋转为 ±15°，虽然合成数据包含更大旋转，但实拍极端角度仍建议补数据。
4. **CPU 性能**：推理约 10~20 ms/图（YOLOv8n, 416, 5 核 CPU）；视频按 12 FPS 抽帧，30 秒 30fps 视频约需 30~60 秒处理；Gradio 视频最长 60 秒，超时截断。
5. **输出视频无音频**：`process_video` 为纯视觉检测，转码时 `-an` 去掉音轨；H.264 依赖系统 `ffmpeg`，缺失时回退 OpenCV `mp4v`（部分浏览器不能直接播放）。
6. **浏览器摄像头权限**：仅 `localhost` 或 HTTPS 可用；局域网 HTTP 访问时请用 IP Webcam/RTSP 方案。
7. **手机视频流依赖网络**：MJPEG/RTSP 受 Wi-Fi 稳定性、AP 隔离、防火墙、手机省电策略影响；`http://ip:8080/video` 是 IP Webcam 的 MJPEG 地址，不是网页地址；RTSP 编码需 OpenCV FFmpeg 支持（H.264 常见，H.265 可能失败）。
8. **Gradio 结果文件**：视频检测结果写入 `outputs/gradio/`，长期运行会累积，需定期清理；`outputs/` 不随交付 zip 提交。
9. **中文字体**：图片上的中文标签依赖系统 CJK 字体（Noto Sans CJK / 微软雅黑 / 苹方等，自动探测；也可用 `FRUIT_CJK_FONT=/path/to/font.ttf` 指定）；无中文字体时 PIL 回退字体可能显示方块，界面 HTML 仍正常。
10. **合成数据生成可复现性**：依赖 NumPy 随机数与版本；跨 NumPy 大版本不保证逐像素一致。
11. **混淆矩阵**：来自 Ultralytics 验证器（`conf=0.001`、`plots=True`），行=预测、列=真实；大量低置信度假阳性会出现在 background 列，属正常现象；如需业务阈值下的矩阵可基于 `predictions` 另行统计。
12. **`test` 集**：默认 `metrics.json` 为 val 指标；test 指标见 `reports_real2/metrics_test.json`，可用 `--split test --reports <临时目录> --output <临时目录>/metrics_test.json` 单独生成（不要把 test 图表写进 val 报告根目录，否则会覆盖 val 图表）。

---

## 14. 常见问题（FAQ）

**Q1：运行 `run_train.sh` 提示找不到数据？**
先执行 `bash run_prepare_data.sh`，或确认 `data.yaml` 中 `train/val/test` 指向 `dataset/images/{train,val,test}` 且目录非空。

**Q2：没有网络，无法下载 `yolov8n.pt`？**
仓库已带 `weights/pretrained/yolov8n.pt`；`train.py` 会优先使用它。也可 `--no-pretrained` 从 `yolov8n.yaml` 随机初始化（合成数据仍可收敛，实拍数据建议用预训练）。

**Q3：Gradio 打不开或端口被占用？**
`bash run_demo.sh --port 7861`；远程服务器可用 SSH 端口转发 `ssh -L 7860:127.0.0.1:7860 user@host` 后在本机访问 `http://127.0.0.1:7860`。不建议直接 `--share` 暴露到公网。

**Q4：手机连不上 IP Webcam？**
按第 10 节逐项排查；先用浏览器打开 `http://手机IP:8080/video` 验证网络与地址，再试 USB `adb forward`。

**Q5：想调整检测框颜色/阈值？**
配色在 `src/classes.py` 的 `MATURITY_COLORS_HEX/RGB`；界面阈值滑块在 `scripts/app.py`（默认 conf 0.25、iou 0.45）；视频抽帧率 `detect_fps=12.0`。

**Q6：评估图为什么叫 `PR_curve.png` 而不是 `BoxPR_curve.png`？**
`evaluate.py` 将 Ultralytics 的 `BoxPR_curve.png` 等统一复制/重命名为 `PR_curve.png`、`P_curve.png`、`R_curve.png`、`F1_curve.png`，便于报告引用。

---

## 15. 验收对照清单

- [x] 检测与分级一体化，9 类由 `data.yaml` 配置（`apple_unripe` … `orange_overripe`）。
- [x] CPU 小模型 YOLOv8n 训练配置、数据增强、早停、`best.pt` / `last.pt` / `results.csv` / 训练曲线。
- [x] labelImg 标注规范文档；标注检查（类别越界/坐标越界/空标注/重复框/格式/文件缺失）；分层划分；类别统计与可视化；synthetic 合成演示数据集。
- [x] 评估：mAP50、mAP50-95、每类 P/R、混淆矩阵、PR 曲线、预测可视化；`reports/metrics.json` + 图片。
- [x] Gradio 中文界面：图片、视频、浏览器摄像头、手机 IP Webcam / RTSP；按成熟度配色；中文标签+置信度；实时统计；conf/IoU 可调。
- [x] README、requirements、一键脚本（train/eval/demo/prepare/smoke）、`best.pt`、数据集与 `data.yaml`、最小测试、冒烟检查。
- [x] 沙盒真实训练、val 评估、Gradio 启动与截图；`docs/screenshots/` 与 `docs/demo_assets/`。
- [x] 演示视频脚本与素材（界面录屏片段、前后对比图、带标注视频）。
- [x] 默认数据集与权重已切换为真实全量新版（`dataset_real2`、`best_real2.pt` → `weights/best.pt`），并如实注明数据来源、CC BY 4.0 许可及「合成数据版指标仅作对照」。

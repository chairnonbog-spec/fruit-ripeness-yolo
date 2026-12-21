# 水果成熟度检测系统 · 本地部署文档

> 面向在本机执行部署的 agent / 操作者。按本文从上到下执行，每一步都给出**预期结果**，用于判断是否成功。
> 项目：基于 YOLOv8 的水果成熟度检测系统（检测 + 分级一体化，9 类：苹果 / 香蕉 / 橙子 × 未熟 / 成熟 / 过熟）。
> 技术栈：Python + PyTorch(CPU) + Ultralytics YOLOv8 + OpenCV + Gradio。

> **重要声明（必须保留并写进报告/答辩）**
> 交付包内置数据集是**程序化合成演示数据集（synthetic）**，内置 `weights/best.pt` 是在该合成数据上训练得到的。
> 文档中的 mAP、P/R 等指标**只证明训练、评估、演示全链路正确，不代表真实场景检测精度**。
> 真实使用/真实课程项目需按 `docs/annotation_guide.md` 用手机实拍 + labelImg 标注后重新训练，并替换 `weights/best.pt`（步骤见第 8 节）。

---

## 0. 部署速查

| 项目 | 实际内容 |
|---|---|
| 解压后的顶层目录 | `项目源代码/`（建议重命名为 `fruit-ripeness-yolov8` 并放在纯英文路径） |
| 模型权重 | `weights/best.pt`（约 6.0 MB，随包提供）；`weights/last.pt`；`weights/pretrained/yolov8n.pt` |
| 数据集 | `dataset/`（synthetic，600 张 / 1448 个目标；train 421、val 120、test 59） |
| 类别配置 | 根目录 `data.yaml`（9 类，`names` 顺序固定） |
| Gradio 入口 | `scripts/app.py`（由 `run_demo.sh` 调用） |
| 默认地址/端口 | `http://127.0.0.1:7860`，监听 `0.0.0.0:7860` |
| 默认演示命令 | Linux：`bash run_demo.sh`；Windows PowerShell：`.\.venv\Scripts\python.exe scripts\app.py --model weights\best.pt --host 0.0.0.0 --port 7860` |
| 一键脚本 | `run_prepare_data.sh` / `run_train.sh` / `run_eval.sh` / `run_demo.sh` / `run_smoke.sh`（均为 bash 脚本） |
| 已验证环境 | Python 3.13.5、torch 2.16.0+cpu、torchvision 0.29.2+cpu、ultralytics 8.4.106、Gradio 6.9.0、OpenCV 4.13.0；5 核 CPU / 9.8 GB 内存，无 GPU |

**Windows 特别注意**：五个 `run_*.sh` 是 bash 脚本，PowerShell 不能直接执行。Windows 10/11 有两种方式：
- 方式 A（推荐，少踩坑）：全程使用 **PowerShell + `.venv\Scripts\python.exe` 直接执行对应的 Python 脚本**（本文每节都给出 PowerShell 命令）。
- 方式 B：安装 Git for Windows，在 **Git Bash** 中执行；但 Windows 虚拟环境的 Python 在 `.venv/Scripts/python.exe`，脚本默认只探测 `.venv/bin/python`，需先 `export PYTHON="$(pwd)/.venv/Scripts/python.exe"`（详见 4.2）。WSL2 中按 Linux 方式部署则无此问题。

---

## 1. 适用环境与预装项

### 1.1 系统与硬件下限

| 项目 | Linux | Windows 10 / 11 |
|---|---|---|
| 系统 | 64 位 Linux（Ubuntu 22.04/24.04、Debian 12+ 等，已验证 Linux 6.18 x86_64） | 64 位 Windows 10（22H2）或 Windows 11 |
| Python | **3.13.x（64 位，已验证 3.13.5）**；`python3 --version` 应显示 3.13 | **Python 3.13.x（64 位，已验证 3.13.5）**；用 `py -3.13 --version` 检查 |
| CPU | x86_64，建议 ≥ 4 核（实测 5 核：20 轮训练约 9 分钟；演示单图推理约 12 ms） | 同左；ARM 未验证 |
| 内存 | 最低 8 GB（实测 9.8 GB）；4 GB 仅可尝试演示，训练可能内存不足 | 同左 |
| 磁盘 | 至少 5 GB 可用（项目解压约 95 MB，依赖与虚拟环境约 2~3 GB，运行输出另计） | 同左 |
| GPU | **不需要**。默认 CPU 版 PyTorch；本项目未在 GPU 上验证 | 不需要；不要为验收额外安装 CUDA 版 torch |

> 如果本机内存只有 4 GB：先只做演示/评估，训练请把 batch 降为 8（`--batch 8`）并关闭其他程序；不保证不 OOM。

### 1.2 需要预装的软件与检查

| 预装项 | 用途 | Linux 检查命令 | Windows PowerShell 检查命令 | 预期结果 |
|---|---|---|---|---|
| Python 3.13.x 64 位 | 运行全部脚本 | `python3 --version` 或 `python3.13 --version` | `py -3.13 --version` 或 `python --version` | 输出 `Python 3.13.x`；`python -c "import struct; print(struct.calcsize('P')*8)"` 输出 `64` |
| ffmpeg（含 libx264） | 视频检测结果转 H.264，浏览器可播放；**冒烟脚本的 H.264 检查也依赖它** | `ffmpeg -version`；`ffmpeg -hide_banner -encoders \| grep libx264` | `ffmpeg -version`；`ffmpeg -hide_banner -encoders \| Select-String libx264` | 有版本输出；编码器列表包含 `libx264` |
| 中文字体 | 检测框中文标签（如“苹果·成熟 0.89”）；界面 HTML 不依赖它 | `fc-list :lang=zh \| head` | `Get-ChildItem C:\Windows\Fonts\msyh*` | Linux 有 Noto Sans CJK / WQY 等；Windows 有 `msyh.ttc`（微软雅黑）或 `simhei.ttf` |
| 端口 7860 | Gradio 默认监听端口 | `ss -ltnp \| grep ':7860' \|\| echo "7860 free"` | `netstat -ano \| findstr :7860` | 输出 `7860 free`（Linux）或空（Windows 表示未被占用） |
| Git Bash（仅 Windows 可选） | 运行 `run_*.sh` 一键脚本 | — | `bash --version`（Git Bash 内） | 能输出版本；不装也可用 PowerShell 直接执行 Python 命令 |
| VC++ 运行库（仅 Windows 可选） | 防止 torch DLL 加载失败 | — | 通常系统已带；报 DLL 错误时安装 “VC++ 2015-2022 x64 Redistributable” | `import torch` 不报 DLL 错误 |

**安装预装项参考命令（需要管理员权限时自行加 sudo / 管理员 PowerShell）：**

Linux（Debian/Ubuntu）：

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg fonts-noto-cjk
# 如系统没有 Python 3.13，请先安装 Python 3.13 及 venv 支持（例如 deadsnakes 源或 python.org 源码包）
# Ubuntu 24.04 自带 3.12 时不要直接照搬 python3.13-venv 包名，先确认 apt 是否有该包
python3 --version
ffmpeg -version | head -1
fc-list :lang=zh | head -3
```

Windows PowerShell：

```powershell
# 安装 ffmpeg（安装后关闭并重开 PowerShell 让 PATH 生效）
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
# 若 winget 不可用：到 https://www.gyan.dev/ffmpeg/builds/ 下载 release full，解压后把 bin 目录加入 PATH
ffmpeg -version
ffmpeg -hide_banner -encoders | Select-String libx264
Get-ChildItem C:\Windows\Fonts\msyh*
```

**预期结果**：上述检查命令均返回有效版本/字体/`libx264`；端口 7860 空闲。若 ffmpeg 暂缺，演示的图片/视频检测仍可运行（会回退 mp4v，浏览器可能无法直接播放），但 `run_smoke.sh` 会因 H.264 检查失败，**验收前必须装好 ffmpeg**。

---

## 2. 获取代码与目录结构

### 2.1 从 Release 解压

从仓库 Release 下载 `final_delivery.zip`，解压到本机（建议纯英文路径，例如 Linux `~/fruit-ripeness-yolov8`，Windows `D:\fruit-ripeness-yolov8`）。

- 压缩包根目录为 `项目源代码/`。解压后进入该目录；如担心 Windows 控制台中文路径编码问题，可将目录重命名为 `fruit-ripeness-yolov8`（只改目录名，不改内部结构）。
- 下文用 `<项目目录>` 指代解压后的项目根目录（即包含 `README.md`、`data.yaml`、`run_demo.sh` 的那一层）。

```bash
# Linux 示例
unzip final_delivery.zip
mv 项目源代码 fruit-ripeness-yolov8
cd fruit-ripeness-yolov8
```

```powershell
# Windows PowerShell 示例（解压后重命名）
Expand-Archive -Path .\final_delivery.zip -DestinationPath .
Rename-Item -Path .\项目源代码 -NewName fruit-ripeness-yolov8
cd .\fruit-ripeness-yolov8
```

> 如果 Release 包外面又多包了一层目录，请进入**包含 `README.md` 和 `data.yaml` 的那一层**再执行后续命令。

### 2.2 解压后应看到的目录结构

```text
<项目目录>/                              # 压缩包内名为「项目源代码」
├── README.md                            # 完整项目说明（安装/数据/训练/评估/演示/手机摄像头/限制）
├── requirements.txt                     # 固定版本依赖（CPU 版 torch）
├── data.yaml                            # 9 类配置 + train/val/test 相对路径 + synthetic: true
├── .gitignore
├── run_prepare_data.sh                  # 一键重建合成数据集
├── run_train.sh                         # 一键训练（自动准备数据、同步 best.pt/曲线）
├── run_eval.sh                          # 一键评估 + 更新演示素材
├── run_demo.sh                          # 一键启动 Gradio
├── run_smoke.sh                         # 一键 pytest + 端到端冒烟
├── configs/
│   └── train_cpu.yaml                   # CPU 训练配置（epochs=20, imgsz=416, batch=16, patience=8 等）
├── src/                                 # 核心模块（classes/fonts/drawing/dataset_utils/inference/synthetic/utils）
├── scripts/
│   ├── app.py                           # Gradio 入口（中文界面）
│   ├── train.py / evaluate.py / predict.py
│   ├── generate_synthetic_dataset.py / split_dataset.py / check_labels.py / dataset_stats.py
│   ├── make_demo_assets.py / capture_screenshots.py / smoke_test.py
├── tests/
│   └── test_pipeline.py                 # pytest 最小回归测试
├── dataset/                             # SYNTHETIC 合成演示数据
│   ├── DATASET_CARD.md / SYNTHETIC_DATASET.txt / manifest.json / summary.json
│   ├── images/{train,val,test}/synthetic_*.jpg    # 421 / 120 / 59 张
│   └── labels/{train,val,test}/synthetic_*.txt    # 1003 / 296 / 149 个框
├── weights/
│   ├── best.pt                          # 训练好的最优权重（约 6.0 MB，演示实际使用）
│   ├── last.pt                          # 最后一轮权重
│   └── pretrained/yolov8n.pt            # COCO 预训练初始化权重（约 6.3 MB，离线重训用）
├── reports/                             # 评估报告与图表
│   ├── metrics.json                     # 真实评估指标（合成 val：mAP50=0.9948, mAP50-95=0.8956）
│   ├── metrics_test.json / test/        # test 集补充指标
│   ├── per_class_metrics.csv / label_check.json / dataset_stats.json
│   ├── results.csv / results.png / training_curves.png / training_summary.json
│   ├── confusion_matrix.png / confusion_matrix_normalized.png / confusion_matrix_conf25.png
│   ├── PR_curve.png / P_curve.png / R_curve.png / F1_curve.png
│   ├── val_batch*_labels.jpg / val_batch*_pred.jpg
│   ├── prediction_grid.jpg + predictions/*.jpg
│   └── dataset_class_distribution.png / dataset_samples.jpg
├── docs/
│   ├── DEPLOYMENT.md                    # 本文件（本地部署文档）
│   ├── annotation_guide.md              # 实拍采集 + labelImg 标注规范
│   ├── demo_video_script.md             # 演示视频录制脚本
│   ├── screenshots/                     # Gradio 截图与录屏帧
│   └── demo_assets/                     # 前后对比图、示例视频、界面录屏片段
├── examples/                            # demo_01.jpg…demo_06.jpg 与 demo_video.mp4（7 秒）
├── runs/train/fruit_yolov8n/            # Ultralytics 原始训练目录（权重/曲线/批次图）
└── outputs/                             # 运行后生成（Gradio 结果视频等；初始不存在属正常）
```

### 2.3 解压完整性快速检查

Linux：

```bash
cd <项目目录>
ls README.md data.yaml requirements.txt run_demo.sh weights/best.pt dataset/manifest.json reports/metrics.json
find dataset/images/val -name '*.jpg' | wc -l
find dataset/images/train -name '*.jpg' | wc -l
find dataset/images/test -name '*.jpg' | wc -l
```

Windows PowerShell：

```powershell
cd <项目目录>
Test-Path README.md, data.yaml, requirements.txt, weights\best.pt, dataset\manifest.json, reports\metrics.json
(Get-ChildItem dataset\images\val -Filter *.jpg).Count
(Get-ChildItem dataset\images\train -Filter *.jpg).Count
(Get-ChildItem dataset\images\test -Filter *.jpg).Count
```

**预期结果**：所有关键文件存在（`True`）；图片数量分别为 **val 120、train 421、test 59**；`weights/best.pt` 大小约 6 MB。若缺少 `weights/best.pt` 或数据集，请确认解压完整或重新下载 Release。

---

## 3. 依赖安装

> 依赖清单以根目录 `requirements.txt` 为准（固定版本）：
> `torch==2.16.0+cpu`、`torchvision==0.29.2+cpu`、`ultralytics==8.4.106`、`opencv-python==4.13.0.92`、`gradio==6.9.0`、`numpy==2.5.5`、`pillow==12.3.0`、`matplotlib==3.11.0`、`seaborn==0.13.2`、`pandas==3.0.5`、`PyYAML==6.0.3`、`pytest==9.1.1`，并带 `--extra-index-url https://download.pytorch.org/whl/cpu`。
> 正确顺序：**先建虚拟环境 → 升级 pip → 先装 CPU 版 torch + torchvision → 再装 requirements.txt**。不要先让 pip 自己解析 torch（容易拉到带 CUDA 依赖的大包或版本不匹配）。

### 3.1 Linux（bash）

```bash
cd <项目目录>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 1) 先装 CPU 版 PyTorch（务必用 --index-url 指向 PyTorch CPU 源）
pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu

# 2) 再装其余依赖（requirements.txt 里的 torch 已满足，不会重复下载）
pip install -r requirements.txt
```

**预期结果**：
- 第一步末尾出现 `Successfully installed ... torch-2.16.0+cpu ... torchvision-0.29.2+cpu ...`；
- 第二步安装其余包成功（已安装的会显示 `Requirement already satisfied`），末尾无红色 ERROR。

> 如果系统 `python3` 不是 3.13（例如 3.12），请改用 `python3.13 -m venv .venv`（确保本机装有 Python 3.13 及 venv 模块）。若 `python3 -m venv` 报缺少 ensurepip/venv，Debian/Ubuntu 安装对应版本的 `python3.x-venv` 包。

### 3.2 Windows 10/11（PowerShell）

推荐直接用虚拟环境里的 `python.exe`，**不需要激活脚本**（可避开 PowerShell 执行策略限制）：

```powershell
cd <项目目录>
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"

& $py -m pip install --upgrade pip

# 1) 先装 CPU 版 PyTorch
& $py -m pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu

# 2) 再装其余依赖
& $py -m pip install -r requirements.txt
```

> 若 `py -3.13` 不存在：用 `python -m venv .venv`（先确认 `python --version` 是 3.13.x 64 位）。
> 若想激活虚拟环境：`.\.venv\Scripts\Activate.ps1`；若提示“禁止运行脚本”，执行 `Set-ExecutionPolicy -Scope Process Bypass` 后重试，或继续使用上面的 `& $py` 写法。
> `$py` 变量只在当前 PowerShell 窗口有效，新开窗口请重新执行 `$py = ".\.venv\Scripts\python.exe"`。

**预期结果**：与 Linux 相同，torch/torchvision 安装为 `2.16.0+cpu` / `0.29.2+cpu`，其余依赖安装成功。

### 3.3 安装后验证（两种系统通用）

Linux（已激活 venv 时）：

```bash
python -c "import torch, torchvision, ultralytics, cv2, gradio, numpy, PIL; print('torch', torch.__version__); print('torchvision', torchvision.__version__); print('cuda', torch.cuda.is_available()); print('ultralytics', ultralytics.__version__); print('cv2', cv2.__version__); print('gradio', gradio.__version__)"
```

Windows PowerShell：

```powershell
& $py -c "import torch, torchvision, ultralytics, cv2, gradio, numpy, PIL; print('torch', torch.__version__); print('torchvision', torchvision.__version__); print('cuda', torch.cuda.is_available()); print('ultralytics', ultralytics.__version__); print('cv2', cv2.__version__); print('gradio', gradio.__version__)"
```

**预期结果**（CPU 部署）：

```text
torch 2.16.0+cpu
torchvision 0.29.2+cpu
cuda False
ultralytics 8.4.106
cv2 4.13.0
gradio 6.9.0
```

如果 `import torch` 报 `DLL load failed`（Windows）：安装 VC++ 2015-2022 x64 运行库后重试。若 `cuda True` 或版本带 `+cu`，见 3.4 与第 7 节。

### 3.4 依赖安装常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| `No matching distribution found for torch==2.16.0+cpu` | Python 不是 3.13 64 位（例如 32 位、3.14 或过旧 pip）；或网络访问不到 `download.pytorch.org` | 用 Python 3.13.x 64 位重建 `.venv`；`python -m pip install --upgrade pip`；确认能访问 PyTorch 源；公司代理需设置 `HTTP_PROXY/HTTPS_PROXY` 或 pip 代理 |
| 安装了很久、下载了几个 GB 的 `nvidia-*` 包 | 误装了 CUDA 版 torch（没有用 `--index-url .../whl/cpu`，或先执行了 `pip install torch` 默认源） | 按第 7 节卸载并重装 CPU 版；不要混装 CUDA 与 `+cpu` |
| `torch` 与 `torchvision` 版本不匹配 / import 报错 | 只升级了其中一个 | 两个一起按固定版本重装：`torch==2.16.0+cpu torchvision==0.29.2+cpu`，不要单独升级 |
| Python 3.13 下老版本 torch 没有 wheel，pip 尝试源码编译并失败 | 旧版 torch（如 2.0/2.1/2.3）未提供 cp313 wheel | 不要降级 Python 去迁就旧 torch；本项目固定使用支持 Python 3.13 的 `torch==2.16.0+cpu` / `torchvision==0.29.2+cpu` |
| `requirements.txt` 再装 torch 时想覆盖已有版本 | 已有版本与固定版本不一致 | 先 `pip show torch torchvision` 核对；不一致时先卸载再按 3.1/3.2 顺序重装 |
| Linux 无显示器/服务器装 `opencv-python` 失败 | 缺少 GUI 依赖 | 可将 `opencv-python==4.13.0.92` 换成 `opencv-python-headless==4.13.0.92`；Gradio 演示不需要本地窗口 |
| `labelImg` 安装失败 | 它依赖 Qt，且本项目运行不需要它（仅人工标注实拍数据时用） | 不必为部署安装；需要时单独建环境安装，见 `docs/annotation_guide.md` |

---

## 4. 启动演示

入口为 `scripts/app.py`，必须从项目根目录运行；默认模型 `weights/best.pt`，默认 `imgsz=416`、`device=cpu`、`host=0.0.0.0`、`port=7860`。启动时会自动读取 `reports/metrics.json` 在页眉页脚显示指标（存在时）。

### 4.1 Linux（bash）

```bash
cd <项目目录>
bash run_demo.sh
```

等价的手动命令（可自定义端口/模型）：

```bash
.venv/bin/python scripts/app.py --model weights/best.pt --host 0.0.0.0 --port 7860
# 自定义端口示例
.venv/bin/python scripts/app.py --model weights/best.pt --host 0.0.0.0 --port 7861
```

`run_demo.sh` 也接受追加参数，例如 `bash run_demo.sh --port 7861`（后面的 `--port` 会覆盖脚本内置的 7860）。

**预期结果**：
- 终端先输出（来自 `scripts/app.py`）：

```text
================================================================
水果成熟度智能检测系统 · Gradio 演示
  模型   : <项目目录>/weights/best.pt
  类别   : apple_unripe, apple_ripe, apple_overripe, banana_unripe, banana_ripe, banana_overripe, orange_unripe, orange_ripe, orange_overripe
  地址   : http://127.0.0.1:7860  （监听 0.0.0.0）
  提示   : 合成数据仅用于验证链路；手机 IP Webcam 地址格式 http://手机IP:8080/video
================================================================
```

- 随后出现 Gradio 的 `Running on local URL:  http://127.0.0.1:7860`（保持终端窗口不要关闭）。
- 另开终端验证：`curl -I http://127.0.0.1:7860/` 返回 `HTTP/1.1 200 OK`。
- 浏览器打开 `http://127.0.0.1:7860`。

### 4.2 Windows 10/11

**方式 A：PowerShell 直接运行（推荐）**

```powershell
cd <项目目录>
.\.venv\Scripts\python.exe scripts\app.py --model weights\best.pt --host 0.0.0.0 --port 7860
```

**方式 B：Git Bash 运行一键脚本**

Windows 虚拟环境的 Python 位于 `.venv/Scripts/python.exe`（不是 `.venv/bin/python`），而 `run_*.sh` 在没有 `.venv/bin/python` 时会使用环境变量 `PYTHON`（否则退回 `python3`）。因此在 Git Bash 中先导出：

```bash
cd /d/fruit-ripeness-yolov8        # 换成你的实际路径
export PYTHON="$(pwd)/.venv/Scripts/python.exe"
bash run_demo.sh
```

**预期结果**：与 Linux 相同的启动横幅与地址；PowerShell 验证：

```powershell
Invoke-WebRequest -Uri http://127.0.0.1:7860/ -UseBasicParsing | Select-Object StatusCode
```

返回 `StatusCode : 200`。浏览器访问 `http://127.0.0.1:7860`。

### 4.3 首屏应看到什么

打开 `http://127.0.0.1:7860` 后，首屏应显示（与 `docs/screenshots/01_gradio_home.png` 一致）：

1. **页眉**：深色渐变横幅，标题“水果成熟度智能检测系统”，副标题“YOLOv8 · 检测与分级一体化”，右侧徽章：
   - “9 类 · 3 水果 × 3 成熟度”
   - “val mAP50 0.995 · mAP50-95 0.896”（读取自随包 `reports/metrics.json`；若你重训后指标不同会显示新值）
   - “YOLOv8n · CPU 可运行”
   - “合成数据 synthetic 演示”
2. **阈值区**：两个滑块“置信度阈值 (conf)”默认 **0.25**、“IoU 阈值 (NMS)”默认 **0.45**；右侧配色图例：未熟=绿色框 `#16A34A`、成熟=琥珀色框 `#F59E0B`、过熟=红色框 `#DC2626`。
3. **三个标签页**：“图片检测”、“视频检测”、“摄像头 / 手机视频流”。
4. **图片检测页**：左侧“上传图片（JPG / PNG）”与“开始检测 / 清空”按钮、示例图片；右侧“检测结果”、统计卡片占位、9 类数量统计表与检测明细表。
5. **页脚**：模型 `best.pt`（YOLOv8n，416px，CPU）、验证集真实指标（mAP50 0.9948 / mAP50-95 0.8956 / P 0.9856 / R 0.9788）以及“合成数据指标仅用于证明链路正确，不代表真实场景检测精度”的声明。

**预期结果**：页面无红色报错弹窗；浏览器标签页标题为“水果成熟度智能检测系统”。

### 4.4 停止服务

在运行 Gradio 的终端按 `Ctrl+C`。若端口被残留进程占用，见第 7 节。

---

## 5. 训练 / 评估 / 冒烟 / 重建数据

> 四个操作都会读写项目目录内文件：**训练会覆盖 `weights/best.pt`、`weights/last.pt`、`reports/training_summary.json` 等；评估会覆盖 `reports/metrics.json` 与图表；重建数据会覆盖 `dataset/` 与 `reports/label_check.json`、`reports/dataset_*`。** 如需保留随包结果，请先备份 `weights/`、`reports/`、`dataset/`。

### 5.1 训练

**Linux（bash）**

```bash
cd <项目目录>
bash run_train.sh
# 等价于默认配置 configs/train_cpu.yaml：epochs=20, imgsz=416, batch=16, device=cpu, patience=8
# 可覆盖参数：
bash run_train.sh --epochs 20 --imgsz 416 --batch 16 --device cpu --patience 8
```

**Windows PowerShell**

```powershell
cd <项目目录>
.\.venv\Scripts\python.exe scripts\train.py --epochs 20 --imgsz 416 --batch 16 --device cpu --patience 8
```

> Windows 首次若数据集缺失，`train.py` 会提示先准备数据；请先执行 5.4 的 PowerShell 数据重建命令（随包已带数据，正常不需要）。

**预期结果**：
- 开头打印 `[信息] 数据集: .../data.yaml  train=421 张  val=120 张  nc=9` 与“当前为程序化合成演示数据集（synthetic）”提示；
- 每个 epoch 有 `27/27` 迭代进度条与验证行（`all 120 296 ...`）；
- 5 核 CPU / 9.8 GB 内存实测：20 轮训练约 **538 秒（约 9 分钟）**，总耗时约 549 秒；机器更慢时 10~20 分钟属正常；
- 结束打印：

```text
训练完成
  运行目录   : <项目目录>/runs/train/fruit_yolov8n
  完成轮数   : 20 / 20（早停: False）
  训练耗时   : 538.3s（results.csv 记录） / 总耗时 549.1s
  最后一轮验证: mAP50=0.99471  mAP50-95=0.89603  P=0.98555  R=0.97876
  CSV 最优轮  : epoch 19  mAP50=0.99471  mAP50-95=0.89603  P=0.98555  R=0.97876
  权重       : <项目目录>/weights/best.pt / <项目目录>/weights/last.pt
```

> 上述数值为沙盒 5 核 CPU 实测参考；不同 CPU/线程数、是否早停会导致耗时和末位小数略有差异，正常应在同一量级（mAP50≈0.99、mAP50-95≈0.89）。

- 产物：`weights/best.pt`、`weights/last.pt`、`reports/results.csv`、`reports/results.png`、`reports/training_curves.png`、`reports/training_summary.json`；原始日志/批次图在 `runs/train/fruit_yolov8n/`。

### 5.2 评估

**Linux（bash）**

```bash
cd <项目目录>
bash run_eval.sh
# 仅评估不更新演示素材时：
.venv/bin/python scripts/evaluate.py --model weights/best.pt --data data.yaml --split val
```

**Windows PowerShell**

```powershell
cd <项目目录>
.\.venv\Scripts\python.exe scripts\evaluate.py --model weights\best.pt --data data.yaml --split val
# 可选：更新示例图片/视频/前后对比（需要 scripts\make_demo_assets.py）
.\.venv\Scripts\python.exe scripts\make_demo_assets.py
```

**预期结果**（使用随包 `weights/best.pt`，val 120 张 / 296 个目标，合成数据）：
- Ultralytics 输出验证表，最后一行应为：

```text
all        120        296      0.986      0.979      0.995      0.896
```

- 脚本汇总输出：

```text
评估完成（split=val，耗时 约 6s）
  总体: mAP50=0.9948  mAP50-95=0.8956  P=0.9856  R=0.9788  F1=0.9822
```

每类参考值（P / R / AP50 / AP50-95）：

| 类别 | P | R | AP50 | AP50-95 |
|---|---:|---:|---:|---:|
| apple_unripe | 1.0000 | 0.8323 | 0.9939 | 0.9169 |
| apple_ripe | 0.9918 | 1.0000 | 0.9950 | 0.9499 |
| apple_overripe | 0.9925 | 1.0000 | 0.9950 | 0.9136 |
| banana_unripe | 0.9934 | 1.0000 | 0.9950 | 0.8679 |
| banana_ripe | 1.0000 | 0.9773 | 0.9950 | 0.8902 |
| banana_overripe | 0.9954 | 1.0000 | 0.9950 | 0.8603 |
| orange_unripe | 0.9028 | 1.0000 | 0.9940 | 0.8928 |
| orange_ripe | 0.9966 | 1.0000 | 0.9950 | 0.8873 |
| orange_overripe | 0.9974 | 1.0000 | 0.9950 | 0.8816 |

- 产物已更新：`reports/metrics.json`（`dataset.synthetic=true`、`overall`、`per_class`、`confusion_matrix`、`confusion_matrix_operating_point`、`training`）、`reports/per_class_metrics.csv`、`reports/confusion_matrix*.png`、`reports/PR_curve.png`、`reports/prediction_grid.jpg`、`reports/predictions/*.jpg` 等。
- 运行 `bash run_eval.sh` 时还会执行 `scripts/make_demo_assets.py`，更新 `examples/`、`docs/demo_assets/`（可能重新生成 `gradio_walkthrough.mp4`，多花约 10 秒）；失败只打印警告，不影响 `metrics.json`。
- 可选 test 集评估（不要覆盖 val 图表）：

```bash
# Linux
.venv/bin/python scripts/evaluate.py --model weights/best.pt --data data.yaml --split test --reports reports/test --output reports/metrics_test.json
```

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe scripts\evaluate.py --model weights\best.pt --data data.yaml --split test --reports reports\test --output reports\metrics_test.json
```

预期 test 总体约 mAP50=0.9925、mAP50-95=0.9033、P=0.9744、R=0.9924。

### 5.3 冒烟（pytest + 端到端）

**Linux（bash）**

```bash
cd <项目目录>
bash run_smoke.sh
```

**Windows PowerShell**

```powershell
cd <项目目录>
.\.venv\Scripts\python.exe -m pytest -q tests\test_pipeline.py
.\.venv\Scripts\python.exe scripts\smoke_test.py
```

**预期结果**：
- pytest：`6 passed`（约 4 秒；测试包含：data.yaml 9 类、标注检查 7 类问题、合成图合法性、绘制统计、模型推理、metrics.json 完整性）；
- `smoke_test.py` 输出 8 项全部 `[PASS]`：

```text
[PASS] 关键交付文件齐全（缺失: 无）
[PASS] data.yaml 类别为 9 类且顺序正确: 9 类
[PASS] 标注检查通过: 600 张 / 1448 个框 / 0 错误
[PASS] metrics.json 完整: mAP50=0.9948, mAP50-95=0.8956, synthetic=True
[PASS] 加载模型成功: best.pt，类别数 9
[PASS] 图片推理成功: synthetic_0002.jpg 检出 4 个目标，统计={'unripe': 1, 'ripe': 2, 'overripe': 1}
[PASS] 视频检测成功: 14 帧, 耗时 约 0.6s, H.264=True, 末帧目标 2 个
[PASS] 视频流（本地模拟 IP Webcam MJPEG）检测成功: 收到 3 帧，首帧目标 2 个
冒烟检查结果: 8/8 通过
```

> 若“视频检测成功”一项 `H.264=False`：说明 ffmpeg 未安装/不在 PATH/无 libx264，见第 7 节。`smoke_test.py` 会自行启动本机随机端口 MJPEG 服务（127.0.0.1），不依赖真实手机；Windows 防火墙若弹窗请允许 Python 访问专用网络（或仅本机回环通常不弹）。

### 5.4 重建合成数据集

**Linux（bash）**

```bash
cd <项目目录>
bash run_prepare_data.sh --force
```

**Windows PowerShell（逐条等价命令）**

```powershell
cd <项目目录>
$py = ".\.venv\Scripts\python.exe"
& $py scripts\generate_synthetic_dataset.py --num-images 600 --seed 42
& $py scripts\split_dataset.py --source dataset\source --output dataset --train 0.7 --val 0.2 --test 0.1 --seed 42 --remove-source
& $py scripts\check_labels.py --dataset dataset --data data.yaml --json-out reports\label_check.json
& $py scripts\dataset_stats.py --dataset dataset --data data.yaml --reports reports
```

（也可在 Git Bash 中 `export PYTHON="$(pwd)/.venv/Scripts/python.exe"` 后执行 `bash run_prepare_data.sh --force`。）

**预期结果**（实测生成约 86 秒，总流程约 1.5~2 分钟）：
- 生成 600 张 640×480 合成图、1448 个框；类别分布基本均衡（各类 160~161 个）；
- 划分：`train: 421 张 / 1003 个目标`、`val: 120 张 / 296 个目标`、`test: 59 张 / 149 个目标`；
- 标注检查：`检查图片: 600 标注文件: 600 目标框: 1448`、`问题总数: 0（错误 0，警告 0）`、`结论: 通过（未发现错误）`；
- 统计输出：`数据集统计（SYNTHETIC 合成数据）`，生成 `reports/dataset_stats.json`、`reports/dataset_class_distribution.png`、`reports/dataset_samples.jpg`；
- 结束：`数据集准备完成：dataset/ 与 data.yaml；报告位于 reports/。`
- 注意：`--force` 会删除并重写 `dataset/images|labels/{train,val,test}` 与 `dataset/source`（划分后删除源目录），保留 `dataset/DATASET_CARD.md` 等；重建后若要恢复随包模型指标，需要重新训练/评估（或从备份恢复 `weights/`、`reports/`）。

---

## 6. 验收自检清单

逐条操作并勾选。以下数量/颜色基于随包 `weights/best.pt` 与 `examples/` 素材；若已重训或换数据，以新模型实际输出为准。

### 6.1 环境与启动

- [ ] `python --version`（或 `py -3.13 --version`）为 3.13.x 64 位；`.venv` 创建成功。
- [ ] `torch.__version__ == 2.16.0+cpu`、`torchvision.__version__ == 0.29.2+cpu`、`torch.cuda.is_available() == False`（CPU 部署）。
- [ ] `ultralytics 8.4.106`、`gradio 6.9.0`、`cv2 4.13.0` 可正常 import。
- [ ] `ffmpeg -version` 正常，且 `libx264` 存在；`fc-list :lang=zh` 或 Windows 字体存在（中文字体可用）。
- [ ] 端口 7860 空闲；`bash run_demo.sh`（或 PowerShell 直接运行 `scripts\app.py`）启动无异常。
- [ ] 终端出现启动横幅（模型路径、9 类、`http://127.0.0.1:7860`）；`curl -I` / `Invoke-WebRequest` 返回 200。
- [ ] 浏览器首屏显示标题“水果成熟度智能检测系统”、徽章“9 类 · 3 水果 × 3 成熟度”“YOLOv8n · CPU 可运行”“合成数据 synthetic 演示”、两个阈值滑块（0.25 / 0.45）、三色图例、三个标签页；页脚显示 val mAP50 0.9948 / mAP50-95 0.8956 与合成数据声明。

### 6.2 图片检测

- [ ] 进入“图片检测”，上传 `examples/demo_01.jpg`（或点击下方示例图片），点击“开始检测”，右侧出现检测结果图，无红色报错。
- [ ] 结果图中共 **4 个框**，中文标签与置信度可读：香蕉·未熟（约 0.97）、香蕉·成熟（约 0.89）、苹果·成熟（约 0.89）、橙子·过熟（约 0.96）（顺序按置信度排序可能略有差异）。
- [ ] 统计卡片显示：检测总数 **4**、未熟 **1**、成熟 **2**、过熟 **1**；9 类数量表中 `apple_ripe=1`、`banana_unripe=1`、`banana_ripe=1`、`orange_overripe=1`，其余为 0；检测明细表 4 行。
- [ ] 框颜色符合成熟度：未熟=绿色 `#16A34A`，成熟=琥珀色 `#F59E0B`，过熟=红色 `#DC2626`；与顶部图例一致。
- [ ] 阈值可调：把置信度调到 0.9 再点“开始检测”，检测框/统计减少（低置信度目标被过滤）；调回 0.25 后恢复；拖动 IoU 滑块后重新检测结果有变化。
- [ ] 点击“清空”后输入/结果/统计/明细恢复初始状态；切换示例图片再检测仍正常。

### 6.3 视频文件检测

- [ ] 切到“视频检测”，输入框已预置 `examples/demo_video.mp4`（7.0 秒、84 帧、640×480、H.264）；若为空可手动上传该文件。
- [ ] 点击“开始视频检测”，进度条推进，最终右侧出现可播放的检测结果视频（无黑屏/无法播放）；下方出现“处理完成：共 84 帧，时长 7.0 秒，检测耗时 … 秒，检测抽帧 12.0 FPS（步长 1），H.264 编码：是”。
- [ ] 播放结果视频：画面带彩色检测框、中文标签、左上角实时统计面板；视频保持 7 秒时长。
- [ ] 下方“末帧各类数量统计”显示 4 个目标：未熟 1、成熟 2、过熟 1（与视频最后画面 `demo_01` 的 4 个水果一致：苹果·成熟、香蕉·未熟、香蕉·成熟、橙子·过熟）。
- [ ] 点击“清空”后视频输出与统计重置；重新上传视频检测仍正常。

### 6.4 视频流（IP Webcam / RTSP / 摄像头）

- [ ] 切到“摄像头 / 手机视频流” → “手机 IP Webcam / RTSP”，展开“手机当摄像头：操作步骤”可看到完整中文步骤。
- [ ] **手机 IP Webcam（Android）**：手机与电脑同一 Wi-Fi，IP Webcam 点击 Start server，地址框填 `http://<手机IP>:8080/video`，点击“开始拉流检测”；状态变为“实时检测中 · 第 N 帧 · 来源 …”，右侧实时显示带框画面、统计卡片与 9 类数量表（把手机对准水果/屏幕上的示例图时数量随之变化）；点击“停止拉流”后状态显示“已请求停止拉流。”。
- [ ] **RTSP（iPhone/网络摄像头，可选）**：填入 `rtsp://user:pass@IP:554/stream1` 可连接并实时检测（依赖摄像头 H.264 编码与局域网可达）。
- [ ] **本地摄像头（服务器端，可选）**：地址框填 `0`（或 `1`）点击开始拉流，可打开运行 Gradio 的这台机器的摄像头并实时检测。
- [ ] **浏览器摄像头（本地）**：切到“浏览器摄像头（本地）”，点击摄像机图标并允许权限（Chrome 按钮可能显示英文 “Click to Access Webcam”），再点击画面下方“录制”按钮；右侧出现实时检测画面与统计（虚拟/无水果画面为 0 个属正常）。在 `localhost` 或 HTTPS 下可用；通过局域网 HTTP 访问时浏览器可能禁止摄像头，此时改用 IP Webcam/RTSP。
- [ ] 无真实手机时的替代验证：`python scripts/smoke_test.py` 的“视频流（本地模拟 IP Webcam MJPEG）”一项 PASS，证明拉流/解码/检测/统计链路正常。

### 6.5 报告与工程交付

- [ ] `reports/metrics.json` 存在，`dataset.synthetic == true`，`overall.mAP50≈0.9948`、`overall.mAP50_95≈0.8956`，`per_class` 9 类齐全，`confusion_matrix.matrix` 为 10×10。
- [ ] `reports/confusion_matrix_conf25.png`、`PR_curve.png`、`prediction_grid.jpg`、`per_class_metrics.csv` 存在且可打开。
- [ ] `bash run_smoke.sh`（或 PowerShell 两条命令）：`6 passed` + 冒烟 `8/8 通过`。
- [ ] 已明确告知使用者/写入报告：内置数据为合成数据，指标不代表真实场景；真实使用需实拍重训并替换 `weights/best.pt`。
- [ ] （可选）`docs/annotation_guide.md` 可打开，包含类别表、框选规则、边界情况；`docs/demo_video_script.md` 与 `docs/screenshots/` 完整。

---

## 7. 常见报错与处理

### 7.1 端口 7860 被占用

**现象**：启动时报 `OSError: Cannot find empty port in range: 7860-7860` / `Address already in use`，或浏览器打不开而终端退出。

**处理**：

Linux：

```bash
ss -ltnp | grep ':7860' || lsof -i :7860
# 结束占用进程（PID 换成实际值），或直接换端口：
bash run_demo.sh --port 7861
# 或：.venv/bin/python scripts/app.py --model weights/best.pt --host 0.0.0.0 --port 7861
```

Windows PowerShell：

```powershell
netstat -ano | findstr :7860
# 若有输出，最后一列为 PID；结束它（确认不是别的业务进程再操作）：
taskkill /PID <PID> /F
# 或换端口：
.\.venv\Scripts\python.exe scripts\app.py --model weights\best.pt --host 0.0.0.0 --port 7861
```

**预期结果**：启动横幅中的地址端口与新端口一致；`curl -I http://127.0.0.1:<新端口>/` 返回 200。

### 7.2 ffmpeg 缺失 / 视频无法在浏览器播放 / 冒烟 H.264 失败

**现象**：视频检测日志出现 `H.264 编码：否（mp4v）`；Gradio 结果视频黑屏或无法播放；`smoke_test.py` 报 `[FAIL] 视频检测成功: ... H.264=False`。

**原因**：系统没有 `ffmpeg`，或不在 PATH，或无 libx264 编码器；`src/inference.py` 的 `transcode_h264()` 会回退 OpenCV `mp4v`。

**处理**：

Linux：`sudo apt-get update && sudo apt-get install -y ffmpeg`；检查 `ffmpeg -hide_banner -encoders | grep libx264`。
Windows：`winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements`（或下载 gyan.dev release full，把 `bin` 加入 PATH），**重开终端**；检查 `ffmpeg -hide_banner -encoders | Select-String libx264`。
安装后重启 Gradio 服务，重新检测视频。**预期结果**：结果信息显示 `H.264 编码：是`，冒烟该项 PASS。

### 7.3 中文字体缺失（检测框中文变方块/乱码）

**现象**：界面 HTML 中文正常，但结果图/视频上的标签显示方框、问号或英文回退；终端可能有 PIL 字体告警。

**原因**：`src/fonts.py` 依次查找：环境变量 `FRUIT_CJK_FONT` → 项目 `assets/fonts/` 或 `fonts/` → 系统字体（Linux Noto Sans CJK / WQY，Windows `msyh.ttc` / `simhei.ttf`，macOS PingFang）。都没有时回退默认字体。

**处理**：
- Linux：`sudo apt-get install -y fonts-noto-cjk`（或 `fonts-wqy-zenhei`）；`fc-list :lang=zh | head` 确认。
- Windows：确认 `C:\Windows\Fonts\msyh.ttc` 存在；若为精简系统，安装 Noto Sans SC 或微软雅黑。
- 也可显式指定字体路径后重启服务：

```bash
# Linux bash
export FRUIT_CJK_FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
bash run_demo.sh
```

```powershell
# Windows PowerShell
$env:FRUIT_CJK_FONT = "C:\Windows\Fonts\msyh.ttc"
.\.venv\Scripts\python.exe scripts\app.py --model weights\best.pt --host 0.0.0.0 --port 7860
```

> 也可把任意 `.ttf/.otf/.ttc` 中文字体复制到 `<项目目录>/assets/fonts/`（目录不存在就新建），程序会自动优先使用。
**预期结果**：检测框标签恢复显示“苹果·成熟 0.89”等中文；视频叠加文字同样正常。

### 7.4 CUDA 版 torch 误装

**现象**：`torch.__version__` 显示 `2.16.0+cu...` 或 `cuda True`；`pip list` 出现大量 `nvidia-*` 包；安装耗时长/占数 GB；或 Windows 下 `import torch` 报 CUDA/DLL 错误；`torch` 与 `torchvision` 版本不匹配。

**处理**（本项目验收用 CPU 版即可）：

```bash
# Linux（venv 内）
pip uninstall -y torch torchvision torchaudio
pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

```powershell
# Windows PowerShell
& $py -m pip uninstall -y torch torchvision torchaudio
& $py -m pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
& $py -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

**预期结果**：输出 `2.16.0+cpu 0.29.2+cpu False`；`pip list` 不再有 `nvidia-*` 依赖。若确实要用 GPU：需按显卡驱动安装匹配 CUDA 版 torch/torchvision，并忽略 requirements 中 `+cpu` 固定项，同时用 `--device 0`；本项目未在 GPU 上验证，不建议验收时改用 GPU。

### 7.5 Gradio 无法外部访问（本机可开，局域网/其他机器打不开）

**原因与处理**：
1. 确认服务监听地址：`scripts/app.py` 默认 `--host 0.0.0.0`；`run_demo.sh` 已传 `--host 0.0.0.0`。若手动运行改成了 `127.0.0.1`，外部无法访问，去掉 `--host 127.0.0.1`。
2. 防火墙放行 TCP 7860：
   - Windows 管理员 PowerShell：`New-NetFirewallRule -DisplayName "Fruit Gradio 7860" -Direction Inbound -Protocol TCP -LocalPort 7860 -Action Allow`
   - Linux：`sudo ufw allow 7860/tcp`（或对应 firewalld 规则）；云服务器还需在安全组放行 7860。
3. 访问 `http://<服务器局域网IP>:7860`（不是 `127.0.0.1`）；先在本机 `curl -I http://127.0.0.1:7860/` 确认服务正常，再从另一台机器 `curl -I http://<IP>:7860/`。
4. 无法开放端口时用 SSH 隧道：`ssh -L 7860:127.0.0.1:7860 user@host`，本机访问 `http://127.0.0.1:7860`。
5. 浏览器摄像头（`getUserMedia`）在非 `localhost` 的 HTTP 页面会被浏览器禁用；远程访问时请用“手机 IP Webcam / RTSP”（由服务端拉流，不受此限制）或给站点配置 HTTPS。
6. 不建议随意加 `--share`（会生成公网 Gradio 链接，需要外网且暴露界面）。

**预期结果**：外部机器浏览器可打开首屏；`http://<IP>:7860` 返回 200。

### 7.6 摄像头权限 / 视频流连不上

**浏览器摄像头**：
- 仅 `http://localhost:7860` / `http://127.0.0.1:7860` 或 HTTPS 页面可调用摄像头；通过局域网 IP 的 HTTP 页面浏览器会拒绝授权。
- Chrome 地址栏左侧站点设置 → 摄像头 → 允许；授权后先点摄像机图标（可能显示 “Click to Access Webcam”），**再点击画面下方的“录制”按钮**才会开始推送实时帧（Gradio 6 的行为；只点授权不点“录制”不会触发检测）。
- 若之前点了“拒绝”，需在站点设置里重置权限或换无痕窗口重试。
- Windows 还需在“设置 → 隐私和安全性 → 相机”中允许桌面应用访问相机。

**IP Webcam / RTSP**：
- 手机与电脑必须在同一 Wi-Fi；手机 IP Webcam 点 **Start server**；地址必须是 **`http://<手机IP>:8080/video`**（带 `/video`，是 MJPEG 流地址，不是网页地址）。
- 先在本机浏览器打开 `http://<手机IP>:8080/video` 测试；打不开则检查 AP 隔离、手机锁屏/省电、电脑防火墙、IP 是否变化。
- USB 方式：`adb forward tcp:8080 tcp:8080`，地址填 `http://127.0.0.1:8080/video`。
- RTSP：确认地址、账号密码、端口 554 可达；程序优先 TCP 并 8 秒超时；H.265 编码的 RTSP 可能无法被 OpenCV 解码，请在摄像头/App 设置为 H.264。
- 服务器本地摄像头编号 `0` 打不开：确认服务器有摄像头且驱动正常（Linux v4l2 / Windows 相机隐私设置）；可尝试 `1`、`2`；无摄像头时改用 IP Webcam。
- 无手机/摄像头时，以 `python scripts/smoke_test.py` 的本地模拟 MJPEG 项（PASS）证明拉流链路；界面中的“手机当摄像头”折叠面板也列出了步骤。

### 7.7 其他常见问题

| 报错/现象 | 处理 |
|---|---|
| `[错误] 未找到 weights/best.pt` / `找不到训练好的模型权重` | 确认从 `<项目目录>` 根目录运行，且 `weights/best.pt` 存在（约 6 MB）；解压不完整请重新解压/下载 |
| `bash: command not found` 或 PowerShell 报 `run_demo.sh 不是可执行程序` | Windows PowerShell 不能直接跑 `.sh`；用第 4.2 的 PowerShell 直接命令，或 Git Bash 并设置 `PYTHON` |
| `No module named 'torch'/'gradio'/'ultralytics'` | 没有用 venv 的 Python；Linux 先 `source .venv/bin/activate`，Windows 用 `.\.venv\Scripts\python.exe` |
| `ModuleNotFoundError: No module named 'src'` | 请从项目根目录运行 `scripts/...`（脚本会自动把项目根加入 `sys.path`，但仍建议 `cd <项目目录>`） |
| 数据集为空/找不到 `dataset/images/train` | 先运行 `bash run_prepare_data.sh --force`（或 5.4 PowerShell 四条命令）；不要只解压部分文件 |
| 训练内存不足 `Killed` / `MemoryError` | 关闭其他程序；降低 batch：`--batch 8`（或 4）；不要同时运行 Gradio 视频检测 |
| 训练报 `找不到 data.yaml` 或路径错误 | 从项目根目录运行；确认 `data.yaml` 存在且没有把 `dataset/` 改名/移走 |
| Gradio 启动报端口/网络错误 | 见 7.1；或 `--host 127.0.0.1` 仅本机使用 |
| `outputs/gradio/` 越来越大 | 结果视频累积；定期删除 `outputs/gradio/` 下旧文件（不影响模型/数据） |
| 图片标签是英文/没有置信度 | 检查是否使用了随包 `scripts/app.py`；正常标签格式为“苹果·成熟 0.89” |
| `torch` import 报 `DLL load failed`（Windows） | 安装 VC++ 2015-2022 x64 Redistributable；确认 64 位 Python 与 64 位 wheel；不要混用 32 位 Python |

---

## 8. 合成数据声明与真实场景替换

### 8.1 必须明确标注的事实

- 内置 `dataset/` 是 **SYNTHETIC 程序化合成演示数据集**：`data.yaml` 中 `synthetic: true`，`dataset/SYNTHETIC_DATASET.txt`、`dataset/DATASET_CARD.md`、`dataset/manifest.json` 均标注 synthetic；图片名为 `synthetic_*.jpg`。
- 内置 `weights/best.pt` 是在这 600 张合成图上训练 20 轮得到；随包 `reports/metrics.json`（val mAP50 **0.9948**、mAP50-95 **0.8956**、P **0.9856**、R **0.9788**）仅证明训练/评估/演示链路正确，**不代表真实场景检测精度**。
- 验收、报告、答辩中必须如实区分“合成数据链路验证指标”与“实拍数据指标”，不得把合成指标当作真实场景精度。

### 8.2 真实使用：实拍重训并替换 best.pt

1. **采集与标注**：按 `docs/annotation_guide.md` 用手机/相机拍摄真实水果，覆盖 9 类（`apple_unripe`…`orange_overripe`）及多光照/背景/角度；用 labelImg 导出 YOLO 格式到 `data_raw/images/` 与 `data_raw/labels/`。
2. **备份与替换数据集**：
   ```bash
   # 建议先备份合成数据与随包权重/报告
   mv dataset dataset_synthetic_backup
   cp -a weights weights_synthetic_backup
   cp -a reports reports_synthetic_backup
   python scripts/split_dataset.py --source data_raw --output dataset --train 0.7 --val 0.2 --test 0.1 --seed 42
   python scripts/check_labels.py --dataset dataset --data data.yaml --json-out reports/label_check.json
   python scripts/dataset_stats.py --dataset dataset --data data.yaml --reports reports
   ```
   > `split_dataset.py` 对无 `summary.json` 的自定义数据默认 `synthetic=false`，会清理旧的 `SYNTHETIC_DATASET.txt`；同时请把 `data.yaml` 的 `synthetic: true` 改为 `false`（类别不变则 `names` 不要改）。
3. **重训**：`bash run_train.sh --epochs 50 --batch 16 --imgsz 416 --device cpu`（实拍数据可适当增加轮数并保留早停）。训练完成后 `scripts/train.py` 会自动把最优权重复制到 `weights/best.pt` 并更新 `reports/training_summary.json`、`results.csv`、训练曲线。
4. **评估**：`bash run_eval.sh`（或 PowerShell 运行 `scripts\evaluate.py`），生成新的 `reports/metrics.json`（`dataset.synthetic=false`）与图表；确认 `per_class`、混淆矩阵合理。
5. **替换 best.pt 的确认**：
   - 若使用本项目 `train.py`，`weights/best.pt` 已被自动替换（可核对修改时间与 `reports/training_summary.json` 的 `artifacts.best`）。
   - 若用其他方式训练，请手动把新权重复制为 `<项目目录>/weights/best.pt`（并建议保留备份）。
6. **重新验证**：`bash run_smoke.sh`（注意 `test_trained_model_inference_if_available` 与 `smoke_test` 会加载新权重；`metrics.json` 需与新权重对应），再 `bash run_demo.sh` 用真实水果图片/视频/手机流复测；更新演示素材 `python scripts/make_demo_assets.py` 与截图（如需）。
7. **更新文档与报告**：把 README/报告中的指标替换为新实拍评估结果，并移除或更新“合成数据”相关声明；不要保留旧合成指标误导读者。

---

## 9. 部署完成回报模板（给执行部署的 agent）

```text
部署机器：<Linux/Windows 版本>，CPU <核数>，内存 <GB>，GPU <无/型号>
Python：<版本>（64 位）
依赖：torch <版本>，torchvision <版本>，ultralytics <版本>，gradio <版本>，ffmpeg <有/无，libx264 有/无>
项目目录：<绝对路径>
weights/best.pt：存在，<字节数> 字节
演示服务：<命令>，http://127.0.0.1:7860（HTTP 200）
首屏检查：通过 / 失败（说明）
图片检测：demo_01.jpg -> 4 个目标（未熟 1 / 成熟 2 / 过熟 1），颜色/中文标签/统计：通过 / 失败
视频检测：84 帧 / 7.0 秒 / H.264=是，末帧统计 4 个：通过 / 失败
视频流：IP Webcam/摄像头 <测试方式>，结果：通过 / 失败（无设备时注明 smoke 模拟流结果）
冒烟：pytest <6 passed?>；smoke_test <8/8?> 
声明：已确认内置数据为 synthetic，指标不代表真实场景精度
```

# 项目演示视频录制脚本（2~3 分钟）

> 用途：供视频线剪辑「项目演示视频」使用。本文包含分镜、旁白逐字稿、操作步骤、素材对应与录制规范；配套素材在 `docs/demo_assets/` 与 `docs/screenshots/`，另同步到 `/workspace/项目演示视频/素材/`。
> 建议成片时长：**2 分 30 秒 ~ 2 分 50 秒**；分辨率 1920×1080，30fps，H.264 MP4。

---

## 0. 一句话主题

**用 YOLOv8 把「水果定位」和「成熟度分级」合并成一个 9 类检测任务，从合成数据集、训练评估到 Gradio 实时演示全链路跑通。**

> 口播必须如实说明：当前指标来自**程序化合成演示数据集（synthetic）**，用于验证工程链路，不代表真实场景精度；真实场景需按标注规范换实拍数据重训。

---

## 1. 成片结构与时间轴

| 镜号 | 时间 | 时长 | 画面/素材 | 操作或转场 | 旁白（逐字稿） | 字幕要点 |
|---|---|---:|---|---|---|---|
| 01 | 0:00–0:14 | 14s | 片头标题卡（深蓝渐变 + 水果检测结果图缓慢推近） | 淡入；可叠 `docs/demo_assets/before_after_01.jpg` 右侧检测图 | “大家好，这是我们完成的《基于 YOLOv8 的水果成熟度检测系统》。它把水果定位和成熟度分级合并成一个检测任务，一次推理就能知道：是什么水果、熟到什么程度、在哪里。” | 基于 YOLOv8 的水果成熟度检测系统；检测 + 分级一体化 |
| 02 | 0:14–0:32 | 18s | `reports/dataset_samples.jpg` 缓慢平移；切 `reports/dataset_class_distribution.png` | 展示 9 类样例与类别分布，可加局部放大框 | “系统定义了 9 个类别：苹果、香蕉、橙子，各分未熟、成熟、过熟。类别统一写在 data.yaml 里。未熟用绿色，成熟用琥珀色，过熟用红色——这既是合成数据的颜色特征，也是界面上检测框的配色规则。” | 9 类 = 3 水果 × 3 成熟度；绿色=未熟 / 琥珀=成熟 / 红色=过熟 |
| 03 | 0:32–0:48 | 16s | `docs/annotation_guide.md` 关键页截图 + `reports/dataset_samples.jpg` 局部；可选 labelImg 界面（如现场录屏） | 字幕滚动展示：类别表、框选规则、边界情况 | “数据集工具链也一并做了：采集与 labelImg 标注规范、标注检查、分层划分、类别统计。检查脚本会自动抓类别越界、坐标越界、空标注、重复框等问题。需要说明的是，仓库自带的是程序化合成演示数据，用来跑通全链路；换成实拍数据时，按规范标注、重新划分再训练即可。” | labelImg 规范；标注检查 4 类问题；自带 synthetic 演示数据 |
| 04 | 0:48–1:08 | 20s | `reports/training_curves.png`（或 `results.png`）；切 `reports/results.csv` 局部；切 `reports/confusion_matrix.png`、`reports/PR_curve.png` | 曲线从左到右推进；高亮 mAP 列 | “训练使用 YOLOv8n 小模型，纯 CPU 就能跑。数据增强开了 mosaic、mixup、HSV、翻转、旋转、平移缩放和随机擦除，并配置了早停。这次在合成数据上训练了 20 轮，用时约 9 分钟（538 秒），验证集 mAP50 达到 0.9948（99.48%），mAP50-95 达到 0.8956（89.56%）。” | YOLOv8n · CPU；Mosaic / Mixup / HSV / 翻转 / 旋转；mAP50=0.9948（99.48%），mAP50-95=0.8956（89.56%） |
| 05 | 1:08–1:26 | 18s | `reports/per_class_metrics.csv` 或 `metrics.json` 指标表（动画高亮每类 P/R）；`reports/confusion_matrix_conf25.png`（业务阈值可读版，可叠标准 `confusion_matrix.png`） | 叠加每类 P/R 小表格（见第 4 节） | “评估脚本输出完整的 metrics.json：总体 mAP、每一类的精确率、召回率和 AP，还有混淆矩阵、PR 曲线和预测可视化。这里再次强调：这些数字来自合成数据，只能证明训练、评估、导出这一套链路是通的，不能代表真实场景精度。” | 每类 P/R + 混淆矩阵 + PR 曲线；合成数据指标≠真实精度 |
| 06 | 1:26–1:58 | 32s | `docs/demo_assets/gradio_walkthrough.mp4` 中「首页 → 上传 → 图片检测结果」片段；或现场录屏 | 界面全屏；鼠标移动到置信度/IoU 滑块；点击「开始检测」；结果出现后停留 3 秒 | “下面是现场演示。打开 Gradio 界面，默认置信度 0.25、IoU 0.45，两个阈值都可以随时调整。在图片检测页上传一张水果图片，点击开始检测。右边马上给出按成熟度着色的检测框，中文标签带置信度；下方统计卡片显示总数、未熟、成熟、过熟各多少，以及 9 类明细表。” | Gradio 中文界面；上传图片 → 开始检测；按成熟度着色 + 实时统计 |
| 07 | 1:58–2:20 | 22s | `docs/screenshots/03_gradio_video_result.png` 或 `docs/demo_assets/demo_detected.mp4` 片段 | 切到「视频检测」标签；点击开始视频检测；播放结果视频；展示末帧统计 | “切到视频检测，上传视频或直接用预置示例，点击开始。系统按 12 FPS 抽帧检测，未检测帧复用上一帧标注，所以输出视频保持原时长，并转成浏览器能直接播放的 H.264。视频里每一帧都带框和统计，结束后给出末帧各类数量。” | 视频文件检测；12 FPS 抽帧；H.264 输出；末帧统计 |
| 08 | 2:20–2:40 | 20s | `docs/screenshots/04_gradio_stream_result.png`（手机视频流实时检测）；可叠手机 IP Webcam 操作步骤截图 | 展示「摄像头 / 手机视频流」标签，URL 输入框与实时画面；字幕列手机步骤 | “手机也能当摄像头：Android 装 IP Webcam，手机和电脑连同一个 Wi-Fi，点 Start server，把地址填成 http 冒号斜杠斜杠手机 IP 冒号 8080 斜杠 video，就能实时拉流检测；iPhone 或网络摄像头可以用 RTSP 地址。浏览器本地摄像头也支持，点摄像机图标授权后再点「录制」即可。” | 手机当摄像头：IP Webcam `/video` 或 RTSP；实时画框与统计 |
| 09 | 2:40–2:55 | 15s | 目录结构图（README 目录树）+ 一键脚本 + 结尾标题卡 | 快速切 `run_train.sh` / `run_eval.sh` / `run_demo.sh`，最后回到系统标题 | “工程交付包括完整源码、合成数据集与 data.yaml、训练好的 best.pt、评估图表、中文 README、一键训练/评估/演示脚本和冒烟测试。再次说明，合成数据只用于验证链路，真实场景需要换实拍数据重训。以上就是我们的演示，谢谢观看。” | 一键脚本：train / eval / demo；best.pt + reports；合成数据仅验证链路 |

> 若成片超时，优先压缩镜号 03（标注规范）与镜号 05（评估）到各 10~12 秒；镜号 06/07/08 的现场演示不要删。

---

## 2. 现场操作步骤（录屏时按此顺序）

### 2.1 启动服务

```bash
cd /workspace/fruit-ripeness-yolov8
bash run_demo.sh
# 浏览器打开 http://127.0.0.1:7860
```

录制前确认：
- 终端显示模型路径 `weights/best.pt`、类别 9 类、地址 7860；浏览器缩放 100%，窗口 1920×1080（或 1440×900 录制后放大到 1080p）。
- 关闭无关标签页、通知、聊天软件；鼠标指针移动放慢，点击后停顿 0.5 秒。

### 2.2 图片检测（镜号 06）

1. 打开首页，停 2 秒，让观众看清标题、9 类说明和配色图例。
2. 在「图片检测」页左侧上传 `examples/demo_01.jpg`（或点击示例图片），停 1 秒。
3. 点击「开始检测」，等待右侧出现检测图与统计（约 1 秒）。
4. 鼠标依次指向检测框、统计卡片、9 类数量表、检测明细表，各停 1 秒。
5. （可选加分）把置信度阈值拖到 0.5 或 0.6 再点一次检测，展示阈值可调、统计随之变化；随后拖回 0.25。

### 2.3 视频检测（镜号 07）

1. 点击顶部「视频检测」标签。
2. 输入框已预置 `examples/demo_video.mp4`（6 秒合成演示视频）；若为空，点击上传选择该文件。
3. 点击「开始视频检测」，进度条走完后右侧出现结果视频（约 10~20 秒，录屏可加速 2×）。
4. 播放结果视频 3~5 秒，展示画面上的彩色框、中文标签和左上角实时统计；滚到下方展示末帧统计表与“处理完成”信息。

### 2.4 手机视频流（镜号 08）

现场有手机时：
1. 手机安装 IP Webcam，连同一 Wi-Fi，点击 Start server，记下 `http://192.168.x.x:8080`。
2. 界面切到「摄像头 / 手机视频流」→「手机 IP Webcam / RTSP」，填入 `http://192.168.x.x:8080/video`，点击「开始拉流检测」。
3. 手机对准苹果/香蕉/橙子（或打印的合成样例图），停 3~4 秒展示实时框与统计；点击「停止拉流」。

无手机/网络受限时（备选）：
- 直接使用 `docs/screenshots/04_gradio_stream_result.png` 与 `docs/demo_assets/gradio_walkthrough.mp4` 中的视频流片段（由本地模拟 IP Webcam 的 MJPEG 流真实检测得到）。
- 或在「浏览器摄像头（本地）」标签点击摄像机图标授权，再点击画面下方「录制」按钮，用笔记本摄像头对准水果/屏幕上的样例图演示。

### 2.5 收尾（镜号 09）

- 展示 `README.md` 的目录结构与一键脚本说明，或终端快速执行 `ls`。
- 结尾字幕：**“合成数据仅验证工程链路，真实场景需实拍数据重训。”**

---

## 3. 素材清单与对应关系

| 素材 | 路径 | 用途 |
|---|---|---|
| 界面首页全图 | `docs/screenshots/01_gradio_home.png` | 镜号 06 开场、封面备选 |
| 图片检测界面全图 | `docs/screenshots/02_gradio_image_result.png` | 镜号 06 核心画面 |
| 图片检测结果特写 | `docs/screenshots/05_image_result_closeup.png` | 镜号 06 画中画/放大 |
| 视频检测界面全图 | `docs/screenshots/03_gradio_video_result.png` | 镜号 07 |
| 手机视频流检测界面全图 | `docs/screenshots/04_gradio_stream_result.png` | 镜号 08 |
| 界面录屏片段（截图序列合成） | `docs/demo_assets/gradio_walkthrough.mp4` | 镜号 06/07/08 可直接剪入 |
| 检测前后对比图 ×3 | `docs/demo_assets/before_after_01.jpg` ~ `03.jpg` | 镜号 01/06 切镜 |
| 对比图纵向拼图 | `docs/demo_assets/before_after_grid.jpg` | 封面/长图展示 |
| 无标注示例输入视频 | `docs/demo_assets/demo_input.mp4`（= `examples/demo_video.mp4`） | 镜号 07 上传演示 |
| 带标注演示视频 | `docs/demo_assets/demo_detected.mp4` | 镜号 07 结果画面/画中画 |
| 界面截图联系表 | `docs/demo_assets/contact_sheet.jpg` | 答辩 PPT/封面备选 |
| 数据集样例网格 | `reports/dataset_samples.jpg` | 镜号 02 |
| 数据集类别分布图 | `reports/dataset_class_distribution.png` | 镜号 02 |
| 训练曲线 | `reports/training_curves.png`（= `reports/results.png`） | 镜号 04 |
| 混淆矩阵 / PR 曲线 | `reports/confusion_matrix_conf25.png`（业务阈值可读版）、`reports/confusion_matrix.png`、`reports/PR_curve.png` | 镜号 04/05 |
| 预测可视化网格 | `reports/prediction_grid.jpg` | 镜号 05/09 备选 |
| 标注规范文档 | `docs/annotation_guide.md` | 镜号 03 截图 |
| 指标数据 | `reports/metrics.json`、`reports/per_class_metrics.csv` | 镜号 05 表格 |
| 本脚本 | `docs/demo_video_script.md` | 录制/配音/剪辑 |

---

## 4. 需要出现在画面中的真实指标

> 以下数字来自 `reports/metrics.json`（在合成验证集 120 张 / 296 个目标上评估，seed=42）。剪辑前请再次核对 `reports/metrics.json`。

| 指标 | 数值 |
|---|---|
| 总体 mAP50 | 0.9948（99.48%） |
| 总体 mAP50-95 | 0.8956（89.56%） |
| 总体 Precision | 0.9856 |
| 总体 Recall | 0.9788 |
| 总体 F1 | 0.9822 |
| test 集补充（59 张 / 149 实例） | mAP50=0.9925，mAP50-95=0.9033，P=0.9744，R=0.9924（见 `reports/metrics_test.json`） |
| 训练轮数 / 耗时 | 20 轮 / 约 9 分钟（538 秒） |
| 环境 | Python 3.13.5 · torch 2.16.0+cpu · ultralytics 8.4.106 · CPU 5 核 |

每类指标见 `reports/per_class_metrics.csv` 与 `README.md` 的“实际训练与评估结果”章节。

---

## 5. 配音与字幕建议

- **语速**：约 240~260 字/分钟；总旁白约 600~700 字，对应 2 分 30 秒左右。
- **语气**：平稳、清晰，技术名词放慢：YOLOv8、mAP50、mAP50-95、mosaic、mixup、IoU、RTSP。
- **背景音乐**：轻快科技感纯音乐，音量 -22dB ~ -26dB，旁白出现时自动压低；不要盖过人声。
- **字幕**：每屏不超过 18 字，关键词用高亮色（与配色一致：绿色未熟、琥珀成熟、红色过熟）。
- **合规提示**：凡出现指标的画面，右上角或底部保留小字“合成数据（synthetic）验证指标，不代表真实场景精度”。

---

## 6. 录制与导出规范

| 项目 | 要求 |
|---|---|
| 分辨率/帧率 | 1920×1080，30fps；录屏可用 1440×1000 后放大，但文字必须清晰 |
| 编码 | H.264 + AAC，MP4，`-pix_fmt yuv420p -movflags +faststart` |
| 画面安全区 | 字幕距底部 ≥ 80px，避开播放器进度条 |
| 鼠标 | 移动速度放慢，点击后停留 0.5s；可后期加 1.3× 放大高亮圈 |
| 转场 | 简洁淡入淡出/硬切，不用花哨 3D 转场；单个镜头不超过 35s |
| 片头/片尾 | 片头 3s 内出现系统名称；片尾保留“合成数据仅验证链路”声明 3s 以上 |
| 音频 | 旁白 -16 LUFS 左右，无爆音；音乐淡入淡出 |

---

## 7. 快速复现素材（给视频线）

```bash
# 1) 若尚未生成演示素材（示例图片/视频、前后对比、带标注视频、截图序列录屏）
cd /workspace/fruit-ripeness-yolov8
python scripts/make_demo_assets.py

# 2) 重新抓取 Gradio 界面截图与录屏帧（需安装 playwright 与系统 Chrome）
python scripts/capture_screenshots.py

# 3) 重新合成界面录屏片段
python scripts/make_demo_assets.py --skip-detected-video
```

> 说明：`gradio_walkthrough.mp4` 是**真实 Gradio 界面**经 Playwright 上传图片/视频/模拟 IP Webcam 视频流后逐帧截图，再用轻微推近 + 字幕合成，不是静态 PPT 动画；Gradio 服务在截图脚本结束时自动关闭。

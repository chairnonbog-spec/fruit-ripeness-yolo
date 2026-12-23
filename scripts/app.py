#!/usr/bin/env python3
"""Gradio 中文演示界面：图片检测、视频文件检测、浏览器摄像头、手机 IP Webcam / RTSP 视频流。

启动：
    python scripts/app.py --model weights/best.pt --host 0.0.0.0 --port 7860
    # 或 bash run_demo.sh
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "True")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.drawing import (  # noqa: E402
    detections_to_dataframe,
    empty_counts_dataframe,
    empty_detail_dataframe,
    empty_stats_html,
    stats_to_dataframe,
    stats_to_html,
)
from src.inference import (  # noqa: E402
    FruitDetector,
    bgr_to_pil,
    parse_source,
    pil_to_bgr,
    process_video,
    stream_frames,
)
from src.utils import ensure_dir, find_model_path, load_json  # noqa: E402

OUTPUT_DIR = ensure_dir(ROOT / "outputs" / "gradio")
EXAMPLES_DIR = ROOT / "examples"
MAX_VIDEO_SECONDS = 60.0

CSS = """
:root {
  --fr-ink: #0f172a;
  --fr-muted: #64748b;
  --fr-line: #e2e8f0;
  --fr-card: rgba(255,255,255,0.92);
}
.gradio-container {
  max-width: 1440px !important;
  margin: 0 auto !important;
  padding: 18px 20px 40px !important;
  background:
    radial-gradient(1100px 500px at 100% -5%, rgba(251,146,60,0.18), transparent 60%),
    radial-gradient(900px 480px at -10% 10%, rgba(22,163,74,0.12), transparent 60%),
    linear-gradient(180deg, #f8fafc 0%, #fffbf5 45%, #f8fafc 100%) !important;
  font-family: "Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei", "PingFang SC", system-ui, sans-serif !important;
}
.fr-hero {
  display: flex; justify-content: space-between; align-items: center; gap: 26px;
  padding: 26px 30px; margin-bottom: 14px; border-radius: 22px;
  background: linear-gradient(118deg, #0f172a 0%, #1e293b 52%, #7c2d12 100%);
  color: #fff; box-shadow: 0 18px 42px rgba(15, 23, 42, 0.20);
  position: relative; overflow: hidden;
}
.fr-hero::after {
  content: ""; position: absolute; right: -70px; top: -110px; width: 300px; height: 300px;
  border-radius: 50%; background: radial-gradient(circle, rgba(251,146,60,0.38), transparent 68%);
}
.fr-kicker { font-size: 12px; letter-spacing: 2.5px; color: #fdba74; font-weight: 700; margin-bottom: 6px; }
.fr-hero h1 { margin: 0 0 8px !important; padding: 0 !important; font-size: 31px !important; line-height: 1.25 !important; font-weight: 800 !important; color: #fff !important; letter-spacing: 0.5px; }
.fr-hero p { margin: 0 !important; color: #cbd5e1 !important; font-size: 14px; line-height: 1.7; max-width: 760px; }
.fr-hero-badges { display: flex; flex-direction: column; gap: 8px; align-items: flex-end; z-index: 1; flex-shrink: 0; }
.fr-badge { display: inline-block; padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; color: #e2e8f0; background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.20); white-space: nowrap; }
.fr-badge-warn { color: #fde68a; border-color: rgba(253,230,138,0.4); background: rgba(245,158,11,0.16); }
.fr-legend { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; padding: 10px 14px; border: 1px solid var(--fr-line); border-radius: 14px; background: var(--fr-card); font-size: 13px; color: #334155; }
.fr-legend-title { font-weight: 700; color: #0f172a; margin-right: 4px; }
.fr-legend-item { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; background: #f8fafc; border: 1px solid #e2e8f0; }
.fr-swatch { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.fr-stats { margin-top: 4px; }
.fr-cards { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.fr-stat-card { border: 1px solid var(--fr-line); border-radius: 14px; padding: 10px 14px; background: #fff; box-shadow: 0 4px 12px rgba(15,23,42,0.04); }
.fr-stat-label { font-size: 12px; font-weight: 600; margin-bottom: 2px; }
.fr-stat-value { font-size: 26px; font-weight: 800; line-height: 1.2; }
.fr-stat-unit { font-size: 12px; font-weight: 500; color: #94a3b8; margin-left: 3px; }
.fr-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.fr-chip { display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border: 1px solid; border-radius: 999px; background: #fff; font-size: 13px; font-weight: 600; }
.fr-chip b { margin-left: 2px; font-size: 14px; }
.fr-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.fr-empty-hint { color: #94a3b8; font-size: 13px; }
.fr-stats-empty { padding: 12px 14px; border: 1px dashed #cbd5e1; border-radius: 14px; background: rgba(248,250,252,0.8); }
.fr-footer { margin-top: 18px; padding: 14px 18px; border-radius: 14px; border: 1px solid var(--fr-line); background: rgba(255,255,255,0.75); color: #64748b; font-size: 12.5px; line-height: 1.8; }
.fr-footer code { background: #f1f5f9; padding: 2px 6px; border-radius: 6px; color: #0f172a; }
.fr-tip { padding: 10px 14px; border-radius: 12px; background: #fff7ed; border: 1px solid #fed7aa; color: #9a3412; font-size: 13px; line-height: 1.7; }
.fr-panel-title { font-size: 15px; font-weight: 800; color: #0f172a; margin: 4px 0 2px; }
@media (max-width: 900px) {
  .fr-hero { flex-direction: column; align-items: flex-start; }
  .fr-hero-badges { flex-direction: row; flex-wrap: wrap; align-items: flex-start; }
  .fr-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
"""

LEGEND_HTML = """
<div class="fr-legend">
  <span class="fr-legend-title">成熟度配色</span>
  <span class="fr-legend-item"><span class="fr-swatch" style="background:#16A34A;"></span>未熟 · 绿色框</span>
  <span class="fr-legend-item"><span class="fr-swatch" style="background:#F59E0B;"></span>成熟 · 琥珀色框</span>
  <span class="fr-legend-item"><span class="fr-swatch" style="background:#DC2626;"></span>过熟 · 红色框</span>
  <span style="color:#94a3b8;">检测与成熟度分级合并为单一 YOLOv8 检测任务（9 类）</span>
</div>
"""

PHONE_GUIDE_MD = """
**手机当摄像头（Android · IP Webcam）**

1. 手机安装 **IP Webcam**（Pavel Khlebovich）应用，手机与电脑连接**同一个 Wi-Fi**。
2. 打开应用，滑动到最底部点击 **Start server**，记下屏幕显示的地址，例如 `http://192.168.1.23:8080`。
3. 在右侧“视频流地址”填入 **`http://192.168.1.23:8080/video`**（注意末尾 `/video`，这是 MJPEG 流地址），点击 **开始拉流检测**。
4. 若连不上：先用电脑浏览器打开 `http://192.168.1.23:8080/video` 测试；确认路由器未开启 AP 隔离、电脑防火墙允许 8080 端口、手机未锁屏。
5. 没有 Wi-Fi 时可用 USB 调试：`adb forward tcp:8080 tcp:8080`，然后地址填 `http://127.0.0.1:8080/video`。

**iPhone / RTSP 摄像头**

- 使用支持 RTSP 的 App（如 Larix Broadcaster、RTSP Camera Server 等），把 App 显示的 RTSP 地址填入，例如 `rtsp://user:pass@192.168.1.50:554/stream1`。
- 也可直接填入局域网 RTSP 摄像头地址；程序已优先使用 TCP 传输并设置 8 秒连接超时。

**本地摄像头（服务器端）**

- 在“视频流地址”中直接填编号 `0`（或 `1`、`2`）可打开**运行 Gradio 服务的这台电脑**的摄像头；若浏览器和服务器在同一台电脑，更推荐左侧“浏览器摄像头”标签页，无需填写地址。

**浏览器摄像头说明**

- 在“浏览器摄像头”标签页点击画面中的摄像机图标并允许权限即可，检测在服务端实时完成。
- 浏览器只允许 `localhost` 或 HTTPS 页面访问摄像头；若通过局域网 IP 访问 Gradio，浏览器可能拒绝授权，此时请使用 IP Webcam / RTSP 方式。
"""


def _header_html(metrics: dict[str, Any] | None) -> str:
    synthetic = bool((metrics or {}).get("dataset", {}).get("synthetic", False))
    data_badge = (
        '<span class="fr-badge fr-badge-warn">合成数据 synthetic 演示</span>'
        if synthetic
        else '<span class="fr-badge fr-badge-warn">真实数据 dataset_real2 · CC BY 4.0</span>'
    )
    badges = [
        '<span class="fr-badge">9 类 · 3 水果 × 3 成熟度</span>',
        '<span class="fr-badge">YOLOv8n · CPU 可运行</span>',
        data_badge,
    ]
    if metrics and metrics.get("overall"):
        o = metrics["overall"]
        badges.insert(1, f'<span class="fr-badge">val mAP50 {o.get("mAP50", 0):.3f} · mAP50-95 {o.get("mAP50_95", 0):.3f}</span>')
    return f"""
<div class="fr-hero">
  <div class="fr-hero-left">
    <div class="fr-kicker">YOLOv8 · 检测与分级一体化</div>
    <h1>水果成熟度智能检测系统</h1>
    <p>一次检测同时完成水果定位与成熟度分级（未熟 / 成熟 / 过熟）。支持上传图片、视频文件、浏览器摄像头、手机 IP Webcam 与 RTSP 视频流，按成熟度用不同颜色标注并实时统计各类数量。</p>
  </div>
  <div class="fr-hero-badges">{''.join(badges)}</div>
</div>
"""


def _footer_html(model_path: Path, imgsz: int, metrics: dict[str, Any] | None) -> str:
    synthetic = bool((metrics or {}).get("dataset", {}).get("synthetic", False))
    metric_line = "尚未找到 reports_real2/metrics.json，请先运行评估脚本。"
    if metrics and metrics.get("overall"):
        o = metrics["overall"]
        metric_line = (
            f"验证集指标（真实评估结果）：mAP50 <b>{o.get('mAP50', 0):.4f}</b> · "
            f"mAP50-95 <b>{o.get('mAP50_95', 0):.4f}</b> · Precision <b>{o.get('precision', 0):.4f}</b> · "
            f"Recall <b>{o.get('recall', 0):.4f}</b>"
        )
    if synthetic:
        dataset_line = "数据集：程序化合成演示数据集（<b>synthetic</b>）"
        note_line = "说明：合成数据指标仅用于证明训练、评估与演示链路正确，<b>不代表真实场景检测精度</b>；换成实拍数据后请重新训练与评估。"
    else:
        dataset_line = "数据集：真实公开数据集 <b>dataset_real2</b>（Fruit Ripeness，CC BY 4.0，署名 Fruitectives Team）"
        note_line = "说明：真实全量数据指标见 <code>reports_real2/</code>；旧合成数据版指标仅作对照，不代表真实场景精度。"
    return f"""
<div class="fr-footer">
  <div>模型：<code>{model_path.name}</code>（YOLOv8n，输入尺寸 {imgsz}px，CPU 推理） · {dataset_line}</div>
  <div>{metric_line}</div>
  <div>{note_line}</div>
</div>
"""


def _extract_media_path(value: Any) -> str | None:
    """兼容 Gradio 不同版本对 Video/File 输入返回 str / tuple / dict。"""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (tuple, list)) and value:
        return str(value[0])
    if isinstance(value, dict):
        for key in ("path", "name", "video"):
            if value.get(key):
                return str(value[key])
    return str(value)


def create_demo(
    model_path: str | Path | None = None,
    imgsz: int = 416,
    device: str = "cpu",
    demo_video: str | Path | None = None,
) -> tuple[gr.Blocks, FruitDetector]:
    """构建 Gradio 界面并返回 (demo, detector)。"""
    resolved_model = find_model_path(model_path) if model_path else find_model_path()
    detector = FruitDetector(resolved_model, imgsz=imgsz, device=device)
    metrics = load_json(ROOT / "reports_real2" / "metrics.json", default=None)
    if metrics is None:
        metrics = load_json(ROOT / "reports" / "metrics.json", default=None)

    def _image_examples() -> list[list[str]]:
        if not EXAMPLES_DIR.is_dir():
            return []
        imgs = sorted([p for p in EXAMPLES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        return [[str(p)] for p in imgs[:6]]

    def _demo_video_path() -> str | None:
        if demo_video and Path(demo_video).exists():
            return str(demo_video)
        for cand in (EXAMPLES_DIR / "demo_video.mp4", ROOT / "docs" / "demo_assets" / "demo_input.mp4"):
            if cand.exists():
                return str(cand)
        return None

    # ---------------- 回调函数 ----------------
    def handle_image(image: Image.Image | np.ndarray | None, conf: float, iou: float):
        if image is None:
            raise gr.Error("请先上传一张水果图片（或点击下方示例图片）。")
        try:
            bgr = pil_to_bgr(image)
            annotated, dets, stats = detector.detect_and_annotate(bgr, conf=float(conf), iou=float(iou), show_panel=True)
            return (
                bgr_to_pil(annotated),
                stats_to_html(stats),
                stats_to_dataframe(stats),
                detections_to_dataframe(dets),
            )
        except Exception as exc:  # noqa: BLE001
            raise gr.Error(f"图片检测失败：{exc}") from exc

    def clear_image():
        return None, None, empty_stats_html("上传图片后点击「开始检测」"), empty_counts_dataframe(), empty_detail_dataframe()

    def handle_video(video_value: Any, conf: float, iou: float, progress=gr.Progress()):
        src_path = _extract_media_path(video_value)
        if not src_path or not Path(src_path).exists():
            raise gr.Error("请先上传一个视频文件（或使用预置示例视频）。")
        out_path = OUTPUT_DIR / f"video_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.mp4"

        def cb(frac: float, desc: str) -> None:
            progress(min(1.0, max(0.0, float(frac))), desc=desc)

        try:
            progress(0.0, desc="准备读取视频…")
            info = process_video(
                detector,
                src_path,
                out_path,
                conf=float(conf),
                iou=float(iou),
                detect_fps=12.0,
                max_seconds=MAX_VIDEO_SECONDS,
                progress_cb=cb,
            )
        except Exception as exc:  # noqa: BLE001
            raise gr.Error(f"视频检测失败：{exc}") from exc
        stats = info["stats"]
        truncated = "（超过 60 秒的部分已截断）" if info["duration_s"] >= MAX_VIDEO_SECONDS - 0.5 else ""
        info_md = (
            f"**处理完成**：共 {info['frames']} 帧，时长 {info['duration_s']} 秒，检测耗时 {info['elapsed_s']} 秒，"
            f"检测抽帧 {info['detect_fps']} FPS（步长 {info['detect_stride']}），H.264 编码：{'是' if info['h264'] else '否（mp4v）'}。"
            f"{truncated} 下方统计为**末帧**各类数量。"
        )
        return info["output_path"], stats_to_html(stats), stats_to_dataframe(stats), info_md

    def clear_video():
        return _demo_video_path(), None, empty_stats_html("上传视频后点击「开始视频检测」"), empty_counts_dataframe(), "等待开始。"

    def handle_webcam_frame(frame: np.ndarray | None, conf: float, iou: float):
        if frame is None:
            return None, empty_stats_html("开启浏览器摄像头后自动开始实时检测"), empty_counts_dataframe()
        try:
            arr = np.asarray(frame)
            if arr.ndim == 2:
                bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            elif arr.shape[2] == 4:
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            else:
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            annotated, _, stats = detector.detect_and_annotate(bgr, conf=float(conf), iou=float(iou), show_panel=True)
            return bgr_to_pil(annotated), stats_to_html(stats), stats_to_dataframe(stats)
        except Exception as exc:  # noqa: BLE001
            return None, empty_stats_html(f"处理失败：{exc}"), empty_counts_dataframe()

    def handle_stream(url: str, conf: float, iou: float) -> Iterator[tuple[Any, ...]]:
        text = (url or "").strip()
        if not text:
            yield None, empty_stats_html("请输入视频流地址"), empty_counts_dataframe(), "请输入 IP Webcam / RTSP 地址，或本地摄像头编号（如 0）。"
            return
        source = parse_source(text)
        yield None, empty_stats_html("正在连接视频源…"), empty_counts_dataframe(), f"正在连接 `{text}` …"
        last: tuple[Any, ...] = (None, empty_stats_html("未收到画面"), empty_counts_dataframe(), f"视频流未返回画面（来源 `{text}`）。")
        try:
            for item in stream_frames(detector, source, conf=float(conf), iou=float(iou), max_fps=8.0):
                pil = bgr_to_pil(item["image_bgr"])
                last = (
                    pil,
                    stats_to_html(item["stats"]),
                    stats_to_dataframe(item["stats"]),
                    f"实时检测中 · 第 {item['frame_index']} 帧 · 来源 `{text}`",
                )
                yield last
        except Exception as exc:  # noqa: BLE001
            yield None, empty_stats_html("视频流连接失败"), empty_counts_dataframe(), f"连接失败：{exc}"
            return
        yield last[0], last[1], last[2], f"视频流已结束（来源 `{text}`）。"

    def stop_stream() -> str:
        return "已请求停止拉流。"

    # ---------------- 界面 ----------------
    with gr.Blocks(title="水果成熟度智能检测系统", fill_width=True) as demo:
        gr.HTML(_header_html(metrics))

        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=220):
                conf_slider = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="置信度阈值 (conf)", info="低于该值的检测框不显示")
            with gr.Column(scale=1, min_width=220):
                iou_slider = gr.Slider(0.10, 0.95, value=0.45, step=0.01, label="IoU 阈值 (NMS)", info="越小越严格，越容易抑制重叠框")
            with gr.Column(scale=2, min_width=360):
                gr.HTML(LEGEND_HTML)

        with gr.Tabs():
            # ============ 图片检测 ============
            with gr.Tab("图片检测"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        gr.HTML('<div class="fr-panel-title">1. 上传水果图片</div>')
                        img_in = gr.Image(type="pil", sources=["upload", "clipboard"], label="上传图片（JPG / PNG）", height=350)
                        with gr.Row():
                            btn_detect = gr.Button("开始检测", variant="primary", scale=2)
                            btn_clear_img = gr.Button("清空", scale=1)
                        examples = _image_examples()
                        if examples:
                            gr.Examples(examples=examples, inputs=[img_in], label="示例图片（点击载入后点「开始检测」）", examples_per_page=3)
                    with gr.Column(scale=1):
                        gr.HTML('<div class="fr-panel-title">2. 检测结果（按成熟度着色）</div>')
                        img_out = gr.Image(type="pil", label="检测结果", height=350, interactive=False)
                        img_stats = gr.HTML(empty_stats_html("上传图片后点击「开始检测」"))
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        img_counts = gr.Dataframe(
                            value=empty_counts_dataframe(),
                            headers=["水果", "成熟度", "类别标识", "数量"],
                            label="各类数量统计（9 类）",
                            interactive=False,
                            wrap=True,
                        )
                    with gr.Column(scale=1):
                        img_detail = gr.Dataframe(
                            value=empty_detail_dataframe(),
                            headers=["类别", "水果", "成熟度", "置信度", "边界框 (x1, y1, x2, y2)"],
                            label="检测明细（按置信度排序）",
                            interactive=False,
                            wrap=True,
                        )
                btn_detect.click(
                    fn=handle_image,
                    inputs=[img_in, conf_slider, iou_slider],
                    outputs=[img_out, img_stats, img_counts, img_detail],
                    api_name="detect_image",
                )
                btn_clear_img.click(
                    fn=clear_image,
                    inputs=[],
                    outputs=[img_in, img_out, img_stats, img_counts, img_detail],
                    api_name=False,
                )

            # ============ 视频检测 ============
            with gr.Tab("视频检测"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        gr.HTML('<div class="fr-panel-title">1. 上传视频文件</div>')
                        video_in = gr.Video(label="输入视频（MP4 / AVI / MOV）", sources=["upload"], height=330, value=_demo_video_path())
                        with gr.Row():
                            btn_video = gr.Button("开始视频检测", variant="primary", scale=2)
                            btn_clear_video = gr.Button("清空", scale=1)
                        gr.HTML('<div class="fr-tip">按 12 FPS 抽帧检测，未检测帧复用上一帧标注，输出视频保持原时长与原帧率；最长处理 60 秒，转码为 H.264 以便浏览器直接播放。</div>')
                    with gr.Column(scale=1):
                        gr.HTML('<div class="fr-panel-title">2. 检测结果视频</div>')
                        video_out = gr.Video(label="检测结果视频", height=330, interactive=False)
                        video_stats = gr.HTML(empty_stats_html("上传视频后点击「开始视频检测」"))
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        video_counts = gr.Dataframe(
                            value=empty_counts_dataframe(),
                            headers=["水果", "成熟度", "类别标识", "数量"],
                            label="末帧各类数量统计",
                            interactive=False,
                            wrap=True,
                        )
                    with gr.Column(scale=1):
                        video_info = gr.Markdown("等待开始。")
                btn_video.click(
                    fn=handle_video,
                    inputs=[video_in, conf_slider, iou_slider],
                    outputs=[video_out, video_stats, video_counts, video_info],
                    api_name="detect_video",
                )
                btn_clear_video.click(
                    fn=clear_video,
                    inputs=[],
                    outputs=[video_in, video_out, video_stats, video_counts, video_info],
                    api_name=False,
                )

            # ============ 实时视频流 ============
            with gr.Tab("摄像头 / 手机视频流"):
                with gr.Tabs():
                    with gr.Tab("浏览器摄像头（本地）"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=1):
                                gr.HTML('<div class="fr-panel-title">浏览器摄像头输入</div>')
                                webcam_in = gr.Image(
                                    sources=["webcam"],
                                    streaming=True,
                                    type="numpy",
                                    label="摄像头画面（点击摄像机图标开启并授权）",
                                    height=330,
                                )
                                gr.HTML('<div class="fr-tip">在 localhost 或 HTTPS 页面中，先点击画面摄像机图标并允许权限，再点击画面下方的「录制」按钮开始实时检测（约 5~10 FPS，检测在服务端完成）。</div>')
                            with gr.Column(scale=1):
                                gr.HTML('<div class="fr-panel-title">实时检测结果</div>')
                                webcam_out = gr.Image(type="pil", label="实时检测结果", height=330, interactive=False)
                                webcam_stats = gr.HTML(empty_stats_html("开启摄像头后自动开始实时检测"))
                        webcam_counts = gr.Dataframe(
                            value=empty_counts_dataframe(),
                            headers=["水果", "成熟度", "类别标识", "数量"],
                            label="实时各类数量统计",
                            interactive=False,
                            wrap=True,
                        )
                        webcam_in.stream(
                            fn=handle_webcam_frame,
                            inputs=[webcam_in, conf_slider, iou_slider],
                            outputs=[webcam_out, webcam_stats, webcam_counts],
                            stream_every=0.2,
                            concurrency_limit=2,
                            show_progress="hidden",
                            api_name="stream_webcam",
                        )
                    with gr.Tab("手机 IP Webcam / RTSP"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=1):
                                gr.HTML('<div class="fr-panel-title">视频流地址</div>')
                                stream_url = gr.Textbox(
                                    label="IP Webcam / RTSP URL（或本地摄像头编号 0）",
                                    placeholder="http://192.168.1.100:8080/video",
                                    info="Android 推荐 IP Webcam 的 /video 地址；iPhone 可用 RTSP 地址；本地摄像头填 0",
                                    lines=2,
                                )
                                with gr.Row():
                                    btn_stream_start = gr.Button("开始拉流检测", variant="primary", scale=2)
                                    btn_stream_stop = gr.Button("停止拉流", variant="stop", scale=1)
                                stream_status = gr.Markdown("等待开始。可先展开下方「手机当摄像头：操作步骤」。")
                            with gr.Column(scale=1):
                                gr.HTML('<div class="fr-panel-title">实时检测结果</div>')
                                stream_out = gr.Image(type="pil", label="实时检测结果", height=330, interactive=False)
                                stream_stats = gr.HTML(empty_stats_html("连接视频流后显示实时统计"))
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=1):
                                stream_counts = gr.Dataframe(
                                    value=empty_counts_dataframe(),
                                    headers=["水果", "成熟度", "类别标识", "数量"],
                                    label="实时各类数量统计",
                                    interactive=False,
                                    wrap=True,
                                )
                            with gr.Column(scale=1):
                                with gr.Accordion("手机当摄像头：操作步骤（IP Webcam / RTSP / 本地摄像头）", open=True):
                                    gr.Markdown(PHONE_GUIDE_MD)
                        stream_event = btn_stream_start.click(
                            fn=handle_stream,
                            inputs=[stream_url, conf_slider, iou_slider],
                            outputs=[stream_out, stream_stats, stream_counts, stream_status],
                            concurrency_limit=2,
                            show_progress="hidden",
                            api_name="stream_url",
                        )
                        btn_stream_stop.click(
                            fn=stop_stream,
                            inputs=[],
                            outputs=[stream_status],
                            cancels=[stream_event],
                            api_name=False,
                        )

        gr.HTML(_footer_html(resolved_model, imgsz, metrics))

    return demo, detector


def main() -> int:
    parser = argparse.ArgumentParser(description="启动水果成熟度检测 Gradio 演示")
    parser.add_argument("--model", default=None, help="权重路径（默认 weights/best.pt）")
    parser.add_argument("--imgsz", type=int, default=416, help="推理输入尺寸")
    parser.add_argument("--device", default="cpu", help="cpu / 0")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    parser.add_argument("--port", type=int, default=7860, help="端口（默认 7860）")
    parser.add_argument("--share", action="store_true", help="是否生成 Gradio 公网分享链接（需外网）")
    parser.add_argument("--demo-video", default=None, help="预置示例视频路径")
    args = parser.parse_args()

    try:
        demo, detector = create_demo(args.model, imgsz=args.imgsz, device=args.device, demo_video=args.demo_video)
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 启动失败：{exc}")
        print("请确认已训练模型（bash run_train.sh），或通过 --model 指定 best.pt。")
        return 1

    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.orange,
        secondary_hue=gr.themes.colors.green,
        neutral_hue=gr.themes.colors.slate,
        font=["system-ui", "-apple-system", "Segoe UI", "Microsoft YaHei", "Noto Sans CJK SC", "sans-serif"],
    )
    print("=" * 64)
    print("水果成熟度智能检测系统 · Gradio 演示")
    print(f"  模型   : {detector.model_path}")
    print(f"  类别   : {', '.join(detector.class_names)}")
    print(f"  地址   : http://127.0.0.1:{args.port}  （监听 {args.host}）")
    print("  提示   : 默认真实数据集 dataset_real2；手机 IP Webcam 地址格式 http://手机IP:8080/video")
    print("=" * 64)
    demo.queue(default_concurrency_limit=8, max_size=32)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=theme,
        css=CSS,
        allowed_paths=[str(OUTPUT_DIR), str(EXAMPLES_DIR), str(ROOT / "dataset")],
        show_error=True,
        quiet=False,
        inbrowser=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

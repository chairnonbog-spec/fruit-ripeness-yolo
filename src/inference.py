"""推理封装：YOLOv8 检测、图片/视频/视频流处理、按成熟度着色与统计。"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np
from PIL import Image

from .classes import normalize_names, parse_class_name
from .drawing import compute_stats, draw_detections


def pil_to_bgr(image: Image.Image | np.ndarray) -> np.ndarray:
    """把 PIL / RGB numpy 转成 OpenCV BGR；已经是 BGR 的 numpy 请直接传 detect。"""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    arr = np.asarray(image)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


class FruitDetector:
    """YOLOv8 水果成熟度检测器（检测框 + 类别 + 成熟度 + 配色统计）。"""

    def __init__(self, model_path: str | Path, imgsz: int = 416, device: str = "cpu") -> None:
        from ultralytics import YOLO

        self.model_path = str(Path(model_path).resolve())
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        self.imgsz = int(imgsz)
        self.device = str(device)
        self.model = YOLO(self.model_path)
        self.names = normalize_names(self.model.names)
        self.class_names = list(self.names)

    def detect(self, image_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> list[dict[str, Any]]:
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return []
        if image_bgr.ndim == 2:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        elif image_bgr.shape[2] == 4:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
        image_bgr = np.ascontiguousarray(image_bgr)
        results = self.model.predict(
            source=image_bgr,
            conf=float(conf),
            iou=float(iou),
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
            max_det=100,
            augment=False,
        )
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)
        dets: list[dict[str, Any]] = []
        for box, score, cid in zip(xyxy, confs, clss):
            name = self.names[cid] if 0 <= cid < len(self.names) else f"class_{cid}"
            info = parse_class_name(name)
            dets.append(
                {
                    "class_id": int(cid),
                    "class_name": name,
                    "fruit": info["fruit"],
                    "maturity": info["maturity"],
                    "fruit_cn": info["fruit_cn"],
                    "maturity_cn": info["maturity_cn"],
                    "conf": float(score),
                    "xyxy": [float(v) for v in box],
                }
            )
        dets.sort(key=lambda d: d["conf"], reverse=True)
        return dets

    def detect_and_annotate(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        show_panel: bool = True,
    ) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
        dets = self.detect(image_bgr, conf=conf, iou=iou)
        stats = compute_stats(dets, self.class_names)
        annotated = draw_detections(image_bgr, dets, stats=stats, class_names=self.class_names, show_panel=show_panel)
        return annotated, dets, stats


def parse_source(value: str | int) -> str | int:
    """把界面/命令行输入解析为 cv2.VideoCapture 可接受的 source。"""
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.isdigit():
        return int(text)
    return text


def open_capture(source: str | int, timeout_ms: int | None = None) -> cv2.VideoCapture:
    """打开本地摄像头 / 视频文件 / HTTP(MJPEG) / RTSP 流。"""
    if isinstance(source, str) and source.lower().startswith("rtsp"):
        # 尽量让 FFmpeg 使用 TCP，减少丢包花屏
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
    cap = cv2.VideoCapture(source)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    if timeout_ms:
        for prop_name in ("CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"):
            prop = getattr(cv2, prop_name, None)
            if prop is not None:
                try:
                    cap.set(prop, float(timeout_ms))
                except Exception:
                    pass
    return cap


def transcode_h264(input_path: str | Path, output_path: str | Path, crf: int = 23) -> bool:
    """用 ffmpeg 把视频转为浏览器可播放的 H.264 + yuv420p；失败时返回 False。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(input_path),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(output_path),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=300)
        return Path(output_path).exists() and Path(output_path).stat().st_size > 0
    except Exception:
        return False


def process_video(
    detector: FruitDetector,
    input_path: str | Path,
    output_path: str | Path,
    conf: float = 0.25,
    iou: float = 0.45,
    detect_fps: float = 12.0,
    max_seconds: float | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """逐帧检测视频并写出带标注的视频（H.264）。为保证 CPU 速度，检测按 detect_fps 抽帧，
    未检测帧复用上一帧标注结果，因此输出视频保持原时长与原帧率。
    """
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {in_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("读取视频尺寸失败")
    if max_seconds is not None and max_seconds > 0:
        total_frames = min(total_frames, int(round(fps * max_seconds))) if total_frames > 0 else int(round(fps * max_seconds))

    out_w, out_h = width - (width % 2), height - (height % 2)
    detect_stride = max(1, int(round(fps / max(1.0, float(detect_fps)))))
    raw_path = out_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("无法创建输出视频（VideoWriter 打开失败）")

    t0 = time.time()
    frame_idx = 0
    processed = 0
    last_annotated: np.ndarray | None = None
    last_dets: list[dict[str, Any]] = []
    last_stats: dict[str, Any] = compute_stats([], detector.class_names)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx >= total_frames and total_frames > 0:
                break
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = frame[:out_h, :out_w]
            if frame_idx % detect_stride == 0 or last_annotated is None:
                annotated, dets, stats = detector.detect_and_annotate(frame, conf=conf, iou=iou, show_panel=True)
                last_annotated, last_dets, last_stats = annotated, dets, stats
                processed += 1
            writer.write(last_annotated)
            frame_idx += 1
            if progress_cb and (frame_idx % 5 == 0 or frame_idx == total_frames):
                denom = max(1, total_frames if total_frames > 0 else frame_idx)
                progress_cb(min(1.0, frame_idx / denom), f"正在检测视频帧 {frame_idx}/{denom if total_frames > 0 else '?'}")
    finally:
        writer.release()
        cap.release()

    if frame_idx == 0 or last_annotated is None:
        raw_path.unlink(missing_ok=True)
        raise RuntimeError("视频中没有可读取的画面帧")

    final_path = out_path
    ok_transcode = transcode_h264(raw_path, out_path)
    if ok_transcode:
        raw_path.unlink(missing_ok=True)
    else:
        # 没有 ffmpeg 或转码失败：退回 OpenCV mp4v 输出
        raw_path.replace(out_path)
        final_path = out_path
    elapsed = time.time() - t0
    return {
        "output_path": str(final_path),
        "stats": last_stats,
        "detections": last_dets,
        "frames": frame_idx,
        "processed_frames": processed,
        "fps": fps,
        "duration_s": round(frame_idx / fps, 2),
        "elapsed_s": round(elapsed, 2),
        "detect_stride": detect_stride,
        "detect_fps": round(fps / detect_stride, 2),
        "width": out_w,
        "height": out_h,
        "h264": bool(ok_transcode),
    }


def stream_frames(
    detector: FruitDetector,
    source: str | int,
    conf: float = 0.25,
    iou: float = 0.45,
    max_fps: float = 8.0,
    max_seconds: float | None = None,
    max_empty_reads: int = 25,
) -> Iterator[dict[str, Any]]:
    """实时视频流生成器：支持 IP Webcam MJPEG / RTSP / 本地摄像头编号。"""
    cap = open_capture(source, timeout_ms=8000)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "无法连接视频源。请检查：① 手机与电脑在同一 Wi-Fi；② 地址是否为 IP Webcam 的 /video 地址；"
            "③ 手机端已点击 Start server；④ 防火墙允许端口；⑤ 本地摄像头编号是否正确。"
        )
    t0 = time.time()
    frame_idx = 0
    empty_reads = 0
    try:
        while True:
            if max_seconds is not None and time.time() - t0 > max_seconds:
                break
            loop_start = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                empty_reads += 1
                if empty_reads >= max_empty_reads:
                    break
                time.sleep(0.03)
                continue
            empty_reads = 0
            annotated, dets, stats = detector.detect_and_annotate(frame, conf=conf, iou=iou, show_panel=True)
            frame_idx += 1
            yield {
                "image_bgr": annotated,
                "detections": dets,
                "stats": stats,
                "frame_index": frame_idx,
                "source_fps": round(1.0 / max(1e-3, time.time() - t0), 1) if frame_idx == 1 else None,
            }
            sleep_s = max(0.0, 1.0 / max(0.5, max_fps) - (time.time() - loop_start))
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        cap.release()


def create_demo_video_from_images(
    detector: FruitDetector,
    image_paths: list[str | Path],
    output_path: str | Path,
    fps: float = 12.0,
    seconds_per_image: float = 1.2,
    conf: float = 0.25,
    iou: float = 0.45,
) -> dict[str, Any]:
    """把若干张带标注的图片合成为演示视频（供 Gradio 示例视频/演示素材使用）。"""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames: list[np.ndarray] = []
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        annotated, _, _ = detector.detect_and_annotate(img, conf=conf, iou=iou, show_panel=True)
        h, w = annotated.shape[:2]
        out_w, out_h = w - w % 2, h - h % 2
        annotated = cv2.resize(annotated[:out_h, :out_w], (640, 480), interpolation=cv2.INTER_AREA)
        repeats = max(1, int(round(fps * seconds_per_image)))
        frames.extend([annotated] * repeats)
    if not frames:
        raise RuntimeError("没有可用图片来合成演示视频")
    raw = out_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frames[0].shape[1], frames[0].shape[0]))
    for f in frames:
        writer.write(f)
    writer.release()
    ok = transcode_h264(raw, out_path)
    if ok:
        raw.unlink(missing_ok=True)
    else:
        raw.replace(out_path)
    return {"output_path": str(out_path), "frames": len(frames), "fps": fps, "h264": bool(ok)}

#!/usr/bin/env python3
"""端到端冒烟检查：数据/标注/权重/指标文件 + 图片推理 + 视频检测 + 本地 MJPEG 视频流检测。

不依赖真实摄像头或手机：视频流检查会在本机启动一个 MJPEG HTTP 服务，模拟 IP Webcam 的 /video 流。
用法：
    python scripts/smoke_test.py
"""
from __future__ import annotations

import http.server
import json
import socketserver
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.classes import CLASS_NAMES, load_class_names  # noqa: E402
from src.dataset_utils import validate_dataset  # noqa: E402
from src.inference import FruitDetector, process_video, stream_frames  # noqa: E402
from src.utils import ensure_dir, find_model_path  # noqa: E402


def _check(condition: bool, message: str, results: list[tuple[str, bool, str]]) -> None:
    results.append((message, bool(condition), ""))
    print(f"[{'PASS' if condition else 'FAIL'}] {message}", flush=True)


class _MJpegServer:
    """极简 MJPEG 服务器：GET /video 返回 multipart/x-mixed-replace，模拟 IP Webcam。"""

    def __init__(self, frames: list[np.ndarray], fps: float = 8.0) -> None:
        self.frames = frames
        self.fps = fps
        self._stop = threading.Event()
        server_ref = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_GET(self):  # noqa: N802
                if not self.path.startswith("/video"):
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                idx = 0
                try:
                    while not server_ref._stop.is_set():
                        frame = server_ref.frames[idx % len(server_ref.frames)]
                        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        if not ok:
                            break
                        data = buf.tobytes()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n")
                        self.wfile.write(data)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        idx += 1
                        time.sleep(1.0 / server_ref.fps)
                except (BrokenPipeError, ConnectionResetError):
                    return

        self._httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> "MJpegServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        except Exception:
            pass

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/video"


def main() -> int:
    results: list[tuple[str, bool, str]] = []
    print("=" * 64)
    print("水果成熟度检测系统 · 冒烟检查")
    print("=" * 64)

    # 1) 关键文件
    required = [
        ROOT / "data.yaml",
        ROOT / "requirements.txt",
        ROOT / "README.md",
        ROOT / "weights" / "best.pt",
        ROOT / "dataset" / "images" / "train",
        ROOT / "dataset" / "images" / "val",
        ROOT / "dataset" / "images" / "test",
        ROOT / "dataset" / "labels" / "train",
        ROOT / "reports" / "metrics.json",
        ROOT / "reports" / "confusion_matrix.png",
        ROOT / "reports" / "PR_curve.png",
        ROOT / "reports" / "results.csv",
        ROOT / "docs" / "annotation_guide.md",
        ROOT / "docs" / "demo_video_script.md",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    _check(not missing, f"关键交付文件齐全（缺失: {missing or '无'}）", results)

    # 2) 类别与标注检查
    try:
        names = load_class_names(ROOT / "data.yaml")
        _check(names == list(CLASS_NAMES), f"data.yaml 类别为 9 类且顺序正确: {len(names)} 类", results)
    except Exception as exc:  # noqa: BLE001
        _check(False, f"读取 data.yaml 失败: {exc}", results)

    try:
        report = validate_dataset(ROOT / "dataset", list(CLASS_NAMES), check_images=False)
        s = report["summary"]
        _check(s["passed"] and s["images_checked"] >= 100, f"标注检查通过: {s['images_checked']} 张 / {s['boxes_checked']} 个框 / {s['errors']} 错误", results)
    except Exception as exc:  # noqa: BLE001
        _check(False, f"标注检查失败: {exc}", results)

    # 3) 指标文件
    try:
        metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
        overall = metrics["overall"]
        ok = metrics["dataset"]["synthetic"] is True and len(metrics["per_class"]) == 9 and len(metrics["confusion_matrix"]["matrix"]) == 10
        _check(ok, f"metrics.json 完整: mAP50={overall['mAP50']:.4f}, mAP50-95={overall['mAP50_95']:.4f}, synthetic={metrics['dataset']['synthetic']}", results)
    except Exception as exc:  # noqa: BLE001
        _check(False, f"metrics.json 检查失败: {exc}", results)

    # 4) 模型与图片推理
    detector = None
    test_images = sorted((ROOT / "dataset" / "images" / "test").glob("*.jpg"))
    try:
        model_path = find_model_path()
        detector = FruitDetector(model_path, imgsz=416, device="cpu")
        _check(detector.class_names == list(CLASS_NAMES), f"加载模型成功: {model_path.name}，类别数 {len(detector.class_names)}", results)
    except Exception as exc:  # noqa: BLE001
        _check(False, f"加载模型失败: {exc}", results)

    if detector is not None and test_images:
        tmpdir = Path(tempfile.mkdtemp(prefix="fruit_smoke_"))
        img = cv2.imread(str(test_images[0]))
        try:
            annotated, dets, stats = detector.detect_and_annotate(img, conf=0.25, iou=0.45)
            out_img = tmpdir / "pred.jpg"
            cv2.imwrite(str(out_img), annotated)
            _check(annotated.shape == img.shape and out_img.exists() and stats["total"] == len(dets),
                   f"图片推理成功: {test_images[0].name} 检出 {stats['total']} 个目标，统计={stats['by_maturity']}", results)
        except Exception as exc:  # noqa: BLE001
            _check(False, f"图片推理失败: {exc}", results)

        # 5) 视频文件检测（用测试图片合成 1.2 秒小视频）
        try:
            src_video = tmpdir / "input.mp4"
            h, w = 480, 640
            writer = cv2.VideoWriter(str(src_video), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (w, h))
            for i in range(14):
                p = test_images[i % len(test_images)]
                frame = cv2.imread(str(p))
                frame = cv2.resize(frame, (w, h))
                writer.write(frame)
            writer.release()
            out_video = tmpdir / "output.mp4"
            info = process_video(detector, src_video, out_video, conf=0.25, iou=0.45, detect_fps=12.0)
            ok = out_video.exists() and out_video.stat().st_size > 1000 and info["frames"] == 14 and info["h264"] is True
            _check(ok, f"视频检测成功: {info['frames']} 帧, 耗时 {info['elapsed_s']}s, H.264={info['h264']}, 末帧目标 {info['stats']['total']} 个", results)
        except Exception as exc:  # noqa: BLE001
            _check(False, f"视频检测失败: {exc}", results)

        # 6) 本地 MJPEG 视频流（模拟手机 IP Webcam /video）
        server = None
        try:
            frames = [cv2.resize(cv2.imread(str(p)), (640, 480)) for p in test_images[:3]]
            server = _MJpegServer(frames, fps=8.0).start()
            got = 0
            first_stats = None
            for item in stream_frames(detector, server.url, conf=0.25, iou=0.45, max_fps=6.0, max_seconds=15.0):
                got += 1
                first_stats = item["stats"]
                if got >= 3:
                    break
            _check(got >= 3 and first_stats is not None, f"视频流（本地模拟 IP Webcam MJPEG）检测成功: 收到 {got} 帧，首帧目标 {first_stats['total'] if first_stats else 0} 个", results)
        except Exception as exc:  # noqa: BLE001
            _check(False, f"视频流检测失败: {exc}", results)
        finally:
            if server is not None:
                server.stop()

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print("-" * 64)
    print(f"冒烟检查结果: {passed}/{total} 通过")
    if passed != total:
        print("存在失败项，请查看上方 [FAIL]。")
        return 1
    print("全部通过。提示：Gradio 界面请另运行 run_demo.sh 并在浏览器验收。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

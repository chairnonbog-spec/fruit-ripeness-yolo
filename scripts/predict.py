#!/usr/bin/env python3
"""命令行推理：图片 / 视频 / 本地摄像头 / IP Webcam / RTSP。

示例：
    python scripts/predict.py --source examples/demo_01.jpg --output outputs/demo_01_pred.jpg
    python scripts/predict.py --source examples/demo_video.mp4 --output outputs/demo_video_pred.mp4
    python scripts/predict.py --source http://192.168.1.100:8080/video --max-seconds 15
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_utils import IMAGE_EXTS  # noqa: E402
from src.drawing import stats_summary_text  # noqa: E402
from src.inference import FruitDetector, open_capture, parse_source, process_video, stream_frames  # noqa: E402
from src.utils import ensure_dir, find_model_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLOv8 水果成熟度检测命令行推理")
    parser.add_argument("--source", required=True, help="图片/视频路径，或摄像头编号 0，或 http/rtsp 视频流 URL")
    parser.add_argument("--model", default=None, help="权重路径（默认 weights/best.pt）")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--output", default=None, help="输出图片/视频路径；不填则保存到 outputs/")
    parser.add_argument("--detect-fps", type=float, default=12.0, help="视频检测抽帧频率（输出保持原帧率与时长）")
    parser.add_argument("--max-seconds", type=float, default=15.0, help="摄像头/视频流最长运行秒数")
    parser.add_argument("--show", action="store_true", help="弹窗显示（需要图形界面）")
    args = parser.parse_args()

    model_path = find_model_path(args.model)
    detector = FruitDetector(model_path, imgsz=args.imgsz, device="cpu")
    out_dir = ensure_dir(ROOT / "outputs")
    src = parse_source(args.source)

    # 1) 图片
    if isinstance(src, str) and Path(src).is_file() and Path(src).suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(src)
        if img is None:
            print(f"[错误] 无法读取图片: {src}")
            return 1
        annotated, dets, stats = detector.detect_and_annotate(img, conf=args.conf, iou=args.iou)
        out_path = Path(args.output) if args.output else out_dir / f"{Path(src).stem}_pred.jpg"
        ensure_dir(out_path.parent)
        cv2.imwrite(str(out_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"图片: {src}")
        print(f"统计: {stats_summary_text(stats)}")
        for d in dets:
            print(f"  - {d['class_name']:16s} conf={d['conf']:.3f} box={[round(v, 1) for v in d['xyxy']]}")
        print(f"结果已保存: {out_path}")
        return 0

    # 2) 视频文件
    if isinstance(src, str) and Path(src).is_file():
        out_path = Path(args.output) if args.output else out_dir / f"{Path(src).stem}_pred.mp4"
        print(f"视频: {src} -> {out_path}")
        info = process_video(detector, src, out_path, conf=args.conf, iou=args.iou, detect_fps=args.detect_fps)
        print(f"完成: 帧数={info['frames']} 时长={info['duration_s']}s 耗时={info['elapsed_s']}s 抽帧步长={info['detect_stride']} h264={info['h264']}")
        print(f"末帧统计: {stats_summary_text(info['stats'])}")
        print(f"结果已保存: {info['output_path']}")
        return 0

    # 3) 摄像头 / 网络视频流
    print(f"视频源: {src}（最长 {args.max_seconds}s，Ctrl+C 停止）")
    cap = open_capture(src, timeout_ms=8000)
    if not cap.isOpened():
        print("[错误] 无法连接视频源，请检查地址、网络与设备。")
        return 1
    cap.release()
    writer = None
    last_print = 0.0
    frames = 0
    try:
        for item in stream_frames(detector, src, conf=args.conf, iou=args.iou, max_fps=8.0, max_seconds=args.max_seconds):
            frames += 1
            annotated = item["image_bgr"]
            if args.output:
                if writer is None:
                    out_path = Path(args.output)
                    ensure_dir(out_path.parent)
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (w - w % 2, h - h % 2))
                h, w = annotated.shape[:2]
                writer.write(annotated[: h - h % 2, : w - w % 2])
            now = time.time()
            if now - last_print >= 1.0 or frames == 1:
                last_print = now
                print(f"  第 {frames} 帧 | {stats_summary_text(item['stats'])}", flush=True)
            if args.show:
                cv2.imshow("Fruit Ripeness Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\n已停止。")
    except RuntimeError as exc:
        print(f"[错误] {exc}")
        return 1
    finally:
        if writer is not None:
            writer.release()
            print(f"已录制标注视频: {args.output}")
        if args.show:
            cv2.destroyAllWindows()
    print(f"结束，共处理 {frames} 帧。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

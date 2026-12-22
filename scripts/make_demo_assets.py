#!/usr/bin/env python3
"""生成演示素材：示例图片、示例输入视频、检测前后对比图、带标注演示视频、界面截图序列合成的界面录屏片段。

供演示视频剪辑使用；视频成品由视频线负责。输出：
    examples/demo_01.jpg ... demo_06.jpg
    examples/demo_video.mp4
    docs/demo_assets/demo_input.mp4
    docs/demo_assets/before_after_01.jpg ... 03.jpg / before_after_grid.jpg
    docs/demo_assets/demo_detected.mp4
    docs/demo_assets/gradio_walkthrough.mp4   （若 docs/screenshots/walkthrough_frames/ 有截图序列）
    docs/demo_assets/contact_sheet.jpg        （若有界面截图）
    docs/demo_assets/assets.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classes import CLASS_NAMES, load_class_names, parse_class_name  # noqa: E402
from src.dataset_utils import _read_label_lines, list_images, load_manifest  # noqa: E402
from src.fonts import get_pil_font  # noqa: E402
from src.inference import FruitDetector, process_video, transcode_h264  # noqa: E402
from src.utils import ensure_dir, find_model_path, now_iso, save_json  # noqa: E402


def select_demo_images(dataset_dir: Path, n: int = 6) -> list[Path]:
    """优先从 test/val 中挑选覆盖不同主类别的图片。"""
    manifest = load_manifest(dataset_dir)
    chosen: list[Path] = []
    seen: set[int] = set()
    if manifest:
        for split in ("test", "val"):
            for f in manifest.get("splits", {}).get(split, {}).get("files", []):
                objs = f.get("objects", [])
                if not objs:
                    continue
                primary = int(objs[0]["class_id"])
                if primary in seen:
                    continue
                p = dataset_dir / f["image"]
                if p.exists():
                    chosen.append(p)
                    seen.add(primary)
                if len(chosen) >= n:
                    return chosen
    for split in ("test", "val", "train"):
        for p in list_images(dataset_dir / "images" / split):
            if len(chosen) >= n:
                return chosen
            lines = _read_label_lines(dataset_dir / "labels" / split / f"{p.stem}.txt")
            primary = lines[0][0] if lines else -1
            if primary not in seen:
                chosen.append(p)
                seen.add(primary)
    for split in ("test", "val"):
        for p in list_images(dataset_dir / "images" / split):
            if len(chosen) >= n:
                return chosen
            if p not in chosen:
                chosen.append(p)
    return chosen[:n]


def make_raw_demo_video(image_paths: list[Path], out_path: Path, width: int = 640, height: int = 480, fps: float = 12.0, seconds_per_image: float = 1.2) -> dict[str, Any]:
    """把若干图片做轻微推近运动，合成为无标注输入视频（H.264）。"""
    frames_per = max(1, int(round(fps * seconds_per_image)))
    raw = out_path.with_suffix(".raw.mp4")
    ensure_dir(out_path.parent)
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    total = 0
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        base = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        for k in range(frames_per):
            t = k / max(1, frames_per - 1)
            zoom = 1.0 + 0.07 * t
            cw, ch = int(width / zoom), int(height / zoom)
            x0 = (width - cw) // 2 + int((t - 0.5) * 8)
            y0 = (height - ch) // 2 + int((0.5 - t) * 6)
            x0 = max(0, min(width - cw, x0))
            y0 = max(0, min(height - ch, y0))
            crop = base[y0 : y0 + ch, x0 : x0 + cw]
            writer.write(cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR))
            total += 1
    writer.release()
    ok = transcode_h264(raw, out_path)
    if ok:
        raw.unlink(missing_ok=True)
    else:
        raw.replace(out_path)
    return {"path": str(out_path), "frames": total, "fps": fps, "duration_s": round(total / fps, 2), "h264": bool(ok)}


def _header_bar(width: int, text: str, color: tuple[int, int, int] = (15, 23, 42), height: int = 48, font_size: int = 24) -> Image.Image:
    bar = Image.new("RGB", (width, height), color)
    d = ImageDraw.Draw(bar)
    d.text((18, max(4, (height - font_size) // 2 - 4)), text, font=get_pil_font(font_size, bold=True), fill=(248, 250, 252))
    return bar


def make_before_after(detector: FruitDetector, image_paths: list[Path], out_dir: Path, conf: float = 0.25, iou: float = 0.45) -> list[dict[str, Any]]:
    ensure_dir(out_dir)
    assets: list[dict[str, Any]] = []
    tiles: list[Image.Image] = []
    for idx, p in enumerate(image_paths[:3], start=1):
        img = cv2.imread(str(p))
        if img is None:
            continue
        annotated, dets, stats = detector.detect_and_annotate(img, conf=conf, iou=iou, show_panel=True)
        tw, th = 640, 480
        left = Image.fromarray(cv2.cvtColor(cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        right = Image.fromarray(cv2.cvtColor(cv2.resize(annotated, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        gap = 16
        canvas = Image.new("RGB", (tw * 2 + gap, th + 96), (248, 250, 252))
        canvas.paste(_header_bar(tw, f"原图  |  {p.name}"), (0, 0))
        canvas.paste(_header_bar(tw, f"检测结果  |  检出 {stats['total']} 个目标"), (tw + gap, 0))
        canvas.paste(left, (0, 48))
        canvas.paste(right, (tw + gap, 48))
        d = ImageDraw.Draw(canvas)
        summary = "   ".join(
            f"{parse_class_name(n)['fruit_cn']}·{parse_class_name(n)['maturity_cn']} {c}"
            for n, c in stats["by_class"].items() if c > 0
        ) or "未检出目标"
        d.rectangle([0, th + 48, tw * 2 + gap, th + 96], fill=(255, 247, 237))
        d.text((18, th + 60), f"统计：{summary}", font=get_pil_font(22, bold=True), fill=(154, 52, 18))
        out_file = out_dir / f"before_after_{idx:02d}.jpg"
        canvas.save(out_file, quality=93)
        assets.append({"file": str(out_file), "source_image": str(p), "detections": len(dets), "stats": stats["by_maturity"]})
        tiles.append(canvas)
    if tiles:
        grid = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles) + 12 * (len(tiles) - 1)), (241, 245, 249))
        y = 0
        for t in tiles:
            grid.paste(t, (0, y))
            y += t.height + 12
        grid.save(out_dir / "before_after_grid.jpg", quality=90)
    return assets


def build_walkthrough_video(frames_dir: Path, out_path: Path, captions_path: Path | None = None, fps: int = 25, seconds_per_frame: float = 2.8) -> dict[str, Any] | None:
    """把界面截图序列合成为 1080p 演示录屏片段（带标题、字幕与轻微推近）。"""
    frames = sorted([p for p in frames_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]) if frames_dir.is_dir() else []
    if not frames:
        return None
    captions: dict[str, str] = {}
    if captions_path and captions_path.exists():
        try:
            data = json.loads(captions_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                captions = {str(k): str(v) for k, v in data.items()}
            elif isinstance(data, list):
                captions = {str(i): str(v) for i, v in enumerate(data)}
        except Exception:
            captions = {}
    W, H = 1920, 1080
    n_frames = max(1, int(round(fps * seconds_per_frame)))
    raw = out_path.with_suffix(".raw.mp4")
    ensure_dir(out_path.parent)
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (W, H))
    title_font = get_pil_font(34, bold=True)
    cap_font = get_pil_font(30, bold=False)
    small_font = get_pil_font(20, bold=False)

    def _bg() -> Image.Image:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        t = xx / W
        r = (15 + 24 * t).astype(np.uint8)
        g = (23 + 14 * t).astype(np.uint8)
        b = (42 + 20 * (yy / H)).astype(np.uint8)
        return Image.fromarray(np.stack([r, g, b], axis=-1))

    bg = _bg()
    total_frames = 0
    for idx, fp in enumerate(frames):
        shot = Image.open(fp).convert("RGB")
        caption = captions.get(fp.name, captions.get(str(idx), ""))
        # 计算截图在 1920x1080 中的展示区域（避开标题与字幕）
        avail_w, avail_h = 1660, 820
        scale = min(avail_w / shot.width, avail_h / shot.height)
        sw, sh = int(shot.width * scale), int(shot.height * scale)
        base_shot = shot.resize((sw, sh), Image.LANCZOS)
        # 圆角边框
        rounded = Image.new("L", (sw, sh), 0)
        ImageDraw.Draw(rounded).rounded_rectangle([0, 0, sw - 1, sh - 1], radius=18, fill=255)
        frame_shot = Image.new("RGB", (sw, sh), (255, 255, 255))
        frame_shot.paste(base_shot, (0, 0), rounded)
        x_center, y_center = W // 2, 64 + 40 + (H - 64 - 150) // 2
        for k in range(n_frames):
            t = k / max(1, n_frames - 1)
            canvas = bg.copy()
            d = ImageDraw.Draw(canvas)
            # 顶部标题
            d.rectangle([0, 0, W, 78], fill=(15, 23, 42))
            d.text((46, 18), "水果成熟度智能检测系统 · YOLOv8 · 界面演示", font=title_font, fill=(248, 250, 252))
            d.text((W - 260, 28), f"片段 {idx + 1}/{len(frames)}", font=small_font, fill=(253, 186, 116))
            # 推近效果
            zoom = 1.0 + 0.035 * t
            cw, ch = int(sw / zoom), int(sh / zoom)
            cx0, cy0 = (sw - cw) // 2, (sh - ch) // 2
            view = frame_shot.crop((cx0, cy0, cx0 + cw, cy0 + ch)).resize((sw, sh), Image.BILINEAR)
            px, py = x_center - sw // 2, y_center - sh // 2
            # 阴影与细边框
            d.rounded_rectangle([px - 5, py - 5, px + sw + 5, py + sh + 5], radius=22, fill=(30, 41, 59), outline=(251, 146, 60), width=2)
            canvas.paste(view, (px, py))
            # 底部字幕
            d.rectangle([0, H - 128, W, H], fill=(15, 23, 42))
            d.rectangle([0, H - 128, W, H - 124], fill=(245, 158, 11))
            if caption:
                d.text((60, H - 96), caption, font=cap_font, fill=(248, 250, 252))
            d.text((W - 360, H - 48), "合成数据演示 · 不代表真实场景精度", font=small_font, fill=(148, 163, 184))
            writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            total_frames += 1
    writer.release()
    ok = transcode_h264(raw, out_path)
    if ok:
        raw.unlink(missing_ok=True)
    else:
        raw.replace(out_path)
    return {"file": str(out_path), "frames": total_frames, "fps": fps, "duration_s": round(total_frames / fps, 2), "h264": bool(ok), "screenshots": [p.name for p in frames]}


def make_contact_sheet(screenshot_dir: Path, out_path: Path) -> str | None:
    files = sorted([p for p in screenshot_dir.glob("*.png") if p.is_file()])
    if not files:
        return None
    cols = 2
    tile_w, tile_h = 760, 520
    rows = int(np.ceil(len(files) / cols))
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (241, 245, 249))
    d = ImageDraw.Draw(sheet)
    font = get_pil_font(22, bold=True)
    for i, p in enumerate(files):
        im = Image.open(p).convert("RGB")
        im.thumbnail((tile_w - 24, tile_h - 60), Image.LANCZOS)
        r, c = divmod(i, cols)
        x0, y0 = c * tile_w + 12, r * tile_h + 12
        d.rectangle([x0, y0, x0 + tile_w - 24, y0 + tile_h - 24], fill=(255, 255, 255), outline=(203, 213, 225))
        d.text((x0 + 12, y0 + 10), p.name, font=font, fill=(15, 23, 42))
        sheet.paste(im, (x0 + 12, y0 + 48))
    ensure_dir(out_path.parent)
    sheet.save(out_path, quality=90)
    return str(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成演示视频素材（示例图片/视频/前后对比/界面录屏片段）")
    parser.add_argument("--model", default=None, help="权重路径（默认 weights/best.pt）")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--skip-walkthrough", action="store_true", help="跳过界面截图序列合成录屏")
    parser.add_argument("--skip-detected-video", action="store_true", help="跳过带标注演示视频生成")
    args = parser.parse_args()

    examples_dir = ensure_dir(ROOT / "examples")
    docs_assets = ensure_dir(ROOT / "docs" / "demo_assets")
    model_path = find_model_path(args.model)
    detector = FruitDetector(model_path, imgsz=args.imgsz, device="cpu")
    dataset_dir = ROOT / "dataset"

    print("[1/5] 挑选示例图片 ...")
    images = select_demo_images(dataset_dir, n=6)
    demo_images: list[Path] = []
    for i, src in enumerate(images, start=1):
        dst = examples_dir / f"demo_{i:02d}.jpg"
        shutil.copy2(src, dst)
        demo_images.append(dst)
    print(f"  已复制 {len(demo_images)} 张到 examples/")

    print("[2/5] 生成示例输入视频 ...")
    # 让目标最丰富的 demo_01 放在视频最后，便于演示“末帧统计”与画面一致
    video_images = demo_images[1:] + demo_images[:1] if len(demo_images) > 1 else demo_images
    video_info = make_raw_demo_video(video_images, examples_dir / "demo_video.mp4")
    shutil.copy2(examples_dir / "demo_video.mp4", docs_assets / "demo_input.mp4")
    print(f"  {video_info}")

    print("[3/5] 生成检测前后对比图 ...")
    before_after = make_before_after(detector, demo_images, docs_assets, conf=args.conf, iou=args.iou)
    for item in before_after:
        print(f"  {item['file']}  检出 {item['detections']} 个")

    detected_video = None
    if not args.skip_detected_video:
        print("[4/5] 生成带标注演示视频（detect_fps=12）...")
        detected_video = process_video(
            detector, examples_dir / "demo_video.mp4", docs_assets / "demo_detected.mp4",
            conf=args.conf, iou=args.iou, detect_fps=12.0,
        )
        print(f"  帧数 {detected_video['frames']}，耗时 {detected_video['elapsed_s']}s，H.264={detected_video['h264']}")
    else:
        print("[4/5] 跳过带标注演示视频")

    walkthrough = None
    frames_dir = ROOT / "docs" / "screenshots" / "walkthrough_frames"
    if not args.skip_walkthrough and frames_dir.is_dir() and any(frames_dir.glob("*.png")):
        print("[5/5] 合成界面录屏片段（截图序列 -> MP4）...")
        walkthrough = build_walkthrough_video(frames_dir, docs_assets / "gradio_walkthrough.mp4", frames_dir / "captions.json")
        print(f"  {walkthrough}")
    else:
        print("[5/5] 未找到界面截图序列，跳过录屏片段合成（运行 scripts/capture_screenshots.py 生成后重试）")

    contact = make_contact_sheet(ROOT / "docs" / "screenshots", docs_assets / "contact_sheet.jpg")

    manifest = {
        "generated_at": now_iso(),
        "note": "演示视频剪辑素材；合成数据仅用于验证链路。",
        "examples": [str(p) for p in demo_images],
        "demo_input_video": str(examples_dir / "demo_video.mp4"),
        "before_after": before_after,
        "demo_detected_video": detected_video,
        "walkthrough_video": walkthrough,
        "contact_sheet": contact,
    }
    save_json(manifest, docs_assets / "assets.json")
    print("演示素材生成完成：docs/demo_assets/assets.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

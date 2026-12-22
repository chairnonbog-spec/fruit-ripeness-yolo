#!/usr/bin/env python3
"""数据集统计与可视化：类别分布、各 split 实例数、框尺寸统计、样例网格图。

输出：
    reports/dataset_stats.json
    reports/dataset_class_distribution.png
    reports/dataset_samples.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classes import (  # noqa: E402
    CLASS_NAMES,
    FRUITS,
    FRUIT_CN,
    MATURITIES,
    MATURITY_CN,
    MATURITY_COLORS_HEX,
    load_class_names,
    parse_class_name,
)
from src.dataset_utils import SPLITS, _read_label_lines, list_images, load_manifest, yolo_to_xyxy  # noqa: E402
from src.drawing import draw_ground_truth  # noqa: E402
from src.fonts import get_matplotlib_font, get_pil_font  # noqa: E402
from src.utils import ensure_dir, now_iso, save_json  # noqa: E402


def collect_objects(dataset_dir: Path, class_names: list[str]) -> dict[str, list[dict[str, Any]]]:
    """返回 {split: [{stem, image_path, class_id, xyxy, w, h, norm_w, norm_h, ...}]}。"""
    manifest = load_manifest(dataset_dir)
    result: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    for split in SPLITS:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        if not img_dir.is_dir():
            continue
        manifest_files = {}
        if manifest:
            for f in manifest.get("splits", {}).get(split, {}).get("files", []):
                manifest_files[f["stem"]] = f
        for img_path in list_images(img_dir):
            w, h = None, None
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
            except Exception:
                continue
            mf = manifest_files.get(img_path.stem)
            if mf and mf.get("objects"):
                for obj in mf["objects"]:
                    cid = int(obj["class_id"])
                    if "bbox_xyxy" in obj:
                        xyxy = [float(v) for v in obj["bbox_xyxy"]]
                    else:
                        cx, cy, bw, bh = obj["bbox_norm"]
                        xyxy = list(yolo_to_xyxy(cx, cy, bw, bh, w, h))
                    x1, y1, x2, y2 = xyxy
                    result[split].append(
                        {
                            "stem": img_path.stem,
                            "image_path": str(img_path),
                            "class_id": cid,
                            "class_name": class_names[cid] if 0 <= cid < len(class_names) else str(cid),
                            "xyxy": xyxy,
                            "norm_w": (x2 - x1) / w,
                            "norm_h": (y2 - y1) / h,
                            "width_px": x2 - x1,
                            "height_px": y2 - y1,
                            "image_w": w,
                            "image_h": h,
                        }
                    )
            else:
                for cid, cx, cy, bw, bh in _read_label_lines(lbl_dir / f"{img_path.stem}.txt"):
                    x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, bw, bh, w, h)
                    result[split].append(
                        {
                            "stem": img_path.stem,
                            "image_path": str(img_path),
                            "class_id": cid,
                            "class_name": class_names[cid] if 0 <= cid < len(class_names) else str(cid),
                            "xyxy": [x1, y1, x2, y2],
                            "norm_w": bw,
                            "norm_h": bh,
                            "width_px": x2 - x1,
                            "height_px": y2 - y1,
                            "image_w": w,
                            "image_h": h,
                        }
                    )
    return result


def make_plots(stats: dict[str, Any], out_dir: Path) -> list[str]:
    class_names = stats["class_names"]
    colors = {"train": "#2563EB", "val": "#F59E0B", "test": "#10B981"}
    title_font = get_matplotlib_font(15, bold=True)
    label_font = get_matplotlib_font(11, bold=False)
    tick_font = get_matplotlib_font(9, bold=False)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.65, 1.0]})

    ax = axes[0]
    x = np.arange(len(class_names))
    bottom = np.zeros(len(class_names))
    for split in SPLITS:
        vals = np.array([stats["by_split"][split]["by_class"].get(n, 0) for n in class_names])
        ax.bar(x, vals, bottom=bottom, label=split, color=colors[split], width=0.68, edgecolor="white", linewidth=0.6)
        bottom += vals
    for xi, total in zip(x, bottom):
        ax.text(xi, total + 2, str(int(total)), ha="center", va="bottom", fontsize=9, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=32, ha="right", fontproperties=tick_font)
    ax.set_ylabel("实例数（个）", fontproperties=label_font)
    ax.set_title("各类别实例数量（按 split 堆叠）", fontproperties=title_font, pad=12)
    ax.set_ylim(0, float(bottom.max()) * 1.24 if len(bottom) else 1.0)
    ax.legend(prop=tick_font, frameon=False, ncol=3, loc="upper right")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax2 = axes[1]
    mat_vals = [stats["by_maturity"].get(m, 0) for m in MATURITIES]
    mat_colors = [MATURITY_COLORS_HEX[m] for m in MATURITIES]
    bars = ax2.bar(range(len(MATURITIES)), mat_vals, color=mat_colors, width=0.58)
    for b, v in zip(bars, mat_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2, str(v), ha="center", va="bottom", fontsize=10, color="#334155")
    ax2.set_xticks(range(len(MATURITIES)))
    ax2.set_xticklabels([MATURITY_CN[m] for m in MATURITIES], fontproperties=label_font)
    ax2.set_ylabel("实例数（个）", fontproperties=label_font)
    ax2.set_title("成熟度分布", fontproperties=title_font, pad=12)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)

    fig.suptitle(
        f"水果成熟度数据集统计（{'SYNTHETIC 合成演示数据' if stats.get('synthetic') else '数据集'}，共 {stats['totals']['images']} 张 / {stats['totals']['instances']} 个目标）",
        fontproperties=get_matplotlib_font(14, bold=True),
        y=1.01,
    )
    fig.tight_layout()
    out = out_dir / "dataset_class_distribution.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [str(out)]


def make_sample_grid(dataset_dir: Path, class_names: list[str], out_path: Path, max_tiles: int = 9) -> str:
    manifest = load_manifest(dataset_dir)
    chosen: list[tuple[str, str, list[dict[str, Any]]]] = []
    seen_classes: set[int] = set()
    if manifest:
        for split in ("val", "test", "train"):
            for f in manifest.get("splits", {}).get(split, {}).get("files", []):
                objs = f.get("objects", [])
                if not objs:
                    continue
                primary = int(objs[0]["class_id"])
                if primary not in seen_classes:
                    seen_classes.add(primary)
                    chosen.append((split, f["stem"], objs))
                if len(chosen) >= max_tiles:
                    break
            if len(chosen) >= max_tiles:
                break
    # 补齐
    if len(chosen) < max_tiles:
        existing = {c[1] for c in chosen}
        for split in ("val", "test", "train"):
            for img_path in list_images(dataset_dir / "images" / split):
                if img_path.stem in existing:
                    continue
                lines = _read_label_lines(dataset_dir / "labels" / split / f"{img_path.stem}.txt")
                objs = [{"class_id": c, "bbox_norm": [cx, cy, bw, bh]} for c, cx, cy, bw, bh in lines]
                if objs:
                    chosen.append((split, img_path.stem, objs))
                    existing.add(img_path.stem)
                if len(chosen) >= max_tiles:
                    break
            if len(chosen) >= max_tiles:
                break

    tile_w, tile_h = 480, 360
    caption_h = 34
    cols = 3
    rows = max(1, int(np.ceil(len(chosen) / cols)))
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + caption_h)), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    cap_font = get_pil_font(17, bold=True)
    for idx, (split, stem, objs) in enumerate(chosen):
        img_path = dataset_dir / "images" / split / f"{stem}.jpg"
        if not img_path.exists():
            img_path = dataset_dir / "images" / split / f"{stem}.png"
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        annotated = draw_ground_truth(img, objs, class_names=class_names, show_panel=False)
        tile = cv2.resize(annotated, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w, r * (tile_h + caption_h)
        canvas.paste(Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)), (x0, y0 + caption_h))
        names = [class_names[int(o["class_id"])] for o in objs if 0 <= int(o["class_id"]) < len(class_names)]
        caption = f"{split}/{stem}  |  " + ", ".join(names[:3]) + ("..." if len(names) > 3 else "")
        draw.rectangle([x0, y0, x0 + tile_w, y0 + caption_h], fill=(15, 23, 42))
        draw.text((x0 + 10, y0 + 6), caption, font=cap_font, fill=(248, 250, 252))
    ensure_dir(out_path.parent)
    canvas.save(out_path, quality=92)
    return str(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="数据集统计与可视化")
    parser.add_argument("--dataset", default=str(ROOT / "dataset"), help="数据集根目录")
    parser.add_argument("--data", default=str(ROOT / "data.yaml"), help="data.yaml 路径")
    parser.add_argument("--reports", default=str(ROOT / "reports"), help="输出目录（默认 reports）")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    out_dir = ensure_dir(args.reports)
    class_names = load_class_names(args.data)
    objects_by_split = collect_objects(dataset_dir, class_names)
    manifest = load_manifest(dataset_dir)

    by_split: dict[str, Any] = {}
    total_by_class = {name: 0 for name in class_names}
    by_maturity = {m: 0 for m in MATURITIES}
    by_fruit = {f: 0 for f in FRUITS}
    all_w: list[float] = []
    all_h: list[float] = []
    all_wh: list[float] = []
    total_images = 0

    for split in SPLITS:
        img_dir = dataset_dir / "images" / split
        n_images = len(list_images(img_dir))
        total_images += n_images
        objs = objects_by_split[split]
        cls_counter = Counter(o["class_name"] for o in objs)
        mat_counter = Counter(parse_class_name(o["class_name"])["maturity"] for o in objs)
        fruit_counter = Counter(parse_class_name(o["class_name"])["fruit"] for o in objs)
        for o in objs:
            if o["class_name"] in total_by_class:
                total_by_class[o["class_name"]] += 1
            m = parse_class_name(o["class_name"])["maturity"]
            if m in by_maturity:
                by_maturity[m] += 1
            f = parse_class_name(o["class_name"])["fruit"]
            if f in by_fruit:
                by_fruit[f] += 1
            all_w.append(o["norm_w"])
            all_h.append(o["norm_h"])
            all_wh.append(o["norm_w"] * o["norm_h"])
        by_split[split] = {
            "images": n_images,
            "instances": len(objs),
            "objects_per_image": round(len(objs) / max(1, n_images), 2),
            "by_class": {name: int(cls_counter.get(name, 0)) for name in class_names},
            "by_maturity": {m: int(mat_counter.get(m, 0)) for m in MATURITIES},
            "by_fruit": {f: int(fruit_counter.get(f, 0)) for f in FRUITS},
        }

    def _stat(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"mean": 0.0, "min": 0.0, "max": 0.0, "median": 0.0}
        arr = np.array(vals, dtype=float)
        return {
            "mean": round(float(arr.mean()), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
            "median": round(float(np.median(arr)), 4),
        }

    synthetic = True
    if manifest is not None:
        synthetic = bool(manifest.get("synthetic", True))
    stats = {
        "generated_at": now_iso(),
        "dataset_dir": str(dataset_dir.resolve()),
        "synthetic": synthetic,
        "note": "程序化合成演示数据集，仅用于验证全链路，不代表真实场景精度。" if synthetic else "",
        "class_names": class_names,
        "totals": {
            "images": total_images,
            "instances": sum(total_by_class.values()),
            "objects_per_image": round(sum(total_by_class.values()) / max(1, total_images), 2),
        },
        "by_class": total_by_class,
        "by_maturity": by_maturity,
        "by_fruit": by_fruit,
        "by_split": by_split,
        "bbox_norm_stats": {
            "width": _stat(all_w),
            "height": _stat(all_h),
            "area": _stat(all_wh),
        },
        "split_manifest": {
            "seed": manifest.get("seed"),
            "ratios": manifest.get("ratios"),
        } if manifest else None,
    }
    save_json(stats, out_dir / "dataset_stats.json")
    plots = make_plots(stats, out_dir)
    sample_grid = make_sample_grid(dataset_dir, class_names, out_dir / "dataset_samples.jpg")
    stats["artifacts"] = {"class_distribution": plots[0], "samples": sample_grid}
    save_json(stats, out_dir / "dataset_stats.json")

    print("=" * 60)
    print(f"数据集统计（{'SYNTHETIC 合成数据' if synthetic else '数据'}）")
    print(f"图片总数: {total_images}   目标实例: {stats['totals']['instances']}   平均每图: {stats['totals']['objects_per_image']}")
    for split, info in by_split.items():
        print(f"  - {split:5s}: {info['images']:4d} 张 / {info['instances']:4d} 实例")
    print("类别分布:")
    for name in class_names:
        print(f"  - {name:16s}: {total_by_class[name]}")
    print("成熟度分布:", {MATURITY_CN[m]: by_maturity[m] for m in MATURITIES})
    print(f"框宽(归一化) 均值/最小/最大: {stats['bbox_norm_stats']['width']}")
    print(f"图表: {plots[0]}")
    print(f"样例网格: {sample_grid}")
    print(f"统计 JSON: {out_dir / 'dataset_stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

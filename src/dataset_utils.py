"""数据集工具：标注校验、YOLO 坐标转换、划分与清单读取。"""
from __future__ import annotations

import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def list_images(directory: str | Path) -> list[Path]:
    d = Path(directory)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    return (cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return cx, cy, w, h


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


def validate_dataset(
    dataset_dir: str | Path,
    class_names: list[str],
    splits: tuple[str, ...] = SPLITS,
    allow_empty: bool = False,
    duplicate_iou: float = 0.85,
    check_images: bool = True,
) -> dict[str, Any]:
    """检查 YOLO 数据集：类别越界、坐标越界、空标注、重复框、格式错误、文件缺失等。"""
    root = Path(dataset_dir)
    nc = len(class_names)
    issues: list[dict[str, Any]] = []
    counts_by_type: Counter[str] = Counter()
    split_reports: dict[str, Any] = {}
    total_images = total_boxes = total_labels = 0

    def add_issue(kind: str, severity: str, file: str, message: str, line: int | None = None) -> None:
        issues.append({"type": kind, "severity": severity, "file": file, "line": line, "message": message})
        counts_by_type[kind] += 1

    for split in splits:
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        images = list_images(img_dir)
        # labelImg 可能在 labels 目录生成 classes.txt / predefined_classes.txt，忽略它们
        labels = (
            sorted(p for p in lbl_dir.glob("*.txt") if p.name.lower() not in {"classes.txt", "predefined_classes.txt"})
            if lbl_dir.is_dir() else []
        )
        img_stems = {p.stem: p for p in images}
        lbl_stems = {p.stem: p for p in labels}
        boxes_in_split = 0

        for stem in sorted(set(img_stems) - set(lbl_stems)):
            add_issue("missing_label", "error", str(img_stems[stem].relative_to(root)), "图片缺少同名 txt 标注文件")
        for stem in sorted(set(lbl_stems) - set(img_stems)):
            add_issue("orphan_label", "error", str(lbl_stems[stem].relative_to(root)), "标注文件缺少同名图片")

        for stem in sorted(set(img_stems) & set(lbl_stems)):
            img_path, lbl_path = img_stems[stem], lbl_stems[stem]
            img_rel = str(img_path.relative_to(root))
            lbl_rel = str(lbl_path.relative_to(root))
            if check_images:
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                except Exception as exc:  # noqa: BLE001
                    add_issue("bad_image", "error", img_rel, f"图片无法读取: {exc}")
            try:
                raw_lines = lbl_path.read_text(encoding="utf-8").splitlines()
            except Exception as exc:  # noqa: BLE001
                add_issue("bad_label_file", "error", lbl_rel, f"标注文件无法读取: {exc}")
                continue
            parsed: list[tuple[int, int, int, tuple[float, float, float, float]]] = []  # (line_no, cls, line_idx, xyxy)
            line_idx = 0
            for line_no, raw in enumerate(raw_lines, start=1):
                text = raw.strip()
                if not text:
                    continue
                parts = text.split()
                if len(parts) != 5:
                    add_issue("bad_format", "error", lbl_rel, f"每行应为 5 列（class cx cy w h），实际 {len(parts)} 列: {text!r}", line_no)
                    line_idx += 1
                    continue
                try:
                    cls = int(parts[0])
                except ValueError:
                    add_issue("bad_class", "error", lbl_rel, f"类别编号不是整数: {parts[0]!r}", line_no)
                    line_idx += 1
                    continue
                if cls < 0 or cls >= nc:
                    add_issue("class_out_of_range", "error", lbl_rel, f"类别越界: class_id={cls}，有效范围 0..{nc - 1}", line_no)
                try:
                    cx, cy, w, h = (float(v) for v in parts[1:])
                except ValueError:
                    add_issue("bad_format", "error", lbl_rel, f"坐标不是数字: {parts[1:]!r}", line_no)
                    line_idx += 1
                    continue
                if not all(math.isfinite(v) for v in (cx, cy, w, h)):
                    add_issue("bad_format", "error", lbl_rel, "坐标包含 NaN/Inf", line_no)
                    line_idx += 1
                    continue
                total_boxes += 1
                boxes_in_split += 1
                eps = 1e-4
                x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
                if w <= 0 or h <= 0:
                    add_issue("degenerate_box", "error", lbl_rel, f"框宽高必须大于 0: w={w}, h={h}", line_no)
                if (
                    cx < -eps or cx > 1 + eps or cy < -eps or cy > 1 + eps
                    or w > 1 + eps or h > 1 + eps
                    or x1 < -eps or y1 < -eps or x2 > 1 + eps or y2 > 1 + eps
                ):
                    add_issue("coord_out_of_range", "error", lbl_rel, f"归一化坐标越界: cx={cx}, cy={cy}, w={w}, h={h}（要求框在 [0,1] 内）", line_no)
                parsed.append((line_no, cls, line_idx, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
                line_idx += 1
            if line_idx == 0:
                sev = "warning" if allow_empty else "error"
                add_issue("empty_label", sev, lbl_rel, "空标注文件（没有任何目标框）")
            # 重复框：同类且 IoU 超过阈值
            for i in range(len(parsed)):
                for j in range(i + 1, len(parsed)):
                    ln_i, cls_i, _, box_i = parsed[i]
                    ln_j, cls_j, _, box_j = parsed[j]
                    if cls_i != cls_j:
                        continue
                    iou = _box_iou(box_i, box_j)
                    if iou >= duplicate_iou:
                        add_issue("duplicate_box", "error", lbl_rel, f"疑似重复框: 第 {ln_i} 行与第 {ln_j} 行同类(class={cls_i})且 IoU={iou:.3f} >= {duplicate_iou}", ln_j)

        total_images += len(images)
        total_labels += len(labels)
        split_reports[split] = {
            "images": len(images),
            "labels": len(labels),
            "boxes": boxes_in_split,
            "missing_label": sum(1 for i in issues if i["type"] == "missing_label" and i["file"].startswith(f"images/{split}/")),
            "empty_label": sum(1 for i in issues if i["type"] == "empty_label" and i["file"].startswith(f"labels/{split}/")),
        }

    error_count = sum(1 for i in issues if i["severity"] == "error")
    warning_count = len(issues) - error_count
    return {
        "dataset_dir": str(root),
        "splits": list(splits),
        "nc": nc,
        "class_names": list(class_names),
        "summary": {
            "images_checked": total_images,
            "labels_checked": total_labels,
            "boxes_checked": total_boxes,
            "issues_total": len(issues),
            "errors": error_count,
            "warnings": warning_count,
            "counts_by_type": dict(sorted(counts_by_type.items())),
            "passed": error_count == 0,
        },
        "split_reports": split_reports,
        "issues": issues,
    }


def _read_label_lines(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    out: list[tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return out
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        try:
            out.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
        except ValueError:
            continue
    return out


def _read_source_manifest(source_dir: Path) -> dict[str, dict[str, Any]]:
    """读取 generator 输出的 manifest.jsonl，按 stem 建立索引。"""
    index: dict[str, dict[str, Any]] = {}
    mf = source_dir / "manifest.jsonl"
    if mf.exists():
        for line in mf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            stem = Path(rec.get("image", "")).stem
            if stem:
                index[stem] = rec
    return index


def split_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
    stratify: bool = True,
    move: bool = False,
    clean: bool = True,
    remove_source: bool = False,
) -> dict[str, Any]:
    """把 source_dir/{images,labels} 按比例划分到 output_dir/{images,labels}/{train,val,test}。

    默认按主类别（第一行标注的类别）分层抽样，保证各 split 类别分布接近。
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train/val/test 比例之和必须为 1.0")
    src = Path(source_dir)
    out = Path(output_dir)
    img_dir, lbl_dir = src / "images", src / "labels"
    images = list_images(img_dir)
    if not images:
        raise FileNotFoundError(f"源目录没有图片: {img_dir}")
    missing = [p.name for p in images if not (lbl_dir / f"{p.stem}.txt").exists()]
    if missing:
        raise FileNotFoundError(f"以下图片缺少标注文件，请先检查: {missing[:10]}")

    # 清理旧划分目录
    if clean:
        for split in SPLITS:
            for sub in ("images", "labels"):
                d = out / sub / split
                if d.exists():
                    shutil.rmtree(d)

    source_manifest = _read_source_manifest(src)
    # 读取每张图的主类别用于分层
    records: list[dict[str, Any]] = []
    for p in images:
        lines = _read_label_lines(lbl_dir / f"{p.stem}.txt")
        primary = lines[0][0] if lines else -1
        records.append({"stem": p.stem, "image": p, "primary": primary, "lines": lines})

    rng = random.Random(seed)
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    if stratify:
        for rec in records:
            groups[rec["primary"]].append(rec)
    else:
        groups[0] = records

    assigned: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    for key in sorted(groups.keys()):
        group = groups[key]
        rng.shuffle(group)
        n = len(group)
        n_val = int(round(n * val_ratio))
        n_test = int(round(n * test_ratio))
        if n >= 3:
            n_val = max(1, n_val) if val_ratio > 0 else 0
            n_test = max(1, n_test) if test_ratio > 0 else 0
        while n_val + n_test > n:
            if n_val >= n_test and n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                break
        n_train = n - n_val - n_test
        assigned["train"].extend(group[:n_train])
        assigned["val"].extend(group[n_train : n_train + n_val])
        assigned["test"].extend(group[n_train + n_val :])

    # 复制/移动文件并写清单
    manifest_splits: dict[str, Any] = {}
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        entries = sorted(assigned[split], key=lambda r: r["stem"])
        files = []
        instances = 0
        class_counter: Counter[int] = Counter()
        for rec in entries:
            src_img, src_lbl = rec["image"], lbl_dir / f"{rec['image'].stem}.txt"
            dst_img = out / "images" / split / src_img.name
            dst_lbl = out / "labels" / split / src_lbl.name
            if move:
                shutil.move(str(src_img), str(dst_img))
                shutil.move(str(src_lbl), str(dst_lbl))
            else:
                shutil.copy2(src_img, dst_img)
                shutil.copy2(src_lbl, dst_lbl)
            lines = rec["lines"]
            instances += len(lines)
            for ln in lines:
                class_counter[ln[0]] += 1
            src_rec = source_manifest.get(rec["stem"], {})
            objects = src_rec.get("objects")
            if objects is None:
                objects = [
                    {"class_id": cid, "bbox_norm": [cx, cy, w, h]} for cid, cx, cy, w, h in lines
                ]
            files.append(
                {
                    "stem": rec["stem"],
                    "image": f"images/{split}/{src_img.name}",
                    "label": f"labels/{split}/{src_lbl.name}",
                    "objects": objects,
                }
            )
        manifest_splits[split] = {
            "images": len(entries),
            "instances": instances,
            "class_counts": {str(k): v for k, v in sorted(class_counter.items())},
            "files": files,
        }

    summary_src = src / "summary.json"
    meta_src = json.loads(summary_src.read_text(encoding="utf-8")) if summary_src.exists() else {}
    # 只有生成器明确标记 synthetic=true 才视为合成数据；实拍/自定义数据默认 synthetic=false
    is_synthetic = bool(meta_src.get("synthetic", False))
    manifest = {
        "name": meta_src.get("name", "fruit-ripeness-dataset"),
        "synthetic": is_synthetic,
        "source_dir": str(src),
        "output_dir": str(out),
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "stratified_by": "primary_class" if stratify else None,
        "totals": {
            "images": sum(manifest_splits[s]["images"] for s in SPLITS),
            "instances": sum(manifest_splits[s]["instances"] for s in SPLITS),
        },
        "splits": manifest_splits,
        "generator_summary": meta_src,
        "note": "synthetic 程序化合成演示数据集，仅用于跑通训练/评估/演示链路，不代表真实场景精度。" if is_synthetic else "",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if meta_src:
        (out / "summary.json").write_text(json.dumps(meta_src, ensure_ascii=False, indent=2), encoding="utf-8")
    elif (out / "summary.json").exists():
        (out / "summary.json").unlink()
    if is_synthetic:
        (out / "SYNTHETIC_DATASET.txt").write_text(
            "本数据集为程序化生成的 SYNTHETIC（合成）水果成熟度演示数据集。\n"
            "仅用于验证 YOLOv8 训练、评估与 Gradio 演示全链路，不代表真实场景检测精度。\n"
            "真实课程项目请使用手机拍摄 + labelImg 标注的数据替换本数据集（见 docs/annotation_guide.md）。\n",
            encoding="utf-8",
        )
    else:
        # 清理旧的合成数据标记，避免实拍数据被误认为 synthetic
        (out / "SYNTHETIC_DATASET.txt").unlink(missing_ok=True)
        (out / "CUSTOM_DATASET.txt").write_text(
            "本数据集由用户提供（实拍/自定义数据）并按 scripts/split_dataset.py 划分。\n"
            "请在 data.yaml 中把 synthetic 设为 false，并确认图片来自真实拍摄、已按 docs/annotation_guide.md 标注。\n",
            encoding="utf-8",
        )
    if remove_source and src.exists():
        shutil.rmtree(src)
    return {
        "output_dir": str(out),
        "totals": manifest["totals"],
        "splits": {s: {"images": manifest_splits[s]["images"], "instances": manifest_splits[s]["instances"]} for s in SPLITS},
        "manifest": str(out / "manifest.json"),
    }


def load_manifest(dataset_dir: str | Path) -> dict[str, Any] | None:
    p = Path(dataset_dir) / "manifest.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))

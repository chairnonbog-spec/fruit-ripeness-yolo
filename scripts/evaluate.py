#!/usr/bin/env python3
"""在 val/test 上评估训练好的模型，输出真实指标 metrics.json、图表与预测可视化。

输出（默认写入 reports/）：
    metrics.json               总体 mAP50 / mAP50-95 / P / R、每类 P/R/AP、混淆矩阵、训练信息
    per_class_metrics.csv      每类指标表
    confusion_matrix.png / confusion_matrix_normalized.png
    PR_curve.png / P_curve.png / R_curve.png / F1_curve.png
    val_batch0_labels.jpg / val_batch0_pred.jpg（Ultralytics 验证可视化）
    predictions/*.jpg          模型预测可视化（按成熟度着色）
    prediction_grid.jpg        预测结果网格图

示例：
    python scripts/evaluate.py --model weights/best.pt --data data.yaml --split val
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classes import CLASS_NAMES, load_class_names, parse_class_name  # noqa: E402
from src.dataset_utils import _read_label_lines, list_images, load_manifest  # noqa: E402
from src.fonts import get_pil_font  # noqa: E402
from src.inference import FruitDetector  # noqa: E402
from src.utils import ensure_dir, find_model_path, get_env_info, load_json, now_iso, rel_to_project, save_json  # noqa: E402


def _select_diverse_images(dataset_dir: Path, split: str, class_names: list[str], max_n: int = 8) -> list[Path]:
    manifest = load_manifest(dataset_dir)
    chosen: list[Path] = []
    seen_classes: set[int] = set()
    if manifest:
        for f in manifest.get("splits", {}).get(split, {}).get("files", []):
            objs = f.get("objects", [])
            if not objs:
                continue
            primary = int(objs[0]["class_id"])
            if primary not in seen_classes:
                seen_classes.add(primary)
                p = dataset_dir / f["image"]
                if p.exists():
                    chosen.append(p)
            if len(chosen) >= max_n:
                break
    if len(chosen) < max_n:
        existing = {p.stem for p in chosen}
        for p in list_images(dataset_dir / "images" / split):
            if p.stem in existing:
                continue
            lines = _read_label_lines(dataset_dir / "labels" / split / f"{p.stem}.txt")
            if lines and lines[0][0] not in seen_classes:
                seen_classes.add(lines[0][0])
                chosen.append(p)
                existing.add(p.stem)
            if len(chosen) >= max_n:
                break
    if len(chosen) < max_n:
        existing = {p.stem for p in chosen}
        for p in list_images(dataset_dir / "images" / split):
            if p.stem not in existing:
                chosen.append(p)
                existing.add(p.stem)
            if len(chosen) >= max_n:
                break
    return chosen[:max_n]


def compute_operating_point_confusion_matrix(
    detector: "FruitDetector",
    dataset_dir: Path,
    split: str,
    class_names: list[str],
    conf: float = 0.25,
    iou: float = 0.45,
    match_iou: float = 0.5,
) -> dict[str, Any]:
    """在业务阈值（默认 conf=0.25、NMS IoU=0.45、匹配 IoU=0.5）下统计混淆矩阵。

    Ultralytics 的 mAP 验证使用 conf=0.001，会产生大量低置信度假阳性，背景列数值很大不便阅读；
    这里额外给出业务阈值下的矩阵，便于报告展示与阈值分析。行=预测，列=真实，最后一行为漏检/最后列为误检。
    """
    nc = len(class_names)
    matrix = np.zeros((nc + 1, nc + 1), dtype=np.int64)
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    for img_path in list_images(img_dir):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes, gt_cls = [], []
        for cid, cx, cy, bw, bh in _read_label_lines(lbl_dir / f"{img_path.stem}.txt"):
            x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
            if 0 <= cid < nc:
                gt_boxes.append([x1, y1, x2, y2])
                gt_cls.append(cid)
        dets = detector.detect(img, conf=conf, iou=iou)
        pred_boxes = [d["xyxy"] for d in dets]
        pred_cls = [int(d["class_id"]) for d in dets]
        if not gt_boxes and not pred_boxes:
            continue
        pairs: list[tuple[float, int, int]] = []
        for gi, g in enumerate(gt_boxes):
            for pi, p in enumerate(pred_boxes):
                ix1, iy1 = max(g[0], p[0]), max(g[1], p[1])
                ix2, iy2 = min(g[2], p[2]), min(g[3], p[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_g = max(0.0, g[2] - g[0]) * max(0.0, g[3] - g[1])
                area_p = max(0.0, p[2] - p[0]) * max(0.0, p[3] - p[1])
                iou_val = inter / max(area_g + area_p - inter, 1e-9)
                if iou_val >= match_iou:
                    pairs.append((iou_val, gi, pi))
        pairs.sort(reverse=True)
        used_g: set[int] = set()
        used_p: set[int] = set()
        for _, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            matrix[pred_cls[pi], gt_cls[gi]] += 1
        for gi in range(len(gt_boxes)):
            if gi not in used_g:
                matrix[nc, gt_cls[gi]] += 1  # 漏检 FN
        for pi in range(len(pred_boxes)):
            if pi not in used_p:
                matrix[pred_cls[pi], nc] += 1  # 误检 FP
    total = int(matrix.sum())
    return {
        "labels": list(class_names) + ["background"],
        "matrix": matrix.tolist(),
        "matrix_normalized": np.round(matrix / max(total, 1), 6).tolist(),
        "rows": "predicted",
        "cols": "ground_truth",
        "operating_point": {"conf": conf, "iou": iou, "match_iou": match_iou},
        "note": "业务阈值下的混淆矩阵：matrix[预测类别][真实类别]；最后一行 background=漏检(FN)，最后一列 background=误检(FP)。",
    }


def _plot_confusion_matrix(cm: dict[str, Any], out_path: Path, title: str) -> None:
    labels = cm["labels"]
    mat = np.array(cm["matrix"], dtype=float)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm = np.divide(mat, np.where(row_sums == 0, 1, row_sums))
    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("True / Ground Truth", fontsize=11)
    ax.set_ylabel("Predicted", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] == 0:
                continue
            color = "white" if norm[i, j] > 0.55 else "#0f172a"
            ax.text(j, i, f"{int(mat[i, j])}\n{norm[i, j] * 100:.1f}%", ha="center", va="center", fontsize=7.5, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized ratio")
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _make_prediction_grid(items: list[tuple[Path, np.ndarray, dict[str, Any]]], out_path: Path, class_names: list[str]) -> None:
    if not items:
        return
    tile_w, tile_h = 480, 360
    caption_h = 36
    cols = min(4, len(items))
    rows = int(np.ceil(len(items) / cols))
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + caption_h)), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    font = get_pil_font(17, bold=True)
    for idx, (path, annotated_bgr, stats) in enumerate(items):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w, r * (tile_h + caption_h)
        tile = cv2.resize(annotated_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        canvas.paste(Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)), (x0, y0 + caption_h))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + caption_h], fill=(15, 23, 42))
        caption = f"{path.stem}  |  检出 {stats['total']} 个"
        draw.text((x0 + 10, y0 + 7), caption, font=font, fill=(248, 250, 252))
    ensure_dir(out_path.parent)
    canvas.save(out_path, quality=92)


def main() -> int:
    parser = argparse.ArgumentParser(description="评估 YOLOv8 水果成熟度模型并输出 metrics.json")
    parser.add_argument("--model", default=None, help="权重路径（默认 weights/best.pt）")
    parser.add_argument("--data", default=str(ROOT / "data.yaml"), help="data.yaml 路径")
    parser.add_argument("--split", default="val", choices=["val", "test", "train"], help="评估划分（默认 val）")
    parser.add_argument("--imgsz", type=int, default=416, help="推理尺寸（默认 416，与训练一致）")
    parser.add_argument("--batch", type=int, default=8, help="验证 batch")
    parser.add_argument("--device", default="cpu", help="cpu / 0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.001, help="验证时低置信度阈值（mAP 计算标准做法）")
    parser.add_argument("--iou", type=float, default=0.6, help="验证 NMS IoU 阈值")
    parser.add_argument("--pred-conf", type=float, default=0.25, help="预测可视化使用的置信度阈值")
    parser.add_argument("--pred-iou", type=float, default=0.45, help="预测可视化使用的 IoU 阈值")
    parser.add_argument("--max-pred-images", type=int, default=8, help="预测可视化图片数量")
    parser.add_argument("--reports", default=str(ROOT / "reports"), help="输出目录（默认 reports）")
    parser.add_argument("--output", default=None, help="metrics.json 路径（默认 reports/metrics.json）")
    parser.add_argument("--skip-predictions", action="store_true", help="跳过预测可视化")
    args = parser.parse_args()

    data_path = Path(args.data).resolve()
    if not data_path.exists():
        print(f"[错误] 找不到 data.yaml: {data_path}")
        return 1
    data_cfg = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    # 由 data.yaml 的 train 路径反推数据集根目录（例如 dataset/images/train -> dataset）
    train_value = data_cfg.get("train", "dataset/images/train")
    if isinstance(train_value, (list, tuple)):
        train_value = train_value[0] if train_value else "dataset/images/train"
    dataset_dir = (data_path.parent / str(train_value)).resolve().parent.parent
    class_names = load_class_names(data_path)
    model_path = find_model_path(args.model) if args.model else find_model_path()
    reports_dir = ensure_dir(args.reports)
    metrics_path = Path(args.output) if args.output else reports_dir / "metrics.json"
    ensure_dir(metrics_path.parent)

    from ultralytics import YOLO

    print(f"[信息] 评估模型: {model_path}")
    print(f"[信息] 数据集: {data_path}  split={args.split}  imgsz={args.imgsz}  device={args.device}")
    t0 = time.time()
    model = YOLO(str(model_path))
    eval_project = ensure_dir(ROOT / "runs" / "eval")
    eval_name = f"{args.split}_{time.strftime('%Y%m%d_%H%M%S')}"
    metrics = model.val(
        data=str(data_path),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        conf=args.conf,
        iou=args.iou,
        plots=True,
        save_json=False,
        project=str(eval_project),
        name=eval_name,
        exist_ok=True,
        verbose=True,
    )
    eval_dir = Path(getattr(metrics, "save_dir", eval_project / eval_name))
    elapsed_eval = time.time() - t0

    # 拷贝 Ultralytics 评估图表到 reports/（兼容 BoxPR_curve.png 与 PR_curve.png 两种命名）
    copied: dict[str, str] = {}
    copied_sources: set[str] = set()
    plot_map = [
        ("confusion_matrix.png", "confusion_matrix.png"),
        ("confusion_matrix_normalized.png", "confusion_matrix_normalized.png"),
        ("BoxPR_curve.png", "PR_curve.png"),
        ("PR_curve.png", "PR_curve.png"),
        ("BoxP_curve.png", "P_curve.png"),
        ("P_curve.png", "P_curve.png"),
        ("BoxR_curve.png", "R_curve.png"),
        ("R_curve.png", "R_curve.png"),
        ("BoxF1_curve.png", "F1_curve.png"),
        ("F1_curve.png", "F1_curve.png"),
        ("val_batch0_labels.jpg", "val_batch0_labels.jpg"),
        ("val_batch0_pred.jpg", "val_batch0_pred.jpg"),
        ("val_batch1_labels.jpg", "val_batch1_labels.jpg"),
        ("val_batch1_pred.jpg", "val_batch1_pred.jpg"),
        ("val_batch2_labels.jpg", "val_batch2_labels.jpg"),
        ("val_batch2_pred.jpg", "val_batch2_pred.jpg"),
    ]
    for src_name, dst_name in plot_map:
        src = eval_dir / src_name
        if src.exists() and dst_name not in copied:
            dst = reports_dir / dst_name
            shutil.copy2(src, dst)
            copied[dst_name] = rel_to_project(dst)
            copied_sources.add(src_name)
    # 其余图表（如有）也拷贝，避免遗漏
    for src in sorted(eval_dir.glob("*")):
        if src.is_file() and src.suffix.lower() in {".png", ".jpg", ".csv"} and src.name not in copied_sources:
            dst = reports_dir / src.name
            shutil.copy2(src, dst)
            copied_sources.add(src.name)

    box = metrics.box
    names = [str(n) for n in (model.names.values() if isinstance(model.names, dict) else model.names)]
    nc = len(names)
    ap_class_index = [int(i) for i in getattr(box, "ap_class_index", [])]
    nt_per_class = getattr(metrics, "nt_per_class", None)
    per_class: dict[str, dict[str, Any]] = {}
    for i, cid in enumerate(ap_class_index):
        name = names[cid] if 0 <= cid < len(names) else f"class_{cid}"
        p, r, ap50, ap = box.class_result(i)
        info = parse_class_name(name)
        instances = int(nt_per_class[cid]) if nt_per_class is not None and cid < len(nt_per_class) else None
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[name] = {
            "class_id": cid,
            "fruit": info["fruit"],
            "maturity": info["maturity"],
            "fruit_cn": info["fruit_cn"],
            "maturity_cn": info["maturity_cn"],
            "precision": round(float(p), 6),
            "recall": round(float(r), 6),
            "f1": round(float(f1), 6),
            "ap50": round(float(ap50), 6),
            "ap50_95": round(float(ap), 6),
            "instances": instances,
        }
    # 按 data.yaml 类别顺序整理，缺失类别补 0（理论上不会缺失）
    ordered_per_class: dict[str, dict[str, Any]] = {}
    for name in names:
        if name in per_class:
            ordered_per_class[name] = per_class[name]
        else:
            info = parse_class_name(name)
            ordered_per_class[name] = {
                "class_id": names.index(name), "fruit": info["fruit"], "maturity": info["maturity"],
                "fruit_cn": info["fruit_cn"], "maturity_cn": info["maturity_cn"],
                "precision": 0.0, "recall": 0.0, "f1": 0.0, "ap50": 0.0, "ap50_95": 0.0, "instances": 0,
            }

    overall_p = float(box.mp)
    overall_r = float(box.mr)
    overall_f1 = (2 * overall_p * overall_r / (overall_p + overall_r)) if (overall_p + overall_r) > 0 else 0.0
    overall = {
        "mAP50": round(float(box.map50), 6),
        "mAP50_95": round(float(box.map), 6),
        "mAP75": round(float(getattr(box, "map75", 0.0)), 6),
        "precision": round(overall_p, 6),
        "recall": round(overall_r, 6),
        "f1": round(overall_f1, 6),
    }

    # 混淆矩阵：Ultralytics 定义为 matrix[predicted, ground_truth]，最后一行/列是 background
    cm_labels = names + ["background"]
    cm_matrix: list[list[int]] = []
    cm_obj = getattr(metrics, "confusion_matrix", None)
    if cm_obj is None:
        cm_obj = getattr(getattr(model, "validator", None), "confusion_matrix", None)
    if cm_obj is not None and getattr(cm_obj, "matrix", None) is not None:
        cm_matrix = [[int(v) for v in row] for row in np.asarray(cm_obj.matrix)]
    else:
        cm_matrix = [[0] * (nc + 1) for _ in range(nc + 1)]
    cm_total = int(sum(sum(row) for row in cm_matrix))
    cm_normalized = [[round(v / cm_total, 6) if cm_total else 0.0 for v in row] for row in cm_matrix]
    confusion_matrix = {
        "labels": cm_labels,
        "matrix": cm_matrix,
        "matrix_normalized": cm_normalized,
        "rows": "predicted",
        "cols": "ground_truth",
        "note": "matrix[预测类别][真实类别]；最后一行 background=漏检(FN)，最后一列 background=误检(FP)。",
    }

    # 数据集与训练信息
    manifest = load_manifest(dataset_dir)
    split_images = len(list_images(dataset_dir / "images" / args.split))
    split_instances = sum(len(_read_label_lines(p)) for p in sorted((dataset_dir / "labels" / args.split).glob("*.txt")))
    training_summary = load_json(reports_dir / "training_summary.json", default={}) or {}
    env = get_env_info()

    # 预测可视化 + 业务阈值混淆矩阵
    pred_files: list[str] = []
    grid_path = None
    cm_operating: dict[str, Any] | None = None
    if not args.skip_predictions:
        print("[信息] 生成预测可视化与业务阈值混淆矩阵 ...")
        detector = FruitDetector(model_path, imgsz=args.imgsz, device=args.device)
        cm_operating = compute_operating_point_confusion_matrix(
            detector, dataset_dir, args.split, names, conf=args.pred_conf, iou=args.pred_iou, match_iou=0.5
        )
        op_name = f"confusion_matrix_conf{int(round(args.pred_conf * 100)):02d}.png"
        op_path = reports_dir / op_name
        _plot_confusion_matrix(
            cm_operating, op_path,
            f"Confusion Matrix @ conf={args.pred_conf}, NMS IoU={args.pred_iou}, match IoU=0.5 ({'synthetic' if bool(data_cfg.get('synthetic', False)) else 'custom'} {args.split})",
        )
        copied[op_name] = rel_to_project(op_path)
        print(f"  业务阈值混淆矩阵: {op_path}")
        pred_dir = ensure_dir(reports_dir / "predictions")
        selected = _select_diverse_images(dataset_dir, args.split, class_names, max_n=args.max_pred_images)
        grid_items: list[tuple[Path, np.ndarray, dict[str, Any]]] = []
        for p in selected:
            img = cv2.imread(str(p))
            if img is None:
                continue
            annotated, dets, stats = detector.detect_and_annotate(img, conf=args.pred_conf, iou=args.pred_iou, show_panel=True)
            out_file = pred_dir / f"{p.stem}_pred.jpg"
            cv2.imwrite(str(out_file), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            pred_files.append(rel_to_project(out_file))
            grid_items.append((p, annotated, stats))
        if grid_items:
            grid_file = reports_dir / "prediction_grid.jpg"
            _make_prediction_grid(grid_items, grid_file, class_names)
            grid_path = rel_to_project(grid_file)
            copied["prediction_grid.jpg"] = grid_path
        print(f"  已保存 {len(pred_files)} 张预测图 -> {pred_dir}")

    # 每类指标 CSV
    csv_path = reports_dir / "per_class_metrics.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "fruit", "maturity", "precision", "recall", "f1", "ap50", "ap50_95", "instances"])
        for name, info in ordered_per_class.items():
            writer.writerow([
                info["class_id"], name, info["fruit"], info["maturity"], info["precision"], info["recall"],
                info["f1"], info["ap50"], info["ap50_95"], info["instances"],
            ])

    synthetic = bool(data_cfg.get("synthetic", False))
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": now_iso(),
        "metrics_source": "ultralytics.YOLO.val()",
        "dataset": {
            "name": manifest.get("name", "fruit-ripeness-dataset") if manifest else "fruit-ripeness-dataset",
            "type": "synthetic" if synthetic else "real_or_custom",
            "synthetic": synthetic,
            "note": "程序化合成演示数据集，仅用于验证训练/评估/演示全链路，不代表真实场景精度。" if synthetic else "",
            "data_yaml": rel_to_project(data_path),
            "split": args.split,
            "split_path": f"dataset/images/{args.split}",
            "images": split_images,
            "instances": int(split_instances),
            "class_names": names,
        },
        "model": {
            "weights": rel_to_project(model_path),
            "architecture": "yolov8n",
            "imgsz": args.imgsz,
            "device": args.device,
            "size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
            "num_classes": nc,
        },
        "evaluation": {
            "conf": args.conf,
            "iou": args.iou,
            "batch": args.batch,
            "elapsed_seconds": round(elapsed_eval, 2),
            "ultralytics_run_dir": rel_to_project(eval_dir),
        },
        "overall": overall,
        "per_class": ordered_per_class,
        "confusion_matrix": confusion_matrix,
        "confusion_matrix_operating_point": cm_operating,
        "training": {
            "epochs_requested": training_summary.get("epochs_requested"),
            "epochs_completed": training_summary.get("epochs_completed"),
            "early_stopped": training_summary.get("early_stopped"),
            "patience": training_summary.get("patience"),
            "duration_seconds": training_summary.get("duration_seconds"),
            "wall_clock_seconds": training_summary.get("wall_clock_seconds"),
            "best_epoch": training_summary.get("best_epoch"),
            "config": training_summary.get("config"),
            "environment": training_summary.get("environment"),
            "source": rel_to_project(reports_dir / "training_summary.json") if (reports_dir / "training_summary.json").exists() else None,
        },
        "environment": env,
        "artifacts": {
            "metrics_json": rel_to_project(metrics_path),
            "per_class_csv": rel_to_project(csv_path),
            "predictions_dir": rel_to_project(reports_dir / "predictions") if pred_files else None,
            "prediction_grid": grid_path,
            **copied,
        },
    }
    save_json(result, metrics_path)

    print("\n" + "=" * 64)
    print(f"评估完成（split={args.split}，耗时 {elapsed_eval:.1f}s）")
    print(f"  总体: mAP50={overall['mAP50']:.4f}  mAP50-95={overall['mAP50_95']:.4f}  P={overall['precision']:.4f}  R={overall['recall']:.4f}  F1={overall['f1']:.4f}")
    print("  每类:")
    print(f"    {'class':16s} {'P':>7s} {'R':>7s} {'AP50':>7s} {'AP50-95':>8s} {'inst':>5s}")
    for name, info in ordered_per_class.items():
        print(f"    {name:16s} {info['precision']:7.4f} {info['recall']:7.4f} {info['ap50']:7.4f} {info['ap50_95']:8.4f} {str(info['instances']):>5s}")
    print(f"  metrics.json : {metrics_path}")
    print(f"  图表目录     : {reports_dir}")
    if synthetic:
        print("  注意：以上为合成数据指标，只能证明链路与工程正确，不代表真实场景精度。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

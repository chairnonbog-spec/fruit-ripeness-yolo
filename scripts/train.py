#!/usr/bin/env python3
"""YOLOv8 水果成熟度检测训练脚本（默认 CPU + yolov8n 小模型配置）。

特性：
- 读取 configs/train_cpu.yaml 默认配置，命令行参数可覆盖
- 数据增强：mosaic / mixup / HSV / 水平垂直翻转 / 旋转 / 平移缩放 / 剪切 / 随机擦除
- 早停（patience）、余弦学习率、最后 N 轮关闭 mosaic
- 训练结束自动同步 weights/best.pt、weights/last.pt、reports/results.csv、训练曲线与 training_summary.json

示例：
    python scripts/train.py --epochs 20 --imgsz 416 --batch 16 --device cpu
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classes import load_class_names  # noqa: E402
from src.dataset_utils import list_images  # noqa: E402
from src.utils import ensure_dir, get_env_info, now_iso, save_json, seed_everything  # noqa: E402

TRAIN_KEYS = [
    "epochs", "imgsz", "batch", "device", "workers", "patience", "seed", "optimizer", "lr0", "lrf",
    "weight_decay", "warmup_epochs", "cos_lr", "close_mosaic", "deterministic", "amp", "cache",
    "project", "name", "exist_ok", "plots", "save", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate",
    "scale", "shear", "perspective", "flipud", "fliplr", "mosaic", "mixup", "erasing", "copy_paste",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 YOLOv8 水果成熟度检测模型")
    parser.add_argument("--config", default=str(ROOT / "configs" / "train_cpu.yaml"), help="训练配置文件")
    parser.add_argument("--model", default=None, help="预训练权重或模型 yaml（默认读配置）")
    parser.add_argument("--data", default=None, help="data.yaml 路径（默认读配置）")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", default=None, help="cpu / 0 / 0,1")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--resume", default=None, help="从 last.pt 恢复训练")
    parser.add_argument("--no-pretrained", action="store_true", help="不使用 COCO 预训练权重，从 yolov8n.yaml 从头训练")
    return parser.parse_args()


def _resolve(path_value: str | Path) -> Path:
    p = Path(path_value)
    return p if p.is_absolute() else (ROOT / p)


def _pick_model(args: argparse.Namespace, config: dict[str, Any]) -> str:
    if args.no_pretrained:
        return "yolov8n.yaml"
    model_value = args.model or config.get("model") or "yolov8n.pt"
    candidate = Path(model_value)
    if candidate.exists():
        return str(candidate)
    resolved = _resolve(model_value)
    if resolved.exists():
        return str(resolved)
    # 默认权重文件不存在时，先尝试自动下载官方 yolov8n.pt，失败则退回随机初始化 yolov8n.yaml
    if str(model_value).endswith("yolov8n.pt"):
        try:
            from ultralytics import YOLO

            print(f"[信息] 未找到 {model_value}，尝试自动下载官方 yolov8n.pt ...")
            YOLO("yolov8n.pt")
            return "yolov8n.pt"
        except Exception as exc:  # noqa: BLE001
            print(f"[警告] 下载预训练权重失败（{exc}），改为从 yolov8n.yaml 随机初始化训练。")
            return "yolov8n.yaml"
    return model_value


def _parse_results_csv(csv_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not csv_path.exists():
        return rows, {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row: dict[str, Any] = {}
            for k, v in raw.items():
                if k is None:
                    continue
                key = k.strip()
                try:
                    row[key] = float(v) if v is not None and v.strip() != "" else None
                except ValueError:
                    row[key] = v
            rows.append(row)
    if not rows:
        return rows, {}
    # 列名兼容：不同版本 Ultralytics 的指标列名略有差异
    map50_key = next((k for k in rows[0] if "mAP50(B)" in k), None)
    map5095_key = next((k for k in rows[0] if "mAP50-95(B)" in k), None)
    time_key = next((k for k in rows[0] if k == "time"), None)

    def _metric_key(row: dict[str, Any], needle: str) -> str | None:
        return next((k for k in row if needle in k), None)

    best_row = None
    best_score = -1.0
    for row in rows:
        k = map5095_key or _metric_key(row, "mAP50-95")
        score = float(row.get(k, 0.0) or 0.0) if k else 0.0
        if score > best_score:
            best_score, best_row = score, row
    epochs_completed = len(rows)
    duration = float(rows[-1].get(time_key, 0.0) or 0.0) if time_key else None
    summary: dict[str, Any] = {
        "epochs_completed": epochs_completed,
        "duration_seconds": duration,
        "best_epoch": int(best_row.get("epoch", epochs_completed)) if best_row else None,
        "best_fitness": round(float(best_row.get("fitness", 0.0) or 0.0), 6) if best_row and "fitness" in best_row else None,
        "last": rows[-1],
        "best": best_row,
        "history": rows,
    }
    return rows, summary


def main() -> int:
    args = _parse_args()
    config_path = Path(args.config)
    config: dict[str, Any] = {}
    if config_path.exists():
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    else:
        print(f"[警告] 找不到配置文件 {config_path}，使用内置默认值。")

    # 命令行覆盖配置
    for key in ("model", "data", "epochs", "imgsz", "batch", "device", "workers", "patience", "seed", "project", "name"):
        val = getattr(args, key, None)
        if val is not None:
            config[key] = val
    config.setdefault("data", "data.yaml")
    config.setdefault("epochs", 20)
    config.setdefault("imgsz", 416)
    config.setdefault("batch", 16)
    config.setdefault("device", "cpu")
    config.setdefault("workers", 0)
    config.setdefault("patience", 8)
    config.setdefault("seed", 42)
    config.setdefault("project", "runs/train")
    config.setdefault("name", "fruit_yolov8n")

    data_path = _resolve(config["data"])
    if not data_path.exists():
        print(f"[错误] 找不到 data.yaml: {data_path}")
        return 1
    data_cfg = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    train_imgs = list_images(data_path.parent / str(data_cfg.get("train", "")))
    val_imgs = list_images(data_path.parent / str(data_cfg.get("val", "")))
    if not train_imgs or not val_imgs:
        print("[错误] 数据集未准备好（train/val 为空）。请先运行：")
        print("  bash run_prepare_data.sh   # 或依次执行生成合成数据 + 划分脚本")
        return 1
    class_names = load_class_names(data_path)
    print(f"[信息] 数据集: {data_path}  train={len(train_imgs)} 张  val={len(val_imgs)} 张  nc={len(class_names)}")
    if data_cfg.get("synthetic", False):
        print("[提示] 当前为程序化合成演示数据集（synthetic），训练指标仅用于验证链路，不代表真实场景精度。")

    seed_everything(int(config["seed"]))
    project = _resolve(config["project"])
    name = str(config["name"])
    run_dir = project / name
    weights_dir = ensure_dir(ROOT / "weights")
    reports_dir = ensure_dir(ROOT / "reports")

    model_arg = args.resume if args.resume else _pick_model(args, config)
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            print(f"[错误] 找不到恢复训练的权重: {resume_path}")
            return 1
        model_arg = str(resume_path.resolve())
    print(f"[信息] 模型: {model_arg}")
    print(f"[信息] 配置: epochs={config['epochs']} imgsz={config['imgsz']} batch={config['batch']} device={config['device']} patience={config['patience']}")

    from ultralytics import YOLO

    t0 = time.time()
    model = YOLO(model_arg)
    train_kwargs: dict[str, Any] = {"data": str(data_path.resolve())}
    for key in TRAIN_KEYS:
        if key in config:
            train_kwargs[key] = config[key]
    # 统一路径：project 使用绝对路径，避免工作目录变化
    train_kwargs["project"] = str(project)
    train_kwargs["name"] = name
    train_kwargs["exist_ok"] = True
    if args.resume:
        train_kwargs["resume"] = True
        print("[信息] 从检查点恢复训练 ...")
    else:
        print("[信息] 开始训练 ...")
    try:
        model.train(**train_kwargs)
    except KeyboardInterrupt:
        print("\n[中断] 用户中止训练。")
        return 130

    elapsed = time.time() - t0
    trainer = getattr(model, "trainer", None)
    save_dir = Path(getattr(trainer, "save_dir", run_dir))
    best_src = Path(getattr(trainer, "best", save_dir / "weights" / "best.pt"))
    last_src = Path(getattr(trainer, "last", save_dir / "weights" / "last.pt"))
    if not best_src.exists():
        best_src = save_dir / "weights" / "best.pt"
    if not last_src.exists():
        last_src = save_dir / "weights" / "last.pt"

    synced: dict[str, str] = {}
    if best_src.exists():
        shutil.copy2(best_src, weights_dir / "best.pt")
        synced["best"] = str(weights_dir / "best.pt")
    if last_src.exists():
        shutil.copy2(last_src, weights_dir / "last.pt")
        synced["last"] = str(weights_dir / "last.pt")

    csv_src = save_dir / "results.csv"
    rows, parsed = _parse_results_csv(csv_src) if csv_src.exists() else ([], {})
    if csv_src.exists():
        shutil.copy2(csv_src, reports_dir / "results.csv")
        synced["results_csv"] = str(reports_dir / "results.csv")
    for fname, dst_name in (("results.png", "results.png"), ("results.png", "training_curves.png")):
        src = save_dir / fname
        if src.exists():
            shutil.copy2(src, reports_dir / dst_name)
            synced[dst_name] = str(reports_dir / dst_name)

    # 读取最终验证指标（训练结束时 trainer.metrics 为最后一轮验证结果）
    final_metrics: dict[str, Any] = {}
    trainer_metrics = getattr(trainer, "metrics", None)
    if trainer_metrics is not None:
        try:
            final_metrics = {
                "precision": round(float(trainer_metrics.box.mp), 6),
                "recall": round(float(trainer_metrics.box.mr), 6),
                "mAP50": round(float(trainer_metrics.box.map50), 6),
                "mAP50_95": round(float(trainer_metrics.box.map), 6),
            }
        except Exception:
            final_metrics = {}
    if not final_metrics and parsed.get("best"):
        best = parsed["best"]
        for key in best:
            if "precision(B)" in key:
                final_metrics["precision"] = round(float(best[key] or 0), 6)
            if "recall(B)" in key:
                final_metrics["recall"] = round(float(best[key] or 0), 6)
            if "mAP50(B)" in key and "95" not in key:
                final_metrics["mAP50"] = round(float(best[key] or 0), 6)
            if "mAP50-95(B)" in key:
                final_metrics["mAP50_95"] = round(float(best[key] or 0), 6)

    best_metrics: dict[str, Any] = {}
    if parsed.get("best"):
        best = parsed["best"]
        for key in best:
            if "precision(B)" in key:
                best_metrics["precision"] = round(float(best[key] or 0), 6)
            if "recall(B)" in key:
                best_metrics["recall"] = round(float(best[key] or 0), 6)
            if "mAP50(B)" in key and "95" not in key:
                best_metrics["mAP50"] = round(float(best[key] or 0), 6)
            if "mAP50-95(B)" in key:
                best_metrics["mAP50_95"] = round(float(best[key] or 0), 6)

    train_config_record = {k: v for k, v in config.items() if k not in ("model", "data")}
    train_config_record["model"] = model_arg
    train_config_record["data"] = str(data_path)
    summary = {
        "generated_at": now_iso(),
        "dataset": {
            "data_yaml": str(data_path),
            "synthetic": bool(data_cfg.get("synthetic", False)),
            "train_images": len(train_imgs),
            "val_images": len(val_imgs),
            "class_names": class_names,
        },
        "model": {"architecture": "yolov8n", "initial_weights": model_arg, "imgsz": int(config["imgsz"]), "device": str(config["device"])},
        "epochs_requested": int(config["epochs"]),
        "epochs_completed": parsed.get("epochs_completed", getattr(trainer, "epoch", None)),
        "early_stopped": bool(parsed.get("epochs_completed", 0) < int(config["epochs"])) if parsed else None,
        "patience": int(config["patience"]),
        "duration_seconds": parsed.get("duration_seconds"),
        "wall_clock_seconds": round(elapsed, 2),
        "best_epoch": parsed.get("best_epoch"),
        "best_metrics_from_csv": best_metrics,
        "final_val_metrics": final_metrics,
        "config": train_config_record,
        "environment": get_env_info(),
        "artifacts": synced,
        "run_dir": str(save_dir),
        "note": "合成数据训练结果仅用于验证链路，不代表真实场景精度。" if data_cfg.get("synthetic", False) else "",
    }
    save_json(summary, reports_dir / "training_summary.json")

    print("\n" + "=" * 64)
    print("训练完成")
    print(f"  运行目录   : {save_dir}")
    print(f"  完成轮数   : {summary['epochs_completed']} / {summary['epochs_requested']}（早停: {summary['early_stopped']}）")
    dur = summary.get("duration_seconds")
    print(f"  训练耗时   : {dur:.1f}s（results.csv 记录） / 总耗时 {elapsed:.1f}s" if dur is not None else f"  训练耗时   : {elapsed:.1f}s")
    if final_metrics:
        print(f"  最后一轮验证: mAP50={final_metrics.get('mAP50')}  mAP50-95={final_metrics.get('mAP50_95')}  P={final_metrics.get('precision')}  R={final_metrics.get('recall')}")
    if best_metrics:
        print(f"  CSV 最优轮  : epoch {summary['best_epoch']}  mAP50={best_metrics.get('mAP50')}  mAP50-95={best_metrics.get('mAP50_95')}  P={best_metrics.get('precision')}  R={best_metrics.get('recall')}")
    print(f"  权重       : {synced.get('best')} / {synced.get('last')}")
    print(f"  训练摘要   : {reports_dir / 'training_summary.json'}")
    print("下一步：bash run_eval.sh 生成完整评估报告与 metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

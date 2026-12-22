#!/usr/bin/env python3
"""YOLO 标注检查脚本：类别越界、坐标越界、空标注、重复框、格式错误、文件缺失。

示例：
    python scripts/check_labels.py --dataset dataset --data data.yaml --json-out reports/label_check.json
退出码：0=无错误；1=发现错误。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classes import load_class_names  # noqa: E402
from src.dataset_utils import SPLITS, validate_dataset  # noqa: E402
from src.utils import save_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 YOLO 标注文件")
    parser.add_argument("--dataset", default=str(ROOT / "dataset"), help="数据集根目录（含 images/ 与 labels/）")
    parser.add_argument("--data", default=str(ROOT / "data.yaml"), help="data.yaml 路径（读取类别列表）")
    parser.add_argument("--splits", default="train,val,test", help="检查的 split，逗号分隔")
    parser.add_argument("--json-out", default=str(ROOT / "reports" / "label_check.json"), help="JSON 报告输出路径")
    parser.add_argument("--allow-empty", action="store_true", help="允许空标注（负样本），仅告警")
    parser.add_argument("--duplicate-iou", type=float, default=0.85, help="判定重复框的 IoU 阈值（默认 0.85）")
    parser.add_argument("--no-image-check", action="store_true", help="跳过图片可读性检查")
    parser.add_argument("--max-print", type=int, default=30, help="最多打印多少条问题")
    args = parser.parse_args()

    class_names = load_class_names(args.data)
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip()) or SPLITS
    report = validate_dataset(
        args.dataset,
        class_names=class_names,
        splits=splits,
        allow_empty=args.allow_empty,
        duplicate_iou=args.duplicate_iou,
        check_images=not args.no_image_check,
    )
    save_json(report, args.json_out)
    s = report["summary"]
    print("=" * 60)
    print("YOLO 标注检查结果")
    print(f"数据集: {report['dataset_dir']}")
    print(f"类别数: {report['nc']}   splits: {', '.join(splits)}")
    print(f"检查图片: {s['images_checked']}   标注文件: {s['labels_checked']}   目标框: {s['boxes_checked']}")
    print(f"问题总数: {s['issues_total']}（错误 {s['errors']}，警告 {s['warnings']}）")
    for split, info in report["split_reports"].items():
        print(f"  - {split:5s}: 图片 {info['images']} / 标注 {info['labels']} / 框 {info['boxes']}")
    if s["counts_by_type"]:
        print("问题类型统计:")
        for k, v in s["counts_by_type"].items():
            print(f"  - {k}: {v}")
    if report["issues"]:
        print(f"\n问题明细（最多显示 {args.max_print} 条）:")
        for item in report["issues"][: args.max_print]:
            line = f" 第 {item['line']} 行" if item["line"] else ""
            print(f"  [{item['severity'].upper()}] {item['type']} | {item['file']}{line} | {item['message']}")
        if len(report["issues"]) > args.max_print:
            print(f"  ... 其余 {len(report['issues']) - args.max_print} 条见 {args.json_out}")
    print(f"报告已保存: {Path(args.json_out).resolve()}")
    if s["passed"]:
        print("结论: 通过（未发现错误）")
        return 0
    print("结论: 未通过（请修复上述 ERROR）")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

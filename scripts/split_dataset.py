#!/usr/bin/env python3
"""按比例分层划分 YOLO 数据集为 train/val/test。

示例（合成数据）：
    python scripts/split_dataset.py --source dataset/source --output dataset \
        --train 0.7 --val 0.2 --test 0.1 --seed 42 --remove-source

示例（实拍数据，labelImg 标注后 images/ 与 labels/ 放在 data_raw/ 下）：
    python scripts/split_dataset.py --source data_raw --output dataset
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_utils import split_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="划分 YOLO 数据集为 train/val/test")
    parser.add_argument("--source", required=True, help="源目录，需包含 images/ 与 labels/")
    parser.add_argument("--output", default=str(ROOT / "dataset"), help="输出目录（默认 dataset）")
    parser.add_argument("--train", type=float, default=0.7, help="训练集比例（默认 0.7）")
    parser.add_argument("--val", type=float, default=0.2, help="验证集比例（默认 0.2）")
    parser.add_argument("--test", type=float, default=0.1, help="测试集比例（默认 0.1）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--no-stratify", action="store_true", help="关闭按主类别分层抽样")
    parser.add_argument("--move", action="store_true", help="移动文件而不是复制")
    parser.add_argument("--no-clean", action="store_true", help="不清理输出目录已有的划分")
    parser.add_argument("--remove-source", action="store_true", help="划分完成后删除源目录（节省空间）")
    args = parser.parse_args()

    result = split_dataset(
        args.source,
        args.output,
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        seed=args.seed,
        stratify=not args.no_stratify,
        move=args.move,
        clean=not args.no_clean,
        remove_source=args.remove_source,
    )
    print("数据集划分完成：")
    print(f"  输出目录 : {result['output_dir']}")
    print(f"  总图片   : {result['totals']['images']}，总实例: {result['totals']['instances']}")
    for split, info in result["splits"].items():
        print(f"  - {split:5s}: {info['images']:4d} 张 / {info['instances']:4d} 个目标")
    print(f"  清单文件 : {result['manifest']}")
    manifest = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
    for split, info in manifest["splits"].items():
        print(f"  {split} 类别分布: {info['class_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""生成程序化合成水果成熟度演示数据集（synthetic）。

示例：
    python scripts/generate_synthetic_dataset.py --num-images 600 --seed 42
默认输出到 dataset/source/{images,labels,manifest.jsonl,summary.json}。
生成后请运行 scripts/split_dataset.py 划分 train/val/test。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.synthetic import generate_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="生成合成水果成熟度数据集（synthetic，仅用于链路演示）")
    parser.add_argument("--output", default=str(ROOT / "dataset" / "source"), help="输出目录（默认 dataset/source）")
    parser.add_argument("--num-images", type=int, default=600, help="图片数量（默认 600）")
    parser.add_argument("--width", type=int, default=640, help="图片宽度")
    parser.add_argument("--height", type=int, default=480, help="图片高度")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    t0 = time.time()
    last = [-1]

    def progress(done: int, total: int) -> None:
        pct = int(done * 100 / total)
        if pct // 10 != last[0]:
            last[0] = pct // 10
            print(f"[生成进度] {done}/{total} ({pct}%)", flush=True)

    summary = generate_dataset(
        args.output,
        num_images=args.num_images,
        width=args.width,
        height=args.height,
        seed=args.seed,
        progress=progress,
    )
    print("\n合成数据集生成完成（synthetic）")
    print(f"  输出目录 : {Path(args.output).resolve()}")
    print(f"  图片数量 : {summary['num_images']}  尺寸: {summary['width']}x{summary['height']}")
    print(f"  目标实例 : {summary['instances']}")
    print("  类别分布 :")
    for name, count in summary["class_counts"].items():
        print(f"    - {name:16s} {count}")
    print(f"  耗时     : {summary['elapsed_seconds']}s（总计 {round(time.time() - t0, 2)}s）")
    print("\n提示：合成数据仅用于跑通工程链路，不代表真实场景精度。")
    print("下一步：python scripts/split_dataset.py --source dataset/source --output dataset")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

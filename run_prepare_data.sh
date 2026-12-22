#!/usr/bin/env bash
# 一键生成并准备合成数据集（synthetic）：生成 -> 划分 -> 标注检查 -> 统计可视化
# 用法：bash run_prepare_data.sh [--force]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY="${PYTHON:-python3}"; fi

FORCE=0
for arg in "$@"; do
  if [ "$arg" = "--force" ]; then FORCE=1; fi
done

if [ "$FORCE" = "1" ] || [ ! -d "$ROOT/dataset/images/train" ] || [ ! -f "$ROOT/dataset/manifest.json" ]; then
  echo "[1/4] 生成合成数据集（synthetic，600 张）..."
  "$PY" scripts/generate_synthetic_dataset.py --num-images 600 --seed 42
  echo "[2/4] 划分 train/val/test（7:2:1，按主类别分层）..."
  "$PY" scripts/split_dataset.py --source dataset/source --output dataset --train 0.7 --val 0.2 --test 0.1 --seed 42 --remove-source
else
  echo "[1/4] 已存在数据集，跳过生成；如需重建请加 --force"
  echo "[2/4] 已存在划分，跳过划分"
fi

echo "[3/4] 检查 YOLO 标注..."
"$PY" scripts/check_labels.py --dataset dataset --data data.yaml --json-out reports/label_check.json

echo "[4/4] 数据集统计与可视化..."
"$PY" scripts/dataset_stats.py --dataset dataset --data data.yaml --reports reports

echo "数据集准备完成：dataset/ 与 data.yaml；报告位于 reports/。"

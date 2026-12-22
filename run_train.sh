#!/usr/bin/env bash
# 一键训练：数据不存在时自动生成，然后训练 YOLOv8n 并同步 best.pt / last.pt / 曲线到 weights/ 与 reports/
# 用法：bash run_train.sh [--epochs 20] [--batch 16] [--imgsz 416] [--device cpu]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY="${PYTHON:-python3}"; fi

if [ ! -f "$ROOT/dataset/images/train/.ready" ] && [ ! -d "$ROOT/dataset/images/train" ]; then
  echo "[信息] 未发现数据集，先自动准备合成数据集..."
  bash "$ROOT/run_prepare_data.sh"
fi

echo "[信息] 开始训练（默认配置 configs/train_cpu.yaml）..."
"$PY" scripts/train.py "$@"
echo "训练完成。下一步：bash run_eval.sh"

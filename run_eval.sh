#!/usr/bin/env bash
# 一键评估：在 val 上评估 best.pt，生成 reports/metrics.json、每类 P/R、混淆矩阵、PR 曲线与预测可视化
# 用法：bash run_eval.sh [--split val] [--model weights/best.pt]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY="${PYTHON:-python3}"; fi

if [ ! -f "$ROOT/weights/best.pt" ]; then
  echo "[错误] 未找到 weights/best.pt，请先运行：bash run_train.sh"
  exit 1
fi

echo "[1/2] 运行验证集评估..."
"$PY" scripts/evaluate.py --model weights/best.pt --data data.yaml --split val "$@"

if [ -f "$ROOT/scripts/make_demo_assets.py" ]; then
  echo "[2/2] 生成演示素材（示例图片/示例视频/检测前后对比）..."
  "$PY" scripts/make_demo_assets.py || echo "[警告] 演示素材生成失败（不影响 metrics.json）"
fi
echo "评估完成：reports/metrics.json 及图表已更新。"

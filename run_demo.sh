#!/usr/bin/env bash
# 一键启动 Gradio 中文演示界面（默认 http://127.0.0.1:7860）
# 用法：bash run_demo.sh [--port 7860] [--host 0.0.0.0] [--model weights/best.pt]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY="${PYTHON:-python3}"; fi

if [ ! -f "$ROOT/weights/best.pt" ]; then
  echo "[错误] 未找到 weights/best.pt，请先运行：bash run_train.sh"
  exit 1
fi

echo "[信息] 启动 Gradio 演示：http://127.0.0.1:7860 （Ctrl+C 停止）"
exec "$PY" scripts/app.py --model weights/best.pt --host 0.0.0.0 --port 7860 "$@"

#!/usr/bin/env bash
# 一键冒烟检查：pytest 最小回归测试 + 端到端冒烟（图片/视频/MJPEG 视频流）
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY="${PYTHON:-python3}"; fi

echo "[1/2] pytest 最小回归测试..."
"$PY" -m pytest -q tests/test_pipeline.py
echo "[2/2] 端到端冒烟检查..."
"$PY" scripts/smoke_test.py

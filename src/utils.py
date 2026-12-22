"""通用工具：路径、JSON、环境信息、随机种子。"""
from __future__ import annotations

import json
import os
import platform
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: str | Path) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return p


def to_builtin(obj: Any) -> Any:
    """把 numpy / Path / tuple 等转成可 JSON 序列化的 Python 原生类型。"""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_env_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    for mod_name in ("torch", "torchvision", "ultralytics", "cv2", "gradio", "numpy", "PIL", "matplotlib", "pandas"):
        try:
            mod = __import__(mod_name)
            info[mod_name] = getattr(mod, "__version__", "installed")
        except Exception:
            info[mod_name] = None
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["torch_device"] = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        info["cuda_available"] = False
        info["torch_device"] = "cpu"
    return info


def find_model_path(preferred: str | Path | None = None) -> Path:
    """按优先级查找可用的模型权重。"""
    candidates: list[Path] = []
    if preferred:
        candidates.append(Path(preferred))
    candidates += [
        PROJECT_ROOT / "weights" / "best.pt",
        PROJECT_ROOT / "runs" / "train" / "fruit_yolov8n" / "weights" / "best.pt",
    ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError(
        "找不到训练好的模型权重，请先运行 `bash run_train.sh`，或通过 --model 指定 best.pt 路径。"
    )


def rel_to_project(path: str | Path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)

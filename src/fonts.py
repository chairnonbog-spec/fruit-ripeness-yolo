"""中文字体查找：优先使用项目内置字体，其次系统 CJK 字体，找不到则回退。"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# (路径, ttc 索引)；Noto Sans CJK 的 ttc 中索引 2 为简体中文
_FONT_CANDIDATES = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
    ("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
    ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
    ("C:/Windows/Fonts/msyh.ttc", 0),
    ("C:/Windows/Fonts/simhei.ttf", 0),
    ("/System/Library/Fonts/PingFang.ttc", 0),
    ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
]
_BOLD_CANDIDATES = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
    ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
    ("C:/Windows/Fonts/msyhbd.ttc", 0),
    ("C:/Windows/Fonts/simhei.ttf", 0),
]


@lru_cache(maxsize=1)
def find_cjk_font(bold: bool = False) -> tuple[str, int] | None:
    """返回 (字体路径, ttc 索引)，未找到中文字体时返回 None。"""
    env_font = os.environ.get("FRUIT_CJK_FONT")
    if env_font and Path(env_font).exists():
        return env_font, 0
    local_dirs = [PROJECT_ROOT / "assets" / "fonts", PROJECT_ROOT / "fonts"]
    for d in local_dirs:
        if d.is_dir():
            for pattern in ("*.ttf", "*.otf", "*.ttc"):
                for p in sorted(d.glob(pattern)):
                    return str(p), 0
    candidates = (_BOLD_CANDIDATES + _FONT_CANDIDATES) if bold else (_FONT_CANDIDATES + _BOLD_CANDIDATES)
    for path, index in candidates:
        if Path(path).exists():
            return path, index
    return None


@lru_cache(maxsize=64)
def get_pil_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    found = find_cjk_font(bold=bold)
    if found is not None:
        path, index = found
        try:
            return ImageFont.truetype(path, size=size, index=index)
        except Exception:
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def has_cjk_font() -> bool:
    return find_cjk_font() is not None


def get_matplotlib_font(size: float = 12, bold: bool = False):
    """返回 matplotlib 的 FontProperties；无中文字体时返回 None。"""
    from matplotlib.font_manager import FontProperties

    found = find_cjk_font(bold=bold)
    if found is None:
        return None
    path, index = found
    try:
        return FontProperties(fname=path, size=size, weight="bold" if bold else "normal")
    except Exception:
        return None

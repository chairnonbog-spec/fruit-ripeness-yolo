"""类别、成熟度与可视化配色定义（与 data.yaml 保持一致）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

FRUITS = ("apple", "banana", "orange")
MATURITIES = ("unripe", "ripe", "overripe")

# 顺序必须与 data.yaml 的 names 一致：苹果 3 类 -> 香蕉 3 类 -> 橙子 3 类
CLASS_NAMES = tuple(f"{fruit}_{maturity}" for fruit in FRUITS for maturity in MATURITIES)

FRUIT_CN = {"apple": "苹果", "banana": "香蕉", "orange": "橙子"}
MATURITY_CN = {"unripe": "未熟", "ripe": "成熟", "overripe": "过熟"}

# 成熟度配色：未熟=绿，成熟=琥珀，过熟=红（用于检测框、图例和统计卡片）
MATURITY_COLORS_HEX = {
    "unripe": "#16A34A",
    "ripe": "#F59E0B",
    "overripe": "#DC2626",
}
MATURITY_COLORS_RGB = {
    "unripe": (22, 163, 74),
    "ripe": (245, 158, 11),
    "overripe": (220, 38, 38),
}
DEFAULT_COLOR_RGB = (100, 116, 139)


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def rgb_to_bgr(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return color[2], color[1], color[0]


MATURITY_COLORS_BGR = {k: rgb_to_bgr(v) for k, v in MATURITY_COLORS_RGB.items()}


def parse_class_name(name: str) -> dict[str, str]:
    """把 apple_unripe 解析成水果/成熟度信息；无法解析时返回安全默认值。"""
    name = str(name)
    fruit, maturity = "unknown", "unknown"
    for f in FRUITS:
        if name.startswith(f + "_"):
            fruit = f
            break
    for m in MATURITIES:
        if name.endswith("_" + m):
            maturity = m
            break
    return {
        "class_name": name,
        "fruit": fruit,
        "maturity": maturity,
        "fruit_cn": FRUIT_CN.get(fruit, "其他"),
        "maturity_cn": MATURITY_CN.get(maturity, "未知"),
        "color_rgb": MATURITY_COLORS_RGB.get(maturity, DEFAULT_COLOR_RGB),
        "color_bgr": MATURITY_COLORS_BGR.get(maturity, rgb_to_bgr(DEFAULT_COLOR_RGB)),
        "color_hex": MATURITY_COLORS_HEX.get(maturity, "#64748B"),
    }


def display_label(name: str, conf: float | None = None) -> str:
    """生成检测框上的中文标签，如「苹果·成熟 0.92」。"""
    info = parse_class_name(name)
    text = f"{info['fruit_cn']}·{info['maturity_cn']}"
    if conf is not None:
        text += f" {conf:.2f}"
    return text


def load_dataset_yaml(data_yaml: str | Path | None = None) -> dict[str, Any]:
    """读取 data.yaml；默认读取项目根目录下的 data.yaml。"""
    if data_yaml is None:
        data_yaml = Path(__file__).resolve().parents[1] / "data.yaml"
    path = Path(data_yaml)
    if not path.exists():
        raise FileNotFoundError(f"找不到数据配置文件: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def names_from_yaml(data: dict[str, Any]) -> list[str]:
    names = data.get("names", CLASS_NAMES)
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    return [str(x) for x in names]


def load_class_names(data_yaml: str | Path | None = None) -> list[str]:
    return names_from_yaml(load_dataset_yaml(data_yaml))


def normalize_names(names: Any) -> list[str]:
    """兼容 Ultralytics 的 dict / list 两种 names 结构。"""
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    return [str(x) for x in names]

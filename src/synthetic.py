"""程序化合成水果成熟度数据集（synthetic）。

设计目标：
- 几何形状区分水果：苹果（圆润+顶部凹陷+果柄+叶片）、香蕉（弯月形+果柄+尖端）、橙子（圆形+油胞纹理+星状果蒂）。
- 颜色区分成熟度：未熟=绿色；成熟=各水果特征色（苹果红、香蕉黄、橙子橙）；过熟=发暗/褐变+大量斑点/霉斑/褶皱。
- 变化：背景（渐变/木纹/布料/深色台面）、光照方向、色温、暗角、噪声、旋转、缩放、遮挡（水果相互重叠）、JPEG 压缩。
- 明确标记为 synthetic：manifest 中 synthetic=true，文件名 synthetic_*.jpg，数据集卡片与 data.yaml 均有说明。

注意：合成数据只能验证工程链路与训练/评估/演示逻辑，不代表真实场景精度。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .classes import CLASS_NAMES, FRUITS, MATURITIES, parse_class_name

# 各水果/成熟度基础色（RGB 0~1）。未熟偏绿，成熟为特征色，过熟偏暗偏褐。
_PALETTES: dict[str, dict[str, list[tuple[float, float, float]]]] = {
    "apple": {
        "unripe": [(0.40, 0.66, 0.16), (0.48, 0.71, 0.19), (0.35, 0.60, 0.14)],
        "ripe": [(0.80, 0.13, 0.11), (0.86, 0.18, 0.12), (0.76, 0.10, 0.15)],
        "overripe": [(0.40, 0.17, 0.11), (0.34, 0.15, 0.09), (0.45, 0.21, 0.13)],
    },
    "orange": {
        "unripe": [(0.32, 0.57, 0.15), (0.40, 0.63, 0.18), (0.27, 0.51, 0.13)],
        "ripe": [(0.96, 0.53, 0.05), (0.98, 0.59, 0.08), (0.92, 0.46, 0.04)],
        "overripe": [(0.47, 0.29, 0.10), (0.41, 0.25, 0.08), (0.52, 0.33, 0.12)],
    },
    "banana": {
        "unripe": [(0.42, 0.64, 0.15), (0.50, 0.69, 0.17), (0.36, 0.57, 0.13)],
        "ripe": [(0.97, 0.83, 0.11), (0.99, 0.87, 0.16), (0.93, 0.77, 0.09)],
        "overripe": [(0.46, 0.32, 0.11), (0.40, 0.27, 0.09), (0.52, 0.37, 0.13)],
    },
}


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _lowfreq_noise(n: int, rng: np.random.Generator, grid: int = 8, sigma: float = 1.0) -> np.ndarray:
    small = rng.normal(0.0, sigma, (grid, grid)).astype(np.float32)
    return cv2.resize(small, (n, n), interpolation=cv2.INTER_CUBIC)


def _mask_from_polygons(n: int, polygons: list[list[tuple[float, float]]]) -> np.ndarray:
    img = Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(img)
    for poly in polygons:
        draw.polygon(poly, fill=255)
    return np.asarray(img, dtype=np.float32) / 255.0


def _ellipse_mask(n: int, ellipses: list[tuple[float, float, float, float, float, int]]) -> np.ndarray:
    """ellipses: (cx, cy, rx, ry, angle_deg, alpha 0-255)，坐标像素。"""
    img = Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(img)
    for cx, cy, rx, ry, angle, alpha in ellipses:
        if rx <= 0 or ry <= 0:
            continue
        box = [cx - rx, cy - ry, cx + rx, cy + ry]
        if abs(angle) < 1e-3:
            draw.ellipse(box, fill=int(alpha))
        else:
            layer = Image.new("L", (n, n), 0)
            ImageDraw.Draw(layer).ellipse(box, fill=int(alpha))
            rot = layer.rotate(angle, center=(cx, cy), resample=Image.BICUBIC)
            img = Image.fromarray(np.maximum(np.asarray(img), np.asarray(rot)))
            draw = ImageDraw.Draw(img)
    return np.asarray(img, dtype=np.float32) / 255.0


def _segment_mask(
    X: np.ndarray, Y: np.ndarray, x1: float, y1: float, x2: float, y2: float, width: float
) -> np.ndarray:
    px, py = X - x1, Y - y1
    dx, dy = x2 - x1, y2 - y1
    t = np.clip((px * dx + py * dy) / (dx * dx + dy * dy + 1e-9), 0.0, 1.0)
    dist = np.hypot(px - t * dx, py - t * dy)
    return _smoothstep(width, width * 0.65, dist)


def _pick_base(palette: dict[str, list[tuple[float, float, float]]], fruit: str, maturity: str, rng: np.random.Generator) -> np.ndarray:
    choices = palette[fruit][maturity]
    base = np.array(choices[int(rng.integers(0, len(choices)))], dtype=np.float32)
    base = base * rng.uniform(0.92, 1.08, size=3).astype(np.float32)
    return np.clip(base, 0.0, 1.0)


def _shade_sphere(
    X: np.ndarray, Y: np.ndarray, norm_r: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (漫反射明暗系数, 高光)，光源方向随机微调。"""
    depth = np.sqrt(np.clip(1.0 - np.clip(norm_r, 0.0, 1.0) ** 2, 0.0, 1.0))
    lx = -0.36 + rng.uniform(-0.08, 0.08)
    ly = -0.42 + rng.uniform(-0.08, 0.08)
    lz = 0.84
    lambert = np.clip(X * lx + Y * ly + depth * lz, 0.0, 1.0)
    shade = 0.50 + 0.64 * lambert
    hx = lx * 0.55 - 0.30
    hy = ly * 0.55 - 0.36
    spec = 0.36 * np.exp(-(((X - hx) / 0.15) ** 2 + ((Y - hy) / 0.19) ** 2)) * (0.35 + 0.65 * depth)
    return shade.astype(np.float32), spec.astype(np.float32)


def _render_apple(maturity: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = 320
    c = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    X, Y = np.meshgrid(c, c)
    theta = np.arctan2(Y, X)
    r = np.hypot(X, Y * 1.04)
    R = 0.78 * (1.0 - 0.07 * np.cos(2 * theta) + 0.035 * np.cos(4 * theta))
    top_dim = np.exp(-(((theta + math.pi / 2) / 0.30) ** 2))
    R = R * (1.0 - 0.14 * top_dim)
    R = R * (1.0 - 0.045 * np.clip(Y, 0.0, 1.0))
    inside = R - r
    body = _smoothstep(0.0, 0.028, inside)
    norm_r = np.clip(r / np.maximum(R, 1e-3), 0.0, 1.0)

    base = _pick_base(_PALETTES, "apple", maturity, rng)
    shade, spec = _shade_sphere(X, Y, norm_r, rng)
    color = base[None, None, :] * shade[..., None]
    color = color + spec[..., None] * np.array([1.0, 0.94, 0.86], dtype=np.float32)
    # 细微竖向果皮纹理与低频色差
    streaks = 1.0 + 0.035 * np.sin(X * 26.0 + 3.0 * _lowfreq_noise(n, rng, grid=6))
    color = color * (streaks[..., None] * (1.0 + 0.05 * _lowfreq_noise(n, rng, grid=9)[..., None]))

    if maturity == "ripe":
        blush = np.exp(-(((X - 0.40) / 0.34) ** 2 + ((Y + 0.12) / 0.48) ** 2))
        color = color * (1.0 - 0.20 * blush[..., None]) + (
            np.array([0.86, 0.58, 0.12], dtype=np.float32)[None, None, :] * shade[..., None]
        ) * (0.20 * blush[..., None])
    elif maturity == "overripe":
        # 褶皱 + 霉斑/黑斑
        wrinkle = 0.5 + 0.5 * np.sin(X * 24.0 + 4.0 * np.sin(Y * 5.0 + rng.uniform(0, 6.28)))
        color = color * (1.0 - 0.10 * wrinkle[..., None] * body[..., None])
        spots = _ellipse_mask(
            n,
            [
                (
                    (rng.uniform(-0.52, 0.52) + 1) * 0.5 * n,
                    (rng.uniform(-0.52, 0.52) + 1) * 0.5 * n,
                    rng.uniform(0.025, 0.085) * 0.5 * n,
                    rng.uniform(0.025, 0.07) * 0.5 * n,
                    rng.uniform(0, 180),
                    int(rng.uniform(0.55, 0.9) * 255),
                )
                for _ in range(int(rng.integers(14, 24)))
            ],
        )
        spots = spots * body
        spot_col = np.array([0.12, 0.07, 0.04], dtype=np.float32)
        mold = _ellipse_mask(
            n,
            [
                (
                    (rng.uniform(-0.5, 0.5) + 1) * 0.5 * n,
                    (rng.uniform(-0.5, 0.5) + 1) * 0.5 * n,
                    rng.uniform(0.05, 0.12) * 0.5 * n,
                    rng.uniform(0.04, 0.09) * 0.5 * n,
                    rng.uniform(0, 180),
                    int(rng.uniform(0.35, 0.6) * 255),
                )
                for _ in range(int(rng.integers(2, 5)))
            ],
        ) * body
        color = color * (1.0 - spots[..., None]) + spot_col[None, None, :] * spots[..., None]
        color = color * (1.0 - 0.7 * mold[..., None]) + np.array([0.36, 0.34, 0.22], dtype=np.float32)[None, None, :] * (0.7 * mold[..., None])
    else:
        # 未熟苹果：浅色果点
        pores = _ellipse_mask(
            n,
            [
                (
                    (rng.uniform(-0.55, 0.55) + 1) * 0.5 * n,
                    (rng.uniform(-0.55, 0.55) + 1) * 0.5 * n,
                    rng.uniform(0.010, 0.022) * 0.5 * n,
                    rng.uniform(0.010, 0.022) * 0.5 * n,
                    0,
                    int(rng.uniform(0.25, 0.45) * 255),
                )
                for _ in range(26)
            ],
        ) * body
        color = color * (1.0 - 0.45 * pores[..., None]) + np.array([0.72, 0.82, 0.45], dtype=np.float32)[None, None, :] * (0.45 * pores[..., None])

    color = np.clip(color, 0.0, 1.0)

    # 果柄与叶片（位于顶部）
    stem = _segment_mask(X, Y, 0.0, -0.72, 0.055, -1.02, 0.040)
    stem_col = np.array([0.30, 0.19, 0.07], dtype=np.float32) if maturity != "unripe" else np.array([0.28, 0.30, 0.10], dtype=np.float32)
    # 叶片：旋转椭圆
    lx, ly = X - 0.30, Y + 0.86
    ang = math.radians(-28)
    u = lx * math.cos(ang) + ly * math.sin(ang)
    v = -lx * math.sin(ang) + ly * math.cos(ang)
    leaf = _smoothstep(1.0, 0.86, (u / 0.27) ** 2 + (v / 0.105) ** 2)
    vein = np.exp(-((v / 0.018) ** 2)) * leaf
    leaf_col = np.array([0.20, 0.46, 0.12], dtype=np.float32)[None, None, :] * (0.82 + 0.25 * (1.0 - np.clip((v + 0.1) / 0.2, 0, 1))[..., None])
    leaf_col = leaf_col * (1.0 - 0.25 * vein[..., None]) + np.array([0.42, 0.62, 0.25], dtype=np.float32)[None, None, :] * (0.25 * vein[..., None])

    alpha = np.clip(np.maximum.reduce([body, stem, leaf]), 0.0, 1.0)
    # 合成：先果体，再果柄，最后叶片
    color = color * (1.0 - stem[..., None]) + stem_col[None, None, :] * stem[..., None]
    color = color * (1.0 - leaf[..., None]) + leaf_col * leaf[..., None]
    return np.clip(color, 0.0, 1.0).astype(np.float32), alpha.astype(np.float32)


def _render_orange(maturity: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = 320
    c = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    X, Y = np.meshgrid(c, c)
    r = np.hypot(X, Y / 0.96)
    R = 0.80 * (1.0 - 0.035 * np.exp(-((Y + 0.74) / 0.12) ** 2))
    inside = R - r
    body = _smoothstep(0.0, 0.026, inside)
    norm_r = np.clip(r / R, 0.0, 1.0)

    base = _pick_base(_PALETTES, "orange", maturity, rng)
    shade, spec = _shade_sphere(X, Y, norm_r, rng)
    color = base[None, None, :] * shade[..., None]
    color = color + spec[..., None] * np.array([1.0, 0.92, 0.72], dtype=np.float32)
    color = color * (1.0 + 0.055 * _lowfreq_noise(n, rng, grid=10)[..., None])

    # 油胞（细密小点）：亮/暗两类
    pore_list_light, pore_list_dark = [], []
    for _ in range(130):
        cx, cy = rng.uniform(-0.62, 0.62), rng.uniform(-0.62, 0.62)
        if cx * cx + cy * cy > 0.62**2:
            continue
        rr = rng.uniform(0.010, 0.026)
        target = pore_list_light if rng.random() < 0.55 else pore_list_dark
        target.append(((cx + 1) * 0.5 * n, (cy + 1) * 0.5 * n, rr * 0.5 * n, rr * 0.5 * n, 0, int(rng.uniform(0.3, 0.65) * 255)))
    pores_light = _ellipse_mask(n, pore_list_light) * body
    pores_dark = _ellipse_mask(n, pore_list_dark) * body
    color = color * (1.0 - 0.35 * pores_light[..., None]) + np.clip(base * 1.45 + 0.12, 0, 1)[None, None, :] * (0.35 * pores_light[..., None])
    color = color * (1.0 - 0.42 * pores_dark[..., None]) + (base * 0.45)[None, None, :] * (0.42 * pores_dark[..., None])

    if maturity == "overripe":
        wrinkle = 0.5 + 0.5 * np.sin(np.arctan2(Y, X) * 11.0 + r * 9.0 + rng.uniform(0, 6.28))
        color = color * (1.0 - 0.10 * wrinkle[..., None])
        spot_mask = _ellipse_mask(
            n,
            [
                (
                    (rng.uniform(-0.55, 0.55) + 1) * 0.5 * n,
                    (rng.uniform(-0.55, 0.55) + 1) * 0.5 * n,
                    rng.uniform(0.035, 0.11) * 0.5 * n,
                    rng.uniform(0.03, 0.09) * 0.5 * n,
                    rng.uniform(0, 180),
                    int(rng.uniform(0.55, 0.9) * 255),
                )
                for _ in range(int(rng.integers(14, 24)))
            ],
        ) * body
        mold_mask = _ellipse_mask(
            n,
            [
                (
                    (rng.uniform(-0.45, 0.45) + 1) * 0.5 * n,
                    (rng.uniform(-0.45, 0.45) + 1) * 0.5 * n,
                    rng.uniform(0.07, 0.16) * 0.5 * n,
                    rng.uniform(0.05, 0.11) * 0.5 * n,
                    rng.uniform(0, 180),
                    int(rng.uniform(0.4, 0.65) * 255),
                )
                for _ in range(int(rng.integers(2, 5)))
            ],
        ) * body
        color = color * (1.0 - spot_mask[..., None]) + np.array([0.12, 0.09, 0.05], dtype=np.float32)[None, None, :] * spot_mask[..., None]
        color = color * (1.0 - 0.72 * mold_mask[..., None]) + np.array([0.40, 0.43, 0.30], dtype=np.float32)[None, None, :] * (0.72 * mold_mask[..., None])
    color = np.clip(color, 0.0, 1.0)

    # 顶部星状果蒂（小绿叶/褐色蒂）
    star_pts = []
    cx, cy = 0.0, -0.79
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        rad = 0.10 if i % 2 == 0 else 0.045
        star_pts.append(((cx + rad * math.cos(ang) + 1) * 0.5 * n, (cy + rad * math.sin(ang) + 1) * 0.5 * n))
    calyx = _mask_from_polygons(n, [star_pts])
    calyx_col = np.array([0.22, 0.34, 0.10], dtype=np.float32) if maturity != "overripe" else np.array([0.20, 0.15, 0.07], dtype=np.float32)
    stem = _segment_mask(X, Y, 0.0, -0.80, 0.02, -0.98, 0.035)
    stem_col = np.array([0.28, 0.19, 0.08], dtype=np.float32)
    # 可选小叶片
    leaf = np.zeros_like(body)
    leaf_col = np.zeros_like(color)
    if rng.random() < 0.65:
        lx, ly = X - 0.26, Y + 0.85
        ang = math.radians(rng.uniform(-45, -15))
        u = lx * math.cos(ang) + ly * math.sin(ang)
        v = -lx * math.sin(ang) + ly * math.cos(ang)
        leaf = _smoothstep(1.0, 0.85, (u / 0.20) ** 2 + (v / 0.075) ** 2)
        leaf_col = np.array([0.20, 0.45, 0.12], dtype=np.float32)[None, None, :] * np.ones_like(color)

    color = color * (1.0 - stem[..., None]) + stem_col[None, None, :] * stem[..., None]
    color = color * (1.0 - calyx[..., None]) + calyx_col[None, None, :] * calyx[..., None]
    color = color * (1.0 - leaf[..., None]) + leaf_col * leaf[..., None]
    alpha = np.clip(np.maximum.reduce([body, stem, calyx, leaf]), 0.0, 1.0)
    return np.clip(color, 0.0, 1.0).astype(np.float32), alpha.astype(np.float32)


def _render_banana(maturity: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    nw, nh = 440, 260
    xs = np.linspace(-1.5, 1.5, nw, dtype=np.float32)
    ys = np.linspace(-0.9, 0.9, nh, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    yc = -0.40 * X**2 + 0.20
    width = 0.265 * np.sqrt(np.clip(1.0 - X**2, 0.0, 1.0)) + 0.018
    dy = Y - yc
    inside = width - np.abs(dy)
    body = _smoothstep(0.0, 0.022, inside) * _smoothstep(1.02, 0.96, np.abs(X))

    base = _pick_base(_PALETTES, "banana", maturity, rng)
    u = np.clip(dy / np.maximum(width, 1e-3), -1.0, 1.0)
    # 圆柱感：上亮下暗 + 棱线 + 两端略暗
    shade = 0.60 + 0.46 * (-u) * 0.62 + 0.20 * (1.0 - u**2)
    shade = shade + 0.28 * np.exp(-(((u + 0.42) / 0.22) ** 2)) * np.exp(-((X - 0.05) / 0.75) ** 2)
    ridges = 1.0 + 0.045 * np.cos(u * math.pi * 3.5 + 0.4)
    ends = 1.0 - 0.14 * np.clip((np.abs(X) - 0.72) / 0.28, 0.0, 1.0)
    color = base[None, None, :] * (shade * ridges * ends)[..., None]
    color = color * (1.0 + 0.045 * _lowfreq_noise(max(nw, nh), rng, grid=8)[:nh, :nw, None])

    if maturity == "ripe":
        # 成熟香蕉：两端略带青/褐，少量糖斑
        green = np.clip((np.abs(X) - 0.82) / 0.18, 0.0, 1.0) * 0.30
        color = color * (1.0 - green[..., None]) + np.array([0.62, 0.66, 0.18], dtype=np.float32)[None, None, :] * (green[..., None] * shade[..., None])
        sugar_spots = []
        for _ in range(int(rng.integers(5, 11))):
            sx = float(rng.uniform(-0.85, 0.85))
            sy = -0.40 * sx**2 + 0.20 + float(rng.uniform(-0.10, 0.10))
            sr = float(rng.uniform(0.012, 0.026))
            sugar_spots.append(
                (
                    (sx + 1.5) / 3.0 * nw,
                    (sy + 0.9) / 1.8 * nh,
                    sr * nw / 3.0,
                    sr * nw / 3.0,
                    0,
                    int(rng.uniform(0.35, 0.6) * 255),
                )
            )
        sugar = _ellipse_mask(max(nw, nh), sugar_spots)[:nh, :nw] * body
        color = color * (1.0 - 0.55 * sugar[..., None]) + np.array([0.30, 0.18, 0.08], dtype=np.float32)[None, None, :] * (0.55 * sugar[..., None])
    elif maturity == "overripe":
        # 过熟香蕉：大面积褐斑/黑斑
        big = _ellipse_mask(
            max(nw, nh),
            [
                (
                    ((cx + 1.5) / 3.0) * nw,
                    ((-0.40 * cx**2 + 0.20 + rng.uniform(-0.10, 0.10) + 0.9) / 1.8) * nh,
                    rng.uniform(0.08, 0.22) * nw / 3.0,
                    rng.uniform(0.05, 0.11) * nw / 3.0,
                    rng.uniform(-30, 30),
                    int(rng.uniform(0.55, 0.88) * 255),
                )
                for cx in rng.uniform(-0.8, 0.8, size=int(rng.integers(12, 20)))
            ],
        )[:nh, :nw] * body
        color = color * (1.0 - big[..., None]) + np.array([0.10, 0.06, 0.03], dtype=np.float32)[None, None, :] * big[..., None]
        dark = _ellipse_mask(
            max(nw, nh),
            [
                (
                    ((rng.uniform(-0.9, 0.9) + 1.5) / 3.0) * nw,
                    ((rng.uniform(-0.35, 0.35) + 0.9) / 1.8) * nh,
                    rng.uniform(0.03, 0.07) * nw / 3.0,
                    rng.uniform(0.03, 0.07) * nw / 3.0,
                    0,
                    int(rng.uniform(0.5, 0.8) * 255),
                )
                for _ in range(int(rng.integers(8, 16)))
            ],
        )[:nh, :nw] * body
        color = color * (1.0 - 0.65 * dark[..., None]) + np.array([0.16, 0.12, 0.06], dtype=np.float32)[None, None, :] * (0.65 * dark[..., None])
    color = np.clip(color, 0.0, 1.0)

    # 果柄（左端）与花端尖端（右端）
    x_left, y_left = -1.0, -0.40 * 1.0 + 0.20
    stem = _segment_mask(X, Y, x_left + 0.03, y_left, x_left - 0.15, y_left - 0.07, 0.052)
    tip = _smoothstep(0.070, 0.035, np.hypot(X - 1.0, Y - (-0.40 + 0.20)))
    stem_col = np.array([0.26, 0.28, 0.10], dtype=np.float32) if maturity != "overripe" else np.array([0.22, 0.14, 0.06], dtype=np.float32)
    tip_col = np.array([0.24, 0.15, 0.06], dtype=np.float32)
    color = color * (1.0 - stem[..., None]) + stem_col[None, None, :] * stem[..., None]
    color = color * (1.0 - tip[..., None]) + tip_col[None, None, :] * tip[..., None]
    alpha = np.clip(np.maximum.reduce([body, stem, tip]), 0.0, 1.0)
    return np.clip(color, 0.0, 1.0).astype(np.float32), alpha.astype(np.float32)


_RENDERERS = {"apple": _render_apple, "orange": _render_orange, "banana": _render_banana}


def render_fruit(fruit: str, maturity: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return _RENDERERS[fruit](maturity, rng)


def _warp_sprite(
    rgb: np.ndarray, alpha: np.ndarray, angle: float, flip_h: bool = False, flip_v: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    if flip_h:
        rgb, alpha = rgb[:, ::-1], alpha[:, ::-1]
    if flip_v:
        rgb, alpha = rgb[::-1, :], alpha[::-1, :]
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    alpha = np.ascontiguousarray(alpha, dtype=np.float32)
    premul = rgb * alpha[..., None]
    if abs(angle) > 0.01:
        h, w = alpha.shape
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        cos, sin = abs(mat[0, 0]), abs(mat[0, 1])
        new_w, new_h = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
        mat[0, 2] += new_w / 2.0 - w / 2.0
        mat[1, 2] += new_h / 2.0 - h / 2.0
        premul = cv2.warpAffine(premul, mat, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        alpha = cv2.warpAffine(alpha, mat, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rgb = premul / np.maximum(alpha[..., None], 1e-4)
    # 裁剪到有效 alpha 区域
    ys, xs = np.where(alpha > 0.02)
    if len(xs) == 0:
        return rgb[:1, :1], alpha[:1, :1]
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return np.clip(rgb[y0:y1, x0:x1], 0.0, 1.0), np.clip(alpha[y0:y1, x0:x1], 0.0, 1.0)


def _make_background(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn, yn = xx / width, yy / height
    style = str(rng.choice(["gradient", "wood", "cloth", "slate"], p=[0.34, 0.30, 0.20, 0.16]))
    if style == "gradient":
        palette = np.array(
            [(0.86, 0.83, 0.77), (0.76, 0.73, 0.68), (0.60, 0.63, 0.69), (0.46, 0.43, 0.40), (0.82, 0.77, 0.68), (0.35, 0.38, 0.44)],
            dtype=np.float32,
        )
        base = palette[int(rng.integers(0, len(palette)))] * rng.uniform(0.88, 1.05)
        ang = rng.uniform(0, 2 * math.pi)
        g = xn * math.cos(ang) + yn * math.sin(ang)
        g = (g - g.min()) / (g.max() - g.min() + 1e-6)
        col = base[None, None, :] * (0.80 + 0.32 * g[..., None])
    elif style == "wood":
        base = np.array([rng.uniform(150, 198), rng.uniform(108, 152), rng.uniform(70, 112)], dtype=np.float32) / 255.0
        horizontal = rng.random() < 0.7
        axis = yy if horizontal else xx
        cross = xx if horizontal else yy
        plank = rng.uniform(78, 128)
        seam = np.abs(((axis / plank) % 1.0) - 0.5) > 0.485
        grain = 0.5 + 0.5 * np.sin(axis * rng.uniform(0.10, 0.22) + 3.0 * _lowfreq_noise(max(width, height), rng, grid=6)[:height, :width] + cross * 0.012)
        col = base[None, None, :] * (0.84 + 0.24 * grain[..., None])
        col[seam] *= 0.55
        # 少量木节
        for _ in range(int(rng.integers(0, 3))):
            cx, cy = rng.uniform(0, width), rng.uniform(0, height)
            d = np.hypot(xx - cx, (yy - cy) * 1.8)
            ring = np.exp(-((d - rng.uniform(12, 26)) / 5.0) ** 2)
            col *= (1.0 - 0.22 * ring[..., None])
    elif style == "cloth":
        palette = np.array([(0.70, 0.77, 0.86), (0.84, 0.76, 0.72), (0.77, 0.73, 0.84), (0.86, 0.83, 0.73)], dtype=np.float32)
        base = palette[int(rng.integers(0, len(palette)))] * rng.uniform(0.88, 1.04)
        weave = 0.018 * np.sin(xx * 1.8) + 0.018 * np.sin(yy * 1.8) + 0.035 * np.sin(xx * 0.035 + yy * 0.02 + rng.uniform(0, 6))
        col = base[None, None, :] * (1.0 + weave[..., None])
        col = col * (1.0 + 0.05 * _lowfreq_noise(max(width, height), rng, grid=7)[:height, :width, None])
    else:
        base = np.array([rng.uniform(52, 82), rng.uniform(58, 90), rng.uniform(68, 102)], dtype=np.float32) / 255.0
        g = xn * rng.uniform(-0.5, 0.5) + yn * rng.uniform(0.2, 0.8)
        g = (g - g.min()) / (g.max() - g.min() + 1e-6)
        col = base[None, None, :] * (0.85 + 0.35 * g[..., None])
        col = col * (1.0 + 0.06 * _lowfreq_noise(max(width, height), rng, grid=10)[:height, :width, None])
    # 细颗粒噪声
    col = col * (1.0 + 0.025 * _lowfreq_noise(max(width, height), rng, grid=32)[:height, :width, None])
    return np.clip(col, 0.04, 0.96).astype(np.float32)


def generate_image(
    width: int,
    height: int,
    class_ids: list[int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """生成一张图（RGB uint8）和对应的目标列表（YOLO 标注来源）。"""
    bg = _make_background(width, height, rng)
    scale_canvas = min(width / 640.0, height / 480.0)

    order = list(range(len(class_ids)))
    rng.shuffle(order)
    placements: list[dict[str, Any]] = []
    boxes_for_overlap: list[tuple[float, float, float, float]] = []

    for idx in order:
        class_id = int(class_ids[idx])
        info = parse_class_name(CLASS_NAMES[class_id])
        fruit, maturity = info["fruit"], info["maturity"]
        rgb, alpha = render_fruit(fruit, maturity, rng)
        if fruit == "banana":
            angle = float(rng.uniform(-55, 55))
            flip_h = bool(rng.random() < 0.25)
            flip_v = bool(rng.random() < 0.20)
        else:
            angle = float(rng.uniform(-180, 180))
            flip_h = bool(rng.random() < 0.5)
            flip_v = False
        rgb, alpha = _warp_sprite(rgb, alpha, angle, flip_h, flip_v)
        bh, bw = alpha.shape
        if fruit == "banana":
            desired = float(rng.uniform(150, 218) * scale_canvas)
        else:
            desired = float(rng.uniform(82, 134) * scale_canvas)
        scale = desired / max(bw, bh)
        new_w, new_h = max(8, int(round(bw * scale))), max(8, int(round(bh * scale)))
        if new_w >= width - 8 or new_h >= height - 8:
            shrink = min((width - 16) / new_w, (height - 16) / new_h)
            new_w, new_h = max(8, int(new_w * shrink)), max(8, int(new_h * shrink))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_AREA)

        best_pos: tuple[float, float, float] | None = None
        for _ in range(140):
            cx = float(rng.uniform(new_w / 2 + 4, width - new_w / 2 - 4))
            cy = float(rng.uniform(new_h / 2 + 4, height - new_h / 2 - 4))
            x0, y0 = cx - new_w / 2, cy - new_h / 2
            x1, y1 = x0 + new_w, y0 + new_h
            max_iou = 0.0
            for bx0, by0, bx1, by1 in boxes_for_overlap:
                ix0, iy0 = max(x0, bx0), max(y0, by0)
                ix1, iy1 = min(x1, bx1), min(y1, by1)
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                union = new_w * new_h + (bx1 - bx0) * (by1 - by0) - inter
                max_iou = max(max_iou, inter / max(union, 1e-6))
            if best_pos is None or max_iou < best_pos[2]:
                best_pos = (cx, cy, max_iou)
            if max_iou <= 0.20:
                break
        assert best_pos is not None
        cx, cy, _ = best_pos
        x0 = int(round(cx - new_w / 2))
        y0 = int(round(cy - new_h / 2))
        x0 = max(0, min(width - new_w, x0))
        y0 = max(0, min(height - new_h, y0))
        boxes_for_overlap.append((float(x0), float(y0), float(x0 + new_w), float(y0 + new_h)))
        placements.append(
            {
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "fruit": fruit,
                "maturity": maturity,
                "rgb": rgb,
                "alpha": alpha,
                "x0": x0,
                "y0": y0,
            }
        )

    # 统一投影阴影（在所有水果之下）
    shadow = np.zeros((height, width), dtype=np.float32)
    for p in placements:
        ph, pw = p["alpha"].shape
        cx, cy = p["x0"] + pw / 2, p["y0"] + ph / 2
        cv2.ellipse(
            shadow,
            (int(cx + pw * 0.05 + 5), int(cy + ph * 0.10 + 7)),
            (max(6, int(pw * 0.42)), max(5, int(ph * 0.28))),
            0, 0, 360, 1.0, -1,
        )
    sigma = max(4.0, min(width, height) * 0.016)
    shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg = bg * (1.0 - 0.42 * np.clip(shadow, 0.0, 1.0)[..., None])

    objects: list[dict[str, Any]] = []
    for p in placements:
        rgb, alpha = p["rgb"], p["alpha"]
        ph, pw = alpha.shape
        x0, y0 = p["x0"], p["y0"]
        roi = bg[y0 : y0 + ph, x0 : x0 + pw]
        a = alpha[..., None]
        bg[y0 : y0 + ph, x0 : x0 + pw] = roi * (1.0 - a) + rgb * a

        # 标注框取 alpha 有效区域（含果柄/叶片），裁剪到画面内
        ys, xs = np.where(alpha > 0.15)
        if len(xs) == 0:
            bx0, by0, bx1, by1 = x0, y0, x0 + pw - 1, y0 + ph - 1
        else:
            bx0, bx1 = x0 + int(xs.min()), x0 + int(xs.max())
            by0, by1 = y0 + int(ys.min()), y0 + int(ys.max())
        bx0, by0 = max(0, bx0), max(0, by0)
        bx1, by1 = min(width - 1, bx1), min(height - 1, by1)
        if bx1 - bx0 < 6 or by1 - by0 < 6:
            continue
        cx_n = (bx0 + bx1) / 2.0 / width
        cy_n = (by0 + by1) / 2.0 / height
        bw_n = (bx1 - bx0) / width
        bh_n = (by1 - by0) / height
        objects.append(
            {
                "class_id": p["class_id"],
                "class_name": p["class_name"],
                "fruit": p["fruit"],
                "maturity": p["maturity"],
                "bbox_xyxy": [int(bx0), int(by0), int(bx1), int(by1)],
                "bbox_norm": [round(cx_n, 6), round(cy_n, 6), round(bw_n, 6), round(bh_n, 6)],
            }
        )

    # 全局光照、色温、暗角与噪声
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn, yn = xx / width, yy / height
    ang = rng.uniform(0, 2 * math.pi)
    light_g = 0.5 + 0.5 * (xn * math.cos(ang) + yn * math.sin(ang) + 1.0) * 0.5
    light = rng.uniform(0.86, 1.08) * (0.90 + 0.20 * light_g)
    bg = bg * light[..., None]
    # 色温
    tint = np.array([1.0 + rng.uniform(-0.035, 0.045), 1.0 + rng.uniform(-0.02, 0.02), 1.0 + rng.uniform(-0.045, 0.035)], dtype=np.float32)
    bg = bg * tint[None, None, :]
    # 暗角
    rr = np.hypot(xn - 0.5, yn - 0.5)
    vignette = 1.0 - rng.uniform(0.08, 0.24) * np.clip((rr - 0.28) / 0.48, 0.0, 1.0) ** 1.6
    bg = bg * vignette[..., None]
    # 轻微模糊与噪声
    if rng.random() < 0.55:
        bg = cv2.GaussianBlur(bg, (3, 3), sigmaX=rng.uniform(0.35, 0.65))
    bg = bg + rng.normal(0.0, rng.uniform(0.008, 0.018), bg.shape).astype(np.float32)
    rgb_u8 = np.clip(bg * 255.0, 0, 255).astype(np.uint8)
    return rgb_u8, objects


def _class_schedule(num_images: int, rng: np.random.Generator) -> list[list[int]]:
    n_per = rng.choice([1, 2, 3, 4], size=num_images, p=[0.16, 0.38, 0.31, 0.15])
    total = int(n_per.sum())
    reps = int(math.ceil(total / len(CLASS_NAMES)))
    pool = np.array(list(range(len(CLASS_NAMES))) * reps, dtype=np.int64)
    rng.shuffle(pool)
    schedule: list[list[int]] = []
    cursor = 0
    for n in n_per:
        schedule.append([int(x) for x in pool[cursor : cursor + int(n)]])
        cursor += int(n)
    return schedule


def generate_dataset(
    output_dir: str | Path,
    num_images: int = 600,
    width: int = 640,
    height: int = 480,
    seed: int = 42,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """生成合成数据集到 output_dir/{images,labels}，并写 manifest.jsonl / summary.json。"""
    out = Path(output_dir)
    images_dir = out / "images"
    labels_dir = out / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    schedule = _class_schedule(num_images, rng)
    t0 = time.time()
    class_counts = {name: 0 for name in CLASS_NAMES}
    manifest_path = out / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as mf:
        for i, class_ids in enumerate(schedule):
            img_rgb, objects = generate_image(width, height, class_ids, rng)
            stem = f"synthetic_{i:04d}"
            img_path = images_dir / f"{stem}.jpg"
            label_path = labels_dir / f"{stem}.txt"
            cv2.imwrite(str(img_path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            lines = []
            for obj in objects:
                cx, cy, w, h = obj["bbox_norm"]
                lines.append(f"{obj['class_id']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                class_counts[obj["class_name"]] += 1
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            record = {
                "image": f"images/{stem}.jpg",
                "label": f"labels/{stem}.txt",
                "width": width,
                "height": height,
                "synthetic": True,
                "seed": seed,
                "objects": objects,
            }
            mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            if progress:
                progress(i + 1, num_images)
    elapsed = round(time.time() - t0, 2)
    summary = {
        "name": "fruit-ripeness-synthetic",
        "synthetic": True,
        "generator": "src/synthetic.py (OpenCV + NumPy + PIL 程序化绘制)",
        "num_images": num_images,
        "width": width,
        "height": height,
        "seed": seed,
        "instances": int(sum(class_counts.values())),
        "class_counts": class_counts,
        "class_names": list(CLASS_NAMES),
        "elapsed_seconds": elapsed,
        "note": "程序化合成演示数据集，仅用于跑通训练/评估/演示全链路，不代表真实场景精度。",
        "manifest": "manifest.jsonl",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "SYNTHETIC_DATASET.txt").write_text(
        "本目录为程序化生成的 SYNTHETIC（合成）水果成熟度演示数据集。\n"
        "仅用于验证 YOLOv8 训练、评估与 Gradio 演示全链路，不代表真实场景检测精度。\n"
        "真实课程项目请使用手机拍摄 + labelImg 标注的数据替换本数据集（见 docs/annotation_guide.md）。\n",
        encoding="utf-8",
    )
    return summary

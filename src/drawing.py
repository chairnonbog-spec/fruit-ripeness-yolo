"""检测结果可视化：按成熟度着色画框、中文标签、实时统计面板、HTML 卡片与表格。"""
from __future__ import annotations

from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .classes import (
    CLASS_NAMES,
    FRUIT_CN,
    FRUITS,
    MATURITIES,
    MATURITY_CN,
    MATURITY_COLORS_HEX,
    MATURITY_COLORS_RGB,
    display_label,
    parse_class_name,
)
from .fonts import get_pil_font


def compute_stats(detections: Iterable[dict[str, Any]], class_names: list[str] | None = None) -> dict[str, Any]:
    """统计总数、各成熟度、各水果、各类别数量（9 类全部保留，便于展示 0 值）。"""
    order = list(class_names) if class_names else list(CLASS_NAMES)
    by_class: dict[str, int] = {name: 0 for name in order}
    by_maturity: dict[str, int] = {m: 0 for m in MATURITIES}
    by_fruit: dict[str, int] = {f: 0 for f in FRUITS}
    dets = list(detections)
    for d in dets:
        name = str(d.get("class_name", ""))
        info = parse_class_name(name)
        if name not in by_class:
            by_class[name] = 0
        by_class[name] += 1
        if info["maturity"] in by_maturity:
            by_maturity[info["maturity"]] += 1
        if info["fruit"] in by_fruit:
            by_fruit[info["fruit"]] += 1
    present = [name for name, count in by_class.items() if count > 0]
    return {
        "total": len(dets),
        "by_class": by_class,
        "by_maturity": by_maturity,
        "by_fruit": by_fruit,
        "present": present,
        "class_names": list(by_class.keys()),
    }


def _panel_lines(stats: dict[str, Any], font, bold_font, max_text_width: int) -> list[tuple[str, Any]]:
    """构造统计面板内容：返回 [(kind, payload)]，kind ∈ {title, maturity, class, empty}。"""
    lines: list[tuple[str, Any]] = [("title", f"检测统计  共 {stats['total']} 个")]
    if stats["total"] == 0:
        lines.append(("empty", "未检测到水果，可降低置信度阈值重试"))
        return lines
    lines.append(("maturity", [(m, stats["by_maturity"].get(m, 0)) for m in MATURITIES]))
    # 逐类数量（仅显示非零类别），按每行最大宽度自动换行
    items: list[list[tuple[str, int]]] = []
    current: list[tuple[str, int]] = []
    for name in stats["class_names"]:
        count = stats["by_class"].get(name, 0)
        if count <= 0:
            continue
        label = display_label(name)
        candidate = current + [(label, count)]
        text = "   ".join(f"{lbl} {c}" for lbl, c in candidate)
        if current and font.getlength(text) > max_text_width:
            items.append(current)
            current = [(label, count)]
        else:
            current = candidate
    if current:
        items.append(current)
    for row in items:
        lines.append(("class", row))
    return lines


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    stats: dict[str, Any] | None = None,
    class_names: list[str] | None = None,
    show_panel: bool = True,
    show_conf: bool = True,
    panel_title: str | None = None,
) -> np.ndarray:
    """在 BGR 图像上画框、标签和统计面板，返回新的 BGR 图像。"""
    if image_bgr is None:
        raise ValueError("image_bgr 不能为空")
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil, "RGBA")
    width, height = pil.size
    base_font_size = max(13, int(round(min(width, height) / 34)))
    font = get_pil_font(base_font_size, bold=False)
    bold_font = get_pil_font(base_font_size, bold=True)
    title_font = get_pil_font(max(base_font_size + 2, int(round(min(width, height) / 30))), bold=True)

    # 大框先画，小框后画，避免小目标被遮挡
    def _area(d: dict[str, Any]) -> float:
        x1, y1, x2, y2 = d["xyxy"]
        return float((x2 - x1) * (y2 - y1))

    for det in sorted(detections, key=_area, reverse=True):
        x1, y1, x2, y2 = [float(v) for v in det["xyxy"]]
        x1, x2 = max(0.0, min(width - 1.0, x1)), max(0.0, min(width - 1.0, x2))
        y1, y2 = max(0.0, min(height - 1.0, y1)), max(0.0, min(height - 1.0, y2))
        info = parse_class_name(str(det.get("class_name", "")))
        color = info["color_rgb"]
        outline = max(3, base_font_size // 5 + 1)
        line_w = max(2, outline - 2)
        # 黑色描边 + 成熟度颜色框，保证在任意水果颜色上都清晰
        draw.rectangle([x1 - outline, y1 - outline, x2 + outline, y2 + outline], outline=(15, 23, 42, 230), width=outline)
        draw.rectangle([x1, y1, x2, y2], outline=color + (255,), width=line_w)

        text = display_label(str(det.get("class_name", "")), float(det.get("conf", 0.0)) if show_conf else None)
        tb = draw.textbbox((0, 0), text, font=bold_font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad_x, pad_y = max(5, base_font_size // 3), max(3, base_font_size // 5)
        label_w, label_h = tw + pad_x * 2, th + pad_y * 2
        lx1 = max(0.0, min(width - label_w, x1))
        ly1 = y1 - label_h - 2
        if ly1 < 0:
            ly1 = min(height - label_h, y1 + 2)
        lx2, ly2 = lx1 + label_w, ly1 + label_h
        draw.rounded_rectangle([lx1, ly1, lx2, ly2], radius=max(4, base_font_size // 4), fill=color + (245,), outline=(15, 23, 42, 255), width=max(1, base_font_size // 10))
        draw.text((lx1 + pad_x, ly1 + pad_y - tb[1]), text, font=bold_font, fill=(255, 255, 255, 255))

    if show_panel:
        if stats is None:
            stats = compute_stats(detections, class_names)
        margin = max(8, int(min(width, height) * 0.02))
        pad = max(8, base_font_size // 2 + 2)
        max_text_width = max(140, int(width * 0.58))
        lines = _panel_lines(stats, font, bold_font, max_text_width)
        if panel_title:
            lines.insert(0, ("title", panel_title))
        line_gap = max(4, base_font_size // 3)
        # 计算面板尺寸
        content_w = 0
        heights: list[int] = []
        for kind, payload in lines:
            if kind == "title":
                tb = draw.textbbox((0, 0), payload, font=title_font)
                content_w = max(content_w, tb[2] - tb[0])
                heights.append(tb[3] - tb[1] + 4)
            elif kind == "maturity":
                seg_w = sum(get_pil_font(base_font_size, bold=True).getlength(f"{MATURITY_CN[m]} {c}") + base_font_size + 16 for m, c in payload)
                content_w = max(content_w, int(seg_w))
                heights.append(base_font_size + 8)
            elif kind == "class":
                text = "   ".join(f"{lbl} {c}" for lbl, c in payload)
                content_w = max(content_w, int(font.getlength(text)))
                heights.append(base_font_size + 6)
            else:
                content_w = max(content_w, int(font.getlength(payload)))
                heights.append(base_font_size + 6)
        panel_w = min(width - margin * 2, content_w + pad * 2)
        panel_h = sum(heights) + line_gap * (len(lines) - 1) + pad * 2
        # 在四个角中选择与检测框重叠面积最小的位置，避免统计面板遮挡标签/目标
        corners = [
            (margin, margin),
            (width - margin - panel_w, margin),
            (margin, height - margin - panel_h),
            (width - margin - panel_w, height - margin - panel_h),
        ]

        def _overlap(rect: tuple[float, float, float, float]) -> float:
            rx1, ry1, rx2, ry2 = rect
            total = 0.0
            for det in detections:
                dx1, dy1, dx2, dy2 = [float(v) for v in det["xyxy"]]
                pad_det = max(6.0, base_font_size * 1.2)
                ix1, iy1 = max(rx1, dx1 - pad_det), max(ry1, dy1 - pad_det * 2)
                ix2, iy2 = min(rx2, dx2 + pad_det), min(ry2, dy2 + pad_det)
                total += max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            return total

        px1, py1 = min(corners, key=lambda c: _overlap((c[0], c[1], c[0] + panel_w, c[1] + panel_h)))
        px1, py1 = max(0.0, px1), max(0.0, py1)
        px2, py2 = px1 + panel_w, py1 + panel_h
        overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.rounded_rectangle([px1, py1, px2, py2], radius=12, fill=(15, 23, 42, 208), outline=(148, 163, 184, 170), width=1)
        pil = Image.alpha_composite(pil.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(pil, "RGBA")
        cy = py1 + pad
        for (kind, payload), lh in zip(lines, heights):
            if kind == "title":
                draw.text((px1 + pad, cy), payload, font=title_font, fill=(248, 250, 252, 255))
            elif kind == "maturity":
                cx = px1 + pad
                mfont = get_pil_font(base_font_size, bold=True)
                for m, c in payload:
                    color = MATURITY_COLORS_RGB.get(m, (148, 163, 184))
                    r = max(4, base_font_size // 4)
                    draw.ellipse([cx, cy + base_font_size / 2 - r + 1, cx + r * 2, cy + base_font_size / 2 + r + 1], fill=color + (255,))
                    cx += r * 2 + 6
                    txt = f"{MATURITY_CN.get(m, m)} {c}"
                    draw.text((cx, cy), txt, font=mfont, fill=(241, 245, 249, 255))
                    cx += mfont.getlength(txt) + 16
            elif kind == "class":
                text = "   ".join(f"{lbl} {c}" for lbl, c in payload)
                draw.text((px1 + pad, cy), text, font=font, fill=(203, 213, 225, 255))
            else:
                draw.text((px1 + pad, cy), payload, font=font, fill=(226, 232, 240, 255))
            cy += lh + line_gap

    out_rgb = np.asarray(pil.convert("RGB"))
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def draw_ground_truth(
    image_bgr: np.ndarray,
    objects: list[dict[str, Any]],
    class_names: list[str] | None = None,
    show_panel: bool = True,
) -> np.ndarray:
    """把 YOLO 标注画到图片上（用于数据集可视化/检查）。"""
    names = class_names or list(CLASS_NAMES)
    dets = []
    for obj in objects:
        cid = int(obj["class_id"])
        name = names[cid] if 0 <= cid < len(names) else f"class_{cid}"
        if "bbox_xyxy" in obj:
            xyxy = obj["bbox_xyxy"]
        else:
            h, w = image_bgr.shape[:2]
            cx, cy, bw, bh = obj["bbox_norm"]
            xyxy = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
        dets.append({"class_name": name, "conf": 0.0, "xyxy": xyxy})
    stats = compute_stats(dets, names)
    return draw_detections(image_bgr, dets, stats=stats, show_panel=show_panel, show_conf=False)


def stats_to_html(stats: dict[str, Any]) -> str:
    """Gradio HTML 统计卡片：总数 + 三档成熟度 + 各类别数量。"""
    total = stats["total"]
    cards = [
        ("检测总数", total, "#0f172a", "#f8fafc", "个"),
        ("未熟", stats["by_maturity"].get("unripe", 0), MATURITY_COLORS_HEX["unripe"], "#f0fdf4", "个"),
        ("成熟", stats["by_maturity"].get("ripe", 0), MATURITY_COLORS_HEX["ripe"], "#fffbeb", "个"),
        ("过熟", stats["by_maturity"].get("overripe", 0), MATURITY_COLORS_HEX["overripe"], "#fef2f2", "个"),
    ]
    cards_html = "".join(
        f'<div class="fr-stat-card" style="border-top:4px solid {color};background:{bg};">'
        f'<div class="fr-stat-label" style="color:{color if idx else "#475569"};">{label}</div>'
        f'<div class="fr-stat-value" style="color:{color};">{value}<span class="fr-stat-unit">{unit}</span></div>'
        f"</div>"
        for idx, (label, value, color, bg, unit) in enumerate(cards)
    )
    chips = []
    for name in stats["class_names"]:
        count = stats["by_class"].get(name, 0)
        if count <= 0:
            continue
        info = parse_class_name(name)
        chips.append(
            f'<span class="fr-chip" style="border-color:{info["color_hex"]};color:{info["color_hex"]};">'
            f'<span class="fr-dot" style="background:{info["color_hex"]};"></span>{info["fruit_cn"]}·{info["maturity_cn"]}'
            f'<b>{count}</b></span>'
        )
    if not chips:
        chips_html = '<span class="fr-empty-hint">暂无检测结果（可尝试降低置信度阈值，或上传含水果的图片/视频）</span>'
    else:
        chips_html = "".join(chips)
    return f'<div class="fr-stats"><div class="fr-cards">{cards_html}</div><div class="fr-chips">{chips_html}</div></div>'


def empty_stats_html(message: str = "等待检测…") -> str:
    return f'<div class="fr-stats fr-stats-empty"><span class="fr-empty-hint">{message}</span></div>'


def stats_to_dataframe(stats: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for name in CLASS_NAMES:
        info = parse_class_name(name)
        rows.append(
            {
                "水果": info["fruit_cn"],
                "成熟度": info["maturity_cn"],
                "类别标识": name,
                "数量": int(stats["by_class"].get(name, 0)),
            }
        )
    # 若模型还有额外类别，一并追加
    for name in stats.get("class_names", []):
        if name not in CLASS_NAMES:
            info = parse_class_name(name)
            rows.append({"水果": info["fruit_cn"], "成熟度": info["maturity_cn"], "类别标识": name, "数量": int(stats["by_class"].get(name, 0))})
    return pd.DataFrame(rows, columns=["水果", "成熟度", "类别标识", "数量"])


def empty_counts_dataframe() -> pd.DataFrame:
    return stats_to_dataframe(compute_stats([], list(CLASS_NAMES)))


def detections_to_dataframe(detections: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for d in sorted(detections, key=lambda x: float(x.get("conf", 0.0)), reverse=True):
        info = parse_class_name(str(d.get("class_name", "")))
        x1, y1, x2, y2 = [int(round(float(v))) for v in d["xyxy"]]
        rows.append(
            {
                "类别": d.get("class_name", ""),
                "水果": info["fruit_cn"],
                "成熟度": info["maturity_cn"],
                "置信度": round(float(d.get("conf", 0.0)), 3),
                "边界框 (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
            }
        )
    return pd.DataFrame(rows, columns=["类别", "水果", "成熟度", "置信度", "边界框 (x1, y1, x2, y2)"])


def empty_detail_dataframe() -> pd.DataFrame:
    return pd.DataFrame(columns=["类别", "水果", "成熟度", "置信度", "边界框 (x1, y1, x2, y2)"])


def stats_summary_text(stats: dict[str, Any]) -> str:
    parts = [f"总数 {stats['total']}"]
    for m in MATURITIES:
        parts.append(f"{MATURITY_CN[m]} {stats['by_maturity'].get(m, 0)}")
    detail = [f"{parse_class_name(n)['fruit_cn']}·{parse_class_name(n)['maturity_cn']} {c}" for n, c in stats["by_class"].items() if c > 0]
    if detail:
        parts.append(" / ".join(detail))
    return " | ".join(parts)

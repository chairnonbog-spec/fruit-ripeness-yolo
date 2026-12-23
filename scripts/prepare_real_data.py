#!/usr/bin/env python3
"""把 Roboflow Fruit Ripeness（Kaggle killa92 镜像）转换为本项目 9 类真实数据集。

处理流程：
1. 校验 zip 并解压到独立目录（可选；若 raw-dir 已含 data.yaml 则跳过）；
2. 只保留 Apple / Banana / Orange；把 Rotten 合并进 Overripe，输出 9 类；
3. MD5 + 64 位 pHash（DCT，Hamming <= 阈值）去重，剔除同图增强副本，按来源图分组；
4. 按主类别（图片中出现的最稀有类别）均衡抽取约 target-images 张；
5. 按来源图分组分层重划 train/val/test = 7:2:1，确保 9 类在三个 split 均出现；
6. 对 train 中 orange_unripe / orange_ripe 过采样（只在 train，不污染 val/test）；
7. 写出 YOLO 目录、manifest.json、dataset_stats.json、ATTRIBUTION.txt 与 data.yaml。

示例：
    python scripts/prepare_real_data.py \
        --zip /workspace/real_data/raw/fruit-ripeness-object-detection-dataset.zip \
        --raw-dir /workspace/real_data/extracted \
        --output dataset_real --data-yaml data.yaml --target-images 2800 --seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classes import CLASS_NAMES, MATURITY_CN, parse_class_name  # noqa: E402
from src.utils import ensure_dir, now_iso, save_json  # noqa: E402

TARGET_FRUITS = ("apple", "banana", "orange")
STAGE_TO_INDEX = {"unripe": 0, "ripe": 1, "overripe": 2, "rotten": 2}
EXPECTED_ZIP_SIZE = 1114367544
SOURCE_URL = "https://www.kaggle.com/api/v1/datasets/download/killa92/fruit-ripeness-object-detection-dataset"
KAGGLE_PAGE = "https://www.kaggle.com/datasets/killa92/fruit-ripeness-object-detection-dataset"
ROBOFLOW_URL = "https://universe.roboflow.com/fruitectives-team/fruit-ripeness-unjex/dataset/2"


def build_class_mapping(source_names: list[str]) -> tuple[dict[int, int], list[str]]:
    mapping: dict[int, int] = {}
    dropped: list[str] = []
    for sid, raw_name in enumerate(source_names):
        name = str(raw_name).strip().lower()
        fruit = next((f for f in TARGET_FRUITS if f in name), None)
        stage = None
        for key in ("unripe", "overripe", "ripe", "rotten"):
            if key in name:
                stage = key
                break
        if fruit is None or stage is None:
            dropped.append(str(raw_name))
            continue
        mapping[sid] = TARGET_FRUITS.index(fruit) * 3 + STAGE_TO_INDEX[stage]
    return mapping, dropped


def compute_phash(pil_img: Image.Image) -> int:
    """64-bit pHash（32x32 灰度 DCT，取左上 8x8 去直流，按中位数二值化）。"""
    gray = pil_img.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float32)
    dct = cv2.dct(arr)
    low = dct[:8, :8].flatten()[1:]  # 去掉直流分量，共 63 位
    med = float(np.median(low))
    bits = (low > med).astype(np.uint8)
    bits = np.concatenate([bits, np.zeros(1, dtype=np.uint8)])  # 补齐到 64 位
    packed = np.packbits(bits, bitorder="big").tobytes()
    return int.from_bytes(packed, "big")


def parse_label(path: Path, mapping: dict[int, int]) -> tuple[list[tuple[int, float, float, float, float]], int]:
    """读取 YOLO 标注，过滤/映射到 9 类；返回 (boxes, dropped_count)。"""
    boxes: list[tuple[int, float, float, float, float]] = []
    dropped = 0
    if not path.exists():
        return boxes, dropped
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        try:
            sid = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        if sid not in mapping:
            dropped += 1
            continue
        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            continue
        x1, y1, x2, y2 = max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        if x2 - x1 <= 0.002 or y2 - y1 <= 0.002:
            continue
        boxes.append((mapping[sid], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    # 去掉同图同类重复框（源数据存在 IoU=1.0 的重复标注）
    kept: list[tuple[int, float, float, float, float]] = []
    for b in boxes:
        duplicate = False
        for k in kept:
            if b[0] != k[0]:
                continue
            ix1, iy1 = max(b[1] - b[3] / 2, k[1] - k[3] / 2), max(b[2] - b[4] / 2, k[2] - k[4] / 2)
            ix2, iy2 = min(b[1] + b[3] / 2, k[1] + k[3] / 2), min(b[2] + b[4] / 2, k[2] + k[4] / 2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = b[3] * b[4] + k[3] * k[4] - inter
            if inter / max(union, 1e-9) >= 0.85:
                duplicate = True
                break
        if not duplicate:
            kept.append(b)
    return kept, dropped


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def environment_versions() -> str:
    """检查并返回关键 Python 依赖版本（缺失会直接抛错）。"""
    import platform
    import torch
    import ultralytics
    import cv2
    import PIL

    return (
        f"python={platform.python_version()} torch={torch.__version__} "
        f"ultralytics={ultralytics.__version__} opencv={cv2.__version__} Pillow={PIL.__version__}"
    )


def verify_and_extract(zip_path: Path, raw_dir: Path) -> Path:
    """校验 zip CRC 并解压；返回包含 data.yaml 的源根目录。"""
    if (raw_dir / "data.yaml").exists():
        print(f"[信息] 已存在解压目录 {raw_dir}，跳过 zip 校验/解压")
        return raw_dir
    if not zip_path.exists():
        raise FileNotFoundError(f"找不到 zip 且 raw-dir 未解压: {zip_path}")
    size = zip_path.stat().st_size
    print(f"[阶段 2/5] 准备源数据：校验 zip {zip_path} ({size} bytes, 期望 {EXPECTED_ZIP_SIZE}) ...", flush=True)
    if size != EXPECTED_ZIP_SIZE:
        print(f"[警告] zip 大小与预期不同（可能 Kaggle 更新版本）: {size} vs {EXPECTED_ZIP_SIZE}")
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"zip CRC 校验失败，首个损坏文件: {bad}")
        print(f"      CRC 校验通过（{len(zf.infolist())} 个条目，{time.time() - t0:.1f}s），解压到 {raw_dir} ...", flush=True)
        ensure_dir(raw_dir)
        zf.extractall(raw_dir)
    print(f"      解压完成（{time.time() - t0:.1f}s）", flush=True)
    # 兼容 zip 外层可能多包一层目录
    if (raw_dir / "data.yaml").exists():
        return raw_dir
    for child in raw_dir.iterdir():
        if child.is_dir() and (child / "data.yaml").exists():
            return child
    raise FileNotFoundError(f"解压后未找到 data.yaml: {raw_dir}")


def collect_candidates(source_root: Path, mapping: dict[int, int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_data = yaml.safe_load((source_root / "data.yaml").read_text(encoding="utf-8")) or {}
    splits = {"train": "train", "valid": "valid", "test": "test"}
    tasks: list[tuple[str, Path, Path]] = []
    for split, folder in splits.items():
        img_dir, lbl_dir = source_root / folder / "images", source_root / folder / "labels"
        if not img_dir.is_dir():
            print(f"[警告] 缺少目录: {img_dir}")
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                tasks.append((split, img, lbl_dir / f"{img.stem}.txt"))
    print(f"[阶段 2/5] 扫描过滤: 扫描源图 {len(tasks)} 张，过滤/映射为 9 类 ...", flush=True)

    def work(item: tuple[str, Path, Path]) -> dict[str, Any] | None:
        split, img_path, lbl_path = item
        boxes, dropped = parse_label(lbl_path, mapping)
        if not boxes:
            return None
        try:
            raw = img_path.read_bytes()
            md5 = hashlib.md5(raw).hexdigest()
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                width, height = im.size
                phash = compute_phash(im)
        except Exception:
            return None
        return {
            "source_split": split,
            "path": str(img_path),
            "name": img_path.name,
            "stem": img_path.stem,
            "ext": img_path.suffix.lower(),
            "md5": md5,
            "phash": phash,
            "width": width,
            "height": height,
            "size": len(raw),
            "boxes": boxes,
            "class_sig": tuple(sorted({b[0] for b in boxes})),
            "dropped_boxes": dropped,
        }

    candidates: list[dict[str, Any]] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, rec in enumerate(ex.map(work, tasks), start=1):
            if rec is not None:
                candidates.append(rec)
            if i % 2000 == 0 or i == len(tasks):
                print(f"      已处理 {i}/{len(tasks)}，保留含目标类别图片 {len(candidates)}（{time.time() - t0:.1f}s）", flush=True)
    stats = {"source_images": len(tasks), "target_images_before_dedup": len(candidates), "source_names": source_data.get("names", [])}
    return candidates, stats


def deduplicate(candidates: list[dict[str, Any]], phash_threshold: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print(f"[阶段 3/5] 去重: MD5 精确去重 + 64-bit pHash（Hamming <= {phash_threshold}）+ 类别签名 ...", flush=True)
    n = len(candidates)
    uf = UnionFind(n)
    md5_map: dict[str, int] = {}
    md5_dup_pairs = 0
    for i, c in enumerate(candidates):
        if c["md5"] in md5_map:
            uf.union(i, md5_map[c["md5"]])
            md5_dup_pairs += 1
        else:
            md5_map[c["md5"]] = i
    # LSH：64-bit 拆成 8 个 8-bit 桶；同签名下 Hamming <= 7 的 pair 必然共享至少一个 byte 桶
    buckets: dict[tuple[tuple[int, ...], int, int], list[int]] = defaultdict(list)
    for i, c in enumerate(candidates):
        h = c["phash"]
        sig = c["class_sig"]
        for k in range(8):
            buckets[(sig, k, (h >> (8 * k)) & 0xFF)].append(i)
    checked_pairs = 0
    phash_unions = 0
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        for a_pos in range(len(ids)):
            i = ids[a_pos]
            for b_pos in range(a_pos + 1, len(ids)):
                j = ids[b_pos]
                if uf.find(i) == uf.find(j):
                    continue
                checked_pairs += 1
                if (candidates[i]["phash"] ^ candidates[j]["phash"]).bit_count() <= phash_threshold:
                    uf.union(i, j)
                    phash_unions += 1
    groups_map: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups_map[uf.find(i)].append(i)
    groups: list[dict[str, Any]] = []
    for members in groups_map.values():
        # 代表图：分辨率面积最大，其次文件更大，其次路径字典序
        rep_idx = max(members, key=lambda k: (candidates[k]["width"] * candidates[k]["height"], candidates[k]["size"], candidates[k]["path"]))
        rep = dict(candidates[rep_idx])
        rep["group_size"] = len(members)
        rep["group_members"] = [candidates[k]["name"] for k in members[:20]]
        groups.append(rep)
    groups.sort(key=lambda g: g["path"])
    stats = {
        "method": f"MD5 exact + 64-bit pHash DCT (Hamming <= {phash_threshold}) + same target-class signature; LSH 8x8-bit buckets",
        "phash_threshold": phash_threshold,
        "target_images_before_dedup": n,
        "md5_duplicate_links": md5_dup_pairs,
        "phash_candidate_pairs_checked": checked_pairs,
        "phash_union_ops": phash_unions,
        "unique_groups": len(groups),
        "removed_as_duplicates": n - len(groups),
        "group_size_histogram": dict(sorted(Counter(g["group_size"] for g in groups).items())),
    }
    return groups, stats


def class_counts(records: list[dict[str, Any]], key: str = "boxes") -> dict[str, int]:
    counts = Counter()
    for r in records:
        for b in r[key]:
            counts[int(b[0])] += 1
    return {name: int(counts.get(i, 0)) for i, name in enumerate(CLASS_NAMES)}


def select_balanced_subset(groups: list[dict[str, Any]], target_images: int | None, rng: random.Random) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """target_images 为 None/<=0 时不设上限，保留去重后的全部来源图组。"""
    total_boxes_by_class = Counter()
    for g in groups:
        for b in g["boxes"]:
            total_boxes_by_class[int(b[0])] += 1
    # 主类别 = 图片中出现的最稀有类别（按全局框数升序）
    for g in groups:
        present = sorted({int(b[0]) for b in g["boxes"]}, key=lambda c: (total_boxes_by_class[c], c))
        g["primary_class"] = int(present[0])
        g["target_classes"] = sorted(present)
    by_primary: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in groups:
        by_primary[g["primary_class"]].append(g)
    for c in range(len(CLASS_NAMES)):
        rng.shuffle(by_primary[c])
    full_mode = target_images is None or target_images <= 0 or len(groups) <= target_images
    if full_mode:
        selected = list(groups)
        quotas = {c: len(by_primary[c]) for c in range(len(CLASS_NAMES))}
    else:
        quotas = {c: 0 for c in range(len(CLASS_NAMES))}
        remaining = target_images
        # 逐张分配给当前配额最少、且仍有候选的类别；优先保留稀有类全部候选
        while remaining > 0:
            eligible = [c for c in range(len(CLASS_NAMES)) if quotas[c] < len(by_primary[c])]
            if not eligible:
                break
            c = min(eligible, key=lambda x: (quotas[x], len(by_primary[x]), x))
            quotas[c] += 1
            remaining -= 1
        selected = []
        for c in range(len(CLASS_NAMES)):
            selected.extend(by_primary[c][: quotas[c]])
    selected.sort(key=lambda g: g["path"])
    # 给每个来源图组编号
    for idx, g in enumerate(selected, start=1):
        g["group_id"] = f"G{idx:05d}"
    return selected, {
        "target_images": None if full_mode else target_images,
        "mode": "full" if full_mode else "capped",
        "available_groups": len(groups),
        "selected_groups": len(selected),
        "primary_class_rule": "rarest target class present in image (by global target box count)",
        "quotas_by_primary_class": {CLASS_NAMES[c]: quotas[c] for c in range(len(CLASS_NAMES))},
        "available_by_primary_class": {CLASS_NAMES[c]: len(by_primary[c]) for c in range(len(CLASS_NAMES))},
    }


def split_groups(selected: list[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_primary: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in selected:
        by_primary[g["primary_class"]].append(g)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for c in range(len(CLASS_NAMES)):
        arr = list(by_primary[c])
        rng.shuffle(arr)
        n = len(arr)
        if n == 0:
            continue
        if n == 1:
            n_train, n_val, n_test = 1, 0, 0
        elif n == 2:
            n_train, n_val, n_test = 1, 1, 0
        else:
            n_val = max(1, int(round(n * 0.2)))
            n_test = max(1, int(round(n * 0.1)))
            while n_val + n_test > n - 1:
                if n_val >= n_test:
                    n_val -= 1
                else:
                    n_test -= 1
            n_train = n - n_val - n_test
        splits["val"].extend(arr[:n_val])
        splits["test"].extend(arr[n_val : n_val + n_test])
        splits["train"].extend(arr[n_val + n_test :])
    for s in splits:
        splits[s].sort(key=lambda g: g["path"])
    return splits


def oversample_train(splits: dict[str, list[dict[str, Any]]], min_boxes: int, max_repeat: int, rng: random.Random) -> dict[str, Any]:
    """对 train 中 orange_unripe(6) / orange_ripe(7) 做复制过采样；返回记录。"""
    target_classes = [6, 7]
    train = splits["train"]
    counts = Counter(int(b[0]) for g in train for b in g["boxes"])
    extra_copies: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"target_classes": [CLASS_NAMES[c] for c in target_classes], "min_boxes": min_boxes, "max_repeat": max_repeat, "per_class": {}}
    for c in target_classes:
        before = counts[c]
        deficit = max(0, min_boxes - before)
        if deficit <= 0:
            summary["per_class"][CLASS_NAMES[c]] = {
                "before_boxes": before,
                "after_boxes": before,
                "copies_added": 0,
                "multiplier": 1.0,
                "repeat_rounds_used": 0,
                "copies_per_source_histogram": {},
            }
            continue
        candidates = [g for g in train if any(int(b[0]) == c for b in g["boxes"])]
        rng.shuffle(candidates)
        copies: list[dict[str, Any]] = []
        repeat_rounds_used = 0
        repeat_round = 1
        while deficit > 0 and repeat_round <= max_repeat and candidates:
            progressed = False
            for g in candidates:
                if deficit <= 0:
                    break
                # 只复制包含该类别的图片；每个来源图最多额外复制 max_repeat 次
                boxes_c = sum(1 for b in g["boxes"] if int(b[0]) == c)
                if boxes_c <= 0:
                    continue
                ng = dict(g)
                ng["is_oversampled"] = True
                ng["oversample_source_group"] = g.get("group_id")
                ng["oversample_repeat"] = repeat_round
                ng["boxes"] = list(g["boxes"])
                copies.append(ng)
                deficit -= boxes_c
                progressed = True
            if not progressed:
                break
            repeat_rounds_used = repeat_round
            repeat_round += 1
        for idx, ng in enumerate(copies, start=1):
            ng["group_id"] = f"{ng.get('group_id', 'G')}_os{ng['oversample_repeat']}_{idx:02d}"
            ng["primary_class"] = c
            train.append(ng)
            extra_copies.append(ng)
            for b in ng["boxes"]:
                counts[int(b[0])] += 1
        after = counts[c]
        copies_hist = Counter(int(ng["oversample_repeat"]) for ng in copies)
        summary["per_class"][CLASS_NAMES[c]] = {
            "before_boxes": before,
            "after_boxes": after,
            "copies_added": len(copies),
            "multiplier": round(after / before, 3) if before else 0.0,
            "repeat_rounds_used": repeat_rounds_used,
            "copies_per_source_histogram": {str(k): int(v) for k, v in sorted(copies_hist.items())},
        }
    return {"summary": summary, "copies": extra_copies}


def write_dataset(
    splits: dict[str, list[dict[str, Any]]],
    output_dir: Path,
    data_yaml: Path,
    seed: int,
    source_info: dict[str, Any],
    dedup_stats: dict[str, Any],
    subset_stats: dict[str, Any],
    oversample_info: dict[str, Any],
    raw_counts: dict[str, Any],
    scan_stats: dict[str, Any],
) -> dict[str, Any]:
    print(f"[阶段 5/5] 写入: 写出 YOLO 数据集到 {output_dir} ...", flush=True)
    ensure_dir(output_dir)
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            d = output_dir / sub / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
    manifest_files: list[dict[str, Any]] = []
    split_stats: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        records = splits[split]
        box_counter: Counter[int] = Counter()
        images_written = 0
        for g in records:
            src_img = Path(g["path"])
            stem = g["stem"]
            # 防止不同来源目录同名
            if g.get("is_oversampled"):
                stem = f"{stem}_os{g['oversample_repeat']}_{g['group_id'].split('_')[-1]}"
            dst_img = output_dir / "images" / split / f"{stem}{g['ext']}"
            dst_lbl = output_dir / "labels" / split / f"{stem}.txt"
            k = 1
            while dst_img.exists():
                k += 1
                dst_img = output_dir / "images" / split / f"{stem}_{k}{g['ext']}"
                dst_lbl = output_dir / "labels" / split / f"{stem}_{k}.txt"
            shutil.copy2(src_img, dst_img)
            lines = [f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in g["boxes"]]
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            for b in g["boxes"]:
                box_counter[int(b[0])] += 1
            images_written += 1
            manifest_files.append(
                {
                    "group_id": g.get("group_id"),
                    "split": split,
                    "image": f"images/{split}/{dst_img.name}",
                    "label": f"labels/{split}/{dst_lbl.name}",
                    "source_name": g["name"],
                    "source_split": g["source_split"],
                    "width": g["width"],
                    "height": g["height"],
                    "primary_class": CLASS_NAMES[g["primary_class"]],
                    "classes": [CLASS_NAMES[int(b[0])] for b in g["boxes"]],
                    "boxes": len(g["boxes"]),
                    "is_oversampled": bool(g.get("is_oversampled", False)),
                    "oversample_source_group": g.get("oversample_source_group"),
                    "group_size_before_dedup": g.get("group_size", 1),
                }
            )
        split_stats[split] = {
            "images": images_written,
            "boxes": int(sum(box_counter.values())),
            "by_class": {name: int(box_counter.get(i, 0)) for i, name in enumerate(CLASS_NAMES)},
            "oversampled_images": sum(1 for g in records if g.get("is_oversampled")),
        }
    effective_counts = {name: sum(split_stats[s]["by_class"][name] for s in ("train", "val", "test")) for name in CLASS_NAMES}
    manifest = {
        "dataset": "fruit-ripeness-real-9class",
        "synthetic": False,
        "created_at": now_iso(),
        "seed": seed,
        "class_names": list(CLASS_NAMES),
        "source": source_info,
        "license": "CC BY 4.0 (original Roboflow Universe: fruitectives-team/fruit-ripeness-unjex v2; Kaggle mirror lists Apache-2.0)",
        "attribution": "Fruitectives Team (Roboflow Universe), Fruit Ripeness dataset, CC BY 4.0. Kaggle mirror: killa92/fruit-ripeness-object-detection-dataset.",
        "mapping": {
            "kept_fruits": list(TARGET_FRUITS),
            "dropped_fruits": ["grape", "mango", "melon", "peach", "pear"],
            "rotten_merged_into": "overripe",
            "target_classes": list(CLASS_NAMES),
        },
        "dedup": dedup_stats,
        "subset": subset_stats,
        "oversampling": oversample_info["summary"],
        "counts_original": raw_counts,
        "counts_effective": effective_counts,
        "splits": split_stats,
        "files": manifest_files,
        "notes": [
            "Rotten merged into Overripe to match 3 maturity levels (unripe/ripe/overripe).",
            "Deduplicated by MD5 + 64-bit pHash (DCT, Hamming threshold) and grouped by source image before split.",
            "Subset balanced at image level by rarest target class; class box counts are imbalanced (orange_unripe/orange_ripe scarce).",
            "Oversampling only applied to train split for orange_unripe/orange_ripe; val/test contain unique groups only.",
        ],
    }
    save_json(manifest, output_dir / "manifest.json")
    total_images = sum(s["images"] for s in split_stats.values())
    total_boxes = sum(s["boxes"] for s in split_stats.values())
    stats = {
        "generated_at": now_iso(),
        "synthetic": False,
        "source": source_info,
        "scan": {
            "source_images": int(scan_stats.get("source_images", 0)),
            "target_images_before_dedup": int(scan_stats.get("target_images_before_dedup", 0)),
            "source_names": scan_stats.get("source_names", []),
        },
        "summary": {
            "raw_images": int(scan_stats.get("source_images", 0)),
            "filtered_images": int(scan_stats.get("target_images_before_dedup", 0)),
            "dedup_groups": int(dedup_stats.get("unique_groups", 0)),
            "final_images": int(total_images),
            "final_boxes": int(total_boxes),
            "oversampled_images_added": int(sum(v.get("copies_added", 0) for v in oversample_info["summary"]["per_class"].values())),
        },
        "dedup": dedup_stats,
        "subset": subset_stats,
        "oversampling": oversample_info["summary"],
        "counts_original": raw_counts,
        "counts_effective": effective_counts,
        "splits": split_stats,
        "total": {"images": int(total_images), "boxes": int(total_boxes)},
    }
    save_json(stats, output_dir / "dataset_stats.json")

    attribution = f"""数据集归属与许可声明（ATTRIBUTION）
============================================================
原始数据集：Fruit Ripeness（Roboflow Universe）
  Workspace / Project: fruitectives-team / fruit-ripeness-unjex（Version 2）
  URL: {ROBOFLOW_URL}
  许可：Creative Commons Attribution 4.0 International（CC BY 4.0）
  https://creativecommons.org/licenses/by/4.0/
  署名：Fruitectives Team（Roboflow Universe）

Kaggle 镜像（本次下载来源）：
  {KAGGLE_PAGE}
  {SOURCE_URL}
  Kaggle 页面标注许可：Apache-2.0；原始 Roboflow 项目标注许可：CC BY 4.0。
  本数据集按更严格的 CC BY 4.0 要求保留署名与许可声明。

本目录的修改（由 scripts/prepare_real_data.py 生成）：
  - 仅保留 Apple / Banana / Orange 三种水果；
  - 将 Rotten 合并到 Overripe，输出 9 类（apple_unripe/ripe/overripe, banana_*, orange_*）；
  - 使用 MD5 + 64 位 pHash 去重，剔除同图增强副本，并按来源图分组；
  - 按 7:2:1 重新划分 train/val/test；
  - 保留去重后的全部 {subset_stats.get('selected_groups')} 张唯一来源图（不设数量上限）；
  - train 中 orange_unripe / orange_ripe 按需复制过采样（仅 train，val/test 无过采样副本）；
  - 图像内容未做其他修改（保持原始 JPEG）。

再次分发或发表时请保留本声明，并引用 Fruitectives Team 的 Fruit Ripeness 数据集。
"""
    (output_dir / "ATTRIBUTION.txt").write_text(attribution, encoding="utf-8")

    # 写 data.yaml（路径相对 data.yaml 所在目录）
    yaml_dir = data_yaml.parent.resolve()
    out_abs = output_dir.resolve()
    rel = lambda p: str(p.relative_to(yaml_dir)) if p.is_relative_to(yaml_dir) else str(p)
    data_cfg = {
        "train": rel(out_abs / "images" / "train"),
        "val": rel(out_abs / "images" / "val"),
        "test": rel(out_abs / "images" / "test"),
        "nc": len(CLASS_NAMES),
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
        "synthetic": False,
        "data_source": {
            "name": "Fruit Ripeness (Roboflow Universe: fruitectives-team/fruit-ripeness-unjex, version 2; Kaggle mirror: killa92/fruit-ripeness-object-detection-dataset)",
            "license": "CC BY 4.0 (original Roboflow Universe; Kaggle mirror lists Apache-2.0)",
            "url": ROBOFLOW_URL,
            "kaggle_mirror": KAGGLE_PAGE,
            "attribution": "Fruitectives Team (Roboflow Universe), Fruit Ripeness, CC BY 4.0",
            "modifications": "Apple/Banana/Orange only; Rotten merged into Overripe; MD5+64-bit pHash dedup; grouped 7:2:1 resplit; full deduplicated dataset (no cap); train-only oversampling for orange_unripe/orange_ripe",
        },
        "maturity_groups": {"unripe": [0, 3, 6], "ripe": [1, 4, 7], "overripe": [2, 5, 8]},
    }
    data_yaml.write_text(
        "# 真实公开数据（非合成）配置，由 scripts/prepare_real_data.py 生成\n"
        "# 原始数据集：Fruit Ripeness (Roboflow Universe: fruitectives-team/fruit-ripeness-unjex v2)\n"
        "# 许可：CC BY 4.0；详见 dataset_real2/ATTRIBUTION.txt\n"
        + yaml.safe_dump(data_cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="转换 Roboflow Fruit Ripeness 为 9 类真实数据集")
    parser.add_argument("--zip", default="/workspace/real_data/raw/fruit-ripeness-object-detection-dataset.zip")
    parser.add_argument("--raw-dir", default="/workspace/real_data/extracted")
    parser.add_argument("--output", default=str(ROOT / "dataset_real"))
    parser.add_argument("--data-yaml", default=str(ROOT / "data.yaml"))
    parser.add_argument("--target-images", type=int, default=0, help="上限；0 表示不设上限，使用去重后全量")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phash-threshold", type=int, default=5)
    parser.add_argument("--oversample-min-boxes", type=int, default=300)
    parser.add_argument("--max-oversample-repeat", type=int, default=3)
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    print(f"[阶段 1/5] 环境检查: {environment_versions()}", flush=True)
    raw_dir = Path(args.raw_dir)
    source_root = raw_dir if args.skip_extract else verify_and_extract(Path(args.zip), raw_dir)
    if args.skip_extract and not (source_root / "data.yaml").exists():
        raise FileNotFoundError(f"--skip-extract 但 {source_root}/data.yaml 不存在")
    source_data = yaml.safe_load((source_root / "data.yaml").read_text(encoding="utf-8")) or {}
    source_names = [str(x) for x in (source_data.get("names") or [])]
    if not source_names:
        raise RuntimeError("源 data.yaml 缺少 names")
    mapping, dropped = build_class_mapping(source_names)
    print(f"[信息] 源类别 {len(source_names)} 个，映射到 9 类；未保留类别 {len(dropped)} 个")
    print(f"[信息] 映射示例: Apple Overripe->{CLASS_NAMES[mapping[0]]}, Orange Rotten->{CLASS_NAMES[mapping[22]]}")

    candidates, scan_stats = collect_candidates(source_root, mapping)
    if not candidates:
        raise RuntimeError("没有找到含目标类别的图片")
    groups, dedup_stats = deduplicate(candidates, args.phash_threshold)
    print(f"      去重前 {len(candidates)} 张 -> 唯一来源图组 {len(groups)} 组（剔除 {len(candidates) - len(groups)} 张增强/重复副本）", flush=True)
    raw_counts = class_counts(groups)
    print("      去重后各类别框数（9 类原始唯一图）:", raw_counts, flush=True)

    rng = random.Random(args.seed)
    print(f"[阶段 4/5] 划分: 去重后 {len(groups)} 组，target_images={args.target_images or '无上限(全量)'} ...", flush=True)
    selected, subset_stats = select_balanced_subset(groups, args.target_images if args.target_images > 0 else None, rng)
    print(f"      选中 {len(selected)} 张 / {len(groups)} 组；各主类别配额: {subset_stats['quotas_by_primary_class']}", flush=True)
    splits = split_groups(selected, args.seed)
    over = oversample_train(splits, args.oversample_min_boxes, args.max_oversample_repeat, random.Random(args.seed + 1))
    print(f"[信息] 过采样（仅 train，orange_unripe/orange_ripe）: {over['summary']['per_class']}", flush=True)
    source_info = {
        "name": "Fruit Ripeness (Roboflow Universe: fruitectives-team/fruit-ripeness-unjex, version 2)",
        "kaggle_mirror": KAGGLE_PAGE,
        "download_url": SOURCE_URL,
        "roboflow_url": ROBOFLOW_URL,
        "license": "CC BY 4.0 (original Roboflow); Kaggle mirror lists Apache-2.0",
        "source_names_count": len(source_names),
        "dropped_source_classes": dropped,
    }
    stats = write_dataset(splits, Path(args.output), Path(args.data_yaml), args.seed, source_info, dedup_stats, subset_stats, over, raw_counts, scan_stats)

    print("[完成] 全部阶段结束")
    print(f"  输出目录: {Path(args.output).resolve()}")
    print(f"  实际图片: {stats['total']['images']} 张（train {stats['splits']['train']['images']} / val {stats['splits']['val']['images']} / test {stats['splits']['test']['images']}）")
    print(f"  实际框数: {stats['total']['boxes']}（train {stats['splits']['train']['boxes']} / val {stats['splits']['val']['boxes']} / test {stats['splits']['test']['boxes']}）")
    for split in ("train", "val", "test"):
        print(f"  {split:5s} 各类框数: {stats['splits'][split]['by_class']}")
    print(f"  data.yaml: {Path(args.data_yaml).resolve()} (synthetic=false)")
    print(f"  耗时: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

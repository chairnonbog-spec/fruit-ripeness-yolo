"""最小回归测试：类别配置、标注检查、合成数据、绘制统计、模型推理与评估产物。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classes import CLASS_NAMES, load_class_names, parse_class_name  # noqa: E402
from src.dataset_utils import validate_dataset  # noqa: E402
from src.drawing import (  # noqa: E402
    compute_stats,
    detections_to_dataframe,
    draw_detections,
    stats_to_dataframe,
    stats_to_html,
)
from src.synthetic import generate_image  # noqa: E402


def test_data_yaml_has_nine_classes_in_order():
    names = load_class_names(ROOT / "data.yaml")
    assert names == list(CLASS_NAMES)
    assert len(names) == 9
    assert names[0] == "apple_unripe" and names[-1] == "orange_overripe"
    info = parse_class_name("banana_overripe")
    assert info["fruit_cn"] == "香蕉" and info["maturity_cn"] == "过熟"
    assert info["color_hex"] == "#DC2626"


def test_label_validator_detects_all_issue_types(tmp_path: Path):
    for split in ("train", "val", "test"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)

    def make_img(name: str) -> None:
        Image.new("RGB", (64, 64), (120, 120, 120)).save(tmp_path / "images" / "train" / name)

    # 正常样本
    make_img("good.jpg")
    (tmp_path / "labels" / "train" / "good.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    # 类别越界 + 坐标越界 + 重复框
    make_img("bad.jpg")
    (tmp_path / "labels" / "train" / "bad.txt").write_text(
        "9 0.5 0.5 0.4 0.4\n"
        "0 0.95 0.5 0.4 0.4\n"
        "0 0.5 0.5 0.4 0.4\n"
        "0 0.5 0.5 0.4 0.4\n",
        encoding="utf-8",
    )
    # 空标注
    make_img("empty.jpg")
    (tmp_path / "labels" / "train" / "empty.txt").write_text("\n", encoding="utf-8")
    # 缺标注
    make_img("nolabel.jpg")
    # 孤立标注
    (tmp_path / "labels" / "train" / "orphan.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    # 格式错误
    make_img("badfmt.jpg")
    (tmp_path / "labels" / "train" / "badfmt.txt").write_text("0 0.5 0.5\n", encoding="utf-8")

    report = validate_dataset(tmp_path, list(CLASS_NAMES), check_images=False)
    types = set(report["summary"]["counts_by_type"].keys())
    assert {"class_out_of_range", "coord_out_of_range", "duplicate_box", "empty_label", "missing_label", "orphan_label", "bad_format"} <= types
    assert report["summary"]["passed"] is False
    assert report["summary"]["errors"] > 0


def test_synthetic_image_and_boxes_are_valid(tmp_path: Path):
    rng = np.random.default_rng(123)
    rgb, objects = generate_image(640, 480, [0, 4, 8], rng)
    assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
    assert len(objects) == 3
    assert {o["class_name"] for o in objects} == {"apple_unripe", "banana_ripe", "orange_overripe"}
    for obj in objects:
        x1, y1, x2, y2 = obj["bbox_xyxy"]
        assert 0 <= x1 < x2 <= 639 and 0 <= y1 < y2 <= 479
        cx, cy, w, h = obj["bbox_norm"]
        assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0 < w <= 1.0 and 0 < h <= 1.0

    # 写成一个最小数据集，标注检查应通过
    for split in ("train", "val", "test"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "images" / "train" / "s.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    (tmp_path / "labels" / "train" / "s.txt").write_text(
        "\n".join(f"{o['class_id']} {o['bbox_norm'][0]:.6f} {o['bbox_norm'][1]:.6f} {o['bbox_norm'][2]:.6f} {o['bbox_norm'][3]:.6f}" for o in objects) + "\n",
        encoding="utf-8",
    )
    report = validate_dataset(tmp_path, list(CLASS_NAMES))
    assert report["summary"]["passed"] is True, report["issues"]


def test_stats_drawing_and_tables():
    dets = [
        {"class_name": "apple_unripe", "conf": 0.9, "xyxy": [10, 10, 80, 80]},
        {"class_name": "apple_ripe", "conf": 0.8, "xyxy": [100, 20, 180, 100]},
        {"class_name": "banana_overripe", "conf": 0.7, "xyxy": [200, 60, 320, 140]},
    ]
    stats = compute_stats(dets)
    assert stats["total"] == 3
    assert stats["by_maturity"] == {"unripe": 1, "ripe": 1, "overripe": 1}
    assert stats["by_class"]["apple_unripe"] == 1 and stats["by_class"]["orange_ripe"] == 0

    img = np.full((240, 360, 3), 200, dtype=np.uint8)
    annotated = draw_detections(img, dets, stats=stats)
    assert annotated.shape == img.shape and annotated.dtype == np.uint8
    assert not np.array_equal(annotated, img)

    df = stats_to_dataframe(stats)
    assert isinstance(df, pd.DataFrame) and len(df) == 9
    assert int(df.loc[df["类别标识"] == "banana_overripe", "数量"].iloc[0]) == 1
    detail = detections_to_dataframe(dets)
    assert len(detail) == 3 and list(detail["置信度"]) == sorted(detail["置信度"], reverse=True)
    html = stats_to_html(stats)
    assert "检测总数" in html and "未熟" in html and "香蕉·过熟" in html


def test_trained_model_inference_if_available():
    model_path = ROOT / "weights" / "best.pt"
    if not model_path.exists():
        pytest.skip("weights/best.pt 尚未训练生成")
    from src.inference import FruitDetector

    detector = FruitDetector(model_path, imgsz=416, device="cpu")
    assert detector.class_names == list(CLASS_NAMES)
    img_path = next(iter(sorted((ROOT / "dataset" / "images" / "val").glob("*.jpg"))), None)
    assert img_path is not None, "验证集为空"
    img = cv2.imread(str(img_path))
    annotated, dets, stats = detector.detect_and_annotate(img, conf=0.25, iou=0.45)
    assert annotated.shape == img.shape
    assert stats["total"] == len(dets)
    assert isinstance(dets, list)


def test_metrics_json_is_complete_if_available():
    metrics_path = ROOT / "reports" / "metrics.json"
    if not metrics_path.exists():
        pytest.skip("reports/metrics.json 尚未生成")
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["dataset"]["synthetic"] is True
    for key in ("mAP50", "mAP50_95", "precision", "recall"):
        assert 0.0 <= data["overall"][key] <= 1.0
    assert list(data["per_class"].keys()) == list(CLASS_NAMES)
    for info in data["per_class"].values():
        for key in ("precision", "recall", "ap50", "ap50_95"):
            assert 0.0 <= info[key] <= 1.0
    cm = data["confusion_matrix"]
    assert len(cm["matrix"]) == 10 and all(len(row) == 10 for row in cm["matrix"])
    assert cm["labels"][-1] == "background"
    assert data["training"]["epochs_completed"] and data["training"]["epochs_completed"] >= 1

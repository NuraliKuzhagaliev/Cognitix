"""YOLO labels to a COCO detection file (scripts/yolo_to_coco.py), as the DEIMv2 trainer reads it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import yolo_to_coco as Y  # noqa: E402

NAMES = ["person", "forklift"]


def make(tmp: Path, name: str, size: tuple[int, int], label: str | None) -> None:
    img = tmp / "images" / "train" / name
    img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size).save(img)
    if label is not None:
        lab = (tmp / "labels" / "train" / name).with_suffix(".txt")
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text(label)


def test_boxes_are_converted_to_pixel_xywh_with_class_ids_kept(tmp_path: Path) -> None:
    make(tmp_path, "a.jpg", (200, 100), "1 0.5 0.5 0.2 0.4\n0 0.1 0.1 0.1 0.1\n")
    coco = Y.convert(tmp_path, "train", NAMES)
    assert coco["images"] == [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100}]
    first = coco["annotations"][0]
    assert first["category_id"] == 1 and first["bbox"] == [80.0, 30.0, 40.0, 40.0] and first["area"] == 1600.0
    assert coco["categories"] == [{"id": 0, "name": "person"}, {"id": 1, "name": "forklift"}]


def test_background_images_stay_and_boxes_are_clipped(tmp_path: Path) -> None:
    make(tmp_path, "empty.jpg", (64, 64), None)
    make(tmp_path, "edge.jpg", (100, 100), "0 0.0 0.5 0.4 0.2\n0 0.5 0.5 0.001 0.5\n")
    coco = Y.convert(tmp_path, "train", NAMES)
    assert [i["file_name"] for i in coco["images"]] == ["edge.jpg", "empty.jpg"]
    assert len(coco["annotations"]) == 1  # the 0.1 px wide box is dropped
    assert coco["annotations"][0]["bbox"] == [0.0, 40.0, 20.0, 20.0]  # half of it was outside the frame


def test_an_unknown_class_is_refused(tmp_path: Path) -> None:
    make(tmp_path, "a.jpg", (10, 10), "7 0.5 0.5 0.5 0.5\n")
    with pytest.raises(ValueError, match="class 7"):
        Y.convert(tmp_path, "train", NAMES)

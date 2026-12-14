"""The warehouse training-set builder: LOCO's split and classes, Construction-PPE's classes, the closed-test guard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import build_warehouse_data as W  # noqa: E402
from cognitix import dataset_merge as D  # noqa: E402

TAX = D.load_taxonomy(W.TAXONOMY)


def _loco(root: Path) -> None:
    (root / "annotations").mkdir(parents=True)
    img = np.full((100, 200, 3), 50, np.uint8)
    for k, split in ((1, "val"), (2, "train"), (3, "train"), (4, "val"), (5, "train")):
        rel = f"dataset/subset-{k}/a{k}.jpg"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / rel), img)
        coco = {"images": [{"id": 1, "file_name": f"a{k}.jpg", "path": f"/{rel}", "width": 200, "height": 100}],
                "categories": [{"id": 1, "name": "forklift"}, {"id": 2, "name": "pallet"},
                               {"id": 3, "name": "pallet_truck"}],
                "annotations": [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 40]},
                                {"image_id": 1, "category_id": 2, "bbox": [100, 50, 50, 20]},
                                {"image_id": 1, "category_id": 3, "bbox": [150, 60, 2, 2]}]}  # too small: dropped
        (root / "annotations" / f"loco-sub{k}-v1-{split}.json").write_text(json.dumps(coco), encoding="utf-8")


def test_loco_keeps_its_authors_split_and_only_taxonomy_classes(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    _loco(tmp_path)
    monkeypatch.setattr(W, "LOCO", tmp_path)
    items = list(W.loco_items(TAX))
    assert [(stem, split) for stem, split, *_ in items] == [("loco_sub1_a1", "val"), ("loco_sub2_a2", "train"),
                                                            ("loco_sub3_a3", "train"), ("loco_sub4_a4", "val"),
                                                            ("loco_sub5_a5", "train")]
    labels = items[0][4]
    assert [(lab.cls, lab.provenance) for lab in labels] == [("forklift", "source")]  # pallets are not in v1
    assert labels[0].box == pytest.approx((0.05, 0.1, 0.3, 0.5))


def test_loco_refuses_a_missing_subset_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _loco(tmp_path)
    (tmp_path / "annotations" / "loco-sub5-v1-train.json").unlink()
    monkeypatch.setattr(W, "LOCO", tmp_path)
    with pytest.raises(SystemExit, match="5 LOCO subset"):
        list(W.loco_items(TAX))


def test_ppe_maps_people_and_forklifts_and_drops_ppe_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "images" / "val" / "x.jpg"), np.zeros((100, 100, 3), np.uint8))
    (tmp_path / "labels" / "val" / "x.txt").write_text("5 0.5 0.5 0.2 0.6\n0 0.5 0.25 0.1 0.1\n10 0.2 0.8 0.3 0.3\n")
    monkeypatch.setattr(W, "PPE", tmp_path)
    (stem, split, place, _, labels), = W.ppe_items(TAX)
    assert (stem, split, place) == ("ppe_x", "val", "construction-ppe")
    assert [lab.cls for lab in labels] == ["person", "forklift"]  # the helmet (class 0) is not a v1 class


def test_only_training_and_validation_buildings_are_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs without the NVIDIA data (CI): a scene tree with one scene of every split, and scene_split stubbed."""
    import bench_events as E

    splits = {"train/Warehouse_000": "test", "train/Warehouse_003": "excluded", "train/Warehouse_010": "val",
              "train/Warehouse_017": "train", "val/Warehouse_020": "test", "val/Warehouse_022": "train",
              "train/Warehouse_099": "none"}
    for scene in splits:
        (tmp_path / scene).mkdir(parents=True)
    monkeypatch.setattr(E, "PAISS", tmp_path)
    monkeypatch.setattr(E, "scene_split", splits.__getitem__)
    assert W.nvidia_scenes() == {"train/Warehouse_010": "val", "train/Warehouse_017": "train",
                                 "val/Warehouse_022": "train"}


@pytest.mark.skipif(not (W.E.PAISS / "train").is_dir(), reason="needs the NVIDIA PhysicalAI-SmartSpaces download")
def test_on_the_downloaded_scenes_the_test_building_is_never_read() -> None:
    import bench_events as E

    scenes = W.nvidia_scenes()
    assert scenes and all(E.scene_split(s) == split for s, split in scenes.items())
    assert set(scenes.values()) == {"train", "val"}
    assert "train/Warehouse_000" not in scenes and "train/Warehouse_003" not in scenes  # test building, re-render

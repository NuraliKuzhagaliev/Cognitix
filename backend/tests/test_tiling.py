"""Tiling for small objects: tile windows, merging duplicates from overlapping tiles, dataset cutting, the decision."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from cognitix import tiling
from cognitix.ml import runtime


def test_tiles_cover_the_frame_with_full_size_windows() -> None:
    wins = runtime.tile_grid(3840, 2160, 768, 0.2)
    assert all(x1 - x0 == 768 and y1 - y0 == 768 for x0, y0, x1, y1 in wins)
    assert max(w[2] for w in wins) == 3840 and max(w[3] for w in wins) == 2160
    covered = np.zeros((2160, 3840), bool)
    for x0, y0, x1, y1 in wins:
        covered[y0:y1, x0:x1] = True
    assert covered.all()
    assert runtime.tile_grid(500, 400, 768, 0.2) == [(0, 0, 500, 400)], "a frame smaller than a tile is one window"


def test_merge_drops_duplicates_and_cut_halves_but_keeps_neighbours() -> None:
    full = {"cls": "bolt", "conf": 0.9, "box": [0.10, 0.10, 0.20, 0.20]}
    same = {"cls": "bolt", "conf": 0.8, "box": [0.101, 0.10, 0.20, 0.201]}
    half = {"cls": "bolt", "conf": 0.7, "box": [0.15, 0.10, 0.20, 0.20], "_cut": True}  # cut by a tile edge
    other_cls = {"cls": "nut", "conf": 0.6, "box": [0.10, 0.10, 0.20, 0.20]}
    neighbour = {"cls": "bolt", "conf": 0.5, "box": [0.21, 0.10, 0.30, 0.20]}
    out = runtime.merge_detections([half, same, full, other_cls, neighbour], iou=0.45)
    assert [d["conf"] for d in out] == [0.9, 0.6, 0.5] and all("_cut" not in d for d in out)


def _dataset(root: Path, n: int = 4, size: tuple[int, int] = (3840, 2160), obj: int = 24) -> Path:
    """A tiny Cognitix-style dataset: big frames, small squares."""
    w, h = size
    coco = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "bolt"}]}
    rng = np.random.default_rng(0)
    aid = 1
    for i in range(n):
        split = "val" if i == n - 1 else "train"
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        img = np.full((h, w, 3), 90, np.uint8)
        name = f"f{i:06d}.jpg"
        for _ in range(6):
            x, y = int(rng.integers(0, w - obj)), int(rng.integers(0, h - obj))
            cv2.rectangle(img, (x, y), (x + obj, y + obj), (20, 220, 240), -1)
            coco["annotations"].append({"id": aid, "image_id": i + 1, "category_id": 0, "bbox": [x, y, obj, obj]})
            aid += 1
        cv2.imwrite(str(root / "images" / split / name), img)
        coco["images"].append({"id": i + 1, "file_name": f"images/{split}/{name}", "width": w, "height": h})
    (root / "annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({"classes": ["bolt"]}), encoding="utf-8")
    return root


def test_plan_tiles_only_small_objects_on_large_frames(tmp_path: Path) -> None:
    small = tiling.plan(_dataset(tmp_path / "a"), 640)
    assert small and small["tiny_share"] == 1.0
    # 24-px objects should measure ~20 px after the resize: tile = 24 * 640 / 20 = 768
    assert small["tile"] == 768
    assert tiling.plan(_dataset(tmp_path / "b", obj=400), 640) is None, "large objects: no tiling"
    assert tiling.plan(_dataset(tmp_path / "c", size=(800, 600), obj=8), 640, "on") is None, "frame ~ model input"
    assert tiling.plan(_dataset(tmp_path / "d"), 640, "off") is None


def test_tile_dataset_keeps_split_and_clips_labels(tmp_path: Path) -> None:
    src = _dataset(tmp_path / "src")
    counts = tiling.tile_dataset(src, tmp_path / "dst", 768)
    assert counts["images"] == 4 and counts["tiles"] > 0 and counts["empty_tiles_kept"] <= counts["tiles"]
    val_tiles = list((tmp_path / "dst" / "images" / "val").glob("*_t*.jpg"))
    assert val_tiles and all(p.stem.startswith("f000003") for p in val_tiles), "tiles stay in their image's split"
    for lab in (tmp_path / "dst" / "labels").rglob("*_t*.txt"):
        for line in lab.read_text().split("\n"):
            if line:
                c, x, y, bw, bh = line.split()
                assert 0 <= float(x) <= 1 and 0 < float(bw) <= 1 and c == "0"


def test_package_carries_tiling_and_runs_tiled(tmp_path: Path) -> None:
    import zipfile

    from cognitix.ml import package
    from test_ml_runtime import make_constant_onnx

    model = make_constant_onnx(tmp_path / "m.onnx", 320, 1, (160.0, 160.0, 64.0, 64.0))
    tiles = {"tile": 640, "overlap": 0.2}
    pkg = package.build_package(tmp_path / "p.zip", version="1.0.0", onnx_path=model, classes=["bolt"], imgsz=320,
                                zone=None, rule=None, dataset_version="1", train_meta={}, tiling=tiles)
    out = tmp_path / "pkg"
    with zipfile.ZipFile(pkg["path"]) as zf:
        zf.extractall(out)
    assert json.loads((out / "rules.json").read_text())["inference"]["tiling"] == tiles
    photos = tmp_path / "photos"
    photos.mkdir()
    cv2.imwrite(str(photos / "big.jpg"), np.full((1440, 2560, 3), 90, np.uint8))
    plain = runtime.run_images(model, ["bolt"], [photos / "big.jpg"], imgsz=320)
    tiled = runtime.run_package_dir(out, images_dir=photos)
    # The constant model "sees" one box in the middle of every input: one for the frame, one more per tile.
    assert plain["counts"]["bolt"] == 1
    assert tiled["counts"]["bolt"] == 1 + len(runtime.tile_grid(2560, 1440, 640, 0.2))

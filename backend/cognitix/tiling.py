"""Tiling for small objects: decide from the labels, cut the dataset into tiles, measure on full frames.

A detector sees the frame resized to imgsz (640). On a 4K frame a 30-px object shrinks to 5 px and is lost. Training
and inference on overlapping tiles at (near) native resolution keep it large enough; the full frame is still used too,
so large objects are not cut apart.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .ml import runtime

TINY_PX = 12  # shorter box side after the resize to imgsz below which YOLO (stride 8) misses objects
TARGET_PX = 20  # what a tiny object should measure after the resize when tiling is on
MIN_TINY_SHARE = 0.2  # tile when at least this share of boxes is tiny
OVERLAP = 0.2
KEEP_IN_TILE = 0.5  # a box is kept in a tile when at least this share of its area is inside
MATCH_IOU = 0.5


def _round32(v: float) -> int:
    return int(max(32, round(v / 32) * 32))


def _dataset_boxes(dataset_dir: Path) -> list[dict[str, Any]]:
    """Per image: split, path, size and pixel boxes, from the dataset's COCO file."""
    coco = json.loads((dataset_dir / "annotations.coco.json").read_text(encoding="utf-8"))
    by_img: dict[int, dict[str, Any]] = {
        im["id"]: {"file": im["file_name"], "w": im["width"], "h": im["height"], "boxes": []} for im in coco["images"]
    }
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        by_img[a["image_id"]]["boxes"].append((int(a["category_id"]), [x, y, x + w, y + h]))
    return list(by_img.values())


def _split_of(file_name: str) -> str:
    """images/<split>/<name> in the COCO export (see export.py)."""
    parts = Path(file_name).parts
    return parts[1] if len(parts) > 2 else "train"


def plan(dataset_dir: Path, imgsz: int, mode: str = "auto") -> dict[str, Any] | None:
    """Tiling settings for this dataset, or None. mode: auto (decide from the boxes) | on | off. Decided from the
    training images only: the validation images judge the result and must not shape it."""
    if mode == "off":
        return None
    images = [im for im in _dataset_boxes(dataset_dir) if _split_of(im["file"]) == "train"]
    shorts, tiny_px, sides = [], [], []
    for im in images:
        side = max(im["w"], im["h"])
        sides.append(side)
        for _, (x1, y1, x2, y2) in im["boxes"]:
            px = min(x2 - x1, y2 - y1)
            resized = px * imgsz / side
            shorts.append(resized)
            if resized < TINY_PX:
                tiny_px.append(px)
    if not sides:
        return None
    side = float(np.median(sides))
    share = (len(tiny_px) / len(shorts)) if shorts else 0.0
    stats = {"tiny_share": round(share, 3), "boxes": len(shorts), "median_side_px": int(side)}
    big_enough = side >= 1.5 * imgsz
    if mode == "auto" and not (big_enough and share >= MIN_TINY_SHARE):
        return None
    if not big_enough:  # "on" for frames that are barely larger than the model input: nothing to gain
        return None
    # Tile size at which the median tiny object measures TARGET_PX after the resize; never below native resolution
    # and never so large that tiling stops helping.
    want = float(np.median(tiny_px)) * imgsz / TARGET_PX if tiny_px else side / 2
    tile = _round32(min(max(want, imgsz), side / 1.5))
    return {"tile": tile, "overlap": OVERLAP, "mode": mode, **stats}


def _clip(box: list[float], win: tuple[int, int, int, int]) -> list[float] | None:
    x0, y0, x1, y1 = win
    cx1, cy1, cx2, cy2 = max(box[0], x0), max(box[1], y0), min(box[2], x1), min(box[3], y1)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area <= 0 or (cx2 - cx1) * (cy2 - cy1) / area < KEEP_IN_TILE:
        return None
    return [cx1 - x0, cy1 - y0, cx2 - x0, cy2 - y0]


def _yolo(cls: int, box: list[float], w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def tile_dataset(src: Path, dst: Path, tile: int, overlap: float = OVERLAP) -> dict[str, int]:
    """Copy a YOLO dataset as full images + overlapping tiles with clipped labels. Tiles inherit the split of their
    source image (no leakage between train and val). Empty tiles are kept up to the number of tiles with objects."""
    if dst.exists():
        shutil.rmtree(dst)
    counts = {"images": 0, "tiles": 0, "empty_tiles_kept": 0, "boxes": 0}
    for im in _dataset_boxes(src):
        rel = Path(im["file"])
        split = rel.parts[1]
        img = cv2.imread(str(src / rel), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        out_img, out_lab = dst / "images" / split, dst / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lab.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, out_img / rel.name)
        (out_lab / f"{rel.stem}.txt").write_text("\n".join(_yolo(c, b, w, h) for c, b in im["boxes"]), encoding="utf-8")
        counts["images"] += 1
        empty: list[tuple[int, tuple[int, int, int, int]]] = []
        n_full = 0
        for i, win in enumerate(runtime.tile_grid(w, h, tile, overlap)):
            tw, th = win[2] - win[0], win[3] - win[1]
            lines = [_yolo(c, cb, tw, th) for c, b in im["boxes"] if (cb := _clip(b, win)) is not None]
            if not lines:
                empty.append((i, win))
                continue
            n_full += 1
            name = f"{rel.stem}_t{i:03d}"
            cv2.imwrite(str(out_img / f"{name}.jpg"), img[win[1]:win[3], win[0]:win[2]], [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out_lab / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
            counts["tiles"] += 1
            counts["boxes"] += len(lines)
        step = max(1, len(empty) // max(1, n_full)) if empty else 1
        for i, win in empty[::step][:max(1, n_full)]:  # a few negatives teach the model what background looks like
            name = f"{rel.stem}_t{i:03d}"
            cv2.imwrite(str(out_img / f"{name}.jpg"), img[win[1]:win[3], win[0]:win[2]], [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out_lab / f"{name}.txt").write_text("", encoding="utf-8")
            counts["empty_tiles_kept"] += 1
    names = json.loads((src / "manifest.json").read_text(encoding="utf-8"))["classes"]
    (dst / "data.yaml").write_text(f"path: {json.dumps(dst.resolve().as_posix())}\ntrain: images/train\n"
                                   f"val: images/val\nnames: {json.dumps(names)}\n", encoding="utf-8")
    return counts


def _match(dets: list[dict[str, Any]], gts: list[tuple[str, list[float]]]) -> tuple[int, list[bool]]:
    """Greedy match by confidence, same class, IoU >= MATCH_IOU. Returns (true positives, matched flag per GT)."""
    used = [False] * len(gts)
    tp = 0
    for d in sorted(dets, key=lambda x: -x["conf"]):
        best, bi = 0.0, -1
        for i, (c, g) in enumerate(gts):
            if not used[i] and c == d["cls"]:
                v = runtime.box_iou(d["box"], g)
                if v > best:
                    best, bi = v, i
        if best >= MATCH_IOU:
            used[bi] = True
            tp += 1
    return tp, used


def evaluate_full_frames(onnx: Path, classes: list[str], dataset_dir: Path, imgsz: int,
                         tiling: dict[str, Any] | None, limit: int = 300) -> dict[str, Any]:
    """Precision / recall on the full validation frames (IoU 0.5, conf 0.25), exactly as the edge package runs:
    once without tiles and, if tiling is set, once with tiles. Recall is also given for tiny objects alone."""
    images = [im for im in _dataset_boxes(dataset_dir) if Path(im["file"]).parts[1] == "val"][:limit]
    detectors = {"plain": runtime.Detector(onnx, classes, imgsz=imgsz)}
    if tiling:
        detectors["tiled"] = runtime.Detector(onnx, classes, imgsz=imgsz, tiling=tiling)
    out: dict[str, Any] = {"images": len(images), "iou": MATCH_IOU}
    for key, det in detectors.items():
        tp = n_det = n_gt = tiny_gt = tiny_tp = 0
        for im in images:
            img = cv2.imread(str(dataset_dir / im["file"]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            w, h = im["w"], im["h"]
            gts = [(classes[c], [b[0] / w, b[1] / h, b[2] / w, b[3] / h]) for c, b in im["boxes"]]
            dets = det.detect(img)
            t, used = _match(dets, gts)
            tp, n_det, n_gt = tp + t, n_det + len(dets), n_gt + len(gts)
            for (c, b), (_, px), u in zip(gts, im["boxes"], used):
                if min(px[2] - px[0], px[3] - px[1]) * imgsz / max(w, h) < TINY_PX:
                    tiny_gt += 1
                    tiny_tp += u
        out[key] = {"precision": round(tp / n_det, 4) if n_det else 0.0, "recall": round(tp / n_gt, 4) if n_gt else 0.0,
                    "tiny_recall": round(tiny_tp / tiny_gt, 4) if tiny_gt else None, "tiny_objects": tiny_gt}
    return out

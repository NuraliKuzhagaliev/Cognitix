"""Labeling large frames in tiles, so Claude and the free detector see small objects at (near) native resolution.

Claude gets every frame downscaled to MODEL_SIDE px. On a 4K frame a 40-px hard hat shrinks to ~10 px and is missed.
Measured on 6 far-camera 4K frames (419 objects, 282 tiny): full frame only - recall 0.45, tiny-object recall 0.22,
precision 0.97; full frame + six 1536-px tiles - recall 0.77, tiny-object recall 0.66, precision 0.98, at ~6x the cost.
The full frame is still labeled too, so objects cut by a tile edge keep a whole box.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .ml import runtime

MODEL_SIDE = 1024  # long side of the image Claude gets (video.jpeg_for_model)
TILE = 1536  # px of the original frame per tile: shrunk 1.5x for Claude instead of 3.75x on a 4K frame
OVERLAP = 0.2
MIN_SIDE = 2048  # frames whose long side is below this are labeled whole: tiles would add cost, not detail
TINY_PX = 12  # a box whose short side is below this in the image Claude gets is easily missed
MIN_TINY_SHARE = 0.2  # "auto" tiles when at least this share of known boxes is tiny
MERGE_IOU = 0.45
CUT_EDGE_PX = 2.0
MODES = ("auto", "on", "off")


def windows(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Tile windows of a frame, or [] for a frame small enough to label whole."""
    if max(width, height) < MIN_SIDE:
        return []
    return runtime.tile_grid(width, height, TILE, OVERLAP)


def tiny_share(boxes_px: list[tuple[float, float]], frame_sides: list[int]) -> float | None:
    """Share of boxes (w, h in frame pixels) that are tiny in the image Claude gets; None without boxes."""
    if not boxes_px:
        return None
    tiny = sum(1 for (w, h), side in zip(boxes_px, frame_sides) if min(w, h) * MODEL_SIDE / side < TINY_PX)
    return tiny / len(boxes_px)


def crop_jpeg(img: np.ndarray, win: tuple[int, int, int, int], max_side: int = MODEL_SIDE) -> tuple[bytes, tuple[int, int]]:
    """JPEG of one tile, downscaled like a whole frame would be; returns the bytes and the size Claude sees."""
    x0, y0, x1, y1 = win
    crop = img[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        crop = cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("JPEG encode failed")
    return buf.tobytes(), (crop.shape[1], crop.shape[0])


def _cut(box: list[float], win: tuple[int, int, int, int], width: int, height: int) -> bool:
    """True when a tile box (pixels of the tile) touches an inner tile edge, i.e. the object may continue outside."""
    x0, y0, x1, y1 = win
    tw, th = x1 - x0, y1 - y0
    return ((box[0] <= CUT_EDGE_PX and x0 > 0) or (box[1] <= CUT_EDGE_PX and y0 > 0)
            or (box[2] >= tw - CUT_EDGE_PX and x1 < width) or (box[3] >= th - CUT_EDGE_PX and y1 < height))


def merge(full: list[dict[str, Any]], tiles: list[tuple[tuple[int, int, int, int], list[dict[str, Any]]]],
          width: int, height: int) -> list[dict[str, Any]]:
    """Claude objects (box in 0..1000 of their image) from the full frame and from tiles -> one list in 0..1000 of the
    full frame. Duplicates from overlapping tiles and halves cut by a tile edge are dropped (greedy, by confidence)."""
    dets: list[dict[str, Any]] = []
    for o in full:
        if len(o.get("box", [])) == 4:
            dets.append({"cls": o["label"], "conf": float(o.get("confidence", 0.5)),
                         "box": [v / 1000 for v in o["box"]], "_obj": o})
    for win, objs in tiles:
        x0, y0, x1, y1 = win
        tw, th = x1 - x0, y1 - y0
        for o in objs:
            if len(o.get("box", [])) != 4:
                continue
            px = [o["box"][0] / 1000 * tw, o["box"][1] / 1000 * th, o["box"][2] / 1000 * tw, o["box"][3] / 1000 * th]
            box = [(x0 + px[0]) / width, (y0 + px[1]) / height, (x0 + px[2]) / width, (y0 + px[3]) / height]
            dets.append({"cls": o["label"], "conf": float(o.get("confidence", 0.5)), "box": box, "_obj": o,
                         "_cut": _cut(px, win, width, height)})
    out = []
    for d in runtime.merge_detections(dets, MERGE_IOU):
        box = [round(min(1.0, max(0.0, v)) * 1000) for v in d["box"]]
        out.append({**d["_obj"], "box": box})
    return out

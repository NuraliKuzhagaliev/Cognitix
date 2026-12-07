"""Masks from boxes: a promptable segmenter (SAM family via ultralytics, CPU) turns each reviewed box into a mask,
stored as polygons normalised to 0..1 (COCO-style: a list of [x1, y1, x2, y2, ...] rings).

One model instance behind a lock: ultralytics predictors are not thread-safe, and on a CPU one image at a time is
fastest anyway. The image encoder runs once per frame; every box of the frame is decoded in the same call.
"""

from __future__ import annotations

import importlib.util
import os
import threading
import time
from typing import Any

import cv2
import numpy as np

from . import config

MODEL_NAME = os.environ.get("COGNITIX_SAM_MODEL", "sam2.1_t.pt")  # measured: see README "Masks from boxes"
MODELS = ("sam2.1_t.pt", "mobile_sam.pt")  # both Apache-2.0 (see docs/THIRD_PARTY_LICENSES.md)
MIN_PART = 0.02  # drop mask fragments smaller than 2% of the largest part (specks from the decoder)
SIMPLIFY = 0.004  # polygon tolerance as a share of the part's perimeter: ~1-2 px on a typical object
MAX_POINTS = 400  # per ring, so a hairy mask cannot bloat the database or the COCO file

_lock = threading.Lock()
_model: Any = None


class SegmenterError(RuntimeError):
    code = "segmenter_unavailable"


def available() -> bool:
    return importlib.util.find_spec("ultralytics") is not None


def _get_model() -> Any:
    """The segmenter, loaded once. Weights go to data/weights (as the detector's), fetched from the official
    ultralytics assets release on first use."""
    global _model
    if _model is None:
        if MODEL_NAME not in MODELS:
            raise SegmenterError(f"COGNITIX_SAM_MODEL must be one of {', '.join(MODELS)}, not {MODEL_NAME!r}.")
        from ultralytics import SAM
        from ultralytics.utils.downloads import attempt_download_asset

        path = config.DATA_DIR / "weights" / MODEL_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            try:
                attempt_download_asset(str(path))
            except Exception as exc:  # network down, proxy, disk full: say what failed instead of a bare 500
                raise SegmenterError(f"Could not download the segmenter weights {MODEL_NAME}: {exc}") from exc
        if not path.exists():
            raise SegmenterError(f"Could not download the segmenter weights {MODEL_NAME}.")
        _model = SAM(str(path))
    return _model


def mask_to_polygons(mask: np.ndarray) -> list[list[float]]:
    """Binary mask (H, W) -> polygons normalised to 0..1, largest part first; specks and holes dropped."""
    h, w = mask.shape[:2]
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts = sorted(((cv2.contourArea(c), c) for c in contours), key=lambda x: -x[0])
    if not parts or parts[0][0] <= 0:
        return []
    out = []
    for area, c in parts:
        if area < parts[0][0] * MIN_PART:
            break
        eps = SIMPLIFY * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        while len(approx) > MAX_POINTS:
            eps *= 1.5
            approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        out.append([round(float(v), 5) for x, y in approx for v in (x / w, y / h)])
    return out


def segment_boxes(image_bgr: np.ndarray, boxes: list[list[float]]) -> tuple[list[list[list[float]]], float]:
    """One mask per box (boxes normalised x1, y1, x2, y2). Returns polygons per box and the wall time in ms."""
    if not boxes:
        return [], 0.0
    h, w = image_bgr.shape[:2]
    px = [[b[0] * w, b[1] * h, b[2] * w, b[3] * h] for b in boxes]
    with _lock:
        model = _get_model()
        start = time.perf_counter()
        found = _predict(model, image_bgr, px)
        if len(found) != len(boxes):
            # ultralytics keeps a mask only if its score > conf; conf=0 keeps every SAM 2 mask (sigmoid scores), but
            # MobileSAM's raw IoU estimate can be <= 0. Never pair a mask with the wrong box: ask box by box, and a
            # box whose mask was dropped gets none.
            found = []
            for b in px:
                one = _predict(model, image_bgr, [b])
                if len(one) > 1:
                    raise RuntimeError(f"The segmenter returned {len(one)} masks for one box.")
                found.append(one[0] if one else None)
        ms = (time.perf_counter() - start) * 1000.0
    out: list[list[list[float]]] = []
    for mask in found:
        if mask is None:
            out.append([])
            continue
        m = mask > 0.5
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        out.append(mask_to_polygons(m))
    return out, ms


def _predict(model: Any, image_bgr: np.ndarray, px: list[list[float]]) -> list[np.ndarray]:
    res = model.predict(image_bgr, bboxes=px, device="cpu", conf=0.0, verbose=False)[0]
    return list(res.masks.data.cpu().numpy()) if res.masks is not None else []

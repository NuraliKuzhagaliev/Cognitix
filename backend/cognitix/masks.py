"""Masks from boxes: a promptable segmenter (SAM family via ultralytics, CPU) turns each reviewed box into a mask,
stored as polygons normalised to 0..1 (COCO-style: a list of [x1, y1, x2, y2, ...] rings, read with the even-odd
rule: outer rings have a negative signed area in image coordinates, holes a positive one). The mask editor in Validate
sends a PNG of the box region; `mask_from_png` turns it back into the same rings.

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
MIN_HOLE = 0.001  # keep a hole of at least 0.1% of its part's area (a gap between an arm and a body)...
MIN_HOLE_PX = 9  # ...and at least 3x3 px, so decoder pinholes do not turn into rings
PNG_SIGNATURE = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])  # the 8-byte PNG file signature
HAND_MIN_PX = 4  # a hand edit keeps every part and hole it drew; only sub-2x2 px crumbs from anti-aliasing go
HAND_SIMPLIFY_PX = 0.5  # only for a hand edit too detailed to keep point for point (see _ring)
HAND_MAX_POINTS = 2000  # points per ring a hand edit keeps as traced; above that it is simplified (~30 KB JSON max)
MAX_PNG_BYTES = 16 * 1024 * 1024  # an edited mask of a whole 4K frame compresses to well under 1 MB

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


def _ring(c: np.ndarray, w: int, h: int, hole: bool, hand: bool = False) -> list[float] | None:
    # A hand edit keeps the traced contour as it is (lossless: filled back it gives the same pixels); only one with
    # more than HAND_MAX_POINTS points is simplified. Segmenter masks are smoothed (decoder edges are noisy anyway).
    eps = HAND_SIMPLIFY_PX if hand else SIMPLIFY * cv2.arcLength(c, True)
    limit = HAND_MAX_POINTS if hand else MAX_POINTS
    approx = c.reshape(-1, 2) if hand and len(c) <= limit else cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    while len(approx) > limit:
        eps *= 1.5
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    if len(approx) < 3:
        return None
    # Fixed orientation (outer rings negative signed area in image coordinates, holes positive), so the area is
    # the plain sum of signed areas and a hole is recognisable without the hierarchy.
    if (_signed_area(approx) > 0) != hole:
        approx = approx[::-1]
    return [round(float(v), 5) for x, y in approx for v in (x / w, y / h)]


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0].astype(float), pts[:, 1].astype(float)
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def mask_to_polygons(mask: np.ndarray, *, hand: bool = False) -> list[list[float]]:
    """Binary mask (H, W) -> rings normalised to 0..1: each kept part, largest first, followed by its holes.
    Rings are read with the even-odd rule. From the segmenter, specks (parts under 2% of the largest) and pinholes are
    dropped as decoder noise; a mask edited by hand (`hand`) keeps everything above HAND_MIN_PX, since a small part or
    hole there was drawn on purpose."""
    min_part, min_part_px = (0.0, HAND_MIN_PX) if hand else (MIN_PART, 0)
    min_hole, min_hole_px = (0.0, HAND_MIN_PX) if hand else (MIN_HOLE, MIN_HOLE_PX)
    h, w = mask.shape[:2]
    contours, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    hier = hier[0]
    parts = sorted(((cv2.contourArea(contours[i]), i) for i in range(len(contours)) if hier[i][3] < 0),
                   key=lambda x: -x[0])
    if not parts or parts[0][0] <= 0:
        return []
    out = []
    for area, i in parts:
        if area < parts[0][0] * min_part or area < min_part_px:
            break
        outer = _ring(contours[i], w, h, hole=False, hand=hand)
        if outer is None:
            continue
        out.append(outer)
        child = hier[i][2]
        while child >= 0:
            if cv2.contourArea(contours[child]) >= max(min_hole_px, area * min_hole):
                ring = _ring(contours[child], w, h, hole=True, hand=hand)
                if ring is not None:
                    out.append(ring)
            child = hier[child][0]
    return out


def rasterize(rings: list[list[float]], h: int, w: int) -> np.ndarray:
    """Rings normalised to 0..1 -> bool mask (H, W), even-odd: a hole ring cuts its part."""
    m = np.zeros((h, w), np.uint8)
    pts = [(np.array(r, np.float64).reshape(-1, 2) * [w, h]).round().astype(np.int32) for r in rings if len(r) >= 6]
    if pts:
        cv2.fillPoly(m, pts, 1)  # one call over every ring fills with the even-odd rule
    return m.astype(bool)


def has_holes(rings: list[list[float]]) -> bool:
    return any(_signed_area(np.array(r, np.float64).reshape(-1, 2)) > 0 for r in rings if len(r) >= 6)


def rle_encode(mask: np.ndarray) -> dict:
    """COCO uncompressed RLE: run lengths over the column-major pixels, starting with background."""
    flat = np.asfortranarray(mask.astype(np.uint8)).ravel(order="F")
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    counts = np.diff(bounds).tolist()
    if flat.size and flat[0] == 1:
        counts = [0] + counts
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def box_region(box: list[float], w: int, h: int) -> tuple[int, int, int, int]:
    """Pixel rectangle (x0, y0, x1, y1), end exclusive, covering a normalised box. The editor uses the same rule
    (web/src/components/MaskEditor.tsx), so the PNG it sends has exactly this size."""
    x0, y0 = max(0, int(np.floor(box[0] * w))), max(0, int(np.floor(box[1] * h)))
    x1, y1 = min(w, int(np.ceil(box[2] * w))), min(h, int(np.ceil(box[3] * h)))
    return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)


def mask_from_png(png: bytes, box: list[float], w: int, h: int) -> np.ndarray:
    """An edited mask (PNG of the box region, painted pixels opaque) -> bool mask of the whole frame."""
    x0, y0, x1, y1 = box_region(box, w, h)
    # The size from the PNG header is checked before decoding: a small file can declare gigabytes of pixels.
    if len(png) < 24 or png[:8] != PNG_SIGNATURE or png[12:16] != b"IHDR":
        raise ValueError("The mask is not a PNG image.")
    pw, ph = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    if (ph, pw) != (y1 - y0, x1 - x0):
        raise ValueError(f"The mask is {pw}x{ph} px, the box is {x1 - x0}x{y1 - y0} px.")
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.shape[:2] != (ph, pw):
        raise ValueError("The mask is not a PNG image.")
    if img.ndim == 3 and img.shape[2] == 4:
        painted = img[:, :, 3] >= 128
    elif img.ndim == 3:
        painted = img.max(axis=2) >= 128
    else:
        painted = img >= 128
    full = np.zeros((h, w), bool)
    full[y0:y1, x0:x1] = painted
    return full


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


# ---------- COCO segmentation from imported datasets ----------

def _rle_counts_from_string(s: str) -> list[int]:
    """COCO compressed RLE (the `counts` string of pycocotools) -> run lengths (rleFrString in maskApi.c)."""
    counts: list[int] = []
    p = 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            if p >= len(s):
                raise ValueError("truncated RLE string")
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and c & 0x10:
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


RLE_MAX_PIXELS = 64 * 1024 * 1024  # a 8192 x 8192 mask; anything larger is not a photo's mask


def rle_decode(rle: dict, max_pixels: int = RLE_MAX_PIXELS) -> np.ndarray:
    """COCO RLE (uncompressed `counts` list or compressed string) -> bool mask (H, W). The size is checked before
    anything is allocated: an imported annotation is untrusted."""
    h, w = (int(v) for v in rle["size"])
    if h < 1 or w < 1 or h * w > max_pixels:
        raise ValueError(f"RLE size {h}x{w} is out of range")
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = _rle_counts_from_string(counts)
    flat = np.zeros(h * w, np.uint8)
    pos, val = 0, 0
    for n in counts:
        n = int(n)
        if n < 0 or pos + n > h * w:
            raise ValueError("RLE runs do not fit the mask size")
        flat[pos:pos + n] = val
        pos, val = pos + n, 1 - val
    return flat.reshape((h, w), order="F").astype(bool)


def coco_segmentation_to_rings(seg: Any, coco_w: int, coco_h: int, img_w: int, img_h: int) -> list[list[float]]:
    """An imported COCO `segmentation` (polygons in pixels of the COCO image size, or RLE) -> our rings for an image
    of img_w x img_h. COCO polygons of one object are a union (they never cut holes), so they are filled one by one
    and traced again; RLE may carry holes. Returns [] for anything unreadable."""
    mask: np.ndarray | None = None
    if coco_w < 1 or coco_h < 1 or img_w < 1 or img_h < 1:
        return []
    try:
        if isinstance(seg, list) and seg and all(isinstance(p, list) for p in seg):
            mask = np.zeros((img_h, img_w), np.uint8)
            sx, sy = img_w / float(coco_w), img_h / float(coco_h)
            for poly in seg:
                if len(poly) >= 6 and len(poly) % 2 == 0:
                    pts = (np.array(poly, np.float64).reshape(-1, 2) * [sx, sy]).round().astype(np.int32)
                    cv2.fillPoly(mask, [pts], 1)
        elif isinstance(seg, dict) and "counts" in seg and "size" in seg:
            # The RLE is the COCO image's mask: a size far beyond that image (and ours) is junk, not a mask.
            m = rle_decode(seg, max_pixels=min(RLE_MAX_PIXELS, 4 * max(coco_w * coco_h, img_w * img_h)))
            if m.shape != (img_h, img_w):
                m = cv2.resize(m.astype(np.uint8), (img_w, img_h), interpolation=cv2.INTER_NEAREST).astype(bool)
            mask = m.astype(np.uint8)
    except (ValueError, TypeError, OverflowError, MemoryError):
        return []
    if mask is None or not mask.any():
        return []
    return mask_to_polygons(mask.astype(bool), hand=True)  # a human-made label: keep it as drawn

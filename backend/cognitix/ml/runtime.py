"""CPU inference runtime: ONNX detector -> IoU tracker -> zone-entry events.

This module ships inside the edge package, so it may import only numpy, cv2,
onnxruntime and the standard library (plus the sibling `events` module).
"""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import time
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

try:  # inside the repo: cognitix.ml.runtime -> cognitix.events
    from ..events import EventRule, Zone, ZoneEventMachine
except ImportError:  # inside the edge package: cognitix_runtime.runtime -> cognitix_runtime.events
    from .events import EventRule, Zone, ZoneEventMachine  # type: ignore[no-redef]

PROVIDER = "CPUExecutionProvider"
PAD_VALUE = 114
# Large offset per class so one NMS call never suppresses boxes of different classes.
_CLASS_OFFSET = 8192.0


@dataclass(frozen=True)
class Letterbox:
    """Geometry of a letterbox transform: resized = original * ratio + pad."""

    ratio: float
    pad_x: float
    pad_y: float
    orig_w: int
    orig_h: int


def letterbox(img: np.ndarray, imgsz: int) -> tuple[np.ndarray, Letterbox]:
    """Resize keeping aspect ratio and pad to imgsz x imgsz (Ultralytics convention)."""
    h, w = img.shape[:2]
    ratio = min(imgsz / h, imgsz / w)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    dw, dh = (imgsz - new_w) / 2, (imgsz - new_h) / 2
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (new_w, new_h) != (w, h) else img
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE, PAD_VALUE, PAD_VALUE)
    )
    return padded, Letterbox(ratio=ratio, pad_x=float(left), pad_y=float(top), orig_w=w, orig_h=h)


def to_input_tensor(padded_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HWC -> RGB float32 NCHW in 0..1."""
    rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[None])


def boxes_to_normalised(xyxy_input: np.ndarray, lb: Letterbox) -> np.ndarray:
    """Map x1,y1,x2,y2 from letterboxed input pixels to normalised 0..1 original-frame coords."""
    out = xyxy_input.astype(np.float64).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - lb.pad_x) / lb.ratio / lb.orig_w
    out[:, [1, 3]] = (out[:, [1, 3]] - lb.pad_y) / lb.ratio / lb.orig_h
    return np.clip(out, 0.0, 1.0)


def decode_output(
    output: np.ndarray, lb: Letterbox, classes: list[str], conf: float, iou: float
) -> list[dict[str, Any]]:
    """Decode a YOLOv8/YOLO11 head output [1, 4+nc, N] (cx,cy,w,h in input pixels) + NMS."""
    preds = np.asarray(output)
    if preds.ndim != 3 or preds.shape[0] != 1 or preds.shape[1] != 4 + len(classes):
        raise ValueError(f"Unexpected model output shape {preds.shape}; expected [1, {4 + len(classes)}, N]")
    preds = preds[0].T  # [N, 4+nc]
    scores_all = preds[:, 4:]
    cls_ids = scores_all.argmax(axis=1)
    scores = scores_all[np.arange(len(cls_ids)), cls_ids]
    keep = scores >= conf
    if not np.any(keep):
        return []
    cxcywh, scores, cls_ids = preds[keep, :4], scores[keep], cls_ids[keep]
    xyxy = np.column_stack(
        [
            cxcywh[:, 0] - cxcywh[:, 2] / 2,
            cxcywh[:, 1] - cxcywh[:, 3] / 2,
            cxcywh[:, 0] + cxcywh[:, 2] / 2,
            cxcywh[:, 1] + cxcywh[:, 3] / 2,
        ]
    )
    offset = cls_ids[:, None] * _CLASS_OFFSET
    nms_boxes = np.column_stack([xyxy[:, 0:2] + offset, cxcywh[:, 2:4]])  # x, y, w, h
    idx = cv2.dnn.NMSBoxes(nms_boxes.tolist(), scores.astype(float).tolist(), conf, iou)
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    norm = boxes_to_normalised(xyxy[idx], lb)
    return [
        {"cls": classes[int(cls_ids[i])], "conf": round(float(scores[i]), 4), "box": [round(float(v), 5) for v in b]}
        for i, b in zip(idx, norm)
    ]


def tile_grid(w: int, h: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Overlapping tile windows (x0, y0, x1, y1) in pixels covering a w x h image; the last row/column is aligned to
    the image edge so every tile has the full size (unless the image is smaller than a tile)."""
    tile = max(32, int(tile))
    step = max(1, int(round(tile * (1.0 - min(0.9, max(0.0, overlap))))))

    def starts(n: int) -> list[int]:
        if n <= tile:
            return [0]
        out = list(range(0, n - tile, step))
        out.append(n - tile)
        return sorted(set(out))

    return [(x, y, min(w, x + tile), min(h, y + tile)) for y in starts(h) for x in starts(w)]


def _ios(a: list[float], b: list[float]) -> float:
    """Intersection over the smaller box: a box cut by a tile edge lies mostly inside the full box."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / smaller if smaller > 0 else 0.0


def merge_detections(dets: list[dict[str, Any]], iou: float, ios: float = 0.6) -> list[dict[str, Any]]:
    """Class-wise greedy NMS over full-frame and tile detections. Whole boxes are taken first (by confidence); a box cut
    by an inner tile edge is kept only when no box of the same class covers it (IoU >= iou or IoS >= ios), so a
    confident half never replaces the whole object."""
    kept: list[dict[str, Any]] = []
    for d in sorted(dets, key=lambda x: (bool(x.get("_cut")), -x["conf"])):
        dup = False
        for k in kept:
            if k["cls"] != d["cls"]:
                continue
            if box_iou(k["box"], d["box"]) >= iou or ((d.get("_cut") or k.get("_cut")) and _ios(k["box"], d["box"]) >= ios):
                dup = True
                break
        if not dup:
            kept.append(d)
    return [{k: v for k, v in d.items() if k != "_cut"} for d in kept]


TILED_MIN_PX = 12  # same threshold as tiling.TINY_PX: below it the full-frame pass is unreliable


class Detector:
    """ONNX Runtime (CPU) object detector for Ultralytics-exported YOLO models.

    With `tiling` ({"tile": px, "overlap": 0..0.9}) a frame larger than the tile is also cut into overlapping tiles at
    native resolution, so small objects are not shrunk away by the resize to imgsz; boxes from the full frame and all
    tiles are merged.
    """

    def __init__(
        self, onnx_path: str | Path, classes: list[str], imgsz: int = 640, conf: float = 0.25, iou: float = 0.45,
        tiling: dict[str, Any] | None = None,
    ) -> None:
        path = Path(onnx_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        if not classes:
            raise ValueError("classes must not be empty")
        self.classes = list(classes)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.tiling = {"tile": int(tiling["tile"]), "overlap": float(tiling.get("overlap", 0.2))} if tiling else None
        self.session = ort.InferenceSession(str(path), providers=[PROVIDER])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        static_hw = model_input.shape[2:]
        if all(isinstance(d, int) for d in static_hw) and list(static_hw) != [imgsz, imgsz]:
            raise ValueError(f"Model expects input {static_hw}, but imgsz={imgsz}")

    def detect(self, frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("detect() expects a BGR image of shape HxWx3")
        full = self._detect_one(frame_bgr)
        h, w = frame_bgr.shape[:2]
        if not self.tiling or max(w, h) <= self.tiling["tile"] * 1.2:
            return full
        # On the shrunk full frame an object under TILED_MIN_PX is poorly placed and the tiles see it at native
        # resolution anyway; keeping both versions only adds misplaced duplicates (measured on 4K frames at the same
        # recall: precision 0.79 -> 0.83; with whole boxes preferred over cut halves in merge_detections: 0.90).
        scale = self.imgsz / max(w, h)
        dets = [d for d in full
                if min((d["box"][2] - d["box"][0]) * w, (d["box"][3] - d["box"][1]) * h) * scale >= TILED_MIN_PX]
        edge = 2.0  # px: a box this close to an inner tile edge was cut by the tile
        for x0, y0, x1, y1 in tile_grid(w, h, self.tiling["tile"], self.tiling["overlap"]):
            tw, th = x1 - x0, y1 - y0
            for d in self._detect_one(frame_bgr[y0:y1, x0:x1]):
                bx1, by1, bx2, by2 = d["box"][0] * tw, d["box"][1] * th, d["box"][2] * tw, d["box"][3] * th
                cut = ((bx1 <= edge and x0 > 0) or (by1 <= edge and y0 > 0)
                       or (bx2 >= tw - edge and x1 < w) or (by2 >= th - edge and y1 < h))
                box = [(x0 + bx1) / w, (y0 + by1) / h, (x0 + bx2) / w, (y0 + by2) / h]
                dets.append({**d, "box": [round(min(1.0, max(0.0, v)), 5) for v in box], "_cut": cut})
        return merge_detections(dets, self.iou)

    def _detect_one(self, img: np.ndarray) -> list[dict[str, Any]]:
        padded, lb = letterbox(img, self.imgsz)
        output = self.session.run(None, {self.input_name: to_input_tensor(padded)})[0]
        return decode_output(output, lb, self.classes, self.conf, self.iou)


CLS_MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet statistics (classification models)
CLS_STD = np.array([0.229, 0.224, 0.225], np.float32)


ZONE_FILL = 114  # grey painted over the part of the crop outside the zone polygon


def zone_crop(frame_bgr: np.ndarray, region: list[float] | None,
              polygon: list[list[float]] | None = None) -> np.ndarray:
    """The classified part of a frame: the `region` crop (normalised x1, y1, x2, y2; whole frame if None) with every
    pixel outside the zone `polygon` (normalised points of the full frame) painted flat grey, so a forklift next to the
    zone looks different from one inside it. Used for Claude's view, the dataset crops and the runtime alike."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = region or [0.0, 0.0, 1.0, 1.0]
    x0, y0 = int(x1 * w), int(y1 * h)
    crop = frame_bgr[y0:max(y0 + 1, int(y2 * h)), x0:max(x0 + 1, int(x2 * w))].copy()
    if polygon and len(polygon) >= 3:
        pts = np.array([[px * w - x0, py * h - y0] for px, py in polygon], np.float32).round().astype(np.int32)
        mask = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        crop[mask == 0] = ZONE_FILL
    return crop


class Classifier:
    """ONNX Runtime (CPU) image classifier: crops `region` (normalised x1, y1, x2, y2; whole frame if None), greys out
    everything outside `polygon` (the zone), resizes to imgsz x imgsz, RGB, ImageNet-normalised; the model outputs class
    probabilities."""

    def __init__(self, onnx_path: str | Path, classes: list[str], imgsz: int = 224,
                 region: list[float] | None = None, polygon: list[list[float]] | None = None) -> None:
        path = Path(onnx_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        if len(classes) < 2:
            raise ValueError("a classifier needs at least 2 classes")
        self.classes = list(classes)
        self.imgsz = imgsz
        self.region = [float(v) for v in region] if region else [0.0, 0.0, 1.0, 1.0]
        self.polygon = [[float(x), float(y)] for x, y in polygon] if polygon else None
        self.session = ort.InferenceSession(str(path), providers=[PROVIDER])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        crop = zone_crop(frame_bgr, self.region, self.polygon)
        img = cv2.resize(crop, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA)
        x = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - CLS_MEAN) / CLS_STD
        probs = self.session.run(None, {self.input_name: x.transpose(2, 0, 1)[None]})[0][0]
        k = int(np.argmax(probs))
        return {"cls": self.classes[k], "conf": round(float(probs[k]), 4),
                "probs": {c: round(float(p), 4) for c, p in zip(self.classes, probs)}}

    detect = predict  # benchmark() measures any model through .detect(frame)


def run_classifier_video(
    onnx_path: str | Path,
    classes: list[str],
    video_path: str | Path,
    *,
    region: list[float] | None = None,
    polygon: list[list[float]] | None = None,
    imgsz: int = 224,
    per_second: float = 10.0,
    confirm: int = 3,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """State timeline of a video: `per_second` samples per second; a new state counts only after `confirm` samples in
    a row (a single misread frame does not flip it). Returns segments and the moments the state changed."""
    model = Classifier(onnx_path, classes, imgsz=imgsz, region=region, polygon=polygon)
    cap = _open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / per_second)))
    segments: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    latencies: list[float] = []
    state: str | None = None
    pending: tuple[str, int, float] | None = None  # candidate class, its first frame, its confidence
    run = 0
    frame_idx = 0
    try:
        while max_frames is None or frame_idx < max_frames:
            ok = cap.grab()
            if not ok:
                break
            if frame_idx % step == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    start = time.perf_counter()
                    pred = model.predict(frame)
                    latencies.append((time.perf_counter() - start) * 1000.0)
                    cls = pred["cls"]
                    if state is None:
                        state = cls
                        segments.append({"cls": cls, "start_frame": frame_idx, "start_t": 0.0})
                    elif cls == state:
                        pending, run = None, 0
                    else:
                        if pending is None or pending[0] != cls:
                            pending, run = (cls, frame_idx, pred["conf"]), 0
                        run += 1
                        if run >= confirm:
                            at = pending[1]
                            segments[-1]["end_t"] = round(at / fps, 3)
                            changes.append({"frame": at, "t": round(at / fps, 3), "from": state, "to": cls})
                            segments.append({"cls": cls, "start_frame": at, "start_t": round(at / fps, 3)})
                            state, pending, run = cls, None, 0
            frame_idx += 1
    finally:
        cap.release()
    if segments:
        segments[-1]["end_t"] = round(frame_idx / fps, 3)
    totals: dict[str, float] = {}
    for seg in segments:
        totals[seg["cls"]] = round(totals.get(seg["cls"], 0.0) + seg["end_t"] - seg["start_t"], 3)
    return {
        "task": "classification",
        "frames": frame_idx,
        "video_fps": round(float(fps), 3),
        "samples": len(latencies),
        "segments": segments,
        "changes": changes,
        "seconds_per_class": totals,
        "latency": {**_latency_summary(latencies), "provider": PROVIDER, "cpu_name": cpu_name()},
    }


def run_classifier_images(onnx_path: str | Path, classes: list[str], images: list[Path], *, imgsz: int = 224,
                          region: list[float] | None = None,
                          polygon: list[list[float]] | None = None) -> dict[str, Any]:
    """One class per image and counts per class."""
    model = Classifier(onnx_path, classes, imgsz=imgsz, region=region, polygon=polygon)
    results, counts, latencies = [], {c: 0 for c in classes}, []
    for p in images:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        start = time.perf_counter()
        pred = model.predict(img)
        latencies.append((time.perf_counter() - start) * 1000.0)
        counts[pred["cls"]] += 1
        results.append({"image": p.name, **pred})
    return {"task": "classification", "images": len(results), "counts": counts, "results": results,
            "latency": {**_latency_summary(latencies), "provider": PROVIDER, "cpu_name": cpu_name()}}


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _Track:
    id: str
    cls: str
    box: list[float]
    missed: int = 0


class IouTracker:
    """Greedy IoU tracker with stable ids "t1", "t2", ...; drops tracks unseen for max_age frames."""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 15) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pairs = sorted(
            (
                (box_iou(tr.box, det["box"]), ti, di)
                for ti, tr in enumerate(self._tracks)
                for di, det in enumerate(detections)
                if tr.cls == det["cls"]
            ),
            reverse=True,
        )
        matched_tracks: set[int] = set()
        assigned: dict[int, str] = {}
        for score, ti, di in pairs:
            if score < self.iou_threshold:
                break
            if ti in matched_tracks or di in assigned:
                continue
            track = self._tracks[ti]
            track.box, track.missed = list(detections[di]["box"]), 0
            matched_tracks.add(ti)
            assigned[di] = track.id

        for ti, track in enumerate(self._tracks):
            if ti not in matched_tracks:
                track.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_age]

        out: list[dict[str, Any]] = []
        for di, det in enumerate(detections):
            if di not in assigned:
                assigned[di] = self._new_track(det).id
            out.append({**det, "track_id": assigned[di]})
        return out

    def _new_track(self, det: dict[str, Any]) -> _Track:
        track = _Track(id=f"t{self._next_id}", cls=det["cls"], box=list(det["box"]))
        self._next_id += 1
        self._tracks.append(track)
        return track


def zone_from_dict(zone: dict[str, Any]) -> Zone:
    points = tuple((float(x), float(y)) for x, y in zone["points"])
    if len(points) < 3:
        raise ValueError("zone must have at least 3 points")
    return Zone(points=points, name=str(zone.get("name", "zone")))


def rule_from_dict(rule: dict[str, Any]) -> EventRule:
    allowed = {f.name for f in fields(EventRule)}
    unknown = set(rule) - allowed
    if unknown:
        raise ValueError(f"Unknown rule parameters: {sorted(unknown)}")
    return EventRule(**rule)


def _latency_summary(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"mean_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}
    ordered = sorted(samples_ms)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    mean = statistics.fmean(ordered)
    return {"mean_ms": round(mean, 2), "p95_ms": round(p95, 2), "fps": round(1000.0 / mean, 2) if mean else 0.0}


def _open_video(video_path: str | Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    return cap


def run_video(
    onnx_path: str | Path,
    classes: list[str],
    video_path: str | Path,
    *,
    zone: dict[str, Any],
    rule: dict[str, Any],
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
    max_frames: int | None = None,
    tiling: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run detector -> tracker -> zone events over a video file, offline on CPU."""
    detector = Detector(onnx_path, classes, imgsz=imgsz, conf=conf, iou=iou, tiling=tiling)
    tracker = IouTracker()
    machine = ZoneEventMachine(zone_from_dict(zone), rule_from_dict(rule))
    cap = _open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    events: list[dict[str, Any]] = []
    latencies: list[float] = []
    track_ids: set[str] = set()
    frame_idx = 0
    try:
        while max_frames is None or frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            start = time.perf_counter()
            tracked = tracker.update(detector.detect(frame))
            latencies.append((time.perf_counter() - start) * 1000.0)
            t = frame_idx / fps
            for det in tracked:
                track_ids.add(det["track_id"])
                ev = machine.update(det["track_id"], det["cls"], frame_idx, t, tuple(det["box"]))
                if ev is not None:
                    events.append(ev.to_dict())
            frame_idx += 1
    finally:
        cap.release()
    return {
        "events": events,
        "frames": frame_idx,
        "video_fps": round(float(fps), 3),
        "tracks": len(track_ids),
        "latency": {**_latency_summary(latencies), "provider": PROVIDER, "cpu_name": cpu_name()},
    }


def run_images(
    onnx_path: str | Path,
    classes: list[str],
    images: list[Path],
    *,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
    tiling: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Detection only (no tracker, no zone rule): boxes per image and counts per class."""
    detector = Detector(onnx_path, classes, imgsz=imgsz, conf=conf, iou=iou, tiling=tiling)
    results: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    latencies: list[float] = []
    for p in images:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        start = time.perf_counter()
        dets = detector.detect(img)
        latencies.append((time.perf_counter() - start) * 1000.0)
        for d in dets:
            counts[d["cls"]] = counts.get(d["cls"], 0) + 1
        results.append({"image": p.name, "detections": dets})
    return {
        "images": len(results),
        "counts": counts,
        "results": results,
        "latency": {**_latency_summary(latencies), "provider": PROVIDER, "cpu_name": cpu_name()},
    }


def run_package_dir(
    package_dir: str | Path, video_path: str | Path | None = None, *, max_frames: int | None = None,
    images_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run an unpacked deploy package (manifest.json + rules.json + model.onnx) on a video or a folder of images.
    Without a zone (photo projects) a video is processed as detection only."""
    root = Path(package_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rules = json.loads((root / "rules.json").read_text(encoding="utf-8"))
    infer = rules.get("inference", {})
    model = root / manifest.get("model_file", "model.onnx")
    if rules.get("task") == "classification":
        region = rules.get("region")
        polygon = (rules.get("zone") or {}).get("points")  # greyed outside, as in training
        if images_dir is not None:
            return run_classifier_images(model, manifest["classes"], list_images(images_dir),
                                         imgsz=int(manifest["imgsz"]), region=region, polygon=polygon)
        return run_classifier_video(model, manifest["classes"], video_path, region=region, polygon=polygon,
                                    imgsz=int(manifest["imgsz"]), max_frames=max_frames)
    tiling = infer.get("tiling")
    if images_dir is not None:
        return run_images(model, manifest["classes"], list_images(images_dir), imgsz=int(manifest["imgsz"]),
                          conf=float(infer.get("conf", 0.25)), iou=float(infer.get("iou", 0.45)), tiling=tiling)
    if not rules.get("zone"):
        raise ValueError("This package has no zone rule (photo project): run it with --images <folder>.")
    return run_video(
        root / manifest.get("model_file", "model.onnx"),
        manifest["classes"],
        video_path,
        zone=rules["zone"],
        rule=rules["rule"],
        imgsz=int(manifest["imgsz"]),
        conf=float(infer.get("conf", 0.25)),
        iou=float(infer.get("iou", 0.45)),
        max_frames=max_frames,
        tiling=tiling,
    )


def cpu_name() -> str:
    """Human-readable CPU model name, best effort per OS."""
    system = platform.system()
    try:
        if system == "Windows":
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(name).strip()
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5, check=True
            )
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine() or "unknown"


IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXT)


def _read_images(paths: list[Path], limit: int) -> list[np.ndarray]:
    frames = []
    for p in paths[:limit]:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(img)
    return frames


def benchmark(
    onnx_path: str | Path,
    classes: list[str],
    video_path: str | Path | None = None,
    imgsz: int = 640,
    max_frames: int = 150,
    images: list[Path] | None = None,
    tiling: dict[str, Any] | None = None,
    task: str = "detection",
    region: list[float] | None = None,
    polygon: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Measure end-to-end per-frame latency (preprocess + inference + decode/NMS, all tiles included; for a
    classifier crop + resize + inference) on CPU, on the first frames of a video or on a list of images."""
    detector: Any = (Classifier(onnx_path, classes, imgsz=imgsz, region=region, polygon=polygon) if task == "classification"
                     else Detector(onnx_path, classes, imgsz=imgsz, tiling=tiling))
    frames: list[np.ndarray] = []
    if images is not None:
        frames = _read_images(images, max_frames)
    else:
        cap = _open_video(video_path)
        try:
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            cap.release()
    if not frames:
        raise ValueError(f"No frames could be read from {video_path or 'the images'}")
    for frame in frames[: min(5, len(frames))]:  # warm-up, not measured
        detector.detect(frame)
    samples: list[float] = []
    for frame in frames:
        start = time.perf_counter()
        detector.detect(frame)
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "device": "CPU",
        "cpu_name": cpu_name(),
        "provider": PROVIDER,
        "frames": len(samples),
        **_latency_summary(samples),
        "imgsz": imgsz,
        "tiling": getattr(detector, "tiling", None),
        "task": task,
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

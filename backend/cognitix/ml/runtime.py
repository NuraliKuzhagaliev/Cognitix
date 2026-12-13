"""Inference runtime: ONNX detector -> tracker -> event rules; image classifier -> state timeline; semantic
segmenter -> area per class and its timeline.

This module ships inside the edge package, so it may import only numpy, cv2, onnxruntime and the standard library
(plus the sibling `events` module). Models run on the CPU by default; set_device() moves them to an NVIDIA GPU (ONNX
Runtime CUDA or TensorRT, needs onnxruntime-gpu) or to Intel hardware through OpenVINO (openvino is imported only
then).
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
    from ..events import EventRule, Obj, RuleSet, Zone, ZoneEventMachine, parse_rules
except ImportError:  # inside the edge package: cognitix_runtime.runtime -> cognitix_runtime.events
    from .events import EventRule, Obj, RuleSet, Zone, ZoneEventMachine, parse_rules  # type: ignore[no-redef]

PROVIDER = "CPUExecutionProvider"
DEVICES = ("cpu", "cuda", "tensorrt", "openvino")
_device = "cpu"  # one of DEVICES; "openvino" may name an OpenVINO device: openvino:GPU, openvino:GPU.1
_device_name = ""  # what the last session really runs on, for the latency reports


def set_device(spec: str) -> None:
    """Where models run from now on: cpu | cuda | tensorrt | openvino[:CPU|GPU|GPU.n|NPU|AUTO]. Checks that the
    needed package is installed; the device itself is checked when the first model loads."""
    global _device
    kind, _, sub = spec.strip().partition(":")
    if kind not in DEVICES or (sub and kind != "openvino"):
        raise ValueError(f"unknown device '{spec}': use cpu, cuda, tensorrt or openvino[:CPU|GPU|GPU.1|NPU|AUTO]")
    if kind in ("cuda", "tensorrt"):
        wanted = "CUDAExecutionProvider" if kind == "cuda" else "TensorrtExecutionProvider"
        if wanted not in ort.get_available_providers():
            extra = '; pip install "tensorrt-cu13<11"' if kind == "tensorrt" else ""
            raise ValueError(f"{kind} needs onnxruntime-gpu instead of onnxruntime (pip uninstall onnxruntime; "
                             f"pip install onnxruntime-gpu[cuda,cudnn]{extra})")
    if kind == "openvino":
        try:
            import openvino as ov
        except ImportError:
            raise ValueError("openvino needs the OpenVINO runtime: pip install openvino") from None
        sub = sub.upper()
        if sub:
            have = list(ov.Core().available_devices)
            known = set(have) | {"AUTO"} | ({"GPU"} if any(d.startswith("GPU") for d in have) else set())
            if sub not in known:
                raise ValueError(f"OpenVINO has no device '{sub}' here; this computer has: {', '.join(have)} "
                                 "(and AUTO)")
    _device = kind + (":" + sub if sub else "")


def device_label() -> str:
    """The device of the last model loaded, for latency reports (e.g. "CUDAExecutionProvider")."""
    return _device_name or PROVIDER


class _Port:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name, self.shape = name, shape


class _OpenVinoSession:
    """The part of onnxruntime.InferenceSession the runtime uses (get_inputs, get_outputs, run), on OpenVINO. Like an
    ONNX Runtime session it may be shared by several camera threads: each thread gets its own infer request (one
    request is not thread-safe), the compiled model is shared."""

    def __init__(self, path: Path, device: str) -> None:
        import threading

        import openvino as ov

        core = ov.Core()
        self.compiled = core.compile_model(str(path), device, {"PERFORMANCE_HINT": "LATENCY"})
        self._local = threading.local()
        try:
            full = core.get_property(device, "FULL_DEVICE_NAME")
        except RuntimeError:  # AUTO and other virtual devices have no single name
            full = ""
        self.name = f"OpenVINO {device}" + (f" ({full})" if full else "")

    @staticmethod
    def _port(p: Any) -> _Port:
        return _Port(p.get_any_name(), [d.get_length() if d.is_static else None for d in p.get_partial_shape()])

    def get_inputs(self) -> list[_Port]:
        return [self._port(p) for p in self.compiled.inputs]

    def get_outputs(self) -> list[_Port]:
        return [self._port(p) for p in self.compiled.outputs]

    def run(self, _names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        request = getattr(self._local, "request", None)
        if request is None:
            request = self._local.request = self.compiled.create_infer_request()
        res = request.infer(feed)
        return [np.array(res[o]) for o in self.compiled.outputs]


_model_choice: str | None = None  # "fp32" | "int8" | None = the package's default model


def set_model(choice: str | None) -> None:
    """Which of the package's models to run: fp32, int8, or None for the one the package chose."""
    global _model_choice
    if choice not in (None, "fp32", "int8"):
        raise ValueError("model must be fp32 or int8")
    _model_choice = choice


def _on_gpu() -> bool:
    kind, _, sub = _device.partition(":")
    return kind in ("cuda", "tensorrt") or (kind == "openvino" and sub.upper().startswith("GPU"))


def package_model(root: Path, manifest: dict[str, Any]) -> Path:
    """The model file of an unpacked package to run (set_model), checked to exist. The package's default model was
    chosen on a CPU; on a GPU the FP32 model runs unless INT8 is asked for (measured: INT8 was slower on the CUDA
    and Intel GPUs tried), and TensorRT takes the FP32 model only (it builds FP16 from it; the INT8 copy's
    asymmetric 8-bit activations are made for CPUs and TensorRT rejects them)."""
    models = manifest.get("models") or {}
    if _device.startswith("tensorrt") and _model_choice == "int8":
        raise ValueError("TensorRT runs the FP32 model (as FP16); the INT8 copy is made for CPUs: use --model fp32, "
                         "or --device cpu / openvino with --model int8")
    if _model_choice is None and _on_gpu() and "fp32" in models:
        name = models["fp32"]["file"]
    elif _model_choice is None:
        name = manifest.get("model_file", "model.onnx")
    elif _model_choice in models:
        name = models[_model_choice]["file"]
    elif _model_choice == "fp32":
        name = manifest.get("model_file", "model.onnx")  # packages from before INT8 hold only the FP32 model
    else:
        raise ValueError("this package has no INT8 model: build a new package, or run with --model fp32")
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"model file missing from the package: {name}")
    return path


def _add_tensorrt_libs() -> None:
    """TensorRT from pip (tensorrt-cu13) keeps its libraries in the tensorrt_libs package, which ONNX Runtime does
    not search: put that folder on the library path before the TensorRT provider loads them."""
    import importlib.util
    import os

    spec = importlib.util.find_spec("tensorrt_libs")
    if spec is None or not spec.submodule_search_locations:
        return  # a system-wide TensorRT (Jetson, a CUDA toolkit install) is found the usual way
    folder = str(next(iter(spec.submodule_search_locations)))
    if folder not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(folder)


def _tensorrt_cache(model: Path) -> Path:
    """.tensorrt_cache next to the model, or, when the package folder is read-only, a folder per model in the
    user's cache (COGNITIX_TENSORRT_CACHE overrides both)."""
    import hashlib
    import os

    override = os.environ.get("COGNITIX_TENSORRT_CACHE")
    tag = hashlib.sha256(f"{model.resolve()}|{model.stat().st_size}|{model.stat().st_mtime_ns}".encode()).hexdigest()
    candidates = ([Path(override) / tag[:16]] if override else
                  [model.parent / ".tensorrt_cache", Path.home() / ".cache" / "cognitix" / "tensorrt" / tag[:16]])
    for folder in candidates:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / ".write_test"
            probe.write_bytes(b"")
            probe.unlink()
            return folder
        except OSError:
            continue
    raise RuntimeError(f"no writable folder for the TensorRT engine cache (tried {', '.join(map(str, candidates))}); "
                       "set COGNITIX_TENSORRT_CACHE to one")


def make_session(path: str | Path) -> Any:
    """An inference session for the model on the current device (set_device). Never falls back silently: a model
    asked to run on the GPU that would end up on the CPU raises, with the reason."""
    global _device_name
    path = Path(path)
    kind, _, sub = _device.partition(":")
    if kind == "openvino":
        ov_sess = _OpenVinoSession(path, sub or "CPU")
        _device_name = ov_sess.name
        return ov_sess
    if kind == "cpu":
        sess = ort.InferenceSession(str(path), providers=[PROVIDER])
    else:
        if hasattr(ort, "preload_dlls"):  # CUDA / cuDNN from the nvidia-* pip wheels
            ort.preload_dlls()
        providers: list[Any] = ["CUDAExecutionProvider", PROVIDER]
        if kind == "tensorrt":
            _add_tensorrt_libs()
            cache = _tensorrt_cache(path)  # built engines are reused: the first start takes minutes
            providers.insert(0, ("TensorrtExecutionProvider", {
                "trt_fp16_enable": True, "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache),
                "trt_timing_cache_enable": True, "trt_timing_cache_path": str(cache)}))
        sess = ort.InferenceSession(str(path), providers=providers)
        want = "TensorrtExecutionProvider" if kind == "tensorrt" else "CUDAExecutionProvider"
        if sess.get_providers()[0] != want:
            raise RuntimeError(f"{kind} is not usable here (ONNX Runtime fell back to {sess.get_providers()[0]}): "
                               "check the NVIDIA driver, CUDA and cuDNN" + (", TensorRT" if kind == "tensorrt" else ""))
    _device_name = sess.get_providers()[0]
    return sess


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
    new_w, new_h = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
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
        self.session = make_session(path)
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
        self.session = make_session(path)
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


class StateSmoother:
    """A classifier's state over time: a new state counts only after `confirm` samples in a row, so a single misread
    frame does not flip it. Keeps O(1) state, so it runs on an endless stream."""

    def __init__(self, confirm: int = 3) -> None:
        if confirm < 1:
            raise ValueError("confirm >= 1 is required")
        self.confirm = confirm
        self.state: str | None = None
        self._pending: tuple[str, int] | None = None  # candidate class and its first sample's frame
        self._run = 0

    def update(self, cls: str, frame: int) -> tuple[str | None, str, int] | None:
        """Feed one sample; returns (previous state, new state, frame it started) when the state changes. The first
        sample sets the state and returns (None, cls, frame)."""
        if self.state is None:
            self.state = cls
            return None, cls, frame
        if cls == self.state:
            self._pending, self._run = None, 0
            return None
        if self._pending is None or self._pending[0] != cls:
            self._pending, self._run = (cls, frame), 0
        self._run += 1
        if self._run < self.confirm:
            return None
        before, at = self.state, self._pending[1]
        self.state, self._pending, self._run = cls, None, 0
        return before, cls, at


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
    smoother = StateSmoother(confirm)
    cap = _open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / per_second)))
    segments: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    latencies: list[float] = []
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
                    change = smoother.update(pred["cls"], frame_idx)
                    if change is not None:
                        before, cls, at = change
                        if before is None:
                            segments.append({"cls": cls, "start_frame": at, "start_t": 0.0})
                        else:
                            segments[-1]["end_t"] = round(at / fps, 3)
                            changes.append({"frame": at, "t": round(at / fps, 3), "from": before, "to": cls})
                            segments.append({"cls": cls, "start_frame": at, "start_t": round(at / fps, 3)})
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
        "latency": {**_latency_summary(latencies), "provider": device_label(), "cpu_name": cpu_name()},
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
            "latency": {**_latency_summary(latencies), "provider": device_label(), "cpu_name": cpu_name()}}


MIN_ZONE_AREA = 0.001  # a zone must cover at least 0.1% of the frame: a share of a line means nothing


def polygon_area(points: list[list[float]]) -> float:
    """Area of a polygon in normalised coordinates (shoelace), as a share of the frame."""
    n = len(points)
    return abs(sum(points[i][0] * points[(i + 1) % n][1] - points[(i + 1) % n][0] * points[i][1]
                   for i in range(n))) / 2.0 if n >= 3 else 0.0


SEG_MIN_PART = 0.0005  # a predicted patch under this share of the frame is noise, not a spill
SEG_MAX_POINTS = 64  # outline points per region in the results (drawing only; the area is counted on pixels)
SEG_MAX_REGIONS = 50  # regions listed per frame, largest first


class Segmenter:
    """ONNX Runtime (CPU) semantic segmenter: letterboxed to imgsz x imgsz, RGB, ImageNet-normalised; the model outputs
    per-pixel class probabilities with background in channel 0. Patches under `min_part` of the frame are dropped as
    noise. Area is the share of the frame (and of the zone `polygon`, when there is one) each class covers, counted on
    the model's label map of the unpadded image: a share does not depend on the resolution it is counted at."""

    def __init__(self, onnx_path: str | Path, classes: list[str], imgsz: int = 512,
                 polygon: list[list[float]] | None = None, min_part: float = SEG_MIN_PART) -> None:
        path = Path(onnx_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        if not classes:
            raise ValueError("a segmenter needs at least 1 class")
        self.classes = list(classes)
        self.imgsz = imgsz
        self.polygon = [[float(x), float(y)] for x, y in polygon] if polygon and len(polygon) >= 3 else None
        if self.polygon is not None and polygon_area(self.polygon) < MIN_ZONE_AREA:
            raise ValueError("the zone is too small or flat to measure an area in")
        self.min_part = float(min_part)
        self.session = make_session(path)
        self.input_name = self.session.get_inputs()[0].name
        n_out = self.session.get_outputs()[0].shape[1]
        if isinstance(n_out, int) and n_out != len(self.classes) + 1:
            raise ValueError(f"the model outputs {n_out} channels, expected {len(self.classes) + 1} "
                             "(background + classes)")
        # Zone masks per frame size; several cameras may share this model from their own threads.
        self._zone_cache: dict[tuple[int, int], np.ndarray] = {}

    def label_map(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Class index per pixel (0 = background) of the unpadded image at the model's scale, specks removed."""
        padded, lb = letterbox(frame_bgr, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.ascontiguousarray(((rgb - CLS_MEAN) / CLS_STD).transpose(2, 0, 1)[None])
        probs = self.session.run(None, {self.input_name: x})[0][0]
        labels = probs.argmax(0).astype(np.uint8)
        nw = max(1, int(round(lb.orig_w * lb.ratio)))
        nh = max(1, int(round(lb.orig_h * lb.ratio)))
        top, left = int(lb.pad_y), int(lb.pad_x)
        labels = np.ascontiguousarray(labels[top:top + nh, left:left + nw])
        min_px = self.min_part * labels.size
        for k in np.unique(labels):
            if k == 0:
                continue
            _, cc, stats, _ = cv2.connectedComponentsWithStats((labels == k).astype(np.uint8), connectivity=8)
            small = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] < min_px) + 1
            if small.size:
                labels[np.isin(cc, small) & (labels == k)] = 0
        return labels

    def _zone_mask(self, shape: tuple[int, int]) -> np.ndarray | None:
        if self.polygon is None:
            return None
        cached = self._zone_cache.get(shape)
        if cached is None:
            h, w = shape
            pts = np.array([[x * w, y * h] for x, y in self.polygon], np.float32).round().astype(np.int32)
            mask = np.zeros(shape, np.uint8)
            cv2.fillPoly(mask, [pts], 1)
            cached = mask.astype(bool)
            if len(self._zone_cache) >= 8:  # a handful of camera resolutions at most; never grows without bound
                self._zone_cache = {}
            self._zone_cache[shape] = cached
        return cached

    def predict(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        labels = self.label_map(frame_bgr)
        h, w = labels.shape
        zone = self._zone_mask((h, w))
        zone_px = int(zone.sum()) if zone is not None else 0
        area: dict[str, float] = {}
        zone_area: dict[str, float] = {}
        regions: list[dict[str, Any]] = []
        for k, cls in enumerate(self.classes, start=1):
            m = labels == k
            px = int(m.sum())
            area[cls] = round(px / labels.size, 5)
            if zone is not None:
                zone_area[cls] = round(int((m & zone).sum()) / zone_px, 5) if zone_px else 0.0
            if px:
                regions.extend(_regions(m, cls))
        regions.sort(key=lambda r: -r["area"])
        out: dict[str, Any] = {"area": area, "regions": regions[:SEG_MAX_REGIONS]}
        if zone is not None:
            out["zone_area"] = zone_area
        return out

    detect = predict  # benchmark() measures any model through .detect(frame)


def _regions(mask: np.ndarray, cls: str) -> list[dict[str, Any]]:
    """Connected patches of one class: area share, normalised box and a simplified outer outline for drawing."""
    h, w = mask.shape
    m8 = mask.astype(np.uint8)
    _, cc, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        x0, y0 = cnt[0][0]
        i = int(cc[y0, x0])
        if i == 0:
            continue
        x, y, bw, bh, a = (int(v) for v in stats[i])
        eps = 0.002 * cv2.arcLength(cnt, True)
        poly = cnt
        while len(poly) > SEG_MAX_POINTS:
            poly = cv2.approxPolyDP(cnt, eps, True)
            eps *= 2
        out.append({
            "cls": cls,
            "area": round(a / mask.size, 5),
            "box": [round(x / w, 4), round(y / h, 4), round((x + bw) / w, 4), round((y + bh) / h, 4)],
            "outline": [[round(float(px) / w, 4), round(float(py) / h, 4)] for px, py in poly.reshape(-1, 2)],
        })
    return out


def run_segmenter_images(onnx_path: str | Path, classes: list[str], images: list[Path], *, imgsz: int = 512,
                         polygon: list[list[float]] | None = None, min_part: float = SEG_MIN_PART) -> dict[str, Any]:
    """Area per class on every image; `counts` is the number of images where the class was found at all."""
    model = Segmenter(onnx_path, classes, imgsz=imgsz, polygon=polygon, min_part=min_part)
    results, latencies = [], []
    counts = {c: 0 for c in classes}
    totals = {c: 0.0 for c in classes}
    for p in images:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        start = time.perf_counter()
        pred = model.predict(img)
        latencies.append((time.perf_counter() - start) * 1000.0)
        for c in classes:
            if pred["area"][c] > 0:
                counts[c] += 1
            totals[c] += pred["area"][c]
        results.append({"image": p.name, **pred})
    n = len(results)
    return {"task": "segmentation", "images": n, "counts": counts,
            "mean_area": {c: round(v / n, 5) if n else 0.0 for c, v in totals.items()},
            "results": results,
            "latency": {**_latency_summary(latencies), "provider": device_label(), "cpu_name": cpu_name()}}


class AreaHysteresis:
    """When a segmented class is present: once its area reaches `min_area` for `confirm` samples in a row, cleared
    after `confirm` samples below it, so one misread frame neither raises nor clears an alarm. O(classes) state."""

    def __init__(self, classes: list[str], *, min_area: float = 0.01, confirm: int = 3) -> None:
        if confirm < 1 or not 0 < min_area <= 1:
            raise ValueError("confirm >= 1 and 0 < min_area <= 1 are required")
        self.min_area, self.confirm = min_area, confirm
        self.present = {c: False for c in classes}
        self._run = {c: 0 for c in classes}
        self._pending: dict[str, tuple[int, float]] = {}  # first frame and area of a change not yet confirmed

    def update(self, area: dict[str, float], frame: int) -> list[tuple[str, str, int, float]]:
        """Feed one sample's area per class; returns (class, "appeared" | "cleared", frame it started, its area)."""
        out: list[tuple[str, str, int, float]] = []
        for c in self.present:
            if (area[c] >= self.min_area) == self.present[c]:
                self._run[c] = 0
                continue
            if self._run[c] == 0:
                self._pending[c] = (frame, area[c])
            self._run[c] += 1
            if self._run[c] >= self.confirm:
                at, at_area = self._pending.pop(c)
                self.present[c], self._run[c] = not self.present[c], 0
                out.append((c, "appeared" if self.present[c] else "cleared", at, at_area))
        return out


def run_segmenter_video(
    onnx_path: str | Path,
    classes: list[str],
    video_path: str | Path,
    *,
    polygon: list[list[float]] | None = None,
    imgsz: int = 512,
    per_second: float = 2.0,
    min_area: float = 0.01,
    confirm: int = 3,
    min_part: float = SEG_MIN_PART,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Area timeline of a video, `per_second` samples per second. The area is the share of the zone (of the frame
    without one). A class counts as present once its area reaches `min_area` for `confirm` samples in a row and as
    cleared after `confirm` samples below it, so one misread frame neither raises nor clears an alarm. Returns the
    timeline, the appeared/cleared events, the peak area and the seconds present per class."""
    if per_second <= 0:
        raise ValueError("per_second > 0 is required")
    hysteresis = AreaHysteresis(classes, min_area=min_area, confirm=confirm)  # validates the thresholds first
    model = Segmenter(onnx_path, classes, imgsz=imgsz, polygon=polygon, min_part=min_part)
    key = "zone_area" if model.polygon else "area"
    cap = _open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / per_second)))
    timeline: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    latencies: list[float] = []
    since: dict[str, float] = {}
    seconds = {c: 0.0 for c in classes}
    peak: dict[str, dict[str, Any]] = {c: {"area": 0.0, "t": None} for c in classes}
    frame_idx = 0
    try:
        while max_frames is None or frame_idx < max_frames:
            if not cap.grab():
                break
            if frame_idx % step == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    start = time.perf_counter()
                    a = model.predict(frame)[key]
                    latencies.append((time.perf_counter() - start) * 1000.0)
                    t = round(frame_idx / fps, 3)
                    timeline.append({"t": t, "area": a})
                    for c in classes:
                        if a[c] > peak[c]["area"]:
                            peak[c] = {"area": a[c], "t": t}
                    for c, kind, at, at_area in hysteresis.update(a, frame_idx):
                        ta = round(at / fps, 3)
                        events.append({"type": kind, "cls": c, "frame": at, "t": ta, "area": at_area})
                        if kind == "appeared":
                            since[c] = ta
                        else:
                            seconds[c] += ta - since.pop(c)
            frame_idx += 1
    finally:
        cap.release()
    end = frame_idx / fps
    for c, ta in since.items():
        seconds[c] += end - ta
    events.sort(key=lambda e: (e["t"], e["cls"]))
    return {
        "task": "segmentation",
        "frames": frame_idx,
        "video_fps": round(float(fps), 3),
        "samples": len(latencies),
        "measure": "zone" if model.polygon else "frame",
        "min_area": min_area,
        "timeline": timeline,
        "events": events,
        "peak_area": peak,
        "seconds_present": {c: round(v, 3) for c, v in seconds.items()},
        "latency": {**_latency_summary(latencies), "provider": device_label(), "cpu_name": cpu_name()},
    }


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

    def live_ids(self) -> set[str]:
        """Ids of the tracks still followed (seen within max_age frames)."""
        return {t.id for t in self._tracks}

    def _new_track(self, det: dict[str, Any]) -> _Track:
        track = _Track(id=f"t{self._next_id}", cls=det["cls"], box=list(det["box"]))
        self._next_id += 1
        self._tracks.append(track)
        return track


@dataclass
class _MTrack:
    id: str
    cls: str
    box: list[float]
    vx: float = 0.0  # centre shift per sample, normalised
    vy: float = 0.0
    hits: int = 1
    missed: int = 0

    def predicted(self) -> list[float]:
        """The box moved on by its velocity for every sample since it was last seen."""
        k = self.missed + 1
        dx, dy = self.vx * k, self.vy * k
        x1, y1, x2, y2 = self.box
        return [x1 + dx, y1 + dy, x2 + dx, y2 + dy]


class MotionTracker:
    """Tracker for low frame rates: matches each detection to where a track is expected to be now, not to where it
    was last seen. Same interface and ids as IouTracker.

    - A track's centre velocity (per sample) is learned from its matches; its predicted box moves on by it, also
      while the object is not seen, so the stale box of a vehicle that drove on does not take over the next one.
    - A pair matches when the detection overlaps the predicted box (IoU >= iou_threshold) or its centre is close to
      the predicted centre: within `gate` times the track's size for a track with a known velocity, `new_gate` for a
      track seen once (its direction is unknown yet), with a similar size (ratio <= max_ratio per side). At 5 samples
      per second a fast vehicle's box overlaps its previous box by less than 0.3 most of the time (UA-DETRAC).
    - Tracks seen in the previous sample choose first; tracks that were lost pick from what is left, and only by
      overlap with their predicted box (a coasting track must not grab a different object nearby).
    """

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 15, gate: float = 0.5, new_gate: float = 1.0,
                 max_ratio: float = 1.6, smooth: float = 0.5) -> None:
        self.iou_threshold, self.max_age = iou_threshold, max_age
        self.gate, self.new_gate, self.max_ratio, self.smooth = gate, new_gate, max_ratio, smooth
        self._tracks: list[_MTrack] = []
        self._next_id = 1

    def restart(self) -> None:
        """Drop every track (the stream broke off: objects moved meanwhile). Ids keep counting, so an object seen
        after the break never gets the id of one seen before it."""
        self._tracks = []

    def _score(self, tr: _MTrack, box: list[float]) -> float | None:
        """How well a detection fits a track (higher is better), None when it may not match it."""
        pred = tr.predicted()
        overlap = box_iou(pred, box)
        if overlap >= self.iou_threshold:
            return 1.0 + overlap
        if tr.missed > 0:
            return None
        tw, th = tr.box[2] - tr.box[0], tr.box[3] - tr.box[1]
        dw, dh = box[2] - box[0], box[3] - box[1]
        if min(tw, th, dw, dh) <= 0 or max(tw / dw, dw / tw, th / dh, dh / th) > self.max_ratio:
            return None
        size = (tw * th) ** 0.5
        dist = (((pred[0] + pred[2]) - (box[0] + box[2])) ** 2 + ((pred[1] + pred[3]) - (box[1] + box[3])) ** 2
                ) ** 0.5 / 2
        limit = (self.gate if tr.hits > 1 else self.new_gate) * size
        if dist > limit:
            return None
        return 1.0 - dist / limit  # below any overlap match

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        assigned: dict[int, str] = {}
        matched: set[int] = set()
        for stage in (0, 1):  # 0: tracks seen in the previous sample, 1: lost tracks
            pairs = []
            for ti, tr in enumerate(self._tracks):
                if ti in matched or (tr.missed > 0) != bool(stage):
                    continue
                for di, det in enumerate(detections):
                    if di in assigned or tr.cls != det["cls"]:
                        continue
                    s = self._score(tr, det["box"])
                    if s is not None:
                        pairs.append((s, -ti, di))
            for s, nti, di in sorted(pairs, reverse=True):
                ti = -nti
                if ti in matched or di in assigned:
                    continue
                self._move(self._tracks[ti], list(detections[di]["box"]))
                matched.add(ti)
                assigned[di] = self._tracks[ti].id
        for ti, tr in enumerate(self._tracks):
            if ti not in matched:
                tr.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_age]
        out: list[dict[str, Any]] = []
        for di, det in enumerate(detections):
            if di not in assigned:
                tr = _MTrack(id=f"t{self._next_id}", cls=det["cls"], box=list(det["box"]))
                self._next_id += 1
                self._tracks.append(tr)
                assigned[di] = tr.id
            out.append({**det, "track_id": assigned[di]})
        return out

    def _move(self, tr: _MTrack, box: list[float]) -> None:
        steps = tr.missed + 1
        vx = ((box[0] + box[2]) - (tr.box[0] + tr.box[2])) / 2 / steps
        vy = ((box[1] + box[3]) - (tr.box[1] + tr.box[3])) / 2 / steps
        a = 1.0 if tr.hits == 1 else self.smooth
        tr.vx, tr.vy = a * vx + (1 - a) * tr.vx, a * vy + (1 - a) * tr.vy
        tr.box, tr.missed, tr.hits = box, 0, tr.hits + 1

    def live_ids(self) -> set[str]:
        """Ids of the tracks still followed (seen within max_age samples)."""
        return {t.id for t in self._tracks}


TRACKERS = {"iou": IouTracker, "motion": MotionTracker}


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


def rules_of(package_rules: dict[str, Any]) -> list[dict[str, Any]]:
    """The rule list of a package's rules.json: "rules", or the one zone-entry "rule" of older packages."""
    if package_rules.get("rules"):
        return list(package_rules["rules"])
    if package_rules.get("rule"):
        return [{"id": "r1", "type": "zone_entry", **package_rules["rule"]}]
    return []


def _latency_summary(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"mean_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}
    ordered = sorted(samples_ms)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    mean = statistics.fmean(ordered)
    return {"mean_ms": round(mean, 2), "p95_ms": round(p95, 2), "fps": round(1000.0 / mean, 2) if mean else 0.0}


def sample_step(fps: float, per_second: float | None) -> int:
    """Every how many frames of a `fps` video a package sampling `per_second` times a second takes one: the same
    on a camera fed from a file (stream.FrameSource) and in the offline run, so both see the same frames."""
    if not per_second:
        return 1
    return max(1, int(round((fps or 25.0) / per_second)))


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
    zone: dict[str, Any] | None,
    rule: dict[str, Any] | None = None,
    rules: list[dict[str, Any]] | None = None,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
    max_frames: int | None = None,
    tiling: dict[str, Any] | None = None,
    per_second: float | None = None,
    trace: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run detector -> tracker -> the project's rules over a video file, offline on CPU. `rule` is the one
    zone-entry rule of older callers; `rules` the list. `per_second`: samples a second, taken as a camera fed this
    file takes them (`sample_step`); None: every frame (packages built before the rate was stored). `trace`: filled
    with the tracked boxes of every sampled frame (frame number -> boxes), for the event benchmark."""
    detector = Detector(onnx_path, classes, imgsz=imgsz, conf=conf, iou=iou, tiling=tiling)
    tracker = MotionTracker()
    rule_list = rules if rules is not None else rules_of({"rule": rule})
    rule_set = RuleSet(zone_from_dict(zone) if zone else None, rule_list)
    cap = _open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    events: list[dict[str, Any]] = []
    latencies: list[float] = []
    track_ids: set[str] = set()
    frame_idx = 0
    step = sample_step(fps, per_second)
    samples = 0
    try:
        while max_frames is None or frame_idx < max_frames:
            if frame_idx % step:
                if not cap.grab():
                    break
                frame_idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            samples += 1
            start = time.perf_counter()
            tracked = tracker.update(detector.detect(frame))
            latencies.append((time.perf_counter() - start) * 1000.0)
            if trace is not None:
                trace[frame_idx] = tracked
            t = frame_idx / fps
            for det in tracked:
                track_ids.add(det["track_id"])
            objs = [Obj(d["track_id"], d["cls"], tuple(d["box"])) for d in tracked]
            events.extend(ev.to_dict() for ev in rule_set.step(frame_idx, t, objs))
            rule_set.forget_except(tracker.live_ids())
            frame_idx += 1
    finally:
        cap.release()
    return {
        "events": events,
        "frames": frame_idx,
        "samples": samples,
        "per_second": per_second,
        "video_fps": round(float(fps), 3),
        "tracks": len(track_ids),
        "latency": {**_latency_summary(latencies), "provider": device_label(), "cpu_name": cpu_name()},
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
        "latency": {**_latency_summary(latencies), "provider": device_label(), "cpu_name": cpu_name()},
    }


def run_package_dir(
    package_dir: str | Path, video_path: str | Path | None = None, *, max_frames: int | None = None,
    images_dir: str | Path | None = None, trace: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run an unpacked deploy package (manifest.json + rules.json + model.onnx) on a video or a folder of images.
    Without a zone (photo projects) a video is processed as detection only."""
    root = Path(package_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rules = json.loads((root / "rules.json").read_text(encoding="utf-8"))
    infer = rules.get("inference", {})
    model = package_model(root, manifest)
    if rules.get("task") == "segmentation":
        polygon = (rules.get("zone") or {}).get("points")
        min_part = float(infer.get("min_part", SEG_MIN_PART))
        if images_dir is not None:
            return run_segmenter_images(model, manifest["classes"], list_images(images_dir),
                                        imgsz=int(manifest["imgsz"]), polygon=polygon, min_part=min_part)
        return run_segmenter_video(model, manifest["classes"], video_path, polygon=polygon,
                                   imgsz=int(manifest["imgsz"]), per_second=float(infer.get("per_second", 2.0)),
                                   min_area=float(infer.get("min_area", 0.01)), confirm=int(infer.get("confirm", 3)),
                                   min_part=min_part, max_frames=max_frames)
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
    if not rules_of(rules):
        raise ValueError("This package has no event rules (photo project): run it with --images <folder>.")
    return run_video(
        model,
        manifest["classes"],
        video_path,
        zone=rules.get("zone"),
        rules=rules_of(rules),
        imgsz=int(manifest["imgsz"]),
        conf=float(infer.get("conf", 0.25)),
        iou=float(infer.get("iou", 0.45)),
        max_frames=max_frames,
        tiling=tiling,
        per_second=float(infer["per_second"]) if infer.get("per_second") else None,  # older packages: every frame
        trace=trace,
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
    classifier crop + resize + inference; for a segmenter letterbox + inference + label map and areas) on CPU, on the first frames of a video or on a list of images."""
    detector: Any
    if task == "classification":
        detector = Classifier(onnx_path, classes, imgsz=imgsz, region=region, polygon=polygon)
    elif task == "segmentation":
        detector = Segmenter(onnx_path, classes, imgsz=imgsz, polygon=polygon)
    else:
        detector = Detector(onnx_path, classes, imgsz=imgsz, tiling=tiling)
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
        "device": _device.split(":")[0].upper() if _device != "cpu" else "CPU",
        "cpu_name": cpu_name(),
        "provider": device_label(),
        "frames": len(samples),
        **_latency_summary(samples),
        "imgsz": imgsz,
        "tiling": getattr(detector, "tiling", None),
        "task": task,
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

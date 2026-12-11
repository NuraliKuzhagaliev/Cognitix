"""Faster inference for the edge package: an INT8 copy of the detector, checked on the validation set.

Static quantization with ONNX Runtime (QDQ format, weights per channel, min/max calibration): calibration runs the
FP32 model on frames of the training split, preprocessed exactly as the runtime does. The whole backbone and neck
are quantized (quantizing only the convolutions left a float round trip around every activation and was slower
than FP32 on the CPU); the detection head's decoding (DFL, box arithmetic, sigmoid, the final concat) stays in
float, where 8-bit steps would move the boxes. Percentile calibration was tried and lost more mAP50. The INT8 model is the same file format and runs everywhere the FP32 one does
(ONNX Runtime CPU / CUDA / TensorRT, OpenVINO).
"""

from __future__ import annotations

import random
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx

from . import runtime

CALIB_IMAGES = 128
EVAL_IMAGES = 300
MATCH_IOU = 0.5
INT8_MAX_MAP_DROP = 0.01  # the INT8 model is the package default only if mAP50 drops by at most this much
INT8_MIN_SPEEDUP = 1.1  # ... and it is at least this much faster on this CPU


def _head_prefix(model: onnx.ModelProto) -> str:
    """Name prefix of the detection head ("/model.23/"): the module that writes the graph output."""
    out = model.graph.output[0].name
    producer = next(n for n in model.graph.node if out in n.output)
    parts = producer.name.split("/")
    return "/".join(parts[:2]) + "/" if len(parts) > 2 else ""


def nodes_kept_in_float(model: onnx.ModelProto) -> list[str]:
    """The head's decoding nodes: everything in the head except its convolution branches (cv2 boxes, cv3 classes)."""
    head = _head_prefix(model)
    if not head:
        return []
    return [n.name for n in model.graph.node
            if n.name.startswith(head) and not n.name.startswith((head + "cv2", head + "cv3", head + "one2one"))]


class _Calibration:
    """Feeds calibration frames to ONNX Runtime's quantizer, letterboxed like the runtime does."""

    def __init__(self, input_name: str, images: list[Path], imgsz: int) -> None:
        self.input_name, self.images, self.imgsz = input_name, list(images), imgsz
        self._i = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        while self._i < len(self.images):
            img = cv2.imread(str(self.images[self._i]), cv2.IMREAD_COLOR)
            self._i += 1
            if img is not None:
                padded, _ = runtime.letterbox(img, self.imgsz)
                return {self.input_name: runtime.to_input_tensor(padded)}
        return None

    def rewind(self) -> None:
        self._i = 0


def quantize_detector(src: Path, dst: Path, calib_images: list[Path], imgsz: int,
                      n_calib: int = CALIB_IMAGES, seed: int = 0) -> dict[str, Any]:
    """Write an INT8 copy of the FP32 detector `src` to `dst`. Returns what was done and how long it took."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    if not calib_images:
        raise ValueError("calibration needs frames of the training split")
    start = time.perf_counter()
    rng = random.Random(seed)
    picked = rng.sample(list(calib_images), min(n_calib, len(calib_images)))
    model = onnx.load(str(src))
    keep_float = nodes_kept_in_float(model)
    input_name = model.graph.input[0].name
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        quant_pre_process(str(src), str(prepared), skip_symbolic_shape=True)
        quantize_static(
            str(prepared), str(dst), _Calibration(input_name, picked, imgsz),
            quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
            per_channel=True, nodes_to_exclude=keep_float, calibrate_method=CalibrationMethod.MinMax,
            # 7-bit weights: on x86 CPUs without VNNI (older Intel / AMD, GitHub's runners) onnxruntime multiplies
            # uint8 x int8 with an instruction that saturates, and full-range weights then lose accuracy on the
            # device even though the build machine (with VNNI) measured them fine.
            reduce_range=True,
        )
    return {"calibration_images": len(picked), "kept_in_float": len(keep_float),
            "size_bytes": dst.stat().st_size, "fp32_size_bytes": src.stat().st_size,
            "duration_s": round(time.perf_counter() - start, 1)}


def _ap(scores: list[tuple[float, bool]], n_gt: int) -> float:
    """Average precision (all-point interpolation) of one class from (confidence, is_true_positive) pairs."""
    if n_gt == 0:
        return float("nan")
    tp = fp = 0
    recalls, precisions = [0.0], [1.0]
    for _, ok in sorted(scores, key=lambda s: -s[0]):
        tp, fp = tp + ok, fp + (not ok)
        recalls.append(tp / n_gt)
        precisions.append(tp / (tp + fp))
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    return float(sum((recalls[i + 1] - recalls[i]) * precisions[i + 1] for i in range(len(recalls) - 1)))


def evaluate_detector(onnx_path: Path, classes: list[str], dataset_dir: Path, imgsz: int, *,
                      limit: int = EVAL_IMAGES, tiling: dict[str, Any] | None = None) -> dict[str, Any]:
    """mAP50 (all-point AP at IoU 0.5, detections from conf 0.001) and precision / recall at conf 0.25 on the
    validation frames, run exactly as the package runs the model (same preprocessing, decoding and NMS)."""
    from ..tiling import _dataset_boxes

    images = [im for im in _dataset_boxes(dataset_dir) if _in_split(im["file"], "val")][:limit]
    det = runtime.Detector(onnx_path, classes, imgsz=imgsz, conf=0.001, tiling=tiling)
    per_cls: dict[str, list[tuple[float, bool]]] = {c: [] for c in classes}
    n_gt = {c: 0 for c in classes}
    tp25 = n_det25 = 0
    used_images = 0
    for im in images:
        img = cv2.imread(str(dataset_dir / im["file"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        used_images += 1
        w, h = im["w"], im["h"]
        gts = [(classes[c], [b[0] / w, b[1] / h, b[2] / w, b[3] / h]) for c, b in im["boxes"]]
        for c, _ in gts:
            n_gt[c] += 1
        taken = [False] * len(gts)
        for d in sorted(det.detect(img), key=lambda x: -x["conf"]):
            best, bi = 0.0, -1
            for i, (c, g) in enumerate(gts):
                if not taken[i] and c == d["cls"]:
                    v = runtime.box_iou(d["box"], g)
                    if v > best:
                        best, bi = v, i
            ok = best >= MATCH_IOU
            if ok:
                taken[bi] = True
            per_cls[d["cls"]].append((d["conf"], ok))
            if d["conf"] >= 0.25:
                n_det25 += 1
                tp25 += ok
    aps = {c: _ap(per_cls[c], n_gt[c]) for c in classes if n_gt[c]}
    total_gt = sum(n_gt.values())
    return {"images": used_images, "objects": total_gt,
            "map50": round(float(np.mean(list(aps.values()))), 4) if aps else None,
            "ap50_per_class": {c: round(v, 4) for c, v in aps.items()},
            "precision": round(tp25 / n_det25, 4) if n_det25 else 0.0,
            "recall": round(tp25 / total_gt, 4) if total_gt else 0.0}


def decide(fp32: dict[str, Any], int8: dict[str, Any]) -> dict[str, Any]:
    """Which model the package runs by default, from the two models' accuracy and CPU latency: {model, code,
    drop_points, speedup, reason}. code (no_boxes | map_drop | slow | faster) lets the UI word it in any language."""
    m32, m8 = fp32.get("map50"), int8.get("map50")
    l32, l8 = fp32["latency"]["mean_ms"], int8["latency"]["mean_ms"]
    speedup = round(l32 / l8, 2) if l8 else 0.0
    if m32 is None or m8 is None:
        return {"model": "fp32", "code": "no_boxes", "drop_points": None, "speedup": speedup,
                "reason": "the validation frames have no boxes to check the INT8 model on"}
    drop = round(m32 - m8, 4)  # mAP50 is rounded to 4 places: 0.80 - 0.79 must count as exactly 1 point
    out = {"drop_points": round(drop * 100, 1), "speedup": speedup}
    if drop > INT8_MAX_MAP_DROP:
        return {"model": "fp32", "code": "map_drop", **out,
                "reason": f"INT8 loses {drop * 100:.1f} points of mAP50 (more than {INT8_MAX_MAP_DROP * 100:.0f})"}
    if speedup < INT8_MIN_SPEEDUP:
        return {"model": "fp32", "code": "slow", **out, "reason": f"INT8 is only {speedup:.2f}x as fast on this CPU"}
    return {"model": "int8", "code": "faster", **out,
            "reason": f"INT8 is {speedup:.2f}x as fast with mAP50 {m8:.3f} vs {m32:.3f}"}


def choose_default(fp32: dict[str, Any], int8: dict[str, Any]) -> tuple[str, str]:
    d = decide(fp32, int8)
    return d["model"], d["reason"]


def _in_split(file: str, split: str) -> bool:
    parts = Path(file).parts
    return len(parts) > 1 and parts[1] == split


def train_images(dataset_dir: Path) -> list[Path]:
    from ..tiling import _dataset_boxes

    return [dataset_dir / im["file"] for im in _dataset_boxes(dataset_dir) if _in_split(im["file"], "train")]

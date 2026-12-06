"""Free local pre-labeling with an open-vocabulary detector (YOLOE): boxes from words, no training, no API spend.

A frame counts as *confident* when the detector has at least one box at or above HIGH and nothing in the
ambiguous band [LOW, HIGH). Confident frames get the detector's boxes as proposals for human review; every other
frame stays for Claude. Measured on the real forklift project (72 human-reviewed frames, yoloe-26l-seg, prompts
"forklift" + "truck", LOW 0.10 / HIGH 0.25): 34 frames confident, all 34 exactly right; the other 38 go to Claude.
On the synthetic demo the detector finds nothing, so every frame goes to Claude (the cascade degrades safely).
Reliability depends on the class (Construction-PPE: person 95% of confident images exact, person + helmet + vest +
forklift only 66%), so the Claude labeling job first checks a sample of detector frames (see service.detector_trust).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import config

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # never pip-install at runtime; deps are pinned in requirements-ml

MODEL_NAME = os.environ.get("COGNITIX_ZEROSHOT_MODEL", "yoloe-26l-seg.pt")
TEXT_ENCODER = "mobileclip2_b.ts"  # the text model YOLOE-26 uses to turn words into class embeddings
LOW = 0.10
HIGH = 0.25
MAX_PROMPTS_PER_CLASS = 6

_lock = threading.Lock()
_model = None
_model_prompts: list[str] | None = None


class DetectorUnavailable(RuntimeError):
    code = "detector_unavailable"


@dataclass(frozen=True)
class Detection:
    cls: str
    box: list[float]  # normalized x1, y1, x2, y2
    confidence: float
    prompt: str


def available() -> bool:
    return importlib.util.find_spec("ultralytics") is not None


def prompts_for(spec: dict) -> dict[str, list[str]]:
    """Detector words per class: the planner's prompts, else the class id as words."""
    out: dict[str, list[str]] = {}
    for o in (spec or {}).get("objects", []):
        words = [w for w in o.get("prompts") or [] if w] or [o["name"].replace("_", " ")]
        out[o["name"]] = list(dict.fromkeys(words))[:MAX_PROMPTS_PER_CLASS]
    return out


def _weights_dir() -> Path:
    d = config.DATA_DIR / "weights"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ensure_assets() -> Path:
    """Download the detector into data/weights and the text encoder where ultralytics looks for it."""
    from ultralytics.utils import SETTINGS
    from ultralytics.utils.downloads import attempt_download_asset

    model_path = _weights_dir() / MODEL_NAME
    if not model_path.exists():
        attempt_download_asset(str(model_path))
    encoder_dir = Path(SETTINGS["weights_dir"])
    encoder = encoder_dir / TEXT_ENCODER
    if not encoder.exists():
        encoder_dir.mkdir(parents=True, exist_ok=True)
        local = _weights_dir() / TEXT_ENCODER
        if local.exists():
            shutil.move(str(local), str(encoder))  # keep one copy of the 250 MB encoder
        else:
            attempt_download_asset(str(encoder))
    if not model_path.exists() or not encoder.exists():
        raise DetectorUnavailable("Could not download the open-vocabulary detector weights.")
    return model_path


def _model_for(prompts: list[str]):
    global _model, _model_prompts
    if not available():
        raise DetectorUnavailable("The local detector needs the ML extras (pip install -r backend/requirements-ml.txt).")
    if _model is None:
        from ultralytics import YOLOE

        _model = YOLOE(str(_ensure_assets()))
        _model_prompts = None
    if _model_prompts != prompts:
        _model.set_classes(prompts)
        _model_prompts = list(prompts)
    return _model


def detect(image_path: Path, class_prompts: dict[str, list[str]]) -> tuple[list[Detection], float]:
    """Detect every class on one image. Returns detections (conf >= LOW) and the inference time in ms."""
    flat: list[tuple[str, str]] = [(cls, w) for cls, words in class_prompts.items() for w in words]
    if not flat:
        return [], 0.0
    with _lock:  # one model instance; ultralytics predictors are not thread-safe
        model = _model_for([w for _, w in flat])
        t0 = time.perf_counter()
        r = model.predict(str(image_path), conf=LOW, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
    dets = []
    for box, conf, idx in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        cls, word = flat[int(idx)]
        dets.append(Detection(cls, [round(float(v), 5) for v in box], round(float(conf), 4), word))
    return _dedupe(dets), ms


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _dedupe(dets: list[Detection]) -> list[Detection]:
    """Synonyms of one class may box the same object twice: keep the most confident box per object."""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda x: -x.confidence):
        if not any(k.cls == d.cls and _iou(k.box, d.box) > 0.6 for k in kept):
            kept.append(d)
    return kept


def is_confident(dets: list[Detection]) -> bool:
    return any(d.confidence >= HIGH for d in dets) and not any(LOW <= d.confidence < HIGH for d in dets)

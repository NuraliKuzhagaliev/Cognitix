"""Build a versioned, self-contained CPU deploy package (zip) for edge machines."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runtime import MIN_ZONE_AREA, polygon_area, rule_from_dict, zone_from_dict

_ML_DIR = Path(__file__).resolve().parent
_RUNTIME_SRC = _ML_DIR / "runtime.py"
_EVENTS_SRC = _ML_DIR.parent / "events.py"

RUNTIME_REQUIREMENTS = "numpy>=1.26\nopencv-python-headless>=4.8\nonnxruntime>=1.17\n"

PREPROCESSING = {
    "resize": "letterbox (keep aspect ratio) to imgsz x imgsz",
    "pad_value": 114,
    "color": "BGR frame -> RGB",
    "scale": "pixel / 255.0",
    "layout": "NCHW float32, batch 1",
}
POSTPROCESSING = {
    "output": "[1, 4 + num_classes, N]; rows cx, cy, w, h in input pixels, then per-class scores",
    "nms": "per-class, OpenCV NMSBoxes",
    "boxes": "x1, y1, x2, y2 normalised 0..1 in the original frame",
}

CLS_PREPROCESSING = {
    "crop": "rules.json region (normalised x1, y1, x2, y2) of the frame",
    "mask": "pixels outside the rules.json zone polygon painted grey (114, 114, 114) before resizing",
    "resize": "imgsz x imgsz (no letterbox)",
    "color": "BGR frame -> RGB",
    "scale": "(pixel / 255 - mean) / std, ImageNet mean 0.485 0.456 0.406, std 0.229 0.224 0.225",
    "layout": "NCHW float32, batch 1",
}
CLS_POSTPROCESSING = {
    "output": "[1, num_classes] probabilities (softmax inside the model)",
    "video": "10 samples per second; a new state counts after 3 samples in a row",
}

SEG_PREPROCESSING = {
    "resize": "letterbox (keep aspect ratio) to imgsz x imgsz",
    "pad_value": 114,
    "color": "BGR frame -> RGB",
    "scale": "(pixel / 255 - mean) / std, ImageNet mean 0.485 0.456 0.406, std 0.229 0.224 0.225",
    "layout": "NCHW float32, batch 1",
}
SEG_POSTPROCESSING = {
    "output": "[1, 1 + num_classes, imgsz, imgsz] per-pixel probabilities (softmax inside the model), channel 0 = "
              "background",
    "labels": "argmax per pixel, letterbox padding cut off; patches under rules.json min_part of the frame dropped",
    "area": "share of the frame (and of the rules.json zone polygon, if any) each class covers",
    "video": "rules.json per_second samples per second; a class is present once its area reaches min_area for "
             "confirm samples in a row, cleared after confirm samples below it",
}
SEG_INFERENCE = {"per_second": 2.0, "min_area": 0.01, "confirm": 3, "min_part": 0.0005}

RUN_PY = '''"""Offline CPU runner: detector -> tracker -> zone-entry events on a video, or detections on a folder of images.

Usage: python run.py --video in.mp4 [--out events.json] [--max-frames N]
       python run.py --images photos/ [--out detections.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cognitix_runtime.runtime import run_package_dir  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Cognitix model package on a video or images (CPU).")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="input video file")
    src.add_argument("--images", help="folder with .jpg / .png images (detection only)")
    parser.add_argument("--out", help="write the full result as JSON to this file")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after N frames")
    args = parser.parse_args()

    if args.images:
        if not Path(args.images).is_dir():
            print(f"error: folder not found: {args.images}", file=sys.stderr)
            return 2
        result = run_package_dir(HERE, images_dir=args.images)
        for r in result["results"]:
            if result.get("task") == "classification":
                print(f"{r['image']}: {r['cls']} {r['conf']:.2f}")
                continue
            if result.get("task") == "segmentation":
                area = ", ".join(f"{c} {v * 100:.2f}%" for c, v in r["area"].items())
                print(f"{r['image']}: {area} of the image, {len(r['regions'])} region(s)")
                continue
            found = ", ".join(f"{d['cls']} {d['conf']:.2f}" for d in r["detections"]) or "nothing"
            print(f"{r['image']}: {found}")
        lat = result["latency"]
        print(f"{result['images']} image(s), {result['counts']}; latency mean {lat['mean_ms']} ms on {lat['cpu_name']}")
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0
    if not Path(args.video).is_file():
        print(f"error: video not found: {args.video}", file=sys.stderr)
        return 2
    result = run_package_dir(HERE, args.video, max_frames=args.max_frames)
    if result.get("task") == "segmentation":
        for ev in result["events"]:
            print(f"[{ev['t']:8.2f}s] frame {ev['frame']:>6}  {ev['cls']} {ev['type']} ({ev['area'] * 100:.2f}% "
                  f"of the {result['measure']})")
        peak = {c: f"{p['area'] * 100:.2f}%" for c, p in result["peak_area"].items()}
        lat = result["latency"]
        print(f"{len(result['events'])} event(s), {result['frames']} frames; peak area {peak}; seconds present "
              f"{result['seconds_present']}; latency mean {lat['mean_ms']} ms, {lat['fps']} FPS on {lat['cpu_name']}")
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0
    if result.get("task") == "classification":
        for ch in result["changes"]:
            print(f"[{ch['t']:8.2f}s] frame {ch['frame']:>6}  {ch['from']} -> {ch['to']}")
        lat = result["latency"]
        print(f"{len(result['changes'])} change(s), {result['frames']} frames; time per state {result['seconds_per_class']}; "
              f"latency mean {lat['mean_ms']} ms, {lat['fps']} FPS on {lat['cpu_name']}")
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0
    for ev in result["events"]:
        print(f"[{ev['t']:8.2f}s] frame {ev['frame']:>6}  {ev['type']}  {ev['object_class']}  track {ev['track_id']}")
    lat = result["latency"]
    print(
        f"{len(result['events'])} event(s), {result['frames']} frames, {result['tracks']} track(s); "
        f"latency mean {lat['mean_ms']} ms, p95 {lat['p95_ms']} ms, {lat['fps']} FPS on {lat['cpu_name']}"
    )
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"result written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

README_TXT = """Cognitix model package {version}

Contents
  model.onnx                 detector ({classes}), input {imgsz}x{imgsz}
  manifest.json              version, classes, preprocessing, dataset version, training metrics, model sha256
  rules.json                 zone polygon (normalised 0..1) and zone-entry rule parameters
  cognitix_runtime/          CPU runtime (ONNX Runtime + OpenCV) and the event rule engine
  run.py                     offline runner

Run (Python 3.10+, CPU only)
  pip install -r requirements.txt
  python run.py --video in.mp4 --out events.json      (zone-entry events; video projects)
  python run.py --images photos/ --out detections.json (detections per image)

The runner prints every zone-entry event and the measured per-frame latency on this machine.
"""


CLS_README_TXT = """Cognitix model package {version}

Contents
  model.onnx                 image classifier ({classes}), input {imgsz}x{imgsz}
  manifest.json              version, classes, preprocessing, dataset version, training metrics, model sha256
  rules.json                 the classified area of the frame (normalised 0..1) and the video smoothing
  cognitix_runtime/          CPU runtime (ONNX Runtime + OpenCV)
  run.py                     offline runner

Run (Python 3.10+, CPU only)
  pip install -r requirements.txt
  python run.py --video in.mp4 --out states.json      (state timeline: every change and time per state)
  python run.py --images photos/ --out classes.json   (one class per image)
"""


SEG_README_TXT = """Cognitix model package {version}

Contents
  model.onnx                 semantic segmentation, U-Net ({classes}), input {imgsz}x{imgsz}
  manifest.json              version, classes, preprocessing, dataset version, training metrics, model sha256
  rules.json                 the zone the area is measured in (if any) and the video thresholds
  cognitix_runtime/          CPU runtime (ONNX Runtime + OpenCV)
  run.py                     offline runner

Run (Python 3.10+, CPU only)
  pip install -r requirements.txt
  python run.py --video in.mp4 --out area.json        (area timeline: when a class appeared and cleared, peak area)
  python run.py --images photos/ --out area.json      (area per class and outlined regions per image)

Area is a share of the frame (or of the zone), not square metres: the package has no camera calibration.
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest(
    version: str, onnx_path: Path, classes: list[str], imgsz: int, dataset_version: str, train_meta: dict[str, Any]
) -> dict[str, Any]:
    return {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_file": "model.onnx",
        "model_sha256": _sha256(onnx_path),
        "model_size_bytes": onnx_path.stat().st_size,
        "classes": classes,
        "imgsz": imgsz,
        "preprocessing": PREPROCESSING,
        "postprocessing": POSTPROCESSING,
        "runtime": {"engine": "onnxruntime", "provider": "CPUExecutionProvider"},
        "dataset_version": dataset_version,
        "train": train_meta,
    }


def build_package(
    out_zip: Path,
    *,
    version: str,
    onnx_path: Path,
    classes: list[str],
    imgsz: int,
    zone: dict[str, Any] | None,
    rule: dict[str, Any] | None,
    dataset_version: str,
    train_meta: dict[str, Any],
    tiling: dict[str, Any] | None = None,
    task: str = "detection",
    region: list[float] | None = None,
) -> dict[str, Any]:
    """Write the deploy zip and return {"path", "size_bytes", "sha256", "files"}.
    `tiling` (the model was trained on tiles) makes the package run tiled inference too. task="classification":
    the model is an image classifier applied to `region` (normalised crop of the frame); no zone rule.
    task="segmentation": a U-Net whose area is measured over the frame, or over `zone` when given."""
    onnx_path, out_zip = Path(onnx_path), Path(out_zip)
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if not version.strip():
        raise ValueError("version must not be empty")
    if not classes:
        raise ValueError("classes must not be empty")
    if task not in ("detection", "classification", "segmentation"):
        raise ValueError(f"unknown task: {task}")
    classify = task == "classification"
    segment = task == "segmentation"
    if zone and task == "detection":  # photo projects ship detection only, without a zone rule
        zone_from_dict(zone)  # validate before shipping
        rule_from_dict(rule or {})

    manifest = _manifest(version, onnx_path, list(classes), imgsz, dataset_version, train_meta)
    if classify:
        r = [float(v) for v in (region or [0.0, 0.0, 1.0, 1.0])]
        if len(r) != 4 or not (0 <= r[0] < r[2] <= 1 and 0 <= r[1] < r[3] <= 1):
            raise ValueError("region must be [x1, y1, x2, y2] inside 0..1")
        manifest.update(task="classification", preprocessing=CLS_PREPROCESSING, postprocessing=CLS_POSTPROCESSING)
        rules: dict[str, Any] = {"task": "classification", "region": r, "zone": zone or None,
                                 "inference": {"per_second": 10, "confirm": 3}}
    elif segment:
        if zone and polygon_area(zone.get("points") or []) < MIN_ZONE_AREA:
            raise ValueError("the zone needs at least 3 points around an area")
        manifest.update(task="segmentation", preprocessing=SEG_PREPROCESSING, postprocessing=SEG_POSTPROCESSING)
        rules = {"task": "segmentation", "zone": zone or None, "inference": dict(SEG_INFERENCE)}
    else:
        inference: dict[str, Any] = {"conf": 0.25, "iou": 0.45}
        if tiling:
            inference["tiling"] = {"tile": int(tiling["tile"]), "overlap": float(tiling["overlap"])}
        rules = {"zone": zone or None, "rule": rule if zone else None, "inference": inference}
    text_files = {
        "manifest.json": json.dumps(manifest, indent=2),
        "rules.json": json.dumps(rules, indent=2),
        "run.py": RUN_PY,
        "README.txt": (CLS_README_TXT if classify else SEG_README_TXT if segment else README_TXT).format(
            version=version, classes=", ".join(classes), imgsz=imgsz),
        "requirements.txt": RUNTIME_REQUIREMENTS,
        "cognitix_runtime/__init__.py": '"""Cognitix edge runtime."""\n',
        "cognitix_runtime/runtime.py": _RUNTIME_SRC.read_text(encoding="utf-8"),
        "cognitix_runtime/events.py": _EVENTS_SRC.read_text(encoding="utf-8"),
    }

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_suffix(out_zip.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(onnx_path, "model.onnx")
        for name, content in text_files.items():
            zf.writestr(name, content)
    tmp.replace(out_zip)

    return {
        "path": str(out_zip.resolve()),
        "size_bytes": out_zip.stat().st_size,
        "sha256": _sha256(out_zip),
        "files": ["model.onnx", *text_files],
    }

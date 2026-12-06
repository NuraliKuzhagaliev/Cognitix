"""Build a versioned, self-contained CPU deploy package (zip) for edge machines."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runtime import rule_from_dict, zone_from_dict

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
) -> dict[str, Any]:
    """Write the deploy zip and return {"path", "size_bytes", "sha256", "files"}.
    `tiling` (the model was trained on tiles) makes the package run tiled inference too."""
    onnx_path, out_zip = Path(onnx_path), Path(out_zip)
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if not version.strip():
        raise ValueError("version must not be empty")
    if not classes:
        raise ValueError("classes must not be empty")
    if zone:  # photo projects ship detection only, without a zone rule
        zone_from_dict(zone)  # validate before shipping
        rule_from_dict(rule or {})

    manifest = _manifest(version, onnx_path, list(classes), imgsz, dataset_version, train_meta)
    inference: dict[str, Any] = {"conf": 0.25, "iou": 0.45}
    if tiling:
        inference["tiling"] = {"tile": int(tiling["tile"]), "overlap": float(tiling["overlap"])}
    rules = {"zone": zone or None, "rule": rule if zone else None, "inference": inference}
    text_files = {
        "manifest.json": json.dumps(manifest, indent=2),
        "rules.json": json.dumps(rules, indent=2),
        "run.py": RUN_PY,
        "README.txt": README_TXT.format(version=version, classes=", ".join(classes), imgsz=imgsz),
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

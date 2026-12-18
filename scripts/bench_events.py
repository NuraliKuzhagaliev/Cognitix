"""Event benchmark on cameras the model never saw: false alarms per camera-hour and missed events.

Data (downloaded separately, see docs/DATASETS.md), under data/external/benchmark/:
  detrac/  UA-DETRAC: DETRAC-{Train,Test}-Annotations-XML.zip and images/DETRAC-Images/MVI_*/img*.jpg
  paiss/MTMC_Tracking_2026/{train,val}/Warehouse_*/  NVIDIA PhysicalAI-SmartSpaces (synthetic warehouse)
  meva/videos/*.r13.avi, meva/annotations/*.{geom,types,activities}.yml  MEVA real cameras (closed test only;
        `detect --set meva` with a COCO model, then scripts/bench_meva.py)

Steps (from the repo root, .venv/Scripts/python scripts/bench_events.py <step> ...):
  prepare-detrac --fold A|B      training set from one half of the UA-DETRAC sites (A: the official train split)
  prepare-warehouse              training set from warehouse buildings 017/018/019 (tested on the 000/006/020 building)
  train --data DIR --run DIR     the same trainer the app uses (YOLO, early stopping, ONNX export)
  detect --set detrac-A|detrac-B|warehouse --model ONNX   boxes on every sampled test frame (cached, conf >= 0.1)
  evaluate --set ... [--dets DIR] reference events vs pipeline events (without --dets: the dataset boxes)
  causes --set ... [--dets DIR] [--package]   the cause matrix: where the errors come from, level by level
  summary REPORT.json ...        markdown table of reports, UA-DETRAC folds also together

detrac-A tests the model trained on fold A on the official test split, detrac-B the fold-B model on the train split:
every UA-DETRAC camera is judged by a model that never saw it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from cognitix import event_bench as B  # noqa: E402
from cognitix.ml.runtime import zone_from_dict  # noqa: E402

DATA = ROOT / "data" / "external" / "benchmark"
DETRAC = DATA / "detrac"
PAISS = DATA / "paiss" / "MTMC_Tracking_2026"
MEVA = DATA / "meva"
WORK = ROOT / "data" / "bench"
CONFIG = ROOT / "benchmarks" / "events"
GREY = 114

WAREHOUSE_TRAIN = {"train/Warehouse_017": ["Camera_0000", "Camera_0001", "Camera_0002"],
                   "train/Warehouse_018": ["Camera_0000", "Camera_0001", "Camera_0002"],
                   "train/Warehouse_019": ["Camera_0000", "Camera_0001", "Camera_0002"]}
WAREHOUSE_VAL = {("train/Warehouse_018", "Camera_0002"), ("train/Warehouse_019", "Camera_0002")}
# The test cameras of the first benchmark (warehouse v1), pinned: downloading more of a scene must not change the
# test set unnoticed. Every camera of these scenes that has ground truth on its own video.
WAREHOUSE_TEST = {
    "train/Warehouse_000": ["Camera_0000", "Camera_0001", "Camera_0002", "Camera_0003"],
    "train/Warehouse_006": ["Camera_0000", "Camera_0001", "Camera_0002", "Camera_0003", "Camera_0004", "Camera_0005", "Camera_0006", "Camera_0007", "Camera_0009", "Camera_0010", "Camera_0012", "Camera_0013", "Camera_0014", "Camera_0015", "Camera_0016", "Camera_0017", "Camera_0018", "Camera_0019"],
    "val/Warehouse_020": ["Camera_0000", "Camera_0001", "Camera_0002", "Camera_0003", "Camera_0004", "Camera_0005", "Camera_0009", "Camera_0010", "Camera_0011", "Camera_0012", "Camera_0013", "Camera_0015", "Camera_0016", "Camera_0017", "Camera_0018", "Camera_0019"],
}

# Building B, the validation building of benchmarks/splits.json: rule settings are chosen here, then measured once on
# the closed test. Every downloaded camera of its scenes, pinned like the test set.
WAREHOUSE_TUNE = {
    "train/Warehouse_010": ["Camera_0000", "Camera_0001", "Camera_0002", "Camera_0003", "Camera_0004", "Camera_0005", "Camera_0006", "Camera_0007", "Camera_0008", "Camera_0009", "Camera_0010"],
    "train/Warehouse_011": ["Camera_0000", "Camera_0001", "Camera_0002", "Camera_0003", "Camera_0004", "Camera_0005", "Camera_0006", "Camera_0007", "Camera_0008", "Camera_0009"],
}
SETS = ["detrac-A", "detrac-B", "warehouse", "warehouse-val", "meva"]


def config_kind(set_name: str) -> str:
    if set_name == "meva":
        return "meva"
    return "warehouse" if set_name.startswith("warehouse") else "detrac"


# --------------------------------------------------------------------------------------------------------------------
# MEVA (real cameras; the boxes exist only for actors of annotated activities, while the activity lasts)
# --------------------------------------------------------------------------------------------------------------------

_GEOM = re.compile(r"id1:\s*(\d+).*?ts0:\s*(\d+).*?g0:\s*(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)")
_TYPE = re.compile(r"id1:\s*(\d+).*?cset3:\s*\{\s*([a-z_]+):")


def meva_videos() -> list[Path]:
    """The closed-test clips: every downloaded video of the cameras benchmarks/splits.json puts in MEVA's test."""
    import dataset_manifest as M

    rule = json.loads(M.SPLITS.read_text(encoding="utf-8"))["datasets"]["meva"]
    cams = {c.split("/")[1]: c for c in rule["test"]}
    out = sorted(p for p in (MEVA / "videos").glob("*.r13.avi") if p.name.split(".")[-3] in cams)
    if len(out) != 48:  # the downloaded set is pinned: 8 cameras x 6 five-minute slots
        raise SystemExit(f"expected the 48 MEVA test clips, found {len(out)}")
    return out


def meva_annotation(stem: str, kind: str) -> Path:
    return MEVA / "annotations" / f"{stem}.{kind}.yml"


def meva_boxes(stem: str, size: tuple[int, int]) -> dict[int, list[tuple[str, str, B.Box]]]:
    """frame -> (actor id, person | vehicle, normalised box) of the annotated actors."""
    types = {m.group(1): m.group(2) for m in _TYPE.finditer(meva_annotation(stem, "types").read_text(encoding="utf-8"))}
    w, h = size
    out: dict[int, list[tuple[str, str, B.Box]]] = {}
    for line in meva_annotation(stem, "geom").read_text(encoding="utf-8").splitlines():
        m = _GEOM.search(line) if "geom:" in line else None
        if m is None or types.get(m.group(1)) not in ("person", "vehicle"):
            continue
        x1, y1, x2, y2 = (float(v) for v in m.group(3, 4, 5, 6))
        box = (max(0.0, x1 / w), max(0.0, y1 / h), min(1.0, x2 / w), min(1.0, y2 / h))
        out.setdefault(int(m.group(2)), []).append((m.group(1), types[m.group(1)], box))
    return out


def meva_activities(stem: str) -> list[dict[str, Any]]:
    """[{name, start, end (frames), actors: [id]}] of a clip."""
    import yaml

    out = []
    for row in yaml.safe_load(meva_annotation(stem, "activities").read_text(encoding="utf-8")) or []:
        act = row.get("act") if isinstance(row, dict) else None
        if not act:
            continue
        start, end = act["timespan"][0]["tsr0"]
        out.append({"name": next(iter(act["act2"])), "start": int(start), "end": int(end),
                    "actors": [str(a["id1"]) for a in act.get("actors", [])]})
    return out


def meva_clips(step: int | None = None) -> list[tuple[B.Clip, Path]]:
    cfg = load_config("meva")
    out = []
    for video in meva_videos():
        stem = video.name[: -len(".r13.avi")]
        cap = cv2.VideoCapture(str(video))
        n, size = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                                          int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        if n <= 0:
            raise SystemExit(f"test video has no frames: {video}")
        site, cam = stem.split(".")[-2:]
        st = step or cfg["step"]
        frames = list(range(0, n, st))
        boxes = meva_boxes(stem, size)
        gt = {f: [B.Obj(t, c, b) for t, c, b in boxes[f]] for f in frames if boxes.get(f)}
        out.append((B.Clip(stem, f"{site}/{cam}", cfg["fps"], st, frames, gt), video))
    return out


def model_classes(model: Path) -> list[str] | None:
    """The class names a detector was trained with: `<model>.classes.json`, else the names Ultralytics writes into
    the ONNX metadata. None if neither says."""
    side = model.with_suffix(".classes.json")
    if side.is_file():
        return list(json.loads(side.read_text(encoding="utf-8")))
    import ast

    import onnxruntime as ort

    meta = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
    if "names" not in meta:
        return None
    names = ast.literal_eval(meta["names"])  # "{0: 'person', 1: 'forklift'}": a literal, never code
    return [names[k] for k in sorted(names)]


def detector_classes(set_name: str, model: Path) -> list[str]:
    """Class names for the boxes of `model` on a set: the model's own list (every set's classes must be in it), or the
    set's list for a model that does not say."""
    if set_name == "meva":
        return meva_detector_classes(model)
    want = load_config(config_kind(set_name))["classes"]
    have = model_classes(model)
    if have is None:
        return want
    missing = [c for c in want if c not in have]
    if missing:
        raise SystemExit(f"{model.name} has no class {missing} that {set_name} needs (it has {have})")
    return have


def meva_detector_classes(model: Path) -> list[str]:
    """The COCO model's classes (from <model>.classes.json, written at export), its vehicle kinds named "vehicle"."""
    names = json.loads(model.with_suffix(".classes.json").read_text(encoding="utf-8"))
    vehicle = set(load_config("meva")["coco_vehicle"])
    return ["vehicle" if n in vehicle else n for n in names]


# --------------------------------------------------------------------------------------------------------------------
# UA-DETRAC
# --------------------------------------------------------------------------------------------------------------------


def detrac_xml() -> dict[str, tuple[str, str]]:
    """sequence -> (official split, xml text)."""
    out = {}
    for name, split in (("DETRAC-Train-Annotations-XML.zip", "train"), ("DETRAC-Test-Annotations-XML.zip", "test")):
        with zipfile.ZipFile(DETRAC / name) as z:
            for n in z.namelist():
                m = re.search(r"(MVI_\d+)\.xml$", n)
                if m:
                    out[m.group(1)] = (split, z.read(n).decode("utf-8"))
    return out


def detrac_fold(fold: str) -> tuple[list[str], list[str]]:
    """(training sequences, test sequences) of a fold."""
    xml = detrac_xml()
    train_split = "train" if fold == "A" else "test"
    train = sorted(s for s, (sp, _) in xml.items() if sp == train_split)
    test = sorted(s for s, (sp, _) in xml.items() if sp != train_split)
    return train, test


def detrac_frame(seq: str, frame: int) -> Path:
    return DETRAC / "images" / "DETRAC-Images" / seq / f"img{frame:05d}.jpg"


def prepare_detrac(fold: str, every: int) -> Path:
    train, _ = detrac_fold(fold)
    xml = detrac_xml()
    sites = sorted({B.detrac_site(s) for s in train})
    val_sites = set(sites[::8])  # every 8th site (whole sites) checks training; the test sites are never seen
    out = WORK / f"detrac_{fold}"
    n = {"train": 0, "val": 0}
    for seq in train:
        split = "val" if B.detrac_site(seq) in val_sites else "train"
        for clip in B.detrac_clips(xml[seq][1], step=every, min_seconds=0):
            for f in clip.frames:
                img = cv2.imread(str(detrac_frame(seq, f)))
                if img is None:
                    raise FileNotFoundError(detrac_frame(seq, f))
                h, w = img.shape[:2]
                for x1, y1, x2, y2 in clip.ignore:  # unannotated vehicles there must not teach "background"
                    img[int(y1 * h):int(np.ceil(y2 * h)), int(x1 * w):int(np.ceil(x2 * w))] = GREY
                stem = f"{clip.name.replace('#', '_')}_{f:05d}"
                _write_sample(out, split, stem, img, [(0, o.box) for o in clip.gt.get(f, [])])
                n[split] += 1
    _write_yaml(out, ["vehicle"])
    print(json.dumps({"out": str(out), "images": n, "val_sites": sorted(val_sites)}))
    return out


# --------------------------------------------------------------------------------------------------------------------
# NVIDIA warehouse
# --------------------------------------------------------------------------------------------------------------------


def warehouse_gt(scene: str, cameras: list[str] | None = None) -> dict[str, dict[int, list[tuple[str, str, B.Box]]]]:
    """camera -> frame -> boxes, cached per camera as compact JSON (the scene files are up to 280 MB). `cameras`:
    these only (default: every downloaded video of the scene)."""
    cache = WORK / "warehouse_gt" / scene.replace("/", "_")
    cams = sorted(cameras) if cameras is not None else sorted(
        p.stem for p in (PAISS / scene / "videos").glob("Camera_*.mp4"))
    if not all((cache / f"{c}.json").is_file() for c in cams):
        with open(PAISS / scene / "ground_truth.json", encoding="utf-8") as fh:
            gt = json.load(fh)
        cache.mkdir(parents=True, exist_ok=True)
        for c in cams:
            boxes = B.nvidia_camera_boxes(gt, c)
            (cache / f"{c}.json").write_text(json.dumps({str(f): [[t, k, list(b)] for t, k, b in v]
                                                         for f, v in boxes.items()}))
        del gt
    out = {}
    for c in cams:
        raw = json.loads((cache / f"{c}.json").read_text())
        out[c] = {int(f): [(t, k, tuple(b)) for t, k, b in v] for f, v in raw.items()}
    return out


def video_frames(path: Path, wanted: set[int]) -> Iterator[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    i = 0
    try:
        last = max(wanted) if wanted else -1
        while i <= last and cap.grab():
            if i in wanted:
                ok, img = cap.retrieve()
                if ok:
                    yield i, img
            i += 1
    finally:
        cap.release()


def scene_split(scene: str) -> str:
    """train / val / test / excluded of a warehouse scene ("train/Warehouse_017") by its building and the excluded
    scenes (re-renders) of benchmarks/splits.json."""
    import dataset_manifest as M

    rule = json.loads(M.SPLITS.read_text(encoding="utf-8"))["datasets"]["nvidia-2026"]
    sid = f"nvidia/{scene}"
    if sid in rule.get("excluded", {}) or sid in rule.get("rerenders", {}):
        return "excluded"
    cal = json.loads((PAISS / scene / "calibration.json").read_text(encoding="utf-8"))
    place = M.building_key(cal)
    return next((s for s in M.SPLIT_NAMES if place in rule.get(s, [])), "none")


def prepare_warehouse(every: int) -> Path:
    out = WORK / "warehouse"
    n = {"train": 0, "val": 0}
    classes = ["person", "forklift", "pallet_truck"]
    for scene in WAREHOUSE_TRAIN:  # the closed test building must never reach training
        if scene_split(scene) != "train":  # its validation cameras too: only the training buildings
            raise SystemExit(f"{scene} is not a training building (benchmarks/splits.json): {scene_split(scene)}")
    for scene, cams in WAREHOUSE_TRAIN.items():
        gt = warehouse_gt(scene, cams)
        for cam in cams:
            split = "val" if (scene, cam) in WAREHOUSE_VAL else "train"
            frames = set(range(0, 9000, every))
            for f, img in video_frames(PAISS / scene / "videos" / f"{cam}.mp4", frames):
                h, w = img.shape[:2]
                boxes = [(classes.index(k), b) for _, k, b in gt[cam].get(f, [])
                         if (b[2] - b[0]) * w >= 4 and (b[3] - b[1]) * h >= 8]
                small = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
                _write_sample(out, split, f"{scene.split('/')[-1]}_{cam}_{f:05d}", small, boxes)
                n[split] += 1
    _write_yaml(out, classes)
    print(json.dumps({"out": str(out), "images": n}))
    return out


def warehouse_clips(step: int | None = None, split: str = "test") -> list[tuple[B.Clip, Path]]:
    """The closed test (split "test") or the validation building's clips (split "val")."""
    cfg = load_config("warehouse")
    scenes = WAREHOUSE_TEST if split == "test" else WAREHOUSE_TUNE
    out = []
    for scene in scenes:
        if scene_split(scene) != split:
            raise SystemExit(f"{scene} is not in the {'closed test' if split == 'test' else 'validation'} building "
                             f"(benchmarks/splits.json)")
        gt = warehouse_gt(scene, scenes[scene])
        for cam, boxes in gt.items():
            video = PAISS / scene / "videos" / f"{cam}.mp4"
            if not video.is_file():  # a pinned test camera must not drop out of the test set unnoticed
                raise FileNotFoundError(f"test video missing: {video}")
            cap = cv2.VideoCapture(str(video))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if n <= 0:
                raise SystemExit(f"test video has no frames: {video}")
            name = f"{scene.split('/')[-1]}/{cam}"
            out.append((B.nvidia_clip(name, boxes, n, fps=cfg["fps"], step=step or cfg["step"]), video))
    return out


# --------------------------------------------------------------------------------------------------------------------
# Shared
# --------------------------------------------------------------------------------------------------------------------


def _write_sample(out: Path, split: str, stem: str, img: np.ndarray, boxes: list[tuple[int, Any]]) -> None:
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    lines = []
    for c, (x1, y1, x2, y2) in boxes:
        if x2 > x1 and y2 > y1:
            lines.append(f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))


def _write_yaml(out: Path, classes: list[str]) -> None:
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    (out / "data.yaml").write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")


def load_config(kind: str) -> dict[str, Any]:
    return json.loads((CONFIG / f"{kind}.json").read_text(encoding="utf-8"))


def test_clips(set_name: str, step: int | None = None) -> list[tuple[B.Clip, Any]]:
    """(clip, frame source) of a test set: a list of JPEG paths per frame (UA-DETRAC) or a video path."""
    if set_name == "warehouse":
        return warehouse_clips(step)
    if set_name == "warehouse-val":
        return warehouse_clips(step, "val")
    if set_name == "meva":
        return meva_clips(step)
    fold = set_name.split("-")[1]
    cfg = load_config("detrac")
    _, test = detrac_fold(fold)
    xml = detrac_xml()
    out = []
    for seq in test:
        for clip in B.detrac_clips(xml[seq][1], fps=cfg["fps"], step=step or cfg["step"]):
            out.append((clip, seq))
    return out


def clip_frames(clip: B.Clip, source: Any) -> Iterator[tuple[int, np.ndarray]]:
    if isinstance(source, Path):
        yield from video_frames(source, set(clip.frames))
        return
    for f in clip.frames:
        img = cv2.imread(str(detrac_frame(source, f)))
        if img is None:
            raise FileNotFoundError(detrac_frame(source, f))
        yield f, img


def _cache_name(clip: B.Clip) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", clip.name) + ".jsonl"


DETECT_CONF, DETECT_IOU = 0.1, 0.45
CACHE_VERSION = 2  # bump when detect() changes what it writes or how it runs the model


def file_sha256(path: Path) -> str:
    """SHA-256 of a model file, or of a model folder (a from_pretrained directory): every file's relative path and
    bytes, in sorted order."""
    h = hashlib.sha256()
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise FileNotFoundError(f"no model at {path}")
    for f in files:
        if path.is_dir():
            h.update(f.relative_to(path).as_posix().encode() + b"\0")
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def cache_meta(set_name: str, model: Path, classes: list[str], imgsz: int, device: str = "cpu",
               extra: dict[str, Any] | None = None, tiling: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the cached boxes depend on. The model is identified by its bytes, not its path: a new ONNX written over
    the old one must not reuse the old boxes. The device is part of the key when it is not the CPU (folders made
    before it was recorded are CPU folders): a GPU's float rounding can move a box across the confidence threshold,
    so boxes of two devices are never mixed in one folder. `extra`: what else the boxes depend on (e.g. the runtime and
    text prompts of a model run outside the package's ONNX runtime); part of the key when given."""
    kind = config_kind(set_name)
    meta = {"version": CACHE_VERSION, "set": set_name, "model": str(model), "model_sha256": file_sha256(model),
            "classes": classes, "imgsz": imgsz, "conf": DETECT_CONF, "iou": DETECT_IOU,
            "step": load_config(kind)["step"], "tiling": tiling}
    if device != "cpu":
        meta["device"] = device
    if extra:
        meta.update(extra)
    meta["key"] = cache_key(meta)
    return meta


def cache_key(meta: dict[str, Any]) -> str:
    """The cache key of a meta.json: everything in it but the model's path (and the key itself), hashed."""
    return hashlib.sha256(json.dumps({k: v for k, v in meta.items() if k not in ("model", "key")},
                                     sort_keys=True).encode()).hexdigest()[:16]


def claim_cache(out: Path, meta: dict[str, Any]) -> None:
    """Use `out` for these boxes: a new folder is stamped with meta.json; a folder with boxes of another model or
    other settings (or from before the key existed) is refused rather than mixed or silently reused."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "meta.json"
    if not path.is_file() and any(out.glob("*.jsonl")):
        raise SystemExit(f"{out} holds boxes without a meta.json: their model is unknown; use a new --out folder")
    try:
        with open(path, "x", encoding="utf-8") as fh:  # one shard creates it; the others find it and compare
            fh.write(json.dumps(meta, indent=1))
        return
    except FileExistsError:
        pass
    old = _read_meta(path)
    if old.get("key") != meta["key"]:
        changed = sorted(k for k in set(meta) | set(old) if k not in ("key", "model") and old.get(k) != meta.get(k))
        raise SystemExit(f"{out} holds boxes of another model or settings ({', '.join(changed) or 'no key'}); "
                         f"use a new --out folder")


def _read_meta(path: Path) -> dict[str, Any]:
    """meta.json, waiting briefly while another shard is still writing it (Windows locks it meanwhile)."""
    for _ in range(50):
        try:
            text = path.read_text(encoding="utf-8")
            if text.strip():
                return json.loads(text)
        except (PermissionError, json.JSONDecodeError):
            pass
        time.sleep(0.1)
    raise SystemExit(f"cannot read {path}")


def detect(set_name: str, model: Path, classes: list[str], imgsz: int, out: Path, shard: tuple[int, int] = (0, 1),
           device: str = "cpu", tiling: dict[str, Any] | None = None) -> None:
    """Cache the boxes of every sampled frame of a set. `tiling` ({"tile": px, "overlap": 0..0.9}): the package's
    tiled detection (the full frame plus overlapping native-resolution tiles, merged), for small objects."""
    if tiling and not (tiling["tile"] >= 64 and 0.0 <= tiling["overlap"] <= 0.9):
        raise ValueError(f"tiling needs a tile of 64 px or more and an overlap of 0..0.9, got {tiling}")
    from cognitix.ml import runtime
    from cognitix.ml.runtime import Detector

    runtime.set_device(device)
    claim_cache(out, cache_meta(set_name, model, classes, imgsz, device, tiling=tiling))
    det = Detector(model, classes, imgsz=imgsz, conf=DETECT_CONF, iou=DETECT_IOU, tiling=tiling)
    i, n = shard
    clips = test_clips(set_name)[i::n]  # several processes can split the clips between them
    started = time.perf_counter()
    done_frames = 0
    total = sum(len(c.frames) for c, _ in clips)
    for k, (clip, source) in enumerate(clips, 1):
        path = out / _cache_name(clip)
        if path.is_file() and sum(1 for _ in path.open()) == len(clip.frames):
            done_frames += len(clip.frames)
            continue
        ms = []
        with open(path.with_suffix(".part"), "w") as fh:
            for f, img in clip_frames(clip, source):
                t0 = time.perf_counter()
                dets = det.detect(img)
                ms.append((time.perf_counter() - t0) * 1000)
                fh.write(json.dumps({"f": f, "d": [[d["cls"], d["conf"], *d["box"]] for d in dets]}) + "\n")
        if len(ms) != len(clip.frames):  # a short video must not pass for a complete cache
            raise RuntimeError(f"{clip.name}: read {len(ms)} of {len(clip.frames)} frames")
        path.with_suffix(".part").replace(path)
        done_frames += len(clip.frames)
        el = time.perf_counter() - started
        print(f"[{k}/{len(clips)}] {clip.name}: {len(clip.frames)} frames, {np.mean(ms):.1f} ms/frame; "
              f"{done_frames}/{total} frames, eta {el / max(done_frames, 1) * (total - done_frames) / 60:.1f} min",
              flush=True)


def load_detections(path: Path) -> dict[int, list[dict[str, Any]]]:
    out = {}
    for line in path.open():
        row = json.loads(line)
        out[row["f"]] = [{"cls": c, "conf": p, "box": [x1, y1, x2, y2]} for c, p, x1, y1, x2, y2 in row["d"]]
    return out


def check_cache(dets_dir: Path, set_name: str, cfg: dict[str, Any], *, need_key: bool = False) -> dict[str, Any]:
    """The cache's meta.json, refused if it holds another set, another sampling step, or lacks one of the set's
    classes (a model may know more). Folders from before the key do not say; they pass unless need_key."""
    meta_path = dets_dir / "meta.json"
    cache = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    if cache.get("set") not in (None, set_name):
        raise SystemExit(f"{dets_dir} holds boxes of {cache['set']}, not {set_name}")
    if need_key and not cache.get("key"):
        raise SystemExit(f"{dets_dir}: no cache key in meta.json; run detect again into a new folder")
    if cache.get("key"):
        if cache.get("step") != cfg["step"]:
            raise SystemExit(f"{dets_dir}: boxes cached with step={cache.get('step')}, the config now has "
                             f"{cfg['step']}; run detect again into a new folder")
        if not set(cfg["classes"]) <= set(cache.get("classes") or []):
            raise SystemExit(f"{dets_dir}: boxes cached with classes={cache.get('classes')}, the config needs "
                             f"{cfg['classes']}; run detect again into a new folder")
    return cache


def clip_detections(dets_dir: Path, clip: B.Clip) -> dict[int, list[dict[str, Any]]]:
    """The cached boxes of a clip; refused unless every sampled frame is there."""
    path = dets_dir / _cache_name(clip)
    if not path.is_file():
        raise FileNotFoundError(f"no detections for {clip.name}: run detect first")
    dets = load_detections(path)
    missing = [f for f in clip.frames if f not in dets]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} of {len(clip.frames)} sampled frames missing (first {missing[0]}); "
                         f"run detect again")
    return dets


def evaluate(set_name: str, dets_dir: Path | None, *, conf: float | None = None, step: int | None = None,
             tracker: str = "motion") -> dict[str, Any]:
    kind = config_kind(set_name)
    cfg = load_config(kind)
    zone = zone_from_dict(cfg["zone"])
    rules = cfg["rules"]
    conf = cfg["conf"] if conf is None else conf
    per_rule: dict[str, list[B.ClipResult]] = {r["id"]: [] for r in rules}
    overall: list[B.ClipResult] = []
    examples: list[dict[str, Any]] = []
    if step is not None and dets_dir is not None:
        raise ValueError("--step works only for the oracle run: detections are cached at the configured step")
    cache = None if dets_dir is None else check_cache(dets_dir, set_name, cfg)
    for clip, _ in test_clips(set_name, step):
        ref = B.reference_events(clip, zone, rules, min_h=cfg["min_h"])
        if dets_dir is None:
            dets = B.oracle_detections(clip)
        else:
            dets = clip_detections(dets_dir, clip)
        got = B.pipeline_events(clip, dets, zone, rules, min_h=cfg["min_h"], conf=conf, tracker=tracker)
        m = B.match_events(ref, got, tol_s=cfg["tol_s"], radius=cfg["radius"])
        overall.append(B.clip_result(clip, m))
        for rid in per_rule:
            per_rule[rid].append(B.clip_result(clip, m, rid))
        for kind_, evs in (("false_alarm", m.false_alarms), ("missed", m.missed)):
            examples += [{"clip": clip.name, "kind": kind_, "rule": e.rule_id, "frame": e.frame, "t": round(e.t, 2),
                          "track": e.track_id, "anchor": e.anchor,
                          **({"direction": e.detail["direction"]} if "direction" in e.detail else {})} for e in evs]
    return {"set": set_name, "detector": "oracle (dataset boxes)" if dets_dir is None else str(dets_dir),
            # which model and settings the boxes came from; null for folders made before the key existed
            "detections": None if cache is None else {k: cache.get(k) for k in ("key", "model", "model_sha256",
                                                                                   "imgsz", "conf", "iou", "version")},
            "conf": conf, "step": step or cfg["step"], "tracker": tracker, "overall": B.summarize(overall),
            "rules": {rid: B.summarize(rs) for rid, rs in per_rule.items()},
            "clips": [r.__dict__ for r in overall], "errors": examples}


def boxes(set_name: str, dets_dir: Path, conf: float | None = None) -> dict[str, Any]:
    """Box recall by class and size, and what the boxes hit, on the cached detections of a set."""
    cfg = load_config(config_kind(set_name))
    meta = check_cache(dets_dir, set_name, cfg, need_key=True)
    conf = cfg["conf"] if conf is None else conf
    frames = []
    for clip, _ in test_clips(set_name):
        dets = clip_detections(dets_dir, clip)
        keep = lambda b: B.keep_box(b, clip.ignore, 0.0)  # noqa: E731  areas the dataset left unannotated
        frames += [([o for o in clip.gt.get(f, []) if keep(o.box)], [d for d in dets[f] if keep(d["box"])])
                   for f in clip.frames]
    return {"set": set_name, "detections": {k: meta.get(k) for k in ("model", "model_sha256", "imgsz", "device")},
            "conf": conf, "iou": 0.5, "min_h": cfg["min_h"], "frames": len(frames),
            "size_bins": {n: [lo, min(hi, 1.0)] for n, lo, hi in B.SIZE_BINS},
            "classes": B.box_report(frames, cfg["classes"], conf=conf, min_h=cfg["min_h"])}


LEVELS = {
    "1_reference": "reference tracks + rules: the reference itself, 0 errors by construction while reference_kind is "
                   "rule_on_gt (with a human reference this level shows the rules' own errors)",
    "2_reference_boxes_tracker": "reference boxes without ids + the tracker + rules: what the tracker adds",
    "3_model_tracker": "the model's cached boxes + the tracker + rules: what the detector adds",
    "4_package": "the deploy package built by the app (build_package), unpacked and run with its own runtime copy on "
                 "the video files at its stored rate: decoding, preprocessing and the runtime as shipped",
}


def config_key(cfg: dict[str, Any], tracker: str = "motion") -> str:
    """Everything that decides which events count, hashed: fixed before a run, part of every report."""
    keep: dict[str, Any] = {k: cfg[k] for k in ("classes", "fps", "step", "min_h", "conf", "tol_s", "radius", "zone",
                                                "rules") if k in cfg}
    keep.update(tracker=tracker, max_age=B.MAX_AGE, match_iou=B.MATCH_IOU, cause_rules=B.CAUSES)
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def build_bench_package(set_name: str, model: Path, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """The package the app would ship for this model with the benchmark's zone and rules, unpacked into out_dir."""
    from cognitix.ml.package import build_package

    cfg = load_config(config_kind(set_name))
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "package.zip"
    info = build_package(zip_path, version=f"bench-{set_name}", onnx_path=model,
                         classes=detector_classes(set_name, model), imgsz=640,
                         zone=cfg["zone"], rule=None, rules=cfg["rules"], dataset_version="event-benchmark",
                         train_meta={"source": "scripts/bench_events.py"})
    root = out_dir / "unpacked"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(root)
    return root, {"zip_sha256": info["sha256"], "model_sha256": file_sha256(model)}


def _package_runner(root: Path) -> Any:
    """run_package_dir from the package's own copy of the runtime, not the app's."""
    import importlib

    def ours(name: str) -> bool:
        return name == "cognitix_runtime" or name.startswith("cognitix_runtime.")

    saved = {k: v for k, v in sys.modules.items() if ours(k)}
    sys.path.insert(0, str(root))
    try:
        for name in saved:
            del sys.modules[name]
        mod = importlib.import_module("cognitix_runtime.runtime")
    finally:
        sys.path.remove(str(root))
        for name in [k for k in sys.modules if ours(k)]:  # the function keeps its module; nothing else sees it
            del sys.modules[name]
        sys.modules.update(saved)
    if Path(mod.__file__).resolve().parent != (root / "cognitix_runtime").resolve():
        raise RuntimeError(f"imported {mod.__file__}, not the package's runtime")
    return mod.run_package_dir


def _level_report(clips: list[B.Clip], per_clip: list[tuple[B.Matched, list[dict[str, Any]]]],
                  rules: list[dict[str, Any]], *, tol_s: float, radius: float) -> dict[str, Any]:
    overall = [B.clip_result(c, m) for c, (m, _) in zip(clips, per_clip)]
    entries = [x for _, attr in per_clip for x in attr]

    def situations(rule_id: str | None) -> dict[str, int]:
        tot = {"missed_uncovered": 0, "false_alarms_uncovered": 0}
        for m, _ in per_clip:
            keep = B.Matched([p for p in m.pairs if rule_id in (None, p[0].rule_id)],
                             [e for e in m.false_alarms if rule_id in (None, e.rule_id)],
                             [e for e in m.missed if rule_id in (None, e.rule_id)])
            for k, v in B.uncovered(keep, rules, tol_s=tol_s, radius=radius).items():
                tot[k] += v
        return tot

    out = {"overall": B.summarize(overall), "causes": B.cause_counts(entries), "uncovered": situations(None),
           "rules": {}}
    for r in rules:
        rid = r["id"]
        out["rules"][rid] = {"summary": B.summarize([B.clip_result(c, m, rid) for c, (m, _) in zip(clips, per_clip)]),
                             "causes": B.cause_counts(x for x in entries if x["event"].rule_id == rid),
                             "uncovered": situations(rid)}
    return out


def causes(set_name: str, dets_dir: Path | None, *, package: bool = False, tracker: str = "motion",
           work: Path | None = None) -> dict[str, Any]:
    """The cause matrix on one clip set: the same reference events, judged at every level the data allows, each
    false alarm and miss with its likely cause (event_bench.CAUSES)."""
    kind = config_kind(set_name)
    cfg = load_config(kind)
    zone, rules = zone_from_dict(cfg["zone"]), cfg["rules"]
    tol_s, radius, min_h = cfg["tol_s"], cfg["radius"], cfg["min_h"]
    cache = None if dets_dir is None else check_cache(dets_dir, set_name, cfg)
    run_package = None
    pkg_info: dict[str, Any] | None = None
    if package:
        if kind != "warehouse":
            raise SystemExit("--package needs video files: UA-DETRAC test clips are image sequences")
        if not cache or not cache.get("model"):
            raise SystemExit("--package needs --dets: the package is built from the model those boxes came from")
        model = Path(cache["model"])
        model = model if model.is_absolute() else ROOT / model
        if not model.is_file():
            raise SystemExit(f"the model of {dets_dir} is gone: {model}")
        pkg_root, pkg_info = build_bench_package(set_name, model, (work or WORK / "packages") / set_name)
        cached = cache.get("model_sha256")
        if cached and cached != pkg_info["model_sha256"]:
            raise SystemExit(f"{model} changed since the boxes in {dets_dir} were cached: levels 3 and 4 would "
                             f"judge different models")
        # folders cached before the key hold no model hash: the same model is then taken on the path's word
        pkg_info["same_model_as_level_3"] = "verified by SHA-256" if cached else "unverified: cache made before the key"
        run_package = _package_runner(pkg_root)
    clips: list[B.Clip] = []
    levels: dict[str, list[tuple[B.Matched, list[dict[str, Any]]]]] = {k: [] for k in LEVELS}
    for clip, source in test_clips(set_name):
        clips.append(clip)
        ref = B.reference_events(clip, zone, rules, min_h=min_h)
        levels["1_reference"].append((B.match_events(ref, ref, tol_s=tol_s, radius=radius), []))
        runs: list[tuple[str, list[B.RuleEvent], dict[int, list[B.Obj]]]] = []
        trace: dict[int, list[B.Obj]] = {}
        got = B.pipeline_events(clip, B.oracle_detections(clip), zone, rules, min_h=min_h, conf=cfg["conf"],
                                tracker=tracker, trace=trace)
        runs.append(("2_reference_boxes_tracker", got, trace))
        if dets_dir is not None:
            trace = {}
            got = B.pipeline_events(clip, clip_detections(dets_dir, clip), zone, rules, min_h=min_h, conf=cfg["conf"],
                                    tracker=tracker, trace=trace)
            runs.append(("3_model_tracker", got, trace))
        if run_package is not None:
            raw: dict[int, list[dict[str, Any]]] = {}
            res = run_package(pkg_root, source, trace=raw)
            got = [B.RuleEvent(**{**e, "anchor": tuple(e["anchor"]) if e["anchor"] else None}) for e in res["events"]]
            trace = {f: [B.Obj(d["track_id"], d["cls"], tuple(d["box"])) for d in ds] for f, ds in raw.items()}
            runs.append(("4_package", got, trace))
        for level, got, trace in runs:
            m = B.match_events(ref, got, tol_s=tol_s, radius=radius)
            levels[level].append((m, B.attribute(clip, m, ref, got, trace, rules, tol_s=tol_s, radius=radius,
                                                 min_h=min_h, zone=zone)))
        print(json.dumps({"clip": clip.name, **{k: len(v[-1][0].false_alarms) for k, v in levels.items() if v}}),
              flush=True)
    report: dict[str, Any] = {
        "set": set_name, "reference_kind": "rule_on_gt", "config_key": config_key(cfg, tracker), "tracker": tracker,
        "step": cfg["step"], "conf": cfg["conf"],
        "detections": None if cache is None else {k: cache.get(k) for k in ("key", "model", "model_sha256", "imgsz",
                                                                           "conf", "iou", "version")},
        "package": pkg_info, "levels": {}, "errors": [],
    }
    for level, about in LEVELS.items():
        if len(levels[level]) != len(clips):
            report["levels"][level] = {"about": about, "run": False}
            continue
        report["levels"][level] = {"about": about, "run": True,
                                   **_level_report(clips, levels[level], rules, tol_s=tol_s, radius=radius)}
        for clip, (_, attr) in zip(clips, levels[level]):
            for x in attr:
                e = x["event"]
                report["errors"].append({"level": level, "clip": clip.name, "kind": x["kind"], "cause": x["cause"],
                                         "rule": e.rule_id, "frame": e.frame, "t": round(e.t, 2), "track": e.track_id,
                                         "anchor": e.anchor})
    return report


def causes_table(report: dict[str, Any]) -> str:
    """Markdown: one row per level, false alarms and misses split by cause."""
    head = "| Level | Cameras | Hours | Reference | False alarms / h | " + " | ".join(
        f"FA: {c}" for c in B.CAUSES) + " | Missed | " + " | ".join(f"miss: {c}" for c in B.MISS_CAUSES) + " |"
    out = [head, "|" + "---|" * (6 + len(B.CAUSES) + len(B.MISS_CAUSES))]
    for level, rep in report["levels"].items():
        if not rep.get("run"):
            continue
        o, c = rep["overall"], rep["causes"]
        out.append(f"| {level} | {o['cameras']} | {o['hours']:.2f} | {o['reference']} | {o.get('fa_per_hour', 0):.1f} | "
                   + " | ".join(str(c["false_alarm"][k]) for k in B.CAUSES)
                   + f" | {o['missed']} ({o.get('miss_rate', 0):.1%}) | "
                   + " | ".join(str(c["missed"][k]) for k in B.MISS_CAUSES) + " |")
    return "\n".join(out)


def summary(reports: list[Path]) -> str:
    """A markdown table of evaluation reports, plus the UA-DETRAC folds together (every camera judged once)."""
    rows = []
    detrac: dict[str, list[B.ClipResult]] = {}  # tracker -> clips of the UA-DETRAC model runs
    for path in reports:
        rep = json.loads(path.read_text(encoding="utf-8"))
        rows.append((f"{path.stem} ({rep.get('tracker', 'iou')})", rep["overall"]))
        if rep["set"].startswith("detrac") and rep["detector"] != "oracle (dataset boxes)" and rep.get("step") == 5:
            detrac.setdefault(rep.get("tracker", "iou"), []).extend(B.ClipResult(**c) for c in rep["clips"])
    for tracker, clips in detrac.items():
        rows.append((f"UA-DETRAC A+B, model ({tracker})", B.summarize(clips)))
    out = ["| Run | Cameras | Hours | Reference events | False alarms / h (95%: Poisson; cameras) | "
           "Missed (95%: Wilson; cameras) |", "|---|---|---|---|---|---|"]
    for name, o in rows:
        fp, fb = o.get("fa_per_hour_ci_poisson", (0, 0)), o.get("fa_per_hour_ci_boot", (0, 0))
        mw, mb = o.get("miss_rate_ci_wilson", (0, 0)), o.get("miss_rate_ci_boot", (0, 0))
        out.append(f"| {name} | {o['cameras']} | {o['hours']:.2f} | {o['reference']} | "
                   f"{o.get('fa_per_hour', 0):.0f} ({fp[0]:.0f}-{fp[1]:.0f}; {fb[0]:.0f}-{fb[1]:.0f}) | "
                   f"{o.get('miss_rate', 0):.1%} ({mw[0]:.1%}-{mw[1]:.1%}; {mb[0]:.1%}-{mb[1]:.1%}) |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare-detrac")
    p.add_argument("--fold", choices=["A", "B"], required=True)
    p.add_argument("--every", type=int, default=10)
    p = sub.add_parser("prepare-warehouse")
    p.add_argument("--every", type=int, default=10)
    p = sub.add_parser("train")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--weights", default=str(ROOT / "weights" / "yolo11n.pt"))
    p.add_argument("--max-hours", type=float, default=6.0)
    p.add_argument("--batch", type=int, default=16,
                   help="images per step; Ultralytics accumulates gradients to 64, so 8 and 16 train alike")
    p = sub.add_parser("detect")
    p.add_argument("--set", required=True, choices=SETS)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th clip starting at i")
    p.add_argument("--device", default="cpu", help="cpu | cuda | tensorrt | openvino[:GPU] (the package's devices)")
    p.add_argument("--tile", type=int, help="also detect on overlapping tiles of this many pixels (small objects)")
    p.add_argument("--tile-overlap", type=float, default=0.2)
    p = sub.add_parser("boxes", help="box recall by class and size on cached detections")
    p.add_argument("--set", required=True, choices=SETS)
    p.add_argument("--dets", type=Path, required=True)
    p.add_argument("--conf", type=float)
    p.add_argument("--out", type=Path)
    p = sub.add_parser("evaluate")
    p.add_argument("--set", required=True, choices=SETS)
    p.add_argument("--dets", type=Path, help="detections from `detect`; without it the dataset boxes (oracle)")
    p.add_argument("--conf", type=float)
    p.add_argument("--step", type=int, help="oracle only: use every step-th frame instead of the configured one")
    p.add_argument("--tracker", choices=["iou", "motion"], default="motion",
                   help="motion: the tracker cameras run (default); iou: the earlier one, for comparison")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("causes")
    p.add_argument("--set", required=True, choices=SETS)
    p.add_argument("--dets", type=Path, help="detections from `detect` (level 3; and the model for --package)")
    p.add_argument("--package", action="store_true", help="level 4: build the app's package and run it on the videos")
    p.add_argument("--tracker", choices=["iou", "motion"], default="motion")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("summary")
    p.add_argument("reports", type=Path, nargs="+")
    a = ap.parse_args()

    if a.cmd == "prepare-detrac":
        prepare_detrac(a.fold, a.every)
    elif a.cmd == "prepare-warehouse":
        prepare_warehouse(a.every)
    elif a.cmd == "train":
        from cognitix.ml.train import train_yolo

        def progress(p: dict[str, Any]) -> None:
            print(json.dumps(p), flush=True)

        result = train_yolo(a.data, a.run, imgsz=a.imgsz, base_weights=a.weights, max_hours=a.max_hours,
                            batch=a.batch, progress=progress)
        (a.run / "result.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result))
    elif a.cmd == "boxes":
        rep = boxes(a.set, a.dets, a.conf)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps(rep["classes"], indent=1))
    elif a.cmd == "detect":
        classes = detector_classes(a.set, a.model)
        i, n = (int(v) for v in a.shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit("--shard must be i/n with 0 <= i < n")
        detect(a.set, a.model, classes, a.imgsz, a.out, (i, n), a.device,
               {"tile": a.tile, "overlap": a.tile_overlap} if a.tile else None)
    elif a.cmd == "evaluate":
        report = evaluate(a.set, a.dets, conf=a.conf, step=a.step, tracker=a.tracker)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1, default=list))
        print(json.dumps({"overall": report["overall"], "rules": report["rules"]}, indent=1, default=list))
    elif a.cmd == "causes":
        report = causes(a.set, a.dets, package=a.package, tracker=a.tracker)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1, default=list))
        print(causes_table(report))
    elif a.cmd == "summary":
        print(summary(a.reports))


if __name__ == "__main__":
    main()

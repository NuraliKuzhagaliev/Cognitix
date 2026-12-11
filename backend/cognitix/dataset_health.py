"""Dataset health check, run on an exported dataset version before training: class balance, empty frames, tiny
boxes, duplicate and near-duplicate images (and the ones shared between train and validation), and the
augmentations each trainer applies. Findings are codes with numbers; the UI words them.

A dataset version never changes after export, so the result is cached next to it (health.json).
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

HEALTH_VERSION = 3
TINY_PX = 12  # a box shorter than this after the resize to the model input is hard to find (as in tiling.py)
DEFAULT_IMGSZ = {"detection": 640, "segmentation": 512, "classification": 224}
SMALL_TRAIN = 50
SMALL_VAL = 10
RARE_CLASS = 15  # examples of a class, train + val
IMBALANCE = 10.0  # most / least frequent class
MOSTLY_EMPTY = 0.7
TINY_SHARE = 0.2
# dHash (64 bits) distance at or below which two images count as near-duplicates; chosen by measurement on the
# project datasets (see README): resaved copies and video frames a moment apart, not two shots of a similar scene.
NEAR_DUP_BITS = 4
LEAK_SHARE = 0.1  # validation images with a near-duplicate in training


# ---------- reading the dataset ----------


def _manifest(ds_dir: Path) -> dict[str, Any]:
    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json is not an object")
    return manifest


def _items(ds_dir: Path, task: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Classes and one record per image: path, split, class indices of its objects, box sizes in pixels."""
    classes: list[str] = list(_manifest(ds_dir).get("classes") or [])
    items: list[dict[str, Any]] = []
    if task == "classification":
        with (ds_dir / "labels.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                items.append({"path": row["path"], "split": row["split"], "classes": [int(row["class_index"])],
                              "w": 0, "h": 0, "boxes": []})
        return classes, items
    coco = json.loads((ds_dir / "annotations.coco.json").read_text(encoding="utf-8"))
    by_id: dict[int, dict[str, Any]] = {}
    for im in coco["images"]:
        name = str(im["file_name"])
        split = "val" if name.startswith("images/val/") else "train"
        by_id[im["id"]] = {"path": name, "split": split, "classes": [], "w": int(im.get("width") or 0),
                           "h": int(im.get("height") or 0), "boxes": []}
    for a in coco["annotations"]:
        it = by_id.get(a["image_id"])
        if it is None:
            continue
        it["classes"].append(int(a["category_id"]))
        x, y, w, h = a["bbox"]
        it["boxes"].append((float(w), float(h)))
    items = list(by_id.values())
    return classes, items


# ---------- duplicates ----------


def dhash_gray(gray: np.ndarray) -> int:
    """64-bit difference hash: the sign of horizontal gradients on a 9x8 grey thumbnail. Robust to resizing and
    re-encoding."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def dhash_variants(gray: np.ndarray) -> list[int]:
    """dHash of the image and of its 7 mirrored / rotated versions (the 8 symmetries of a rectangle), the original
    first. Dataset exports (Roboflow and others) often add flipped or rotated copies of a photo; a copy made that
    way has the plain hash of one of these variants."""
    out = []
    for k in range(4):
        r = np.rot90(gray, k)
        out += [dhash_gray(np.ascontiguousarray(r)), dhash_gray(np.ascontiguousarray(r[:, ::-1]))]
    return out


def _read_gray(path: Path, crop: Callable[[np.ndarray], np.ndarray] | None) -> np.ndarray | None:
    """The image in grey (JPEG decoded at 1/8 size, cheap), or `crop(image)` when only a part of it is what the
    dataset keeps (a classification project's region)."""
    if crop is not None:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return None
        part = crop(img)
        return cv2.cvtColor(part, cv2.COLOR_BGR2GRAY) if part.size else None
    gray = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if gray is None:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return gray


def dhash(path: Path, crop: Callable[[np.ndarray], np.ndarray] | None = None) -> int | None:
    """dHash of an image file, or of `crop(image)`."""
    gray = _read_gray(path, crop)
    return None if gray is None else dhash_gray(gray)


def dhash_all(path: Path, crop: Callable[[np.ndarray], np.ndarray] | None = None) -> list[int] | None:
    """dHash of an image file and of its mirrored / rotated versions (dhash_variants)."""
    gray = _read_gray(path, crop)
    return None if gray is None else dhash_variants(gray)


def scan(hashes: list[int], max_bits: int = NEAR_DUP_BITS, val: list[bool] | None = None,
         components: bool = False, variants: list[list[int]] | None = None) -> dict[str, Any]:
    """Near-duplicates (hashes within `max_bits` bits) without listing the pairs, whose number grows with the square
    of the images (a fixed camera's frames are nearly all alike): one vectorised row at a time.

    Returns the pair count, which images have a near-duplicate, with `val` (True = validation image) the validation
    images that have one in training and up to 5 example index pairs, and with `components` a component label per
    image (the smallest index of its connected group; transitive: a chain of small changes is one group).

    With `variants` (per image, the hashes of its mirrored / rotated versions, dhash_variants) a mirrored or rotated
    copy counts as a copy too."""
    h = np.array(hashes, dtype=np.uint64)
    alt = np.array(variants, dtype=np.uint64) if variants is not None else None
    n = len(h)
    is_val = np.array(val, dtype=bool) if val is not None else None
    has_dup = np.zeros(n, dtype=bool)
    leak = np.zeros(n, dtype=bool)
    comp = np.arange(n)
    pairs = 0
    examples: list[tuple[int, int]] = []
    for i in range(n - 1):
        if alt is None:
            dist = np.bitwise_count(h[i + 1:] ^ h[i])
        else:  # the nearest of image i's 8 versions to each later image as it is
            dist = np.bitwise_count(h[i + 1:, None] ^ alt[i][None, :]).min(axis=1)
        nb = np.nonzero(dist <= max_bits)[0] + i + 1
        if not len(nb):
            continue
        pairs += len(nb)
        has_dup[i] = True
        has_dup[nb] = True
        if is_val is not None:
            cross = nb[is_val[nb] != is_val[i]]
            if len(cross):
                if is_val[i]:
                    leak[i] = True
                else:
                    leak[cross] = True
                if len(examples) < 5:
                    examples.append((i, int(cross[0])))
        if components:
            labels = np.unique(np.append(comp[nb], comp[i]))
            if len(labels) > 1:
                comp[np.isin(comp, labels)] = labels[0]
    counts = Counter(hashes)
    return {"pairs": int(pairs), "exact_pairs": sum(c * (c - 1) // 2 for c in counts.values()),
            "has_dup": has_dup, "leak": leak, "examples": examples, "components": comp if components else None}


def duplicate_groups(paths: dict[str, Path], max_bits: int = NEAR_DUP_BITS,
                     crop: Callable[[np.ndarray], np.ndarray] | None = None) -> dict[str, str]:
    """Near-duplicate groups as {key: group key} (the group key is one of its members); images without a
    near-duplicate, and unreadable ones, are left out. `crop`: hash only that part of each image."""
    variants, kept = [], []
    for k, path in paths.items():
        hv = dhash_all(path, crop)
        if hv is not None:
            variants.append(hv)
            kept.append(k)
    comp = scan([v[0] for v in variants], max_bits, components=True, variants=variants)["components"]
    sizes = Counter(comp.tolist())
    return {kept[i]: kept[int(c)] for i, c in enumerate(comp) if sizes[int(c)] > 1}


def _duplicates(ds_dir: Path, items: list[dict[str, Any]]) -> dict[str, Any]:
    variants: list[list[int]] = []
    kept: list[dict[str, Any]] = []
    unreadable = 0
    for it in items:
        hv = dhash_all(ds_dir / it["path"])
        if hv is None:
            unreadable += 1
            continue
        variants.append(hv)
        kept.append(it)
    found = scan([v[0] for v in variants], val=[it["split"] == "val" for it in kept], variants=variants)
    return {"images": len(kept), "unreadable": unreadable, "pairs": found["pairs"],
            "exact_pairs": found["exact_pairs"], "images_with_duplicate": int(found["has_dup"].sum()),
            "val_with_train_duplicate": int(found["leak"].sum()),
            "val_images": sum(1 for it in kept if it["split"] == "val"),
            "leak_examples": [[kept[i]["path"], kept[j]["path"]] for i, j in found["examples"]],
            "max_bits": NEAR_DUP_BITS}


# ---------- augmentations ----------


def augmentations(task: str) -> list[dict[str, Any]]:
    """What the trainer does to the training images (never to validation), with the values the code uses."""
    if task == "classification":  # ml/classify.py
        return [{"name": "random_resized_crop", "value": "scale 0.75–1.0, ratio 0.9–1.1"},
                {"name": "flip_lr", "value": "0.5"},
                {"name": "color_jitter", "value": "brightness 0.3, contrast 0.3, saturation 0.2, hue 0.02"}]
    if task == "segmentation":  # ml/segment.py _augment
        return [{"name": "scale", "value": "0.75–1.25"}, {"name": "crop", "value": "p 0.5, ≥ 70%"},
                {"name": "flip_lr", "value": "0.5"}, {"name": "brightness_contrast", "value": "×0.75–1.25, ±25"}]
    try:  # Ultralytics' defaults, which ml/train.py does not override
        from ultralytics.cfg import DEFAULT_CFG_DICT as d
    except ImportError:
        return [{"name": "ultralytics_defaults", "value": "—"}]
    out = [{"name": "mosaic", "value": str(d["mosaic"])}, {"name": "close_mosaic", "value": str(d["close_mosaic"])},
           {"name": "hsv", "value": f"h {d['hsv_h']}, s {d['hsv_s']}, v {d['hsv_v']}"},
           {"name": "translate", "value": str(d["translate"])}, {"name": "scale", "value": str(d["scale"])},
           {"name": "flip_lr", "value": str(d["fliplr"])}]
    out += [{"name": k, "value": str(d[k])} for k in ("degrees", "mixup", "copy_paste", "flipud") if d.get(k)]
    return out


# ---------- the check ----------


def _finding(level: str, code: str, **params: Any) -> dict[str, Any]:
    return {"level": level, "code": code, "params": params}


def check(ds_dir: Path, task: str, media: str = "images", imgsz: int | None = None,
          use_cache: bool = True) -> dict[str, Any]:
    """`media`: "images" (a photo set: copies across train and val are a leak) or "video" (a fixed camera repeats
    itself: similar frames in both splits are expected, the split is by time)."""
    ds_dir = Path(ds_dir)
    cache = ds_dir / "health.json"
    if use_cache and cache.is_file():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if (isinstance(cached, dict) and cached.get("health_version") == HEALTH_VERSION
                    and cached.get("task") == task and cached.get("media") == media
                    and cached.get("imgsz") == (imgsz or DEFAULT_IMGSZ.get(task, 640))):
                return cached
        except (OSError, ValueError):
            pass
    imgsz = imgsz or DEFAULT_IMGSZ.get(task, 640)
    classes, items = _items(ds_dir, task)
    findings: list[dict[str, Any]] = []
    n_train = sum(1 for it in items if it["split"] == "train")
    n_val = len(items) - n_train

    if n_train < SMALL_TRAIN:
        findings.append(_finding("warn", "small_train", n=n_train, min=SMALL_TRAIN))
    if n_val < SMALL_VAL:
        findings.append(_finding("warn", "small_val", n=n_val, min=SMALL_VAL))

    # Balance: objects per class (images per class for classification).
    per_class = {c: {"train": 0, "val": 0} for c in classes}
    for it in items:
        for k in it["classes"]:
            if 0 <= k < len(classes):
                per_class[classes[k]][it["split"]] += 1
    totals = {c: v["train"] + v["val"] for c, v in per_class.items()}
    rare = sorted(c for c, n in totals.items() if n < RARE_CLASS)
    if rare:
        findings.append(_finding("warn", "rare_class", classes=rare, min=RARE_CLASS,
                                 counts={c: totals[c] for c in rare}))
    present = {c: n for c, n in totals.items() if n > 0}
    if len(present) >= 2:
        hi, lo = max(present, key=present.__getitem__), min(present, key=present.__getitem__)
        ratio = present[hi] / present[lo]
        if ratio > IMBALANCE:
            findings.append(_finding("warn", "imbalance", most=hi, least=lo, ratio=round(ratio, 1)))
    no_val = sorted(c for c, v in per_class.items() if v["train"] > 0 and v["val"] == 0)
    if no_val:
        findings.append(_finding("warn", "class_missing_val", classes=no_val))

    tiny_share = None
    if task != "classification":
        empty = sum(1 for it in items if not it["classes"])
        share = empty / len(items) if items else 0.0
        if items and empty == 0 and len(items) >= 20:
            findings.append(_finding("warn", "no_empty"))
        elif share > MOSTLY_EMPTY:
            findings.append(_finding("warn", "mostly_empty", share=round(share, 3)))
        shorts = [min(w, h) * imgsz / max(it["w"], it["h"]) for it in items if it["w"] and it["h"]
                  for w, h in it["boxes"]]
        if shorts:
            tiny_share = sum(1 for s in shorts if s < TINY_PX) / len(shorts)
            if tiny_share >= TINY_SHARE:
                findings.append(_finding("warn", "tiny_boxes", share=round(tiny_share, 3), px=TINY_PX, imgsz=imgsz,
                                         tiling=task == "detection"))
    else:
        empty = 0

    dups = _duplicates(ds_dir, items)
    if dups["unreadable"]:
        findings.append(_finding("warn", "unreadable", n=dups["unreadable"]))
    leaks = dups["val_with_train_duplicate"]
    if leaks and media == "video":
        findings.append(_finding("info", "val_similar_video", n=leaks, val=dups["val_images"]))
    elif dups["val_images"] and leaks / dups["val_images"] >= LEAK_SHARE:
        findings.append(_finding("warn", "val_leak", n=leaks, val=dups["val_images"]))
    elif leaks:
        findings.append(_finding("info", "val_leak_few", n=leaks, val=dups["val_images"]))
    if dups["pairs"]:
        findings.append(_finding("info", "duplicates", images=dups["images_with_duplicate"], pairs=dups["pairs"],
                                 exact=dups["exact_pairs"]))

    result = {
        "health_version": HEALTH_VERSION, "task": task, "media": media, "imgsz": imgsz,
        "summary": {"train": n_train, "val": n_val, "classes": per_class, "empty_images": empty,
                    "tiny_share": None if tiny_share is None else round(tiny_share, 3), "tiny_px": TINY_PX,
                    "duplicates": dups,
                    # How the export handled copies of one photo: "kept_together", "could_not_separate", or None
                    # (a video project, or a version built before copies were grouped).
                    "near_duplicates": _manifest(ds_dir).get("near_duplicates")},
        "findings": findings, "ok": not any(f["level"] == "warn" for f in findings),
        "augmentations": augmentations(task),
    }
    try:  # write then rename: a reader never sees half a file
        tmp = cache.with_name(f"health.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(result), encoding="utf-8")
        os.replace(tmp, cache)
    except OSError:
        pass
    return result

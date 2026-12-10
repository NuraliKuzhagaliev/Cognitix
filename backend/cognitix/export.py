"""Dataset versions: YOLO layout for training + COCO JSON + provenance manifest, zipped for download."""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from . import masks

DATASET_STATES = {"accepted", "corrected", "added"}


def split_by_time(frames: list[dict], val_ratio: float = 0.2, cuts: list[float] | None = None) -> dict[str, str]:
    """Neighbouring frames must never land in both train and val (that inflates the validation score).
    With cut points (a video glued from several clips) val starts at the latest cut that still leaves at least
    `val_ratio` of the frames for validation, so whole clips go to val. Without cuts: the last time block."""
    ordered = sorted(frames, key=lambda f: f["t"])
    for c in sorted(cuts or [], reverse=True):
        val = [f for f in ordered if f["t"] >= c]
        if len(val) >= max(1, round(len(ordered) * val_ratio)) and len(val) < len(ordered):
            ids = {f["id"] for f in val}
            return {f["id"]: ("val" if f["id"] in ids else "train") for f in ordered}
    n_val = max(1, round(len(ordered) * val_ratio)) if len(ordered) >= 2 else 0
    val_ids = {f["id"] for f in ordered[len(ordered) - n_val:]} if n_val else set()
    return {f["id"]: ("val" if f["id"] in val_ids else "train") for f in ordered}


def split_project_and_device_frames(frames: list[dict], cuts: list[float] | None = None) -> dict[str, str]:
    """split_by_time on the project's own frames; frames sent back by devices (origin_json set) always go to train.
    Validation stays the same block of the project's video from one dataset version to the next, so model versions
    trained before and after device frames came in are scored on the same frames."""
    own = [f for f in frames if not f.get("origin_json")]
    split = split_by_time(own, cuts=cuts)
    split.update({f["id"]: "train" for f in frames if f.get("origin_json")})
    return split


def keep_groups_together(split: dict[str, str], frames: list[dict], groups: dict[str, str] | None,
                         classes_of: dict[str, set[str]] | None = None) -> tuple[dict[str, str], str | None]:
    """Copies of one photo (near-duplicates, see dataset_health) must not sit in both train and val: a model is then
    scored on pictures it trained on. Each group goes whole to the split of its earliest member; if that shrinks
    validation, whole groups from the end of training move to it until it is back to its size (never more than
    twice it, and training keeps at least one image).

    classes_of (frame id -> classes on it) guards the classes: a class that had validation images must keep some.
    A fixed camera's empty parking spot looks the same every day, so one class can be one big group; such a group
    is left split by time (its copies stay on both sides) rather than taking the class out of validation.

    Returns the split and what happened: None (no groups), "kept_together", or "could_not_separate" (some group
    stayed on both sides: it would have emptied a split or taken a class out of validation)."""
    if not groups:
        return split, None
    when = {f["id"]: f["t"] for f in frames}
    # Frames sent back by devices stay in training (split_project_and_device_frames): each is a group of its own.
    device = {f["id"] for f in frames if f.get("origin_json")}
    members: dict[str, list[str]] = {}
    for fid in sorted(split, key=lambda f: when.get(f, 0.0)):
        members.setdefault(fid if fid in device else groups.get(fid, fid), []).append(fid)
    loose: set[str] = set()  # groups left split by time
    for _ in range(len(members) + 1):
        out = _group_split(split, members, loose, when, classes_of or {}, device)
        lost = _classes_in_val(split, classes_of) - _classes_in_val(out, classes_of)
        straddling = {g for g, ms in members.items() if g not in loose and len({split[f] for f in ms}) > 1}
        culprits = {g for g in straddling if any(classes_of.get(f, set()) & lost for f in members[g])} if lost else set()
        if not culprits:
            break
        loose |= culprits
    want = sum(1 for part in split.values() if part == "val")
    have = sum(1 for part in out.values() if part == "val")
    if want and (have == 0 or have == len(out)):
        return split, "could_not_separate"
    return out, "could_not_separate" if loose else "kept_together"


def _classes_in_val(split: dict[str, str], classes_of: dict[str, set[str]] | None) -> set[str]:
    if classes_of is None:
        return set()
    return {c for fid, part in split.items() if part == "val" for c in classes_of.get(fid, ())}


def _group_split(split: dict[str, str], members: dict[str, list[str]], loose: set[str],
                 when: dict[str, float], classes_of: dict[str, set[str]],
                 train_only: frozenset[str] | set[str] = frozenset()) -> dict[str, str]:
    """Whole groups to the split of their earliest member (loose groups keep the time split), then validation
    refilled from the latest whole training groups; a group holding the last training images of a class stays."""
    out = {fid: split[fid] if g in loose else split[ms[0]] for g, ms in members.items() for fid in ms}
    want = sum(1 for part in split.values() if part == "val")
    have = sum(1 for part in out.values() if part == "val")
    n_train = len(out) - have
    in_train = Counter(c for fid, part in out.items() if part == "train" for c in classes_of.get(fid, ()))
    latest_first = sorted((ms for g, ms in members.items() if g not in loose and out[ms[0]] == "train"
                           and not train_only.intersection(ms)),
                          key=lambda ms: when.get(ms[0], 0.0), reverse=True)
    for ms in latest_first:
        if have >= want:
            break
        if have + len(ms) > max(2 * want, want + 1) or n_train - len(ms) < 1:
            continue
        moved = Counter(c for fid in ms for c in classes_of.get(fid, ()))
        if any(in_train[c] <= n for c, n in moved.items()):
            continue
        for fid in ms:
            out[fid] = "val"
        have += len(ms)
        n_train -= len(ms)
        in_train -= moved
    return out


def polygon_area(rings: list[list[float]], width: int, height: int) -> float:
    """Pixel area of a mask's rings normalised to 0..1 (shoelace formula). Holes have the opposite orientation
    (see masks.py), so the signed sum subtracts them."""
    total = 0.0
    for r in rings:
        xs, ys = [v * width for v in r[0::2]], [v * height for v in r[1::2]]
        n = len(xs)
        total += 0.5 * sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))
    return abs(total)


def yolo_line(cls_index: int, box: list[float]) -> str:
    x1, y1, x2, y2 = (min(1.0, max(0.0, v)) for v in box)
    return f"{cls_index} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def build_dataset(
    out_dir: Path,
    *,
    version: int,
    project: dict,
    classes: list[str],
    frames: list[dict],
    objects_by_frame: dict[str, list[dict]],
    cuts: list[float] | None = None,
    task: str = "detection",
    groups: dict[str, str] | None = None,
) -> dict:
    """frames: verified frames only (dict with id, frame_no, t, path, width, height). task "segmentation" marks the
    version for U-Net training, which reads images/<split> with the class-index PNGs in masks/<split>."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    classes_of = {f["id"]: {o["cls"] for o in objects_by_frame.get(f["id"], [])
                            if o["state"] in DATASET_STATES and o["cls"] in classes} for f in frames}
    split, near_dups = keep_groups_together(split_project_and_device_frames(frames, cuts), frames, groups, classes_of)
    cls_index = {c: i for i, c in enumerate(classes)}
    coco = {"images": [], "annotations": [], "categories": [{"id": i, "name": c} for i, c in enumerate(classes)]}
    provenance = []
    counts = {"task": task, "train": 0, "val": 0, "boxes": 0, "masks": 0, "masks_rle": 0, "mask_images": 0, "empty_frames": 0,
              "corrected": 0, "added": 0, "rejected": 0}
    ann_id = 1
    semantic: list[tuple[Path, int, int, list[tuple[int, list]]] | None] = []  # per image, None = not fully masked
    for img_id, fr in enumerate(sorted(frames, key=lambda f: f["t"]), start=1):
        part = split[fr["id"]]
        counts[part] += 1
        name = f"f{fr['frame_no']:06d}.jpg"
        (out_dir / "images" / part).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / part).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fr["path"], out_dir / "images" / part / name)
        coco["images"].append(
            {"id": img_id, "file_name": f"images/{part}/{name}", "width": fr["width"], "height": fr["height"],
             "frame_no": fr["frame_no"], "t": fr["t"]}
        )
        lines = []
        w, h = fr["width"], fr["height"]
        painted: list[tuple[int, list]] | None = []
        for ob in objects_by_frame.get(fr["id"], []):
            if ob["state"] == "rejected":
                counts["rejected"] += 1
            provenance.append(
                {"object_id": ob["id"], "frame_no": fr["frame_no"], "t": fr["t"], "class": ob["cls"],
                 "state": ob["state"], "source": ob["source"], "box": ob["box"],
                 "original_box": ob.get("original_box"), "confidence": ob.get("confidence"),
                 "provenance": ob.get("provenance")}
            )
            if ob["state"] not in DATASET_STATES or ob["cls"] not in cls_index:
                continue
            counts["boxes"] += 1
            counts["corrected"] += ob["state"] == "corrected"
            counts["added"] += ob["state"] == "added"
            lines.append(yolo_line(cls_index[ob["cls"]], ob["box"]))
            x1, y1, x2, y2 = ob["box"]
            ann = {"id": ann_id, "image_id": img_id, "category_id": cls_index[ob["cls"]],
                   "bbox": [x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h], "area": (x2 - x1) * w * (y2 - y1) * h,
                   "iscrowd": 0}
            if ob.get("mask"):  # area is the mask's, as COCO evaluation expects
                if masks.has_holes(ob["mask"]):  # COCO polygons cannot cut a hole: uncompressed RLE instead
                    ann["segmentation"] = masks.rle_encode(masks.rasterize(ob["mask"], h, w))
                    counts["masks_rle"] += 1
                else:  # polygons in pixels
                    ann["segmentation"] = [[round(v * (w if i % 2 == 0 else h), 2) for i, v in enumerate(ring)]
                                           for ring in ob["mask"]]
                ann["area"] = round(polygon_area(ob["mask"], w, h), 2)
                counts["masks"] += 1
                if painted is not None:
                    painted.append((cls_index[ob["cls"]] + 1, ob["mask"]))
            else:
                painted = None  # a box without a mask: its pixels would be labelled background in the PNG
            coco["annotations"].append(ann)
            ann_id += 1
        semantic.append((Path("masks") / part / name.replace(".jpg", ".png"), w, h, painted)
                        if painted is not None else None)
        if not lines:
            counts["empty_frames"] += 1
        (out_dir / "labels" / part / name.replace(".jpg", ".txt")).write_text("\n".join(lines), encoding="utf-8")

    if counts["masks"]:
        per_split = _write_semantic_masks(out_dir, semantic)
        counts["mask_images"] = sum(per_split.values())
        counts["mask_images_train"], counts["mask_images_val"] = per_split.get("train", 0), per_split.get("val", 0)
    if not all(re.fullmatch(r"[a-z0-9_]{1,40}", c, re.ASCII) for c in classes):
        raise ValueError("unsafe class name")
    # JSON is valid YAML: a class name cannot inject extra YAML keys.
    (out_dir / "data.yaml").write_text(
        f"path: {json.dumps(out_dir.resolve().as_posix())}\ntrain: images/train\nval: images/val\n"
        f"names: {json.dumps(classes)}\n",
        encoding="utf-8",
    )
    (out_dir / "annotations.coco.json").write_text(json.dumps(coco, ensure_ascii=False, indent=1), encoding="utf-8")
    manifest = {
        "dataset_version": version,
        "task": task,
        "project": {"id": project["id"], "name": project["name"], "prompt": project["prompt"]},
        "classes": classes,
        "split": f"by clip boundaries {cuts} (val = whole clips at the end)" if cuts else "contiguous time block (last 20% -> val)",
        "near_duplicates": near_dups,
        "counts": counts,
        "masks": "masks/<split>/<image>.png: one byte per pixel, 0 = background, k = class k-1 of `classes`; only "
                 "for images where every box has a mask (an image with a box but no mask gets no PNG)"
        if counts["masks"] else None,
        "objects": provenance,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return counts


def _write_semantic_masks(out_dir: Path, semantic: list) -> dict[str, int]:
    """Class-index PNGs for segmentation training (U-Net), counted per split. Larger objects first, so a smaller one
    on top stays visible where they overlap. A reviewed frame without objects gets an all-background PNG: it teaches
    the model what a clean floor looks like."""
    import cv2
    import numpy as np

    written: dict[str, int] = {}
    for item in semantic:
        if item is None:
            continue
        rel, w, h, painted = item
        img = np.zeros((h, w), np.uint8)
        for value, rings in sorted(painted, key=lambda x: -polygon_area(x[1], w, h)):
            img[masks.rasterize(rings, h, w)] = value
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / rel), img)
        written[rel.parts[1]] = written.get(rel.parts[1], 0) + 1
    return written


CROP_MAX_SIDE = 640  # classification crops are stored no larger than this; the model reads them at 224 px


def _frame_object(kept: list[dict]) -> dict:
    """A classified photo's label: the latest human decision wins."""
    return max(kept, key=lambda o: o.get("updated_at") or 0)


def _frame_class(objs: list[dict], cls_index: dict[str, int]) -> str:
    return _frame_object([o for o in objs if o["state"] in DATASET_STATES and o["cls"] in cls_index])["cls"]


def build_classification_dataset(
    out_dir: Path,
    *,
    version: int,
    project: dict,
    classes: list[str],
    frames: list[dict],
    objects_by_frame: dict[str, list[dict]],
    region: list[float],
    cuts: list[float] | None = None,
    polygon: list[list[float]] | None = None,
    groups: dict[str, str] | None = None,
) -> dict:
    """One class per reviewed frame: crops of `region` (outside the zone `polygon` greyed, as at runtime) in
    images/<split>/<class>/, labels.csv (path, class index),
    manifest with provenance. Split as for detection (whole clips / time blocks, never neighbours in both)."""
    import cv2

    from .ml.runtime import zone_crop

    if out_dir.exists():
        shutil.rmtree(out_dir)
    if not all(re.fullmatch(r"[a-z0-9_]{1,40}", c, re.ASCII) for c in classes):
        raise ValueError("unsafe class name")
    cls_index = {c: i for i, c in enumerate(classes)}
    # Split only the frames that have a class, so unlabeled frames at the end cannot empty the validation block.
    labeled = [f for f in frames if any(o["state"] in DATASET_STATES and o["cls"] in cls_index
                                        for o in objects_by_frame.get(f["id"], []))]
    classes_of = {f["id"]: {_frame_class(objects_by_frame[f["id"]], cls_index)} for f in labeled}
    split, near_dups = keep_groups_together(split_project_and_device_frames(labeled, cuts), labeled, groups,
                                            classes_of)
    counts: dict = {"train": 0, "val": 0, "images": 0, "unlabeled": 0, "corrected": 0, "added": 0, "rejected": 0,
                    "per_class": {c: {"train": 0, "val": 0} for c in classes}}
    rows, provenance = ["path,class_index,class,split,frame_no,t"], []
    for fr in sorted(frames, key=lambda f: f["t"]):
        objs = objects_by_frame.get(fr["id"], [])
        for ob in objs:
            counts["rejected"] += ob["state"] == "rejected"
            provenance.append({"object_id": ob["id"], "frame_no": fr["frame_no"], "t": fr["t"], "class": ob["cls"],
                               "state": ob["state"], "source": ob["source"], "confidence": ob.get("confidence"),
                               "provenance": ob.get("provenance")})
        kept = [o for o in objs if o["state"] in DATASET_STATES and o["cls"] in cls_index]
        if not kept:
            counts["unlabeled"] += 1
            continue
        ob = _frame_object(kept)
        img = cv2.imread(str(fr["path"]), cv2.IMREAD_COLOR)
        if img is None:
            counts["unlabeled"] += 1
            continue
        crop = zone_crop(img, region, polygon)
        ch, cw = crop.shape[:2]
        scale = min(1.0, CROP_MAX_SIDE / max(ch, cw))
        if scale < 1.0:
            crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_AREA)
        part = split[fr["id"]]
        rel = f"images/{part}/{ob['cls']}/f{fr['frame_no']:06d}.jpg"
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(f"{rel},{cls_index[ob['cls']]},{ob['cls']},{part},{fr['frame_no']},{fr['t']}")
        counts[part] += 1
        counts["images"] += 1
        counts["per_class"][ob["cls"]][part] += 1
        counts["corrected"] += ob["state"] == "corrected"
        counts["added"] += ob["state"] == "added"
    (out_dir / "labels.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    manifest = {
        "dataset_version": version,
        "task": "classification",
        "project": {"id": project["id"], "name": project["name"], "prompt": project["prompt"]},
        "classes": classes,
        "region": region,
        "polygon": polygon,
        "split": f"by clip boundaries {cuts} (val = whole clips at the end)" if cuts else "contiguous time block (last 20% -> val)",
        "near_duplicates": near_dups,
        "counts": counts,
        "labels": provenance,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return counts


def zip_dir(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src.rglob("*")):
            if not p.is_file():
                continue
            name = p.relative_to(src).as_posix()
            if name == "data.yaml":
                # The local copy keeps an absolute path for training here; the archive must be portable.
                lines = p.read_text(encoding="utf-8").splitlines()
                portable = ["# set `path` to the folder where this archive is unpacked", "path: ."]
                zf.writestr(name, "\n".join(portable + [ln for ln in lines if not ln.startswith("path:")]) + "\n")
            else:
                zf.write(p, name)
    return dst

"""Dataset versions: YOLO layout for training + COCO JSON + provenance manifest, zipped for download."""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path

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
) -> dict:
    """frames: verified frames only (dict with id, frame_no, t, path, width, height)."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    split = split_by_time(frames, cuts=cuts)
    cls_index = {c: i for i, c in enumerate(classes)}
    coco = {"images": [], "annotations": [], "categories": [{"id": i, "name": c} for i, c in enumerate(classes)]}
    provenance = []
    counts = {"train": 0, "val": 0, "boxes": 0, "empty_frames": 0, "corrected": 0, "added": 0, "rejected": 0}
    ann_id = 1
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
            w, h = fr["width"], fr["height"]
            coco["annotations"].append(
                {"id": ann_id, "image_id": img_id, "category_id": cls_index[ob["cls"]],
                 "bbox": [x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h], "area": (x2 - x1) * w * (y2 - y1) * h,
                 "iscrowd": 0}
            )
            ann_id += 1
        if not lines:
            counts["empty_frames"] += 1
        (out_dir / "labels" / part / name.replace(".jpg", ".txt")).write_text("\n".join(lines), encoding="utf-8")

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
        "project": {"id": project["id"], "name": project["name"], "prompt": project["prompt"]},
        "classes": classes,
        "split": f"by clip boundaries {cuts} (val = whole clips at the end)" if cuts else "contiguous time block (last 20% -> val)",
        "counts": counts,
        "objects": provenance,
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

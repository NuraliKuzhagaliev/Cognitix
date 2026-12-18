"""Convert a YOLO-format split (images/<split>, labels/<split>) into a COCO detection file for DETR-family trainers.

Category ids are the YOLO class indices themselves (0-based, no remapping), which is what DEIMv2 expects with
`remap_mscoco_category: False`. Images without a label file, or with an empty one, are kept as background images.

    python scripts/yolo_to_coco.py --data data/bench/warehouse_v2 --split train --out instances_train.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def convert(data: Path, split: str, names: list[str]) -> dict:
    """COCO dict for one split; boxes are clipped to the image and degenerate ones (under 1 px) dropped."""
    images, annotations = [], []
    files = sorted(p for p in (data / "images" / split).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    for image_id, img in enumerate(files, start=1):
        with Image.open(img) as im:  # reads the header only
            w, h = im.size
        rel = img.relative_to(data / "images" / split).as_posix()
        images.append({"id": image_id, "file_name": rel, "width": w, "height": h})
        label = (data / "labels" / split / rel).with_suffix(".txt")
        if not label.is_file():
            continue
        for line in label.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            cls, cx, cy, bw, bh = int(parts[0]), *(float(v) for v in parts[1:5])
            if not 0 <= cls < len(names):
                raise ValueError(f"{label}: class {cls} outside 0..{len(names) - 1}")
            x0, y0 = max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h)
            x1, y1 = min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": cls,
                                "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                                "area": round((x1 - x0) * (y1 - y0), 2), "iscrowd": 0})
    return {"images": images, "annotations": annotations,
            "categories": [{"id": i, "name": n} for i, n in enumerate(names)]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--names", nargs="+", default=["person", "forklift", "pallet_truck", "humanoid_robot",
                                                   "mobile_robot"])
    a = ap.parse_args()
    coco = convert(a.data, a.split, a.names)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(coco))
    print(f"{a.split}: {len(coco['images'])} images, {len(coco['annotations'])} boxes -> {a.out}")


if __name__ == "__main__":
    main()

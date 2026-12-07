"""Measure masks from boxes: box-prompted SAM models on the CPU against COCO val2017 ground-truth masks.

Random val2017 images (seed 0) with 1-8 objects of at least 32x32 px (COCO "medium" and "large", polygons only, no
crowd). Each model gets the ground-truth boxes of an image in one call, as Cognitix sends a frame's reviewed boxes.
Reported: mask IoU of the raw mask and of the simplified polygons Cognitix stores, and wall time per image.

Data (official): http://images.cocodataset.org/annotations/annotations_trainval2017.zip (CC BY 4.0) unpacked to
<coco>/annotations/instances_val2017.json; the chosen images are fetched from images.cocodataset.org/val2017.

    python scripts/eval_masks.py --coco data/external/coco --images 100 --out data/eval-masks.json
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from cognitix.masks import mask_to_polygons  # noqa: E402


def gt_mask(ann: dict, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for poly in ann["segmentation"]:
        cv2.fillPoly(m, [np.array(poly, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
    return m.astype(bool)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def rasterise(rings: list[list[float]], h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for ring in rings:
        cv2.fillPoly(m, [(np.array(ring, np.float32).reshape(-1, 2) * [w, h]).round().astype(np.int32)], 1)
    return m.astype(bool)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", type=Path, required=True)
    ap.add_argument("--images", type=int, default=100)
    ap.add_argument("--models", default="sam2.1_t.pt,mobile_sam.pt")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    data = json.loads((args.coco / "annotations" / "instances_val2017.json").read_text(encoding="utf-8"))
    imgs = {i["id"]: i for i in data["images"]}
    by_img: dict[int, list[dict]] = {}
    for a in data["annotations"]:
        if a["iscrowd"] or a["area"] < 32 * 32 or not isinstance(a["segmentation"], list):
            continue
        by_img.setdefault(a["image_id"], []).append(a)
    chosen = random.Random(0).sample(sorted(i for i, v in by_img.items() if 1 <= len(v) <= 8), args.images)
    img_dir = args.coco / "val2017"
    img_dir.mkdir(exist_ok=True)
    for iid in chosen:
        path = img_dir / imgs[iid]["file_name"]
        if not path.is_file():
            urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{imgs[iid]['file_name']}", path)

    from ultralytics import SAM

    report: dict = {"images": args.images, "instances": sum(len(by_img[i]) for i in chosen),
                    "cpu": platform.processor(), "models": {}}
    for name in args.models.split(","):
        model = SAM(name)
        raw, stored, medium, large, times = [], [], [], [], []
        model.predict(cv2.imread(str(img_dir / imgs[chosen[0]]["file_name"])), bboxes=[[0, 0, 50, 50]], device="cpu",
                      conf=0.0, verbose=False)  # warm-up: lazy init is not counted
        for iid in chosen:
            info, anns = imgs[iid], by_img[iid]
            img = cv2.imread(str(img_dir / info["file_name"]))
            boxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns]
            start = time.perf_counter()
            res = model.predict(img, bboxes=boxes, device="cpu", conf=0.0, verbose=False)[0]  # one mask per box
            times.append(time.perf_counter() - start)
            masks = res.masks.data.cpu().numpy() > 0.5 if res.masks is not None else []
            assert len(masks) == len(anns), "masks must line up with the boxes"
            for a, m in zip(anns, masks):
                g = gt_mask(a, info["height"], info["width"])
                if m.shape != g.shape:
                    m = cv2.resize(m.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                raw.append(iou(m, g))
                stored.append(iou(rasterise(mask_to_polygons(m), *g.shape), g))
                (medium if a["area"] < 96 * 96 else large).append(raw[-1])
        report["models"][name] = {
            "mean_iou": round(float(np.mean(raw)), 4),
            "mean_iou_stored_polygons": round(float(np.mean(stored)), 4),
            "median_iou": round(float(np.median(raw)), 4),
            "share_iou_ge_0.75": round(float(np.mean(np.array(raw) >= 0.75)), 4),
            "medium_32_96px_iou": round(float(np.mean(medium)), 4) if medium else None,
            "large_96px_plus_iou": round(float(np.mean(large)), 4) if large else None,
            "instances": len(raw),
            "sec_per_image_mean": round(float(np.mean(times)), 3),
            "sec_per_image_p95": round(float(np.percentile(times, 95)), 3),
        }
        print(name, report["models"][name], flush=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

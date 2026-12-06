"""Measure tiling on small objects with real photos: "far camera" 4K frames glued from Construction-PPE images.

Each 3840x2160 frame is a 4x4 grid of real Construction-PPE photos (CC BY 4.0), so people and hard hats become as
small as on a wide camera. Two YOLO11n models are trained the same way (until validation stops improving), one on the
frames, one on tiles + frames; both are measured on the full validation frames as the edge package runs them.

    python scripts/eval_tiling.py --ppe data/external/construction-ppe/construction-ppe --out data/eval-tiling
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from cognitix import tiling  # noqa: E402
from cognitix.ml import train  # noqa: E402

KEEP = {5: "person", 0: "helmet"}  # Construction-PPE class ids -> our classes
CLASSES = ["person", "helmet"]
W, H, GRID = 3840, 2160, 4


def _labels(ppe: Path, split: str, img: Path) -> list[tuple[int, list[float]]]:
    lab = ppe / "labels" / split / f"{img.stem}.txt"
    out = []
    for line in lab.read_text().splitlines() if lab.exists() else []:
        p = line.split()
        if len(p) == 5 and int(p[0]) in KEEP:
            c, x, y, w, h = int(p[0]), *map(float, p[1:])
            out.append((CLASSES.index(KEEP[c]), [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
    return out


def build(ppe: Path, out: Path, n_train: int, n_val: int, seed: int = 0) -> Path:
    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(seed)
    coco = {"images": [], "annotations": [], "categories": [{"id": i, "name": c} for i, c in enumerate(CLASSES)]}
    cw, ch = W // GRID, H // GRID
    aid, iid = 1, 0
    for split, src_split, n in (("train", "train", n_train), ("val", "val", n_val)):
        pool = sorted((ppe / "images" / src_split).glob("*.jpg"))
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for k in range(n):
            frame = np.zeros((H, W, 3), np.uint8)
            lines = []
            iid += 1
            for cell in range(GRID * GRID):
                src = rng.choice(pool)
                img = cv2.imread(str(src))
                if img is None:
                    continue
                ox, oy = (cell % GRID) * cw, (cell // GRID) * ch
                frame[oy:oy + ch, ox:ox + cw] = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
                for c, (x1, y1, x2, y2) in _labels(ppe, src_split, src):
                    bx = [ox + x1 * cw, oy + y1 * ch, ox + x2 * cw, oy + y2 * ch]
                    if bx[2] - bx[0] < 2 or bx[3] - bx[1] < 2:
                        continue
                    lines.append(f"{c} {(bx[0] + bx[2]) / 2 / W:.6f} {(bx[1] + bx[3]) / 2 / H:.6f} "
                                 f"{(bx[2] - bx[0]) / W:.6f} {(bx[3] - bx[1]) / H:.6f}")
                    coco["annotations"].append({"id": aid, "image_id": iid, "category_id": c,
                                                "bbox": [bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1]]})
                    aid += 1
            name = f"f{k:06d}_{split}.jpg"
            cv2.imwrite(str(out / "images" / split / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out / "labels" / split / f"{Path(name).stem}.txt").write_text("\n".join(lines))
            coco["images"].append({"id": iid, "file_name": f"images/{split}/{name}", "width": W, "height": H})
    (out / "annotations.coco.json").write_text(json.dumps(coco))
    (out / "manifest.json").write_text(json.dumps({"classes": CLASSES}))
    (out / "data.yaml").write_text(f"path: {json.dumps(out.resolve().as_posix())}\ntrain: images/train\n"
                                   f"val: images/val\nnames: {json.dumps(CLASSES)}\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=int, default=200)
    ap.add_argument("--val", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--weights", default="data/weights/yolo11n.pt")
    ap.add_argument("--runs", default="frames_only,tiles", help="which models to train, comma-separated")
    ap.add_argument("--reuse", action="store_true", help="keep the frames and tiles built by an earlier call")
    a = ap.parse_args()
    ds = a.out / "frames"
    if not (a.reuse and (ds / "data.yaml").is_file()):
        build(a.ppe, ds, a.train, a.val)
    plan = tiling.plan(ds, 640)
    print("tiling plan:", plan, flush=True)
    assert plan, "the far-camera frames should need tiles"
    tiles = a.out / f"tiles{plan['tile']}"
    if a.reuse and (tiles / "data.yaml").is_file():
        plan["dataset"] = {"images": len(list((tiles / "images").rglob("*.jpg")))}
    else:
        plan["dataset"] = tiling.tile_dataset(ds, tiles, plan["tile"], plan["overlap"])
    res_path = a.out / "results.json"
    results = json.loads(res_path.read_text()) if a.reuse and res_path.is_file() else {}
    results["plan"] = plan
    for name in a.runs.split(","):
        data = {"frames_only": ds, "tiles": tiles}[name]
        r = train.train_yolo(data, a.out / f"run_{name}", epochs=a.epochs, patience=a.patience, base_weights=a.weights)
        if r["epochs"] is None:  # the run had finished before (resumed only for validation): read its log
            r.update(_epochs_from_log(a.out / f"run_{name}" / "train" / "results.csv", a.patience))
        ev = tiling.evaluate_full_frames(Path(r["onnx"]), CLASSES, ds, 640, plan if name == "tiles" else None)
        results[name] = {k: r[k] for k in ("epochs", "best_epoch", "stop_reason", "duration_s", "device", "metrics")}
        results[name]["full_frame_eval"] = ev
        print(name, json.dumps(results[name]), flush=True)
        res_path.write_text(json.dumps(results, indent=1))  # after every run, so a later failure loses nothing
    print(json.dumps(results, indent=1))


def _epochs_from_log(csv: Path, patience: int) -> dict:
    """Epoch count, best epoch (by Ultralytics fitness 0.1*mAP50 + 0.9*mAP50-95) and duration from results.csv."""
    rows = [line.split(",") for line in csv.read_text().splitlines()[1:] if line.strip()]
    fit = [0.1 * float(r[7]) + 0.9 * float(r[8]) for r in rows]
    best = max(range(len(fit)), key=fit.__getitem__) + 1
    return {"epochs": len(rows), "best_epoch": best, "duration_s": float(rows[-1][1]),
            "stop_reason": "converged" if len(rows) - best >= patience else "epochs"}


if __name__ == "__main__":
    main()

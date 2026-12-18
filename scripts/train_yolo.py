"""Train an Ultralytics YOLO detector with the stage V recipe at a chosen input size (scripts/kaggle_job.py runs it).

The same settings as the app's train_yolo (COCO weights, early stop 25, seed 0, deterministic) without the app's
package, so it runs on Kaggle with ultralytics alone; `--device 0,1` trains on Kaggle's two T4s (DDP, the batch is
split between them). `--resume` continues from out/train/weights/last.pt; a run whose out/result.json exists has
finished (Ultralytics marks its last.pt as having nothing to resume) and is not trained again. The best checkpoint is exported to ONNX
(static input, opset 17), as the app does.

`--rfs T`: repeat-factor sampling (LVIS, Gupta et al. 2019) for rare classes: a class in a share f of the training
images gets r = max(1, sqrt(T / f)), an image is repeated by the largest r of its classes (the fraction by a seeded
draw), listed in train_rfs.txt; the validation split is unchanged.

    python scripts/train_yolo.py --data /tmp/cognitix/warehouse_v2 --out /kaggle/working/yolo11s_960 \\
        --model yolo11s.pt --imgsz 960 --device 0,1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

ONNX_OPSET = 17
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def repeat_factors(data: Path, t: float, seed: int = 0) -> tuple[Path, dict[str, object]]:
    """data.yaml copy whose train split is a list with rare-class images repeated (see --rfs); and a summary."""
    import yaml

    cfg = yaml.safe_load((data / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    images = sorted(p for p in (data / "images" / "train").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    classes_of = {}
    for img in images:
        lab = data / "labels" / "train" / (img.stem + ".txt")
        rows = lab.read_text().split("\n") if lab.is_file() else []
        classes_of[img] = {int(r.split()[0]) for r in rows if r.strip()}
    known = set(names) if isinstance(names, dict) else set(range(len(names)))
    for img, cs in classes_of.items():
        if cs - known:
            raise ValueError(f"{img.name}: class ids {sorted(cs - known)} are not in data.yaml names")
    share = Counter(c for cs in classes_of.values() for c in cs)
    r_cls = {c: max(1.0, math.sqrt(t / (n / len(images)))) for c, n in share.items()}
    rng = random.Random(seed)
    listed: list[str] = []
    for img in images:
        r = max((r_cls[c] for c in classes_of[img]), default=1.0)
        k = int(r) + (1 if rng.random() < r - int(r) else 0)
        listed += [str(img.resolve())] * k
    (data / "train_rfs.txt").write_text("\n".join(listed) + "\n")
    out = {**cfg, "path": str(data.resolve()), "train": str((data / "train_rfs.txt").resolve())}
    path = data / "data_rfs.yaml"
    path.write_text(yaml.safe_dump(out, sort_keys=False))
    summary = {"t": t, "images": len(images), "listed": len(listed),
               "repeat_by_class": {names[c]: round(r, 2) for c, r in sorted(r_cls.items())}}
    return path, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="dataset folder with data.yaml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="continue from out/train/weights/last.pt")
    ap.add_argument("--rfs", type=float, help="repeat-factor sampling threshold for rare classes, e.g. 0.3")
    a = ap.parse_args()
    if a.resume and (a.out / "result.json").is_file():
        print(f"{a.out / 'result.json'} exists: the run finished, nothing to resume", flush=True)
        return
    data_yaml, rfs = a.data / "data.yaml", None
    if a.rfs:
        data_yaml, rfs = repeat_factors(a.data, a.rfs)
        print(json.dumps(rfs), flush=True)
    from ultralytics import YOLO

    weights = a.out / "train" / "weights"
    last = weights / "last.pt"
    started = time.time()
    resumed = a.resume and last.is_file()
    if resumed:
        YOLO(str(last)).train(resume=True, device=a.device, workers=a.workers)
    else:
        YOLO(a.model).train(data=str(data_yaml), epochs=a.epochs, patience=a.patience, imgsz=a.imgsz,
                            batch=a.batch, project=str(a.out), name="train", exist_ok=True, seed=0,
                            deterministic=True, plots=False, device=a.device, workers=a.workers, verbose=False)
    best = weights / "best.pt" if (weights / "best.pt").is_file() else last
    onnx = YOLO(str(best)).export(format="onnx", imgsz=a.imgsz, dynamic=False, simplify=False, opset=ONNX_OPSET)
    (a.out / "result.json").write_text(json.dumps({"model": a.model, "imgsz": a.imgsz, "weights": str(best),
                                                   "onnx": str(onnx), "resumed": resumed,
                                                   "rfs": rfs,
                                                   "wall_s": round(time.time() - started)}, indent=1))


if __name__ == "__main__":
    main()

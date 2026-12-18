"""Fine-tune YOLOE-26 as a closed-set detector on a YOLO-format dataset (stage V, detector comparison).

The detection model is built from yoloe-26<size>.yaml and loaded with the open-vocabulary segmentation checkpoint;
Ultralytics' YOLOEPETrainer sets the head's vocabulary to the dataset's class names (text embeddings fused into the
classifier) and, with no layers frozen, trains every layer: full fine-tuning, the same recipe as the YOLO11 runs
(early stopping after 25 epochs without improvement, seed 0).

    python scripts/train_yoloe.py --size l --data data/bench/warehouse_v2 --run data/bench/runs/warehouse_v2_yoloe26l
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="l", choices=["s", "m", "l"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training images (smoke tests)")
    ap.add_argument("--no-val", action="store_true", help="skip validation (smoke tests)")
    a = ap.parse_args()
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEPETrainer

    model = YOLOE(f"yoloe-26{a.size}.yaml")
    model.load(str(ROOT / "data" / "weights" / f"yoloe-26{a.size}-seg.pt"))
    started = time.time()
    model.train(data=str((a.data / "data.yaml").resolve()), epochs=a.epochs, patience=a.patience, imgsz=a.imgsz,
                batch=a.batch, device=a.device, workers=4 if a.device != "cpu" else 0, project=str(a.run.resolve()),
                name="train", exist_ok=True, seed=0, deterministic=True, plots=False, verbose=False,
                trainer=YOLOEPETrainer, fraction=a.fraction, val=not a.no_val)
    best = a.run / "train" / "weights" / "best.pt"
    (a.run / "result.json").write_text(json.dumps({
        "base": f"yoloe-26{a.size}-seg.pt", "weights": str(best if best.is_file() else best.with_name("last.pt")),
        "epochs_max": a.epochs, "patience": a.patience, "imgsz": a.imgsz, "batch": a.batch,
        "duration_s": round(time.time() - started, 1)}, indent=1))


if __name__ == "__main__":
    main()

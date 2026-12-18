"""Fine-tune RF-DETR on a YOLO-format dataset (stage V, detector comparison). Runs in its own venv (torch + rfdetr):

    D:/cognitix-venvs/detr/Scripts/python scripts/train_rfdetr.py --size medium --data data/bench/warehouse_v2 \\
        --out data/bench/runs/rfdetr_medium

rfdetr reads the Ultralytics layout (data.yaml with train/val paths) directly. Batch 2 with 8 accumulation steps is
the package's guidance for 8 GB cards (effective batch 16). Training stops when validation mAP has not improved for
`--patience` epochs; the checkpoint with the best validation mAP is kept (checkpoint_best_total.pth).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", required=True, choices=["small", "medium", "large"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--checkpointing", action="store_true", help="gradient checkpointing: less memory, ~20% slower")
    ap.add_argument("--resume", type=Path, help="last.ckpt of an interrupted run in --out: continue from it")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    import rfdetr

    cls = {"small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "large": rfdetr.RFDETRLarge}[a.size]
    model = cls(gradient_checkpointing=a.checkpointing) if a.checkpointing else cls()
    a.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    model.train(dataset_dir=str(a.data.resolve()), output_dir=str(a.out.resolve()), epochs=a.epochs,
                batch_size=a.batch, grad_accum_steps=a.accum, early_stopping=True,
                early_stopping_patience=a.patience, num_workers=a.workers, tensorboard=False, progress_bar=None,
                **({"resume": str(a.resume)} if a.resume else {}))  # last.ckpt is rewritten every epoch
    (a.out / "result.json").write_text(json.dumps({
        "size": a.size, "rfdetr": rfdetr.__version__ if hasattr(rfdetr, "__version__") else None,
        "epochs_max": a.epochs, "patience": a.patience, "batch": a.batch, "accum": a.accum,
        "duration_s": round(time.time() - started, 1), "data": str(a.data)}, indent=1))


if __name__ == "__main__":
    main()

"""Fine-tune D-FINE (Hugging Face transformers) on a YOLO-format dataset (stage V, detector comparison). Runs in its
own venv (torch + transformers):

    D:/cognitix-venvs/detr/Scripts/python scripts/train_dfine.py --ckpt ustc-community/dfine-medium-obj2coco \\
        --data data/bench/warehouse_v2 --out data/bench/runs/dfine_medium

The checkpoint's processor resizes every image to 640x640 (as in its pretraining). Augmentation: horizontal flip,
random scale-crop and colour jitter, done here on the image and its boxes before the processor. The model with the
lowest validation loss is kept (early stopping after `--patience` evaluations without improvement) and saved to
<out>/best with its processor, so it reloads with from_pretrained.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def read_split(root: Path, split: str) -> list[tuple[Path, list[tuple[int, float, float, float, float]]]]:
    """(image, [(class, cx, cy, w, h) normalised]) for every image of a split of an Ultralytics-layout dataset."""
    out = []
    for img in sorted((root / "images" / split).glob("*.jpg")):
        lab = root / "labels" / split / f"{img.stem}.txt"
        rows = []
        if lab.is_file():
            for line in lab.read_text().split("\n"):
                if line.strip():
                    c, *v = line.split()
                    rows.append((int(c), *map(float, v)))
        out.append((img, rows))
    return out


def augment(img: np.ndarray, boxes: np.ndarray, cls: np.ndarray, rng: random.Random
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flip, scale-crop (keep 60-100% of each side) and colour jitter; boxes are x1,y1,x2,y2 in pixels, `cls` their
    classes (boxes the crop cuts below 2 px are dropped with their class)."""
    h, w = img.shape[:2]
    if rng.random() < 0.5:
        img = img[:, ::-1]
        if len(boxes):
            boxes = boxes.copy()
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    if rng.random() < 0.5:
        s = rng.uniform(0.6, 1.0)
        cw, ch = int(w * s), int(h * s)
        x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
        img = img[y0:y0 + ch, x0:x0 + cw]
        if len(boxes):
            b = boxes - [x0, y0, x0, y0]
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, cw)
            b[:, [1, 3]] = b[:, [1, 3]].clip(0, ch)
            keep = ((b[:, 2] - b[:, 0]) >= 2) & ((b[:, 3] - b[:, 1]) >= 2)
            boxes, cls = b[keep], cls[keep]
    img = np.ascontiguousarray(img)
    if rng.random() < 0.5:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= rng.uniform(0.7, 1.3)
        hsv[..., 2] *= rng.uniform(0.7, 1.3)
        img = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    return img, boxes, cls


class YoloDetection:
    """torch Dataset yielding the processor's tensors and COCO-style targets."""

    def __init__(self, items: list[Any], processor: Any, train: bool, seed: int = 0) -> None:
        self.items, self.processor, self.train, self.seed = items, processor, train, seed
        self._rng: random.Random | None = None

    @property
    def rng(self) -> random.Random:
        """Made in the process that uses it: each DataLoader worker gets its own torch seed (new every epoch unless
        workers persist), so the workers do not all draw the same flips and crops from one copied generator."""
        if self._rng is None:
            import torch

            self._rng = random.Random(self.seed * 1_000_003 + torch.initial_seed())
        return self._rng

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        path, rows = self.items[i]
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        cls = np.array([r[0] for r in rows], np.int64)
        b = np.array([[(r[1] - r[3] / 2) * w, (r[2] - r[4] / 2) * h, (r[1] + r[3] / 2) * w, (r[2] + r[4] / 2) * h]
                      for r in rows], np.float32).reshape(-1, 4)
        if self.train:
            img, b, cls = augment(img, b, cls, self.rng)
        anns = [{"bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "category_id": int(c),
                 "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0} for (x1, y1, x2, y2), c in zip(b, cls)]
        rgb = np.ascontiguousarray(img[:, :, ::-1])  # the processor refuses negative strides
        enc = self.processor(images=rgb, annotations={"image_id": i, "annotations": anns}, return_tensors="pt")
        return {"pixel_values": enc["pixel_values"][0], "labels": enc["labels"][0]}


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    return {"pixel_values": torch.stack([x["pixel_values"] for x in batch]), "labels": [x["labels"] for x in batch]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Hugging Face id of a D-FINE checkpoint")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint-* folder in --out")
    a = ap.parse_args()
    from transformers import (AutoImageProcessor, DFineForObjectDetection, EarlyStoppingCallback, Trainer,
                              TrainingArguments)

    names = yaml.safe_load((a.data / "data.yaml").read_text(encoding="utf-8"))["names"]
    id2label = {int(k): v for k, v in names.items()}
    processor = AutoImageProcessor.from_pretrained(a.ckpt)
    model = DFineForObjectDetection.from_pretrained(a.ckpt, id2label=id2label,
                                                    label2id={v: k for k, v in id2label.items()},
                                                    ignore_mismatched_sizes=True)
    train = YoloDetection(read_split(a.data, "train"), processor, train=True)
    val = YoloDetection(read_split(a.data, "val"), processor, train=False)
    args = TrainingArguments(
        output_dir=str(a.out), num_train_epochs=a.epochs, per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch, gradient_accumulation_steps=a.accum, learning_rate=a.lr,
        weight_decay=1e-4, warmup_steps=300, lr_scheduler_type="cosine", max_grad_norm=0.1, fp16=True,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, dataloader_num_workers=4,
        remove_unused_columns=False, report_to=[], logging_steps=100, seed=0)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, data_collator=collate,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)])
    started = time.time()
    trainer.train(resume_from_checkpoint=a.resume or None)
    best = a.out / "best"
    trainer.save_model(str(best))
    processor.save_pretrained(str(best))
    (a.out / "result.json").write_text(json.dumps({
        "ckpt": a.ckpt, "epochs_max": a.epochs, "patience": a.patience, "batch": a.batch, "accum": a.accum,
        "lr": a.lr, "best_checkpoint": trainer.state.best_model_checkpoint, "best_eval_loss": trainer.state.best_metric,
        "epochs_done": trainer.state.epoch, "duration_s": round(time.time() - started, 1), "data": str(a.data)},
        indent=1))


if __name__ == "__main__":
    main()

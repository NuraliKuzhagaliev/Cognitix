"""Frame / zone classification: fine-tune a torchvision ResNet18 (ImageNet weights) until validation stops improving,
then export ONNX with a softmax head for the CPU runtime.

The dataset is the one export.build_classification_dataset writes: labels.csv (path, class index, split) with crops
in images/<split>/<class>/. Fitness for early stopping is balanced accuracy on val (mean recall over classes), so a
rare class counts as much as a frequent one; ties go to the lower validation loss.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Callable

ProgressFn = Callable[[dict[str, Any]], None]

IMGSZ = 224
MEAN = (0.485, 0.456, 0.406)  # ImageNet statistics the pretrained weights expect
STD = (0.229, 0.224, 0.225)
ARCHS = ("resnet18", "mobilenet_v3_small")
ONNX_OPSET = 17
PRETRAINED = True  # ImageNet weights from download.pytorch.org (torchvision); tests switch this off (no download)


def _read_split(dataset_dir: Path) -> dict[str, list[tuple[Path, int]]]:
    out: dict[str, list[tuple[Path, int]]] = {"train": [], "val": []}
    with (dataset_dir / "labels.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["split"]].append((dataset_dir / row["path"], int(row["class_index"])))
    return out


def _model(arch: str, n_classes: int, pretrained: bool) -> Any:
    import torch.nn as nn
    from torchvision import models

    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    else:
        raise ValueError(f"arch must be one of {ARCHS}")
    return m


class _Images:
    """Crops decoded once into memory (classification sets are small: hundreds to a few thousand crops)."""

    def __init__(self, items: list[tuple[Path, int]], transform: Any) -> None:
        from PIL import Image

        self.images = []
        for path, label in items:
            with Image.open(path) as im:
                self.images.append((im.convert("RGB").resize((IMGSZ + 32, IMGSZ + 32)), label))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> tuple[Any, int]:
        img, label = self.images[i]
        return self.transform(img), label


def _metrics(conf: list[list[int]], classes: list[str]) -> dict[str, Any]:
    n = len(classes)
    total = sum(sum(r) for r in conf)
    correct = sum(conf[i][i] for i in range(n))
    per_class = {}
    recalls = []
    for i, c in enumerate(classes):
        support = sum(conf[i])
        predicted = sum(conf[r][i] for r in range(n))
        recall = conf[i][i] / support if support else None
        per_class[c] = {"precision": round(conf[i][i] / predicted, 4) if predicted else None,
                        "recall": round(recall, 4) if recall is not None else None, "support": support}
        if recall is not None:
            recalls.append(recall)
    return {"accuracy": round(correct / total, 4) if total else 0.0,
            "balanced_accuracy": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
            "per_class": per_class, "confusion": conf}


def train_classifier(
    dataset_dir: Path,
    run_dir: Path,
    *,
    epochs: int = 100,
    patience: int = 15,
    arch: str = "resnet18",
    device: str | None = None,
    progress: ProgressFn | None = None,
    max_hours: float | None = None,
    pretrained: bool | None = None,
    batch: int = 32,
) -> dict[str, Any]:
    """Fine-tune until val balanced accuracy has not improved for `patience` epochs (ceiling `epochs`).
    A run interrupted mid-way continues from run_dir/last.pt when called again with the same run_dir."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import transforms as T

    from .train import default_device

    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be >= 1")
    pretrained = PRETRAINED if pretrained is None else pretrained
    dataset_dir, run_dir = Path(dataset_dir).resolve(), Path(run_dir).resolve()
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    classes: list[str] = manifest["classes"]
    split = _read_split(dataset_dir)
    if not split["train"] or not split["val"]:
        raise ValueError("The dataset needs reviewed frames in both train and val.")
    device = device or default_device()
    dev = torch.device("cuda:0" if device not in ("cpu",) else "cpu")
    torch.manual_seed(0)
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    norm = T.Normalize(MEAN, STD)
    train_tf = T.Compose([T.RandomResizedCrop(IMGSZ, scale=(0.75, 1.0), ratio=(0.9, 1.1)), T.RandomHorizontalFlip(),
                          T.ColorJitter(0.3, 0.3, 0.2, 0.02), T.ToTensor(), norm])
    val_tf = T.Compose([T.Resize((IMGSZ, IMGSZ)), T.ToTensor(), norm])
    train_ds, val_ds = _Images(split["train"], train_tf), _Images(split["val"], val_tf)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0, drop_last=len(train_ds) > batch)
    val_dl = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=0)

    model = _model(arch, len(classes), pretrained).to(dev)
    counts = [0] * len(classes)
    for _, label in split["train"]:
        counts[label] += 1
    # Rare classes weigh more, so "free" seen 10x more often than "occupied" does not drown it.
    weights = torch.tensor([len(split["train"]) / (len(classes) * c) if c else 0.0 for c in counts], device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    state = {"epoch": 0, "best_fit": (-1.0, 0.0), "best_epoch": 0, "stop_reason": None, "finished": False}
    last, best = run_dir / "last.pt", run_dir / "best.pt"
    resumed = last.is_file()
    if resumed:
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]

    def evaluate() -> tuple[float, list[list[int]]]:
        model.eval()
        conf = [[0] * len(classes) for _ in classes]
        total_loss, n = 0.0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(dev), y.to(dev)
                out = model(x)
                total_loss += float(nn.functional.cross_entropy(out, y, reduction="sum"))
                n += len(y)
                for t, p in zip(y.tolist(), out.argmax(1).tolist()):
                    conf[t][p] += 1
        return total_loss / max(1, n), conf

    while not state["finished"] and state["epoch"] < epochs:
        model.train()
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        state["epoch"] += 1
        val_loss, conf = evaluate()
        m = _metrics(conf, classes)
        fit = (m["balanced_accuracy"], -val_loss)
        if fit > tuple(state["best_fit"]):
            state["best_fit"], state["best_epoch"] = fit, state["epoch"]
            torch.save(model.state_dict(), best)
        if state["epoch"] - state["best_epoch"] >= patience:
            state["stop_reason"], state["finished"] = "converged", True
        elif max_hours and time.perf_counter() - started > max_hours * 3600:
            state["stop_reason"], state["finished"] = "time_cap", True
        # Checkpoint first: the progress callback is where a cancel lands, and the epoch must survive it.
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, last)
        if progress is not None:
            progress({"epoch": state["epoch"], "epochs": epochs,
                      "metrics": {"accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
                                  "val_loss": round(val_loss, 4)}})
    if state["stop_reason"] is None:
        state["stop_reason"] = "epochs"

    model.load_state_dict(torch.load(best, map_location=dev, weights_only=True))
    val_loss, conf = evaluate()
    metrics = _metrics(conf, classes)
    metrics["val_loss"] = round(val_loss, 4)
    onnx_path = run_dir / "best.onnx"
    export_onnx(model.cpu().eval(), onnx_path)
    return {
        "task": "classification",
        "arch": arch,
        "weights": str(best),
        "onnx": str(onnx_path),
        "metrics": metrics,
        "classes": classes,
        "epochs": state["epoch"],
        "epochs_max": epochs,
        "best_epoch": state["best_epoch"],
        "patience": patience,
        "stop_reason": state["stop_reason"],
        "resumed": resumed,
        "imgsz": IMGSZ,
        "device": device,
        "train_images": len(split["train"]),
        "val_images": len(split["val"]),
        "duration_s": round(time.perf_counter() - started, 2),
        "base_weights": f"torchvision {arch} IMAGENET1K_V1" if pretrained else "none",
    }


def export_onnx(model: Any, path: Path) -> None:
    """ONNX with softmax: input [1, 3, 224, 224] float32 (RGB, ImageNet-normalised), output [1, n] probabilities."""
    import torch

    class WithSoftmax(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: Any) -> Any:
            return torch.softmax(self.inner(x), dim=1)

    torch.onnx.export(WithSoftmax(model), (torch.zeros(1, 3, IMGSZ, IMGSZ),), str(path), opset_version=ONNX_OPSET,
                      input_names=["images"], output_names=["probs"], dynamo=False)

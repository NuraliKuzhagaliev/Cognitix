"""Semantic segmentation: a U-Net with a torchvision ResNet18 encoder (ImageNet weights) trained until validation mean
IoU stops improving, exported to ONNX with a softmax head for the CPU runtime.

Written here rather than taken from segmentation_models_pytorch: no new dependencies (timm, huggingface_hub), the same
torchvision weights the classifier already uses, and a plain graph (Conv, Resize, Concat) that exports to ONNX without
surprises. The dataset is the one export.build_dataset writes for a segmentation project: images/<split>/<name>.jpg
with class-index PNGs in masks/<split>/<name>.png (0 = background, k = class k-1). Images and masks are letterboxed to
IMGSZ x IMGSZ exactly as the package does it (pad 114 for the image; the padding is ignored by the loss and the
metrics), so the validation score is measured the way the package sees the frame.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

ProgressFn = Callable[[dict[str, Any]], None]

IMGSZ = 512  # multiple of 32 (the encoder's stride)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet statistics the pretrained encoder expects
STD = np.array([0.229, 0.224, 0.225], np.float32)
IGNORE = 255  # mask value of letterbox padding: not counted in the loss or the metrics
PAD = 114
ONNX_OPSET = 17
ARCH = "unet_resnet18"
PRETRAINED = True  # ImageNet encoder weights from download.pytorch.org (torchvision); tests switch this off


def letterbox_pair(img: np.ndarray, mask: np.ndarray | None, size: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit into size x size keeping the aspect ratio, centred, as runtime.letterbox does for the package."""
    h, w = img.shape[:2]
    r = min(size / w, size / h)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    left, top = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), PAD, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if mask is None:
        return out, None
    m = np.full((size, size), IGNORE, np.uint8)
    m[top:top + nh, left:left + nw] = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return out, m


def to_tensor_input(img_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HxWx3 -> float32 3xHxW, RGB, ImageNet-normalised (the package does the same)."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


def read_pairs(dataset_dir: Path, split: str) -> list[tuple[Path, Path]]:
    """(image, mask) for every image of the split that has a mask PNG (images with an unmasked box have none)."""
    out = []
    for m in sorted((dataset_dir / "masks" / split).glob("*.png")):
        img = dataset_dir / "images" / split / (m.stem + ".jpg")
        if img.is_file():
            out.append((img, m))
    return out


class _Pairs:
    """Images and masks decoded once and kept at a working size: long side 1.25 x IMGSZ (room for scale jitter)."""

    def __init__(self, pairs: list[tuple[Path, Path]], imgsz: int, train: bool) -> None:
        self.items: list[tuple[np.ndarray, np.ndarray]] = []
        cap = int(imgsz * (1.25 if train else 1.0))
        for ip, mp in pairs:
            img = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
            if img is None or mask is None or mask.shape[:2] != img.shape[:2]:
                continue
            s = min(1.0, cap / max(img.shape[:2]))
            if s < 1.0:
                size = (int(img.shape[1] * s), int(img.shape[0] * s))
                img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
            self.items.append((img, mask))
        self.imgsz, self.train = imgsz, train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        img, mask = self.items[i]
        if self.train:
            img, mask = _augment(img, mask)
        x, m = letterbox_pair(img, mask, self.imgsz)
        return to_tensor_input(x), m.astype(np.int64)


def _augment(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale, crop, flip and light colour jitter, applied to the image and its mask alike."""
    s = random.uniform(0.75, 1.25)
    h, w = img.shape[:2]
    nw, nh = max(8, int(w * s)), max(8, int(h * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    if random.random() < 0.5:  # a random crop of at least 70% of each side
        cw, ch = int(nw * random.uniform(0.7, 1.0)), int(nh * random.uniform(0.7, 1.0))
        x0, y0 = random.randint(0, nw - cw), random.randint(0, nh - ch)
        img, mask = img[y0:y0 + ch, x0:x0 + cw], mask[y0:y0 + ch, x0:x0 + cw]
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    alpha, beta = random.uniform(0.75, 1.25), random.uniform(-25, 25)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


ENCODERS = {"unet_resnet18": "resnet18", "unet_resnet34": "resnet34"}  # same channels (64..512), different depth


def build_unet(n_out: int, pretrained: bool, arch: str = "unet_resnet18") -> Any:
    """U-Net: a ResNet18/34 encoder (strides 2..32) and a decoder that upsamples x2 and concatenates the skip at each
    step."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models

    def block(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if arch == "unet_resnet34":
                r = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            else:
                r = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # /2, 64
            self.pool = r.maxpool  # /4
            self.enc1, self.enc2, self.enc3, self.enc4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 64 ... /32 512
            self.dec4 = block(512 + 256, 256)
            self.dec3 = block(256 + 128, 128)
            self.dec2 = block(128 + 64, 64)
            self.dec1 = block(64 + 64, 64)
            self.dec0 = block(64, 32)
            self.head = nn.Conv2d(32, n_out, 1)

        @staticmethod
        def _up(x: Any) -> Any:
            return F.interpolate(x, scale_factor=2.0, mode="nearest")

        def forward(self, x: Any) -> Any:
            s0 = self.stem(x)
            e1 = self.enc1(self.pool(s0))
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            e4 = self.enc4(e3)
            d = self.dec4(torch.cat([self._up(e4), e3], 1))
            d = self.dec3(torch.cat([self._up(d), e2], 1))
            d = self.dec2(torch.cat([self._up(d), e1], 1))
            d = self.dec1(torch.cat([self._up(d), s0], 1))
            return self.head(self.dec0(self._up(d)))

    return UNet()


def iou_metrics(conf: np.ndarray, classes: list[str]) -> dict[str, Any]:
    """conf[t, p] over valid pixels (0 = background). mIoU over the object classes present in val or predicted."""
    tp = np.diag(conf).astype(np.float64)
    union = conf.sum(0) + conf.sum(1) - tp
    per_class = {}
    ious = []
    for k, c in enumerate(classes, start=1):
        if union[k] > 0:
            iou = float(tp[k] / union[k])
            ious.append(iou)
            per_class[c] = {"iou": round(iou, 4), "pixels_val": int(conf[k].sum()), "pixels_pred": int(conf[:, k].sum())}
        else:
            per_class[c] = {"iou": None, "pixels_val": 0, "pixels_pred": 0}
    total = conf.sum()
    return {"miou": round(float(np.mean(ious)), 4) if ious else 0.0,
            "pixel_accuracy": round(float(tp.sum() / total), 4) if total else 0.0,
            "background_iou": round(float(tp[0] / union[0]), 4) if union[0] > 0 else None,
            "per_class": per_class}


def train_segmenter(
    dataset_dir: Path,
    run_dir: Path,
    *,
    epochs: int = 150,
    patience: int = 20,
    imgsz: int = IMGSZ,
    batch: int = 8,
    device: str | None = None,
    progress: ProgressFn | None = None,
    max_hours: float | None = None,
    pretrained: bool | None = None,
    arch: str = "unet_resnet18",
) -> dict[str, Any]:
    """Train until val mIoU has not improved for `patience` epochs (ceiling `epochs`). A run interrupted mid-way
    continues from run_dir/last.pt when called again with the same run_dir."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from .train import default_device

    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be >= 1")
    if imgsz % 32:
        raise ValueError("imgsz must be a multiple of 32")
    if arch not in ENCODERS:
        raise ValueError(f"arch must be one of {tuple(ENCODERS)}")
    pretrained = PRETRAINED if pretrained is None else pretrained
    dataset_dir, run_dir = Path(dataset_dir).resolve(), Path(run_dir).resolve()
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    classes: list[str] = manifest["classes"]
    n_out = len(classes) + 1
    train_pairs, val_pairs = read_pairs(dataset_dir, "train"), read_pairs(dataset_dir, "val")
    if not train_pairs or not val_pairs:
        raise ValueError("The dataset needs masked frames in both train and val.")
    device = device or default_device()
    dev = torch.device("cuda:0" if device not in ("cpu",) else "cpu")
    cuda = dev.type == "cuda"
    random.seed(0)
    torch.manual_seed(0)
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    train_ds, val_ds = _Pairs(train_pairs, imgsz, True), _Pairs(val_pairs, imgsz, False)
    if not len(train_ds) or not len(val_ds):
        raise ValueError("No readable image/mask pairs in train or val.")
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0, drop_last=len(train_ds) > batch)
    val_dl = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=0)

    model = build_unet(n_out, pretrained, arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    def loss_fn(logits: Any, target: Any) -> Any:
        """Cross-entropy plus soft Dice on the object classes: a spill covering 2% of the frame still counts."""
        ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
        valid = (target != IGNORE).unsqueeze(1)
        probs = torch.softmax(logits.float(), 1) * valid
        onehot = F.one_hot(target.clamp(max=n_out - 1), n_out).permute(0, 3, 1, 2).float() * valid
        inter = (probs * onehot).sum((0, 2, 3))[1:]
        denom = (probs + onehot).sum((0, 2, 3))[1:]
        dice = 1 - ((2 * inter + 1) / (denom + 1)).mean()
        return ce + dice

    state = {"epoch": 0, "best_fit": (-1.0, 0.0), "best_epoch": 0, "stop_reason": None, "finished": False,
             "elapsed_s": 0.0}
    last, best = run_dir / "last.pt", run_dir / "best.pt"
    resumed = last.is_file()
    if resumed:
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = {"elapsed_s": 0.0, **ck["state"]}
    before = float(state["elapsed_s"])  # training time of earlier sessions of this run

    def evaluate() -> tuple[float, np.ndarray]:
        model.eval()
        conf = np.zeros((n_out, n_out), np.int64)
        total_loss, n = 0.0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(dev), y.to(dev)
                with torch.autocast("cuda", enabled=cuda):
                    out = model(x)
                total_loss += float(loss_fn(out.float(), y)) * len(y)
                n += len(y)
                pred, t = out.argmax(1), y
                valid = t != IGNORE
                idx = (t[valid] * n_out + pred[valid]).cpu().numpy()
                conf += np.bincount(idx, minlength=n_out * n_out).reshape(n_out, n_out)
        return total_loss / max(1, n), conf

    while not state["finished"] and state["epoch"] < epochs:
        model.train()
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with torch.autocast("cuda", enabled=cuda):
                out = model(x)
            loss = loss_fn(out.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        state["epoch"] += 1
        val_loss, conf = evaluate()
        m = iou_metrics(conf, classes)
        fit = (m["miou"], -val_loss)
        if fit > tuple(state["best_fit"]):
            state["best_fit"], state["best_epoch"] = fit, state["epoch"]
            torch.save(model.state_dict(), best)
        state["elapsed_s"] = before + time.perf_counter() - started
        if state["epoch"] - state["best_epoch"] >= patience:
            state["stop_reason"], state["finished"] = "converged", True
        elif max_hours and state["elapsed_s"] > max_hours * 3600:
            state["stop_reason"], state["finished"] = "time_cap", True
        # Checkpoint first: the progress callback is where a cancel lands, and the epoch must survive it.
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, last)
        if progress is not None:
            progress({"epoch": state["epoch"], "epochs": epochs,
                      "metrics": {"miou": m["miou"], "pixel_accuracy": m["pixel_accuracy"], "val_loss": round(val_loss, 4)}})
    if state["stop_reason"] is None:
        state["stop_reason"] = "epochs"

    model.load_state_dict(torch.load(best, map_location=dev, weights_only=True))
    val_loss, conf = evaluate()
    metrics = iou_metrics(conf, classes)
    metrics["val_loss"] = round(val_loss, 4)
    onnx_path = run_dir / "best.onnx"
    export_onnx(model.cpu().eval(), onnx_path, imgsz)
    return {
        "task": "segmentation",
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
        "imgsz": imgsz,
        "device": device,
        "train_images": len(train_ds),
        "val_images": len(val_ds),
        "duration_s": round(time.perf_counter() - started, 2),
        "base_weights": f"torchvision {ENCODERS[arch]} IMAGENET1K_V1 (encoder)" if pretrained else "none",
    }


def export_onnx(model: Any, path: Path, imgsz: int = IMGSZ) -> None:
    """ONNX with softmax: input "images" [1, 3, imgsz, imgsz] float32 (RGB, ImageNet-normalised, letterboxed),
    output "probs" [1, 1 + classes, imgsz, imgsz] (channel 0 = background)."""
    import torch

    class WithSoftmax(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: Any) -> Any:
            return torch.softmax(self.inner(x), dim=1)

    torch.onnx.export(WithSoftmax(model), (torch.zeros(1, 3, imgsz, imgsz),), str(path), opset_version=ONNX_OPSET,
                      input_names=["images"], output_names=["probs"], dynamo=False)

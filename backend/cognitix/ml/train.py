"""Local YOLO training on an exported Cognitix dataset, followed by ONNX export."""

from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path
from typing import Any, Callable

ONNX_OPSET = 17  # loads in onnxruntime >= 1.14, well inside what 1.32 supports

ProgressFn = Callable[[dict[str, Any]], None]


class TrainingUnavailable(RuntimeError):
    """Training cannot run in this environment (missing dependency, etc.)."""


def ultralytics_available() -> bool:
    return importlib.util.find_spec("ultralytics") is not None


def _validate_dataset(dataset_dir: Path) -> Path:
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset has no data.yaml: {data_yaml}")
    for split in ("train", "val"):
        images = dataset_dir / "images" / split
        if not images.is_dir() or not any(images.iterdir()):
            raise ValueError(f"Dataset split '{split}' has no images in {images}")
    return data_yaml


def _epoch_callback(progress: ProgressFn) -> Callable[[Any], None]:
    def on_fit_epoch_end(trainer: Any) -> None:
        # Ultralytics fires this once more from final_eval() with epoch == epochs; that is not a training epoch.
        if int(trainer.epoch) >= int(trainer.epochs):
            return
        metrics = {str(k): float(v) for k, v in (trainer.metrics or {}).items()}
        progress({"epoch": int(trainer.epoch) + 1, "epochs": int(trainer.epochs), "metrics": metrics})

    return on_fit_epoch_end


def default_device() -> str:
    """The first CUDA GPU when torch sees one (an order of magnitude faster), otherwise the CPU."""
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def loader_workers(device: str) -> int:
    """Dataloader processes. On a GPU the CPU-side decoding and augmentation is the bottleneck: measured on 1000
    photos (RTX 4060 Laptop) 22 s per epoch with 0 workers, 7.5 s with 6. On the CPU the workers would compete with the
    training itself, so it stays single-process there."""
    if device == "cpu":
        return 0
    n = max(2, min(6, (os.cpu_count() or 4) // 2))
    free = free_commit_gb()
    if free is not None:
        # Windows spawns workers: each re-imports torch with its CUDA libraries, and Ultralytics runs `workers` train
        # processes plus twice as many for validation. When the commit limit is reached a worker dies on start and
        # training hangs, so the count follows the memory actually free.
        n = min(n, int((free - COMMIT_RESERVE_GB) / (TRAIN_WORKER_GB + 2 * VAL_WORKER_GB)))
    return max(0, n)


# Committed memory per worker process, measured with CUDA torch on Windows (train ~1.55 GB, validation ~0.94 GB).
TRAIN_WORKER_GB = 1.6
VAL_WORKER_GB = 1.0
COMMIT_RESERVE_GB = 5.0  # the training process grows by ~5 GB once CUDA is up (measured 7.3 GB at peak)


def free_commit_gb() -> float | None:
    """Committed memory still available (RAM + page file) on Windows; None elsewhere (workers fork cheaply)."""
    if os.name != "nt":
        return None
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = _Status()
    st.dwLength = ctypes.sizeof(_Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    return st.ullAvailPageFile / 1024**3


def _cap_callback(max_hours: float, started: float, state: dict[str, Any]) -> Callable[[Any], None]:
    """Safety limit, not a quality knob: finish the current epoch and stop if training runs far longer than expected."""

    def on_fit_epoch_end(trainer: Any) -> None:
        if not trainer.stop and time.perf_counter() - started > max_hours * 3600:
            trainer.stop = True
            state["stop_reason"] = "time_cap"

    return on_fit_epoch_end


def train_yolo(
    dataset_dir: Path,
    run_dir: Path,
    *,
    epochs: int = 300,
    patience: int = 25,
    imgsz: int = 640,
    base_weights: str = "yolo11n.pt",
    device: str | None = None,
    progress: ProgressFn | None = None,
    max_hours: float | None = None,
    batch: int | float = 16,
) -> dict[str, Any]:
    """Fine-tune `base_weights` until validation stops improving, validate the best checkpoint, export it to ONNX.

    `epochs` is a ceiling; training stops earlier when the validation fitness has not improved for `patience` epochs
    (early stopping). `max_hours` only guards against a run going far beyond any expected length. A run interrupted
    mid-way (crash, restart) continues from its last checkpoint when called again with the same `run_dir`.
    `batch`: images per step, or a float in (0, 1) for Ultralytics AutoBatch at that share of the GPU memory.
    All metrics come from Ultralytics' validation run of the best weights on the val split.
    """
    if not ultralytics_available():
        raise TrainingUnavailable(
            "Training needs the 'ultralytics' package: pip install -r backend/requirements-ml.txt"
        )
    if epochs < 1 or patience < 1 or imgsz < 32 or imgsz % 32:
        raise ValueError("epochs and patience must be >= 1 and imgsz a positive multiple of 32")

    import ultralytics
    from ultralytics import YOLO

    device = device or default_device()
    dataset_dir, run_dir = Path(dataset_dir).resolve(), Path(run_dir).resolve()
    data_yaml = _validate_dataset(dataset_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    weights = run_dir / "train" / "weights"
    last = weights / "last.pt"

    started = time.perf_counter()
    state: dict[str, Any] = {"stop_reason": None, "resumed": last.is_file()}
    common = {"data": str(data_yaml), "device": device, "workers": loader_workers(device), "plots": False}

    def build(source: str) -> Any:
        m = YOLO(source)
        if progress is not None:
            m.add_callback("on_fit_epoch_end", _epoch_callback(progress))
        if max_hours:
            m.add_callback("on_fit_epoch_end", _cap_callback(max_hours, started, state))
        return m

    trainer = None
    if state["resumed"]:
        model = build(str(last))
        # A finished run strips the optimizer from last.pt; only validation/export remain then. Ultralytics would
        # otherwise silently start a fresh default-length training in ./runs instead of resuming.
        ckpt = model.ckpt or {}
        if ckpt.get("epoch", -1) >= 0 and ckpt.get("optimizer") is not None:
            model.train(resume=True, **common)
            trainer = model.trainer
    else:
        model = build(base_weights)
        model.train(
            epochs=epochs,
            patience=patience,
            imgsz=imgsz,
            project=str(run_dir),
            name="train",
            exist_ok=True,
            verbose=False,
            seed=0,
            deterministic=True,
            batch=batch,
            **common,
        )
        trainer = model.trainer
    best = weights / "best.pt"
    if not best.is_file():
        best = last
    epochs_done = int(trainer.epoch) + 1 if trainer is not None else None
    best_epoch = int(trainer.stopper.best_epoch) + 1 if trainer is not None else None
    if trainer is not None and state["stop_reason"] is None:
        state["stop_reason"] = "converged" if epochs_done is not None and epochs_done < int(trainer.epochs) else "epochs"

    best_model = YOLO(str(best))
    val = best_model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        device=device,
        split="val",
        project=str(run_dir),
        name="val",
        exist_ok=True,
        workers=loader_workers(device),
        plots=False,
        verbose=False,
    )
    metrics = {
        "map50": float(val.box.map50),
        "map50_95": float(val.box.map),
        "precision": float(val.box.mp),
        "recall": float(val.box.mr),
    }
    onnx_path = best_model.export(format="onnx", imgsz=imgsz, dynamic=False, simplify=False, opset=ONNX_OPSET)

    return {
        "weights": str(best),
        "onnx": str(Path(onnx_path).resolve()),
        "metrics": metrics,
        "epochs": epochs_done,
        "epochs_max": epochs,
        "best_epoch": best_epoch,
        "patience": patience,
        "stop_reason": state["stop_reason"],
        "resumed": state["resumed"],
        "imgsz": imgsz,
        "device": device,
        "duration_s": round(time.perf_counter() - started, 2),
        "base_weights": base_weights,
        "ultralytics_version": str(ultralytics.__version__),
    }

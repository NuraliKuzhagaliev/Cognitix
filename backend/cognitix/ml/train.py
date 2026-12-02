"""Local YOLO training on an exported Cognitix dataset, followed by ONNX export."""

from __future__ import annotations

import importlib.util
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


def train_yolo(
    dataset_dir: Path,
    run_dir: Path,
    *,
    epochs: int = 30,
    imgsz: int = 640,
    base_weights: str = "yolo11n.pt",
    device: str = "cpu",
    progress: ProgressFn | None = None,
    time_hours: float | None = None,
) -> dict[str, Any]:
    """Fine-tune `base_weights` on the dataset, validate the best checkpoint, export it to ONNX.

    All metrics come from Ultralytics' validation run of the best weights on the val split.
    """
    if not ultralytics_available():
        raise TrainingUnavailable(
            "Training needs the 'ultralytics' package: pip install -r backend/requirements-ml.txt"
        )
    if epochs < 1 or imgsz < 32 or imgsz % 32:
        raise ValueError("epochs must be >= 1 and imgsz a positive multiple of 32")

    import ultralytics
    from ultralytics import YOLO

    dataset_dir, run_dir = Path(dataset_dir).resolve(), Path(run_dir).resolve()
    data_yaml = _validate_dataset(dataset_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    model = YOLO(base_weights)
    if progress is not None:
        model.add_callback("on_fit_epoch_end", _epoch_callback(progress))
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        device=device,
        project=str(run_dir),
        name="train",
        exist_ok=True,
        workers=0,  # Windows: avoid dataloader worker processes
        plots=False,
        verbose=False,
        seed=0,
        deterministic=True,
        # Ultralytics times the first epoch and then fits the epoch count into this wall-clock budget.
        **({"time": time_hours} if time_hours else {}),
    )
    trainer = model.trainer
    best = Path(trainer.best)
    if not best.is_file():
        best = Path(trainer.last)
    epochs_done = int(trainer.epoch) + 1

    best_model = YOLO(str(best))
    val = best_model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        device=device,
        split="val",
        project=str(run_dir),
        name="val",
        exist_ok=True,
        workers=0,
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
        "imgsz": imgsz,
        "device": device,
        "duration_s": round(time.perf_counter() - started, 2),
        "base_weights": base_weights,
        "ultralytics_version": str(ultralytics.__version__),
    }

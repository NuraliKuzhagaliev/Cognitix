"""Train one Ultralytics detector of the stage V comparison on a Modal GPU, with the same recipe as the local runs.

The training set lives in the Modal volume `cognitix-data` (warehouse_v2.zip + sha256.json, the archive uploaded to
Kaggle); it is unpacked inside the container and every file is checked against its SHA-256 before training. Runs are
written to the volume `cognitix-runs` and committed after every epoch, so a stopped or preempted container continues
from its last checkpoint when the same run is started again (train_yolo resumes from train/weights/last.pt).

    modal volume put cognitix-data D:/cognitix-kaggle/dataset/warehouse_v2.zip /
    modal volume put cognitix-data D:/cognitix-kaggle/dataset/sha256.json /
    modal run --detach scripts/modal_train.py --model yolo11l --run yolo11l_640            # full run
    modal run --detach scripts/modal_train.py --model yolo11l --run probe_yolo11l --epochs 1  # timing probe
    modal volume get cognitix-runs yolo11l_640 data/bench/runs/modal/                      # fetch the result

A run started elsewhere (on the laptop) continues here too: put its train/ folder into the volume under the run's
name (`modal volume put cognitix-runs data/bench/runs/warehouse_v2_m640/train /yolo11m_640/train`) and start the run;
`localize_checkpoint` points the checkpoint's saved paths at the container before Ultralytics resumes from it.

GPU type: env COGNITIX_GPU when the app is started (default A100-40GB).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get("COGNITIX_GPU", "A100-40GB")
BASES = {"yolo11m": "yolo11m.pt", "yolo11l": "yolo11l.pt", "yolo11x": "yolo11x.pt",
         "yoloe26l": "yoloe-26l-seg.pt", "yoloe26s": "yoloe-26s-seg.pt"}  # YOLOE: full fine-tune, closed set
CLIP = "clip @ https://github.com/ultralytics/CLIP/archive/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40.zip"
CLASSES = ["person", "forklift", "pallet_truck", "humanoid_robot", "mobile_robot"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", "ultralytics==8.4.225", "onnx==1.23.2",
                 "onnxruntime==1.32.0", CLIP)
    .add_local_dir(ROOT / "backend" / "cognitix", "/root/cognitix")
    .add_local_file(ROOT / "scripts" / "kaggle_job.py", "/root/kaggle_job.py")
)
app = modal.App("cognitix-train", image=image)
data_vol = modal.Volume.from_name("cognitix-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("cognitix-runs", create_if_missing=True)


def localize_checkpoint(last: Path, out: Path, data_yaml: Path) -> bool:
    """Ultralytics resumes into the save_dir stored in last.pt; a checkpoint made on another machine (a Windows path)
    would write its next epochs outside the volume. Point save_dir, project and data at this container. True when
    the checkpoint was changed."""
    import torch

    ckpt = torch.load(last, map_location="cpu", weights_only=False)  # our own training output
    args = ckpt.get("train_args") or {}
    want = {"save_dir": str(out / "train"), "project": str(out), "name": "train", "data": str(data_yaml)}
    if all(args.get(k) == v for k, v in want.items()):
        return False
    args.update(want)
    ckpt["train_args"] = args
    tmp = last.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(last)
    return True


@app.function(gpu=GPU, cpu=8, memory=32768, timeout=20 * 3600, retries=modal.Retries(max_retries=2),
              volumes={"/data": data_vol, "/runs": runs_vol})
def train(model: str, run: str, epochs: int, max_hours: float, batch: int) -> dict:
    sys.path.insert(0, "/root")
    import kaggle_job
    from cognitix.ml.train import train_yolo

    kaggle_job.INPUT = Path("/data")  # the same unpack-and-verify step as on Kaggle
    kaggle_job.DATA = Path("/tmp/cognitix/warehouse_v2")
    started = time.time()
    out = Path("/runs") / run
    clock = kaggle_job.RunClock(out)  # max_hours bounds the run over all attempts (retries=2), not each one
    data = kaggle_job.prepare_data()
    print(f"data ready in {time.time() - started:.0f} s, GPU {GPU}", flush=True)
    max_hours = clock.left(max_hours) / 3600
    if max_hours <= 0:
        raise SystemExit(f"{run} has used its time already ({clock.spent() / 3600:.1f} h)")

    last = out / "train" / "weights" / "last.pt"
    if not model.startswith("yoloe") and last.is_file() and localize_checkpoint(last, out, data / "data.yaml"):
        print(f"{last}: paths pointed at this container", flush=True)

    def progress(p: dict) -> None:
        print(json.dumps({**p, "elapsed_s": round(time.time() - started)}), flush=True)
        clock.save()
        runs_vol.commit()  # keep last.pt if the container stops

    if model.startswith("yoloe"):
        result = train_yoloe(data, out, model, epochs, max_hours, batch, progress)
    else:
        result = train_yolo(data, out, epochs=epochs, imgsz=640, base_weights=BASES[model], max_hours=max_hours,
                            batch=batch, progress=progress)
    clock.save()
    result.update({"gpu": GPU, "model": model, "wall_s": round(time.time() - started), "spent_s": round(clock.spent())})
    (out / "result.json").write_text(json.dumps(result, indent=1))
    runs_vol.commit()
    return result


def train_yoloe(data: Path, out: Path, model: str, epochs: int, max_hours: float, batch: int, progress) -> dict:
    """YOLOE-26 fine-tuned as a closed-set detector, as scripts/train_yoloe.py does locally (YOLOEPETrainer sets the
    head's vocabulary to the dataset's names; every layer trains), plus resume from last.pt and the time cap."""
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEPETrainer

    last = out / "train" / "weights" / "last.pt"
    started = time.time()
    resumed = last.is_file()
    if resumed:
        m = YOLOE(str(last))
    else:
        m = YOLOE(f"yoloe-26{model[-1]}.yaml")
        m.load(BASES[model])

    def on_epoch(trainer) -> None:
        if int(trainer.epoch) < int(trainer.epochs):
            progress({"epoch": int(trainer.epoch) + 1, "epochs": int(trainer.epochs),
                      "metrics": {str(k): float(v) for k, v in (trainer.metrics or {}).items()}})
        if time.time() - started > max_hours * 3600:
            trainer.stop = True

    m.add_callback("on_fit_epoch_end", on_epoch)
    common = {"data": str(data / "data.yaml"), "device": "0", "workers": 8, "plots": False, "trainer": YOLOEPETrainer}
    if resumed:
        m.train(resume=True, **common)
    else:
        m.train(epochs=epochs, patience=25, imgsz=640, batch=batch, project=str(out), name="train", exist_ok=True,
                seed=0, deterministic=True, verbose=False, **common)
    best = out / "train" / "weights" / "best.pt"
    return {"base_weights": BASES[model], "weights": str(best if best.is_file() else last), "epochs_max": epochs,
            "patience": 25, "imgsz": 640, "batch": batch, "resumed": resumed,
            "duration_s": round(time.time() - started, 1)}


@app.local_entrypoint()
def main(model: str = "yolo11l", run: str = "", epochs: int = 300, max_hours: float = 18.0, batch: int = 16) -> None:
    if model not in BASES:
        raise SystemExit(f"--model must be one of {sorted(BASES)}")
    print(json.dumps(train.remote(model, run or f"{model}_640", epochs, max_hours, batch), indent=1))

"""Fine-tune DEIMv2 on a Modal GPU with the official code (github.com/Intellindust-AI-Lab/DEIMv2), stage V.

The DEIMv2 code runs only inside the Modal container, never on the local machine. The source is a local clone at a
pinned commit, copied into the image; the COCO weights come from the authors' Hugging Face repository. Data: the
same verified archive as the other runs (volume cognitix-data), converted to COCO json in the container. Outputs go
to the volume cognitix-runs/<run>, committed every few minutes; starting the same run again resumes from last.pth.

    modal run --detach scripts/modal_deimv2.py --run probe_deimv2_m --probe-minutes 10   # does it train, how fast
    modal run --detach scripts/modal_deimv2.py --run deimv2_m                             # full fine-tune

Licence note: DEIMv2 is under a non-commercial licence (see the clone's LICENSE.md); it is measured here only.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("DEIMV2_SRC", "D:/cognitix-venvs/deimv2-src"))
COMMIT = "bb2376066a688acf22d3b267aec7bf36a9174cf7"
GPU = os.environ.get("COGNITIX_GPU", "A100-40GB")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "faster-coco-eval==1.8.1", "PyYAML", "tensorboard",
                 "scipy", "calflops", "transformers", "safetensors", "huggingface_hub", "pillow", "onnx==1.17.0")
    .add_local_dir(SRC, "/root/deimv2", ignore=[".git", "outputs", "figures", "*.jpg",
                                                  "configs/deimv2/cognitix_*.yml"])
    .add_local_file(ROOT / "scripts" / "kaggle_job.py", "/root/cognitix/kaggle_job.py")
    .add_local_file(ROOT / "scripts" / "yolo_to_coco.py", "/root/cognitix/yolo_to_coco.py")
    .add_local_file(ROOT / "scripts" / "deimv2_job.py", "/root/cognitix/deimv2_job.py")
)
app = modal.App("cognitix-deimv2", image=image)
data_vol = modal.Volume.from_name("cognitix-data")
runs_vol = modal.Volume.from_name("cognitix-runs")


def loads(path: Path) -> bool:
    """True when a checkpoint file is whole (torch.save is not atomic: a write cut by a stop leaves a broken file)."""
    import torch

    try:
        torch.load(path, map_location="cpu", weights_only=False)  # our own training output
        return True
    except Exception:  # noqa: BLE001  any read error means a cut file
        return False


def keep_good(last: Path) -> None:
    """Copy a whole last.pth to last.good.pth (atomic rename), the fallback if a later write is cut."""
    if last.is_file() and loads(last):
        tmp = last.with_suffix(".good.tmp")
        shutil.copy2(last, tmp)
        tmp.replace(last.with_suffix(".good.pth"))


def commit_every(seconds: float, stop: threading.Event, last: Path, clock) -> None:
    """Commit the volume about every `seconds`, once last.pth has stopped changing; a whole copy goes to
    last.good.pth first, so a commit that still catches a write in progress leaves a checkpoint to resume from."""
    while not stop.wait(seconds):
        prev = None
        while not stop.is_set():
            now = (last.stat().st_mtime, last.stat().st_size) if last.is_file() else None
            if now == prev:
                break
            prev = now
            stop.wait(15.0)
        keep_good(last)
        clock.save()
        runs_vol.commit()


def resume_point(last: Path) -> Path | None:
    """last.pth when it is whole, else the last whole copy, else None (start from the pretrained weights)."""
    good = last.with_suffix(".good.pth")
    for p in (last, good):
        if p.is_file() and loads(p):
            return p
        if p.is_file():
            print(f"{p.name} is cut (stopped mid-write); not resuming from it", flush=True)
    return None


@app.function(gpu=GPU, cpu=8, memory=32768, timeout=20 * 3600, retries=modal.Retries(max_retries=1),
              volumes={"/data": data_vol, "/runs": runs_vol})
def train(run: str, size: str, batch: int, probe_minutes: float, max_hours: float) -> dict:
    sys.path.insert(0, "/root/cognitix")
    import deimv2_job as J
    import kaggle_job
    import yolo_to_coco as Y
    from huggingface_hub import hf_hub_download

    started = time.time()
    clock = kaggle_job.RunClock(Path("/runs") / run)
    kaggle_job.INPUT, kaggle_job.DATA = Path("/data"), Path("/tmp/cognitix/warehouse_v2")
    data = kaggle_job.prepare_data()
    coco = Path("/tmp/cognitix/coco")
    coco.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        c = Y.convert(data, split, J.NAMES)
        (coco / f"instances_{split}.json").write_text(json.dumps(c))
        print(f"{split}: {len(c['images'])} images, {len(c['annotations'])} boxes", flush=True)
    out = Path("/runs") / run
    out.mkdir(parents=True, exist_ok=True)
    src = Path("/root/deimv2")
    cfg = J.write_config(src, size, data / "images", coco, out, batch=batch, workers=8)
    last = out / "last.pth"
    resume = resume_point(last)
    if resume is not None:
        start = ["-r", str(resume)]
    else:
        weights = hf_hub_download(J.HF_WEIGHTS[size], "model.safetensors")
        start = ["-t", str(J.tuning_checkpoint(Path(weights), Path("/tmp/cognitix/tune.pth")))]
    cmd = ["torchrun", "--nproc_per_node=1", "--master_port=7777", "train.py", "-c", str(cfg), "--use-amp",
           "--seed=0", *start]
    print(f"data ready in {time.time() - started:.0f} s, GPU {GPU}: {' '.join(cmd)}", flush=True)
    limit = probe_minutes * 60 if probe_minutes else clock.left(max_hours)  # max_hours covers every attempt
    stop = threading.Event()
    threading.Thread(target=commit_every, args=(300.0, stop, last, clock), daemon=True).start()
    p = subprocess.Popen(cmd, cwd=src, start_new_session=True)  # torchrun and its worker in one process group
    try:
        code = p.wait(timeout=max(60.0, limit))
        status = "finished" if code == 0 else f"failed ({code})"
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGTERM)  # the worker too, not only torchrun
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:  # a stuck trainer must not fail the function (a retry would start over)
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        status = "probe_done" if probe_minutes else "time_up"
    stop.set()
    keep_good(last)  # nothing writes now; a cut last.pth is left out, last.good.pth stays the resume point
    clock.save()
    attempt = {"status": status, "resumed": start[0] == "-r", "wall_s": round(time.time() - started)}
    old = json.loads((out / "result.json").read_text()) if (out / "result.json").is_file() else {}
    result = {"run": run, "size": size, "status": status, "commit": COMMIT, "batch": batch, "gpu": GPU,
              "spent_s": round(clock.spent()), "attempts": [*old.get("attempts", []), attempt]}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    runs_vol.commit()
    return result


@app.function(cpu=8, memory=16384, timeout=3600, volumes={"/runs": runs_vol})
def export(run: str, size: str) -> dict:
    """The best checkpoint (after the no-augmentation stage when there is one) to ONNX with the repository's own
    tools/deployment/export_onnx.py, plus <model>.classes.json for the local onnxruntime runner."""
    sys.path.insert(0, "/root/cognitix")
    import deimv2_job as J

    out = Path("/runs") / run
    best = next((out / n for n in ("best_stg2.pth", "best_stg1.pth", "last.pth") if (out / n).is_file()), None)
    if best is None:
        raise SystemExit(f"no checkpoint in {out}")
    src = Path("/root/deimv2")
    tmp = Path("/tmp/cognitix")
    cfg = J.write_config(src, size, tmp / "images", tmp / "coco", out, batch=1, workers=0)
    subprocess.run(["python", "tools/deployment/export_onnx.py", "-c", str(cfg), "-r", str(best), "--check"],
                   cwd=src, check=True)
    onnx_path = best.with_suffix(".onnx")
    onnx_path.with_suffix(".classes.json").write_text(json.dumps(J.NAMES))
    runs_vol.commit()
    return {"checkpoint": best.name, "onnx": onnx_path.name, "mb": round(onnx_path.stat().st_size / 2**20, 1)}


@app.local_entrypoint()
def main(run: str = "deimv2_m", size: str = "m", batch: int = 32, probe_minutes: float = 0.0,
         max_hours: float = 8.0, export_only: bool = False) -> None:
    head = subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        raise SystemExit(f"{SRC} is at {head or '?'}, expected the reviewed commit {COMMIT}")
    if export_only:
        print(json.dumps(export.remote(run, size), indent=1))
        return
    print(json.dumps(train.remote(run, size, batch, probe_minutes, max_hours), indent=1))

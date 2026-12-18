"""One detector training job on a Kaggle GPU (stage V), safe across Kaggle's session limit.

Kaggle runs a committed notebook in the background for up to about 12 hours and keeps only what is in
/kaggle/working when the run ends normally. So this script:
1. installs the pinned packages (Kaggle's own torch is kept: the trained model does not depend on its patch version),
2. unpacks the training set and checks every file against its SHA-256 list,
3. continues from the previous version's output when that is attached as an input (a checkpoint found there is
   copied back into /kaggle/working),
4. stops the training itself before the time limit and exits normally, so the checkpoints are saved, and writes
   status.json ("finished" or "time_up": run the next version to continue).

The job name comes from the JOB environment variable or the stub notebook that imports this file.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STARTED = time.time()
LIMIT_S = float(os.environ.get("JOB_LIMIT_HOURS", "11")) * 3600  # Kaggle stops GPU sessions at 12 h
WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
DATA = Path("/tmp/cognitix/warehouse_v2")  # unpacked here: writable, so trainers can put label caches next to labels
PACKAGES = {"rfdetr": ["rfdetr[train,onnx]==1.13.2"], "dfine": ["transformers==5.27.1", "accelerate"],
            "yolo": ["ultralytics==8.4.225", "onnx==1.23.2"]}
JOBS = {
    "rfdetr_medium": {"family": "rfdetr", "out": "rfdetr_medium",
                      "args": ["--size", "medium", "--epochs", "40", "--patience", "8"]},
    "dfine_medium": {"family": "dfine", "out": "dfine_medium",
                     "args": ["--ckpt", "ustc-community/dfine-medium-obj2coco", "--epochs", "24", "--patience", "4"],
                     # one GPU: the HF Trainer would wrap the model in nn.DataParallel on Kaggle's two T4s, which
                     # splits the images but not D-FINE's denoising queries (crashed: "Expected size 8 but got size 4")
                     "gpus": "0"},
    "yolo11s_960": {"family": "yolo", "out": "yolo11s_960",  # small objects: the finalist at a larger input
                    "args": ["--model", "yolo11s.pt", "--imgsz", "960", "--device", "0,1"]},
    "yolo11s_640_rfs": {"family": "yolo", "out": "yolo11s_640_rfs",  # forklifts: rare-class repeats, same input
                        "args": ["--model", "yolo11s.pt", "--imgsz", "640", "--device", "0,1", "--rfs", "0.3"]},
}


def log(msg: str) -> None:
    print(f"[{(time.time() - STARTED) / 60:6.1f} min] {msg}", flush=True)


def find(name: str) -> Path:
    hits = sorted(INPUT.rglob(name))
    if not hits:
        raise SystemExit(f"{name} not found under {INPUT}: attach the cognitix datasets")
    return hits[0]


def prepare_data() -> Path:
    """The training set, unpacked (or already extracted by Kaggle) and checked file by file."""
    sums = json.loads(find("sha256.json").read_text())
    zips = sorted(INPUT.rglob("warehouse_v2.zip"))
    if zips:
        if not DATA.is_dir():
            with zipfile.ZipFile(zips[0]) as z:
                z.extractall(DATA)
        root = DATA
    else:  # Kaggle extracted the archive itself
        root = find("manifest-loco.jsonl").parent

    def check(rel: str) -> bool:
        """Read once, verify, and copy into the writable DATA when the source is Kaggle's read-only input."""
        src = root / rel
        if not src.is_file():
            return False
        data = src.read_bytes()
        if root != DATA:
            (DATA / rel).parent.mkdir(parents=True, exist_ok=True)
            (DATA / rel).write_bytes(data)
        return hashlib.sha256(data).hexdigest() == sums[rel]

    with ThreadPoolExecutor(32) as pool:  # the input disk is network storage: many reads in flight
        ok = dict(zip(sums, pool.map(check, sums)))
    bad = [rel for rel, good in ok.items() if not good]
    if bad:
        raise SystemExit(f"{len(bad)} of {len(sums)} files missing or changed, e.g. {bad[:3]}")
    log(f"training set checked: {len(sums)} files")
    ds = DATA
    names = ["person", "forklift", "pallet_truck", "humanoid_robot", "mobile_robot"]
    (ds / "data.yaml").write_text(f"path: {ds}\ntrain: images/train\nval: images/val\nnames:\n"
                                  + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    return ds


def restore(out: Path) -> bool:
    """Copy the previous output folder back, when one is attached; True when there is a checkpoint. With several
    previous versions attached, the one with the newest checkpoint."""
    def newest(d: Path) -> float:
        marks = [*d.rglob("*.ckpt"), *d.glob("checkpoint-*"), *d.rglob("last.pt")]
        return max((m.stat().st_mtime for m in marks), default=-1.0)

    found = [(newest(p), p) for p in INPUT.rglob(out.name) if p.is_dir() and p != out]
    found = [(t, p) for t, p in found if t >= 0]
    if not found:
        return False
    prev = max(found)[1]
    shutil.copytree(prev, out, dirs_exist_ok=True)
    log(f"continuing from {prev}")
    return True


def rfdetr_checkpoint(out: Path) -> Path | None:
    """What rfdetr resumes from: last.ckpt (rewritten every epoch), else the newest periodic checkpoint."""
    ckpts = sorted(out.rglob("*.ckpt"), key=lambda p: (p.name == "last.ckpt", p.stat().st_mtime))
    return ckpts[-1] if ckpts else None


class RunClock:
    """Wall time a run has used over all its attempts (a cloud retry, a restart after the client died), kept next to
    its checkpoints, so one --max-hours bounds the whole run rather than each attempt."""

    def __init__(self, out: Path) -> None:
        self.path = out / "clock.json"
        self.before = json.loads(self.path.read_text())["spent_s"] if self.path.is_file() else 0.0
        self.started = time.time()

    def spent(self) -> float:
        return self.before + time.time() - self.started

    def left(self, max_hours: float) -> float:
        return max(0.0, max_hours * 3600 - self.spent())

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"spent_s": round(self.spent(), 1)}))


def run(cmd: list[str], gpus: str | None = None) -> str:
    """Run the trainer; stop it before the session limit. 'finished' or 'time_up'."""
    left = LIMIT_S - (time.time() - STARTED)
    log(f"training, {left / 3600:.1f} h left: {' '.join(cmd)}")
    env = {**os.environ, **({"CUDA_VISIBLE_DEVICES": gpus} if gpus is not None else {})}
    p = subprocess.Popen(cmd, start_new_session=True, env=env)
    try:
        code = p.wait(timeout=max(60.0, left))
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGINT)  # let the trainer close its files
        try:
            p.wait(timeout=300)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
        return "time_up"
    if code != 0:
        raise SystemExit(f"trainer failed with exit code {code}")
    return "finished"


def main(job: str) -> None:
    spec = JOBS[job]
    code = find("kaggle_job.py").parent
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES[spec["family"]]], check=True)
    ds = prepare_data()
    out = WORK / spec["out"]
    resumed = restore(out)
    cmd = [sys.executable, str(code / f"train_{spec['family']}.py"), "--data", str(ds), "--out", str(out),
           *spec["args"]]
    if resumed and spec["family"] == "rfdetr":
        ckpt = rfdetr_checkpoint(out)
        resumed = ckpt is not None
        cmd += ["--resume", str(ckpt)] if ckpt else []
    elif resumed:
        cmd += ["--resume"]
    status = run(cmd, spec.get("gpus"))
    (WORK / "status.json").write_text(json.dumps({"job": job, "status": status, "resumed": resumed,
                                                  "hours": round((time.time() - STARTED) / 3600, 2)}))
    log(f"status: {status}")


if __name__ == "__main__":
    main(os.environ["JOB"])

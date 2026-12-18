"""Cache a detector's boxes on a benchmark set on a Modal GPU instead of the laptop (stage V, detector comparison).

The same `bench_events.py detect` (the package's ONNX runtime, YOLO-format output) or `detect_native.py` (DEIMv2
ONNX) runs in the container; only the data paths differ. The set's videos and ground truth live in the volume
`cognitix-data` under paiss/ (the layout of data/external/benchmark/), the model and the resulting cache in
`cognitix-runs`. The cache key records the device ("cuda"), not the GPU model: boxes from an A100 and from the laptop
GPU can differ by float rounding, which is noted in the report.

    modal volume put cognitix-data data/external/benchmark/paiss/MTMC_Tracking_2026/train/Warehouse_010 \\
        /paiss/MTMC_Tracking_2026/train/Warehouse_010                      # once per scene of the set
    modal run --detach scripts/modal_bench.py --set warehouse-val --model yolo11m_640/train/weights/best.onnx \\
        --classes person,forklift,pallet_truck,humanoid_robot,mobile_robot --out dets/warehouse-val-v2-m640-cuda
    modal volume get cognitix-runs dets/warehouse-val-v2-m640-cuda data/bench/dets/

meta.json then names the model by its container path; the path is not part of the cache key (the SHA-256 is), so
point "model" at the local copy of the same file before `compare_detectors.py speed` reads it.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get("COGNITIX_GPU", "L4")  # inference only: a small GPU is enough

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libglib2.0-0")
    .pip_install("numpy==2.5.5", "opencv-python-headless==5.1.0.95", "onnxruntime-gpu[cuda,cudnn]==1.32.0")
    .add_local_dir(ROOT / "backend" / "cognitix", "/root/repo/backend/cognitix")
    .add_local_dir(ROOT / "benchmarks", "/root/repo/benchmarks")
    .add_local_file(ROOT / "scripts" / "bench_events.py", "/root/repo/scripts/bench_events.py")
    .add_local_file(ROOT / "scripts" / "detect_native.py", "/root/repo/scripts/detect_native.py")
    .add_local_file(ROOT / "scripts" / "dataset_manifest.py", "/root/repo/scripts/dataset_manifest.py")  # splits
)
app = modal.App("cognitix-bench", image=image)
data_vol = modal.Volume.from_name("cognitix-data")
runs_vol = modal.Volume.from_name("cognitix-runs")


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=6 * 3600, volumes={"/data": data_vol, "/runs": runs_vol})
def detect(set_name: str, model: str, classes: list[str], imgsz: int, out: str, runtime: str,
           tiling: dict | None = None) -> dict:
    sys.path.insert(0, "/root/repo/scripts")
    import bench_events as E

    E.DATA = Path("/data")
    E.PAISS = E.DATA / "paiss" / "MTMC_Tracking_2026"
    E.MEVA = E.DATA / "meva"
    model_path, out_path = Path("/runs") / model, Path("/runs") / out
    started = time.time()
    stop = threading.Event()

    def commit_every(seconds: float = 300.0) -> None:  # finished clips are renamed into place whole: safe to commit
        while not stop.wait(seconds):
            runs_vol.commit()

    threading.Thread(target=commit_every, daemon=True).start()
    if runtime == "onnx":
        E.detect(set_name, model_path, classes, imgsz, out_path, device="cuda", tiling=tiling)
    else:
        import detect_native as N

        N.run(set_name, N.make_runner(runtime, model_path, imgsz, "cuda"), model_path, imgsz, out_path, "cuda")
    stop.set()
    runs_vol.commit()
    meta = json.loads((out_path / "meta.json").read_text())
    return {"out": out, "clips": len(list(out_path.glob("*.jsonl"))), "key": meta["key"], "gpu": GPU,
            "wall_s": round(time.time() - started)}


@app.local_entrypoint()
def main(set: str, model: str, out: str, classes: str = "", imgsz: int = 640, runtime: str = "onnx",
         tile: int = 0, tile_overlap: float = 0.2) -> None:
    if runtime not in ("onnx", "deimv2-onnx"):  # the image carries onnxruntime only
        raise SystemExit(f"runtime {runtime!r} is not in this image: onnx or deimv2-onnx")
    names = [c for c in classes.split(",") if c]
    if runtime == "onnx" and not names:
        raise SystemExit("--classes is needed for an ONNX model (the class order it was exported with)")
    if tile and runtime != "onnx":
        raise SystemExit("tiling is the package runtime's: --runtime onnx")
    if tile and not (tile >= 64 and 0.0 <= tile_overlap <= 0.9):
        raise SystemExit("--tile needs 64 px or more and --tile-overlap 0..0.9")
    tiling = {"tile": tile, "overlap": tile_overlap} if tile else None
    print(json.dumps(detect.remote(set, model, names, imgsz, out, runtime, tiling), indent=1))

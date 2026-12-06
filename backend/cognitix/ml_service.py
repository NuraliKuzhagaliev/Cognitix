"""Train and Deploy stages: wire the local YOLO trainer and the CPU edge runtime into project jobs."""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import agents, config, db, jobs, llm, service, tiling


def _latest_dataset(pid: str) -> dict:
    ds = service.list_datasets(pid)
    if not ds:
        raise service.Invalid("Build a dataset version in Validate first.")
    return ds[0]


def training_status(pid: str) -> dict:
    from .ml import train

    runs = db.all_rows("SELECT * FROM runs WHERE project_id=? AND kind IN ('train','package') ORDER BY created_at DESC", pid)
    return {
        "ultralytics_available": train.ultralytics_available(),
        "runs": [{"id": r["id"], "kind": r["kind"], "meta": db.loads(r["meta_json"]), "created_at": r["created_at"]}
                 for r in runs],
        "datasets": service.list_datasets(pid),
    }


# Train until validation stops improving: the epoch count is a ceiling, `patience` epochs without a better validation
# score end the run, and the hour limit only catches a run that goes far beyond any expected length. Small projects
# finish in minutes, a 1000-photo set in a few hours on a laptop CPU, much faster on a GPU.
TRAIN_EPOCHS_MAX = 300
TRAIN_PATIENCE = 25
TRAIN_MAX_HOURS = 12.0


TILING_MODES = ("auto", "on", "off")


def start_training(pid: str, epochs: int | None = None, use_engineer: bool = False, max_hours: float | None = None,
                   patience: int | None = None, tiling: str = "auto") -> dict:
    if tiling not in TILING_MODES:
        raise service.Invalid("tiling must be auto, on or off.")
    ds = _latest_dataset(pid)
    if ds["stats"].get("boxes", 0) < 1:
        raise service.Invalid("The dataset has no boxes.")
    return jobs.start(pid, "train", {"dataset_version": ds["version"],
                                     "epochs": max(1, min(1000, int(epochs or TRAIN_EPOCHS_MAX))),
                                     "patience": max(1, min(100, int(patience or TRAIN_PATIENCE))),
                                     "use_engineer": bool(use_engineer),
                                     "max_hours": float(max_hours or TRAIN_MAX_HOURS),
                                     "tiling": tiling})


@jobs.register("train")
def _job_train(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    from .ml import train

    version = int(params["dataset_version"])
    ds_dir = service.dataset_dir(pid, version)
    epochs, imgsz, plan = int(params["epochs"]), 640, None
    if params.get("use_engineer"):
        ctx.progress(0, epochs, "Claude ML engineer is choosing the architecture and settings")
        ds = _latest_dataset(pid)
        project = service.get_project(pid)
        try:
            plan = agents.plan_training(pid, project["spec"], ds["stats"]).data
        except llm.LlmError as e:
            plan = {"error": str(e)}
        if plan and plan.get("architecture") not in (None, "yolo"):
            raise service.Invalid("This version supports detection (YOLO) only.")
    # Small objects on large frames: train on tiles (plus the full frames) and run the package on tiles too.
    tplan = tiling.plan(ds_dir, imgsz, str(params.get("tiling") or "auto"))
    train_dir = ds_dir
    if tplan:
        train_dir = ds_dir.parent / f"v{version}-tiles{tplan['tile']}"
        if not (train_dir / "data.yaml").is_file():  # a resumed job reuses the tiles it was trained on
            ctx.progress(0, epochs, f"Small objects ({tplan['tiny_share']:.0%} of boxes): cutting frames into "
                                    f"{tplan['tile']}-px tiles")
            tplan["dataset"] = tiling.tile_dataset(ds_dir, train_dir, tplan["tile"], tplan["overlap"])
    # One folder per job: a resumed job (after a crash or restart) continues from the last checkpoint in it.
    run_dir = service.project_dir(pid) / "train" / f"ds{version}-{ctx.job_id}"
    device = train.default_device()
    patience = int(params.get("patience") or TRAIN_PATIENCE)
    max_hours = float(params.get("max_hours") or TRAIN_MAX_HOURS)
    where = "GPU" if device != "cpu" else "CPU"
    ctx.progress(0, epochs, f"Training YOLO on {where} until validation stops improving")
    clock: dict[str, float] = {}

    def on_epoch(p: dict) -> None:
        m = p.get("metrics", {})
        n = int(p["epoch"])
        # Time per epoch from epochs finished in this process (a resumed run starts mid-way).
        now = time.monotonic()
        clock.setdefault("t0", now)
        clock.setdefault("n0", n)
        per_epoch = (now - clock["t0"]) / max(1, n - clock["n0"]) if n > clock["n0"] else 0.0
        ctx.progress(n, int(p["epochs"]),
                     f"Epoch {n} (up to {p['epochs']}; stops after {patience} epochs without improvement)",
                     map50=m.get("metrics/mAP50(B)"), epoch_s=round(per_epoch, 1),
                     eta_max_s=round(per_epoch * (int(p["epochs"]) - n)))

    weights_dir = config.DATA_DIR / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    base = weights_dir / "yolo11n.pt"
    result = train.train_yolo(train_dir, run_dir, epochs=epochs, patience=patience, imgsz=imgsz, device=device,
                              base_weights=str(base) if base.exists() else "yolo11n.pt", progress=on_epoch,
                              max_hours=max_hours)
    downloaded = Path("yolo11n.pt")
    if not base.exists() and downloaded.exists():
        downloaded.replace(base)
    ds_classes = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))["classes"]
    ctx.progress(epochs, epochs, "Measuring the model on the full validation frames, as the package will run it")
    full_eval = tiling.evaluate_full_frames(Path(result["onnx"]), ds_classes, ds_dir, imgsz, tplan)
    meta = {**result, "dataset_version": version, "max_hours": max_hours, "engineer_plan": plan, "classes": ds_classes,
            "tiling": tplan, "full_frame_eval": full_eval}
    rid = db.new_id("run")
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "train", db.dumps(meta), db.now())
    service.update_project(pid, stage="deploy")
    return {"run_id": rid, **{k: meta[k] for k in ("metrics", "epochs", "best_epoch", "stop_reason", "duration_s", "device",
                                                  "dataset_version", "tiling", "full_frame_eval")}}


def _classes(pid: str) -> list[str]:
    spec = service.get_project(pid)["spec"] or {}
    return [o["name"] for o in spec.get("objects", [])]


def _latest_train(pid: str) -> tuple[str, dict]:
    row = db.one("SELECT * FROM runs WHERE project_id=? AND kind='train' ORDER BY created_at DESC LIMIT 1", pid)
    if not row:
        raise service.Invalid("No trained model yet. Run training in Train.")
    return row["id"], db.loads(row["meta_json"])


def start_package(pid: str) -> dict:
    _latest_train(pid)
    project = service.get_project(pid)
    if not project["zone"] and project["media_kind"] == "video":
        raise service.Invalid("Draw the zone on a frame first: it is part of the rules package.")
    return jobs.start(pid, "package", {})


@jobs.register("package")
def _job_package(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    from .ml import package, runtime

    train_id, meta = _latest_train(pid)
    project = service.get_project(pid)
    photos = project["media_kind"] == "images"
    src = None if photos else service._video_info(pid)[0]
    images = [Path(r["path"]) for r in db.all_rows("SELECT path FROM frames WHERE project_id=? ORDER BY frame_no", pid)]
    n = db.one("SELECT COUNT(*) n FROM runs WHERE project_id=? AND kind='package'", pid)["n"] + 1
    version = f"{n}.0.0"
    ctx.progress(0, 3, "Building the package: model, preprocessing, classes, rules")
    out = service.project_dir(pid) / "packages" / f"cognitix-{pid}-{version}.zip"
    train_meta = {k: meta.get(k) for k in ("metrics", "epochs", "imgsz", "ultralytics_version", "duration_s")}
    train_meta["base_weights"] = Path(str(meta.get("base_weights", ""))).name  # no local paths in the package
    pkg = package.build_package(out, version=version, onnx_path=Path(meta["onnx"]), classes=meta["classes"],
                                imgsz=int(meta["imgsz"]), zone=None if photos else project["zone"],
                                rule=None if photos else project["rule"],
                                dataset_version=str(meta["dataset_version"]), train_meta=train_meta,
                                tiling=meta.get("tiling"))
    ctx.progress(1, 3, f"Measuring latency on this CPU (150 {'photos' if photos else 'frames of the project video'})")
    tiles = meta.get("tiling")
    bench = runtime.benchmark(Path(meta["onnx"]), meta["classes"], src, imgsz=int(meta["imgsz"]), max_frames=150,
                              images=images if photos else None, tiling=tiles)
    if photos:
        ctx.progress(2, 3, "Running the package on the project photos: detections per image")
        run = runtime.run_images(Path(meta["onnx"]), meta["classes"], images, imgsz=int(meta["imgsz"]), tiling=tiles)
        edge_run = {"events": [], "frames": run["images"], "detections": run["counts"], "latency": run["latency"]}
    else:
        ctx.progress(2, 3, "Running the package: detector → tracker → zone rule")
        run = runtime.run_video(Path(meta["onnx"]), meta["classes"], src, zone=project["zone"], rule=project["rule"],
                                imgsz=int(meta["imgsz"]), max_frames=None, tiling=tiles)
        edge_run = {"events": run["events"], "frames": run["frames"], "latency": run["latency"]}
    rid = db.new_id("run")
    result = {"version": version, "package": {k: pkg[k] for k in ("size_bytes", "sha256", "files")},
              "benchmark": bench, "edge_run": edge_run,
              "train_run": train_id, "zone_version": project["zone_version"], "rule_version": project["rule_version"]}
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "package", db.dumps({**result, "path": pkg["path"]}), db.now())
    ctx.progress(3, 3, "Done")
    return result


def package_zip(pid: str, run_id: str) -> Path:
    row = db.one("SELECT meta_json FROM runs WHERE id=? AND project_id=? AND kind='package'", run_id, pid)
    if not row:
        raise service.NotFound(run_id)
    return Path(db.loads(row["meta_json"])["path"])

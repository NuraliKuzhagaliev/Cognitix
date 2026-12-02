"""Train and Deploy stages: wire the local YOLO trainer and the CPU edge runtime into project jobs."""

from __future__ import annotations

from pathlib import Path

from . import agents, config, db, jobs, llm, service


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


def start_training(pid: str, epochs: int, use_engineer: bool, time_budget_min: float | None = None) -> dict:
    ds = _latest_dataset(pid)
    if ds["stats"].get("boxes", 0) < 1:
        raise service.Invalid("The dataset has no boxes.")
    return jobs.start(pid, "train", {"dataset_version": ds["version"], "epochs": max(1, min(200, int(epochs))),
                                     "use_engineer": bool(use_engineer),
                                     "time_budget_min": time_budget_min})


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
    run_dir = service.project_dir(pid) / "train" / f"ds{version}-{db.new_id('r')}"
    ctx.progress(0, epochs, "Training YOLO on CPU (the first run downloads yolo11n.pt)")

    def on_epoch(p: dict) -> None:
        m = p.get("metrics", {})
        ctx.progress(int(p["epoch"]), int(p["epochs"]), f"Epoch {p['epoch']} of {p['epochs']}",
                     map50=m.get("metrics/mAP50(B)"))

    weights_dir = config.DATA_DIR / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    base = weights_dir / "yolo11n.pt"
    budget = params.get("time_budget_min")
    result = train.train_yolo(ds_dir, run_dir, epochs=epochs, imgsz=imgsz,
                              base_weights=str(base) if base.exists() else "yolo11n.pt", progress=on_epoch,
                              time_hours=float(budget) / 60 if budget else None)
    downloaded = Path("yolo11n.pt")
    if not base.exists() and downloaded.exists():
        downloaded.replace(base)
    meta = {**result, "dataset_version": version, "time_budget_min": budget, "engineer_plan": plan, "classes": _classes(pid)}
    rid = db.new_id("run")
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "train", db.dumps(meta), db.now())
    service.update_project(pid, stage="deploy")
    return {"run_id": rid, **{k: meta[k] for k in ("metrics", "epochs", "duration_s", "device", "dataset_version")}}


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
    if not project["zone"]:
        raise service.Invalid("Draw the zone on a frame first: it is part of the rules package.")
    return jobs.start(pid, "package", {})


@jobs.register("package")
def _job_package(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    from .ml import package, runtime

    train_id, meta = _latest_train(pid)
    project = service.get_project(pid)
    src, _info = service._video_info(pid)
    n = db.one("SELECT COUNT(*) n FROM runs WHERE project_id=? AND kind='package'", pid)["n"] + 1
    version = f"{n}.0.0"
    ctx.progress(0, 3, "Building the package: model, preprocessing, classes, rules")
    out = service.project_dir(pid) / "packages" / f"cognitix-{pid}-{version}.zip"
    train_meta = {k: meta.get(k) for k in ("metrics", "epochs", "imgsz", "ultralytics_version", "duration_s")}
    train_meta["base_weights"] = Path(str(meta.get("base_weights", ""))).name  # no local paths in the package
    pkg = package.build_package(out, version=version, onnx_path=Path(meta["onnx"]), classes=meta["classes"],
                                imgsz=int(meta["imgsz"]), zone=project["zone"], rule=project["rule"],
                                dataset_version=str(meta["dataset_version"]), train_meta=train_meta)
    ctx.progress(1, 3, "Measuring latency on this CPU (150 frames of the project video)")
    bench = runtime.benchmark(Path(meta["onnx"]), meta["classes"], src, imgsz=int(meta["imgsz"]), max_frames=150)
    ctx.progress(2, 3, "Running the package: detector → tracker → zone rule")
    run = runtime.run_video(Path(meta["onnx"]), meta["classes"], src, zone=project["zone"], rule=project["rule"],
                            imgsz=int(meta["imgsz"]), max_frames=None)
    rid = db.new_id("run")
    result = {"version": version, "package": {k: pkg[k] for k in ("size_bytes", "sha256", "files")},
              "benchmark": bench, "edge_run": {"events": run["events"], "frames": run["frames"],
                                               "latency": run["latency"]},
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

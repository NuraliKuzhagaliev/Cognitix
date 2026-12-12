"""Train and Deploy stages: wire the local YOLO trainer and the CPU edge runtime into project jobs."""

from __future__ import annotations

import csv
import json
import math
import time
import zipfile
from pathlib import Path

from . import config, dataset_health, db, events, gate, jobs, service, tiling, train_plan


def _latest_dataset(pid: str) -> dict:
    ds = service.list_datasets(pid)
    if not ds:
        raise service.Invalid("Build a dataset version in Validate first.")
    return ds[0]


def health(pid: str, version: int | None = None) -> dict:
    """Health check of a dataset version (the latest by default): balance, empty frames, tiny boxes, duplicates."""
    project = service.get_project(pid)  # an unknown project is 404, not "build a dataset first"
    datasets = service.list_datasets(pid)
    ds = next((d for d in datasets if version is None or d["version"] == version), None)
    if ds is None:
        raise service.Invalid("Build a dataset version in Validate first.") if version is None else service.NotFound(
            f"v{version}")
    media = "images" if project["media_kind"] == "images" else "video"
    try:
        result = dataset_health.check(service.dataset_dir(pid, ds["version"]), _dataset_task(ds["stats"]), media)
    except (OSError, KeyError, ValueError, TypeError, csv.Error) as e:
        raise service.Invalid("The dataset version's files are missing or damaged: build a new version in "
                              "Validate.") from e
    return {"dataset_version": ds["version"], **result}


def _torch_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None


def training_status(pid: str) -> dict:
    from .ml import train

    runs = db.all_rows("SELECT * FROM runs WHERE project_id=? AND kind IN ('train','package') ORDER BY created_at DESC", pid)
    task = service.get_project(pid)["task"]
    return {
        "ultralytics_available": train.ultralytics_available(),
        # Classification and segmentation train with torchvision alone; detection needs ultralytics.
        "can_train": train.ultralytics_available() if task == "detection" else _torch_available(),
        "plan": train_plan.latest(pid),
        "compare": compare_runs(pid),
        "catalog": train_plan.catalog(task),
        "plan_estimate_usd": train_plan.PLAN_ESTIMATE_USD,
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
CLS_EPOCHS_MAX = 100  # classifiers on a few hundred crops converge in tens of epochs
CLS_PATIENCE = 15
SEG_EPOCHS_MAX = 300  # U-Net: a few hundred to a few thousand masked images, stopped by val mIoU
SEG_PATIENCE = 25


TILING_MODES = ("auto", "on", "off")


def _dataset_task(stats: dict) -> str:
    """The task a dataset version was built for, from its stats: segmentation and newer detection versions record
    it, classification versions count crops per class, older detection versions record nothing."""
    return str(stats.get("task") or ("classification" if "per_class" in stats else "detection"))


def start_training(pid: str, epochs: int | None = None, max_hours: float | None = None, patience: int | None = None,
                   tiling: str = "auto", arch: str | None = None, imgsz: int | None = None,
                   plan_id: str | None = None) -> dict:
    """Without a plan: the task's default model and size (the user's epochs, patience and tiling). With an approved
    plan (`plan_id`, see train_plan.decide): its model, size and settings."""
    if tiling not in TILING_MODES:
        raise service.Invalid("tiling must be auto, on or off.")
    ds = _latest_dataset(pid)
    task = service.get_project(pid)["task"]
    default = train_plan.catalog(task)["default"]
    model = train_plan.validate(task, {"architecture": arch or default["architecture"],
                                       "imgsz": imgsz or default["imgsz"],
                                       "tiling": tiling if task == "detection" else "off"})
    chosen = {"arch": model["architecture"], "imgsz": model["imgsz"], "plan_id": plan_id}
    ds_task = _dataset_task(ds["stats"])
    if ds_task != task:
        raise service.Invalid(f"The latest dataset version was built for {ds_task}, the project is now {task}: build "
                              "a new dataset version in Validate.")
    classify = task == "classification"
    segment = task == "segmentation"
    if segment:
        st = ds["stats"]
        if st.get("mask_images_train", 0) < 1 or st.get("mask_images_val", 0) < 1:
            raise service.Invalid("Segmentation needs masked frames in both train and val. Make masks on reviewed "
                                  "frames near the end too (Validate, Masks for reviewed boxes).")
        return jobs.start(pid, "train", {"dataset_version": ds["version"],
                                         "epochs": max(1, min(1000, int(epochs or SEG_EPOCHS_MAX))),
                                         "patience": max(1, min(100, int(patience or SEG_PATIENCE))),
                                         "max_hours": float(max_hours or TRAIN_MAX_HOURS), "tiling": "off",
                                         **chosen})
    if classify:
        st = ds["stats"]
        if st.get("train", 0) < 1 or st.get("val", 0) < 1:
            raise service.Invalid("The dataset needs reviewed frames in both train and val.")
        if sum(1 for c in (st.get("per_class") or {}).values() if c["train"]) < 2:
            raise service.Invalid("Training needs examples of at least two classes.")
        # A one-class validation block scores a constant model at 100%: early stopping would pick it.
        if sum(1 for c in (st.get("per_class") or {}).values() if c["val"]) < 2:
            raise service.Invalid("Validation (the end of the video) has frames of only one class, so the score would "
                                  "mean nothing. Review frames of the other class near the end, or add a clip with it.")
    elif ds["stats"].get("boxes", 0) < 1:
        raise service.Invalid("The dataset has no boxes.")
    ceiling = CLS_EPOCHS_MAX if classify else TRAIN_EPOCHS_MAX
    return jobs.start(pid, "train", {"dataset_version": ds["version"],
                                     "epochs": max(1, min(1000, int(epochs or ceiling))),
                                     "patience": max(1, min(100, int(patience or (CLS_PATIENCE if classify
                                                                                    else TRAIN_PATIENCE)))),
                                     "max_hours": float(max_hours or TRAIN_MAX_HOURS),
                                     "tiling": "off" if classify else tiling, **chosen})


def _train_classifier(pid: str, params: dict, ctx: jobs.JobContext, version: int, ds_dir: Path) -> dict:
    from .ml import classify, train

    epochs, patience = int(params["epochs"]), int(params.get("patience") or CLS_PATIENCE)
    max_hours = float(params.get("max_hours") or TRAIN_MAX_HOURS)
    arch = str(params.get("arch") or "resnet18")
    device = train.default_device()
    run_dir = service.project_dir(pid) / "train" / f"ds{version}-{ctx.job_id}"
    ctx.progress(0, epochs, f"Training the classifier ({arch}) on {'GPU' if device != 'cpu' else 'CPU'} "
                            "until validation stops improving")

    def on_epoch(p: dict) -> None:
        m = p["metrics"]
        ctx.progress(int(p["epoch"]), int(p["epochs"]),
                     f"Epoch {p['epoch']} (up to {p['epochs']}; stops after {patience} epochs without improvement)",
                     accuracy=m["accuracy"], balanced_accuracy=m["balanced_accuracy"])

    result = classify.train_classifier(ds_dir, run_dir, epochs=epochs, patience=patience, device=device,
                                       progress=on_epoch, max_hours=max_hours, arch=arch)
    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = {**result, "dataset_version": version, "max_hours": max_hours, "engineer_plan": None,
            "plan": train_plan.summary(pid, params.get("plan_id")), "region": manifest["region"], "polygon": manifest.get("polygon"), "tiling": None,
            "full_frame_eval": None}
    rid = db.new_id("run")
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "train", db.dumps(meta), db.now())
    service.update_project(pid, stage="deploy")
    return {"run_id": rid, **{k: meta[k] for k in ("metrics", "epochs", "best_epoch", "stop_reason", "duration_s", "device",
                                                  "dataset_version", "task")}}


def _train_segmenter(pid: str, params: dict, ctx: jobs.JobContext, version: int, ds_dir: Path) -> dict:
    from .ml import segment, train

    epochs, patience = int(params["epochs"]), int(params.get("patience") or SEG_PATIENCE)
    max_hours = float(params.get("max_hours") or TRAIN_MAX_HOURS)
    arch, imgsz = str(params.get("arch") or segment.ARCH), int(params.get("imgsz") or segment.IMGSZ)
    device = train.default_device()
    run_dir = service.project_dir(pid) / "train" / f"ds{version}-{ctx.job_id}"
    ctx.progress(0, epochs, f"Training the segmenter ({arch}, {imgsz} px) on {'GPU' if device != 'cpu' else 'CPU'} "
                            "until validation mean IoU stops improving")
    clock: dict[str, float] = {}

    def on_epoch(p: dict) -> None:
        m, n = p["metrics"], int(p["epoch"])
        now = time.monotonic()
        clock.setdefault("t0", now)
        clock.setdefault("n0", n)
        per_epoch = (now - clock["t0"]) / max(1, n - clock["n0"]) if n > clock["n0"] else 0.0
        ctx.progress(n, int(p["epochs"]),
                     f"Epoch {n} (up to {p['epochs']}; stops after {patience} epochs without improvement)",
                     miou=m["miou"], pixel_accuracy=m["pixel_accuracy"], epoch_s=round(per_epoch, 1))

    # 8 images per step fit the default U-Net at 512 in 3.3 GB (measured); a deeper encoder or larger input halves it.
    batch = 8 if arch == segment.ARCH and imgsz <= segment.IMGSZ else 4
    result = segment.train_segmenter(ds_dir, run_dir, epochs=epochs, patience=patience, device=device,
                                     progress=on_epoch, max_hours=max_hours, arch=arch, imgsz=imgsz, batch=batch)
    meta = {**result, "dataset_version": version, "max_hours": max_hours, "engineer_plan": None,
            "plan": train_plan.summary(pid, params.get("plan_id")), "tiling": None, "full_frame_eval": None}
    rid = db.new_id("run")
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "train", db.dumps(meta), db.now())
    service.update_project(pid, stage="deploy")
    return {"run_id": rid, **{k: meta[k] for k in ("metrics", "epochs", "best_epoch", "stop_reason", "duration_s", "device",
                                                  "dataset_version", "task")}}


@jobs.register("train")
def _job_train(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    from .ml import train

    version = int(params["dataset_version"])
    ds_dir = service.dataset_dir(pid, version)
    ds_task = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8")).get("task")
    if ds_task == "classification":
        return _train_classifier(pid, params, ctx, version, ds_dir)
    if ds_task == "segmentation":
        return _train_segmenter(pid, params, ctx, version, ds_dir)
    epochs, imgsz = int(params["epochs"]), int(params.get("imgsz") or 640)
    arch = str(params.get("arch") or "yolo11n")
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
    ctx.progress(0, epochs, f"Training {arch} ({imgsz} px) on {where} until validation stops improving")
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
    base = weights_dir / f"{arch}.pt"  # Ultralytics fetches the official weights on first use
    result = train.train_yolo(train_dir, run_dir, epochs=epochs, patience=patience, imgsz=imgsz, device=device,
                              base_weights=str(base) if base.exists() else f"{arch}.pt", progress=on_epoch,
                              max_hours=max_hours, batch=yolo_batch(arch, imgsz, device))
    downloaded = Path(f"{arch}.pt")
    if not base.exists() and downloaded.exists():
        downloaded.replace(base)
    ds_classes = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))["classes"]
    ctx.progress(epochs, epochs, "Measuring the model on the full validation frames, as the package will run it")
    full_eval = tiling.evaluate_full_frames(Path(result["onnx"]), ds_classes, ds_dir, imgsz, tplan)
    meta = {**result, "dataset_version": version, "max_hours": max_hours, "engineer_plan": None, "arch": arch,
            "plan": train_plan.summary(pid, params.get("plan_id")), "classes": ds_classes,
            "tiling": tplan, "full_frame_eval": full_eval}
    rid = db.new_id("run")
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "train", db.dumps(meta), db.now())
    service.update_project(pid, stage="deploy")
    return {"run_id": rid, **{k: meta[k] for k in ("metrics", "epochs", "best_epoch", "stop_reason", "duration_s", "device",
                                                  "dataset_version", "tiling", "full_frame_eval")}}


def yolo_batch(arch: str, imgsz: int, device: str) -> int | float:
    """16 images per step for the default yolo11n at 640 (every measured run). A bigger model or input on a GPU
    lets Ultralytics size the batch to 60% of the GPU memory: yolo11s at 960 with 16 images needs 9.6 GB, more than a
    laptop's 8 GB, and the spill into shared memory ended in a cuDNN failure (measured)."""
    if device == "cpu" or (arch == "yolo11n" and imgsz <= 640):
        return 16
    return 0.6


def _classes(pid: str) -> list[str]:
    spec = service.get_project(pid)["spec"] or {}
    return [o["name"] for o in spec.get("objects", [])]


def _latest_train(pid: str) -> tuple[str, dict]:
    row = db.one("SELECT * FROM runs WHERE project_id=? AND kind='train' ORDER BY created_at DESC LIMIT 1", pid)
    if not row:
        raise service.Invalid("No trained model yet. Run training in Train.")
    return row["id"], db.loads(row["meta_json"])


# The validation score each task ranks its runs by: detection mAP50-95 (stricter than mAP50, what Ultralytics' fitness
# mostly weighs), classification balanced accuracy (a rare class counts as much as a frequent one), segmentation mean
# IoU. Runs are only ranked against runs scored on the same validation frames, i.e. the same dataset version.
RANK_METRIC = {"detection": "map50_95", "classification": "balanced_accuracy", "segmentation": "miou"}


def _run_task(meta: dict) -> str:
    return str(meta.get("task") or "detection")  # older detection runs did not record the task


def _score(value: object) -> float | None:
    """A finite number, or None: a run row may hold NaN, a bool or a string (agent scripts write their own
    result.json), and none of those may rank a model or reach the UI as a score."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _buildable(meta: dict) -> bool:
    return bool(meta.get("onnx")) and Path(str(meta["onnx"])).is_file()


def _rank_key(run: dict) -> tuple[float, float, float]:
    ms = (run["package"] or {}).get("mean_ms")
    return round(float(run["score"]), 4), -float(ms) if ms is not None else -1e9, float(run["created_at"])


DEVICE_SILENT_S = 3600.0  # a device that has not reported for this long is not counted as running a version


def registry(pid: str) -> dict:
    """Every package version of the project, newest first: the model behind it, its scores and speed, whether it can
    still be downloaded, the devices that run it now, the devices it failed on, and its unsure share in the field."""
    from . import devices

    project = service.get_project(pid)
    metric = RANK_METRIC.get(project["task"], "map50_95")
    trains = {r["id"]: db.loads(r["meta_json"]) or {} for r in db.all_rows(
        "SELECT id, meta_json FROM runs WHERE project_id=? AND kind='train'", pid)}
    devs = db.all_rows("SELECT name, version, state, last_seen, status_json, history_json FROM devices "
                       "WHERE project_id=? AND revoked_at IS NULL", pid)
    recent = time.time() - DEVICE_SILENT_S
    running: dict[str, list[str]] = {}
    failed: dict[str, set[str]] = {}
    for d in devs:
        now_on = d["version"] if d["state"] != "stopped" and (d["last_seen"] or 0) >= recent else None
        if now_on:
            running.setdefault(now_on, []).append(d["name"])
        # In time order: a failure counts until the device later runs that version. A network or disk error on the
        # way ("next try in ...") says nothing about the version itself.
        failed_here: set[str] = set()
        for h in [*(db.loads(d["history_json"]) or []), db.loads(d["status_json"]) or {}]:
            v = h.get("failed_version")
            if v and "next try in" not in str(h.get("reason") or ""):
                failed_here.add(str(v))
            if h.get("state") == "running" and h.get("version"):
                failed_here.discard(str(h["version"]))
        for v in failed_here - {now_on}:
            failed.setdefault(v, set()).add(d["name"])
    field = devices.drift_totals(pid)
    rows = []
    for r in db.all_rows("SELECT id, meta_json, created_at FROM runs WHERE project_id=? AND kind='package' "
                         "ORDER BY created_at DESC", pid):
        m = db.loads(r["meta_json"]) or {}
        if not m.get("version"):
            continue
        t = trains.get(str(m.get("train_run") or ""), {})
        models = m.get("models") or {}
        default = models.get("default")
        chosen = models.get(default) or {} if default else {}
        f = field.get(str(m["version"]))
        rows.append({
            "version": str(m["version"]), "created_at": r["created_at"], "train_run": m.get("train_run"),
            "arch": t.get("arch") or Path(str(t.get("base_weights") or "")).stem or None, "imgsz": t.get("imgsz"),
            "dataset_version": t.get("dataset_version"), "metric": metric,
            "score": _score((t.get("metrics") or {}).get(metric)) if isinstance(t.get("metrics"), dict) else None,
            "model": default or "fp32", "map50": chosen.get("map50"),
            "mean_ms": (m.get("benchmark") or {}).get("mean_ms"),
            "size_bytes": (m.get("package") or {}).get("size_bytes"),
            "downloadable": Path(str(m.get("path") or "")).is_file(),
            "gate": m.get("gate"),
            "running_on": sorted(running.get(str(m["version"]), [])),
            "failed_on": sorted(failed.get(str(m["version"]), set())),
            "field": {"samples": f["samples"], "unsure": f["unsure"],
                      "share": round(f["unsure"] / f["samples"], 5) if f["samples"] else None} if f else None,
        })
    return {"metric": metric, "target": devices.target_version(pid), "versions": rows}


def compare_runs(pid: str) -> dict:
    """The project's trained models side by side: the score they are ranked by, what they were trained on, and the
    latency and size of their latest package. `best` is the top run of the current dataset version and task, and the
    model a package is built from unless the user picks another."""
    project = service.get_project(pid)
    task = project["task"]
    ds = service.list_datasets(pid)
    current = ds[0]["version"] if ds else None
    metric = RANK_METRIC.get(task, "map50_95")
    packages: dict[str, dict] = {}
    for r in db.all_rows("SELECT meta_json, created_at FROM runs WHERE project_id=? AND kind='package' "
                         "ORDER BY created_at", pid):
        m = db.loads(r["meta_json"])
        packages[m.get("train_run")] = {"version": m.get("version"), "mean_ms": (m.get("benchmark") or {}).get("mean_ms"),
                                        "size_bytes": (m.get("package") or {}).get("size_bytes")}
    latest_pkg = db.one("SELECT meta_json FROM runs WHERE project_id=? AND kind='package' ORDER BY created_at DESC "
                        "LIMIT 1", pid)
    packaged_run = db.loads(latest_pkg["meta_json"]).get("train_run") if latest_pkg else None
    rows = []
    for r in db.all_rows("SELECT id, meta_json, created_at FROM runs WHERE project_id=? AND kind='train' "
                         "ORDER BY created_at DESC", pid):
        m = db.loads(r["meta_json"])
        metrics = m.get("metrics") if isinstance(m.get("metrics"), dict) else {}
        score = _score(metrics.get(metric)) if _run_task(m) == task else None
        plan = m.get("plan") or {}
        rows.append({
            "id": r["id"], "created_at": r["created_at"], "task": _run_task(m),
            "arch": m.get("arch") or Path(str(m.get("base_weights") or "")).stem or None,
            "imgsz": m.get("imgsz"), "dataset_version": m.get("dataset_version"),
            "current_dataset": m.get("dataset_version") == current, "same_task": _run_task(m) == task,
            "metric": metric, "score": score, "metrics": metrics, "epochs": m.get("epochs"),
            "duration_s": m.get("duration_s"), "device": m.get("device"),
            "source": ("agent" if m.get("trained_by") else "plan" if plan.get("final") else "default"),
            "package": packages.get(r["id"]), "packaged_latest": r["id"] == packaged_run, "best": False,
            "buildable": _buildable(m),
        })
    # Only a model that can still be packaged (its ONNX file is there) can be the best, i.e. the default package.
    ranked = [x for x in rows if x["same_task"] and x["current_dataset"] and x["score"] is not None and x["buildable"]]
    if ranked:
        # Highest score; a tie goes to the faster measured package, then to the newer run.
        top = max(ranked, key=_rank_key)
        top["best"] = True
    return {"metric": metric, "dataset_version": current, "runs": rows,
            "best": next((x["id"] for x in rows if x["best"]), None)}


def _package_run(pid: str, train_run: str | None) -> tuple[str, dict]:
    """The run to package: the one asked for, else the best of the current dataset, else the newest model of the
    project's task that can still be packaged."""
    if not train_run:
        cmp = compare_runs(pid)
        train_run = cmp["best"] or next((r["id"] for r in cmp["runs"] if r["same_task"] and r["buildable"]), None)
    if not train_run:
        raise service.Invalid("No trained model of this task to package yet. Run training in Train.")
    row = db.one("SELECT * FROM runs WHERE id=? AND project_id=? AND kind='train'", train_run, pid)
    if not row:
        raise service.NotFound(train_run)
    meta = db.loads(row["meta_json"])
    if _run_task(meta) != service.get_project(pid)["task"]:
        raise service.Invalid("This model was trained for another task type: pick a model of the project's task.")
    if not meta.get("onnx") or not Path(str(meta["onnx"])).is_file():
        raise service.Invalid("This model's ONNX file is missing: train it again or pick another model.")
    return row["id"], meta


def start_package(pid: str, train_run: str | None = None) -> dict:
    """Package `train_run`, or the best model of the current dataset version (see compare_runs)."""
    if jobs.active_job(pid, "package"):
        raise service.Invalid("A package is being built: wait for it to finish.")
    if jobs.active_job(pid, "train") or jobs.active_job(pid, "train_agent"):
        raise service.Invalid("A training is running: package once it has finished, so you can compare the models.")
    train_id, _ = _package_run(pid, train_run)
    project = service.get_project(pid)
    if (not project["zone"] and project["media_kind"] == "video" and project["task"] == "detection"
            and any(events.needs_zone(r) for r in project["rules"])):
        raise service.Invalid("Draw the zone on a frame first: the rules need it and it is part of the package.")
    newest = db.one("SELECT id FROM runs WHERE project_id=? AND kind='train' ORDER BY created_at DESC LIMIT 1", pid)
    # The newest training when the build started: the pipeline counts the package as current only against it.
    return jobs.start(pid, "package", {"train_run": train_id, "newest_train": newest["id"] if newest else None})


@jobs.register("package")
def _job_package(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    from .ml import package, runtime

    # Older jobs (before the choice) have no train_run: they packaged the newest model.
    train_id, meta = _package_run(pid, params.get("train_run")) if params.get("train_run") else _latest_train(pid)
    project = service.get_project(pid)
    photos = project["media_kind"] == "images"
    src = None if photos else service._video_info(pid)[0]
    images = [Path(r["path"]) for r in db.all_rows("SELECT path FROM frames WHERE project_id=? ORDER BY frame_no", pid)]
    n = db.one("SELECT COUNT(*) n FROM runs WHERE project_id=? AND kind='package'", pid)["n"] + 1
    version = f"{n}.0.0"
    out = service.project_dir(pid) / "packages" / f"cognitix-{pid}-{version}.zip"
    train_meta = {k: meta.get(k) for k in ("metrics", "epochs", "imgsz", "ultralytics_version", "duration_s")}
    train_meta["base_weights"] = Path(str(meta.get("base_weights", ""))).name  # no local paths in the package
    if meta.get("task") in ("classification", "segmentation"):
        ctx.progress(0, 3, "Building the package: model, preprocessing, classes, rules")
    if meta.get("task") == "classification":
        return _package_classifier(pid, ctx, meta, train_id, project, photos, src, images, out, version, train_meta,
                                   params.get("newest_train"))
    if meta.get("task") == "segmentation":
        return _package_segmenter(pid, ctx, meta, train_id, project, photos, src, images, out, version, train_meta,
                                  params.get("newest_train"))
    tiles = meta.get("tiling")
    onnx, classes, imgsz = Path(meta["onnx"]), meta["classes"], int(meta["imgsz"])
    what = f"150 {'photos' if photos else 'frames of the project video'}"
    int8, int8_skipped = _int8_copy(pid, ctx, meta, out, src, images if photos else None, what)
    run_onnx = Path(int8["path"]) if int8 and int8["default"] else onnx
    if int8:
        bench = int8["int8" if int8["default"] else "fp32"]["latency"]
    else:
        ctx.progress(3, 5, f"Measuring latency on this CPU ({what})")
        bench = runtime.benchmark(onnx, classes, src, imgsz=imgsz, max_frames=150, images=images if photos else None,
                                  tiling=tiles)
    try:
        pkg = package.build_package(out, version=version, onnx_path=onnx, classes=classes, imgsz=imgsz,
                                    zone=None if photos else project["zone"],
                                    rule=None, rules=None if photos else project["rules"],
                                    dataset_version=str(meta["dataset_version"]), train_meta=train_meta,
                                    tiling=tiles, int8=int8)
        if photos:
            ctx.progress(4, 5, "Running the package on the project photos: detections per image")
            run = runtime.run_images(run_onnx, classes, images, imgsz=imgsz, tiling=tiles)
            edge_run = {"events": [], "frames": run["images"], "detections": run["counts"],
                        "latency": run["latency"]}
        else:
            ctx.progress(4, 5, "Running the package: detector → tracker → rules")
            rate = json.loads(zipfile.ZipFile(pkg["path"]).read("rules.json"))["inference"]["per_second"]
            run = runtime.run_video(run_onnx, classes, src, zone=project["zone"], rules=project["rules"],
                                    imgsz=imgsz, max_frames=None, tiling=tiles,
                                    per_second=rate)  # the frames the package takes on a camera
            edge_run = {"events": run["events"], "frames": run["frames"], "samples": run.get("samples"),
                        "per_second": rate, "latency": run["latency"]}
    finally:
        if int8:
            Path(int8["path"]).unlink(missing_ok=True)  # inside the zip now, or the package failed
    if int8:
        models = {k: int8[k] for k in ("fp32", "int8", "reason", "why", "quantization")}
        models["default"] = "int8" if int8["default"] else "fp32"
    else:
        models = {"default": "fp32", "reason": int8_skipped["reason"], "why": int8_skipped}
    ctx.progress(4, 5, "Quality gate: comparing with the version the devices run, on the same validation frames")
    result_gate = gate.check(pid, Path(pkg["path"]), {**meta, "task": "detection"})
    rid = db.new_id("run")
    result = {"version": version, "package": {k: pkg[k] for k in ("size_bytes", "sha256", "files")},
              "benchmark": bench, "edge_run": edge_run, "models": models, "gate": result_gate,
              "train_run": train_id, "newest_train": params.get("newest_train"),
              "zone_version": project["zone_version"],
              "rule_version": project["rule_version"]}
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "package", db.dumps({**result, "path": pkg["path"]}), db.now())
    ctx.progress(5, 5, "Done")
    return result


def _int8_copy(pid: str, ctx: jobs.JobContext, meta: dict, out_zip: Path, src: Path | None,
               photos: list[Path] | None, what: str) -> tuple[dict | None, dict]:
    """An INT8 copy of the detector next to the package, with both models measured the same way: mAP50 on the
    validation frames of the dataset the model was trained on and latency on this CPU. (None, why) when there is no
    dataset to calibrate and check on, or quantization fails: the package then ships the FP32 model alone. why has
    a code (no_dataset | failed) for the UI and the reason in English."""
    from .ml import accel, runtime

    onnx, classes, imgsz, tiles = Path(meta["onnx"]), meta["classes"], int(meta["imgsz"]), meta.get("tiling")
    ds = service.dataset_dir(pid, int(meta["dataset_version"]))
    if not (ds / "annotations.coco.json").is_file():
        return None, {"code": "no_dataset",
                      "reason": "the dataset version the model was trained on is gone: nothing to calibrate on"}
    dst = out_zip.parent / (out_zip.stem + ".int8.onnx")
    try:
        ctx.progress(0, 5, "Making an INT8 copy of the model (calibration on training frames)")
        quant = accel.quantize_detector(onnx, dst, accel.train_images(ds), imgsz)
        ctx.progress(1, 5, "Checking both models on the validation frames (mAP50)")
        scores = {name: accel.evaluate_detector(path, classes, ds, imgsz, tiling=tiles)
                  for name, path in (("fp32", onnx), ("int8", dst))}
        ctx.progress(2, 5, f"Measuring both models on this CPU ({what})")
        for name, path in (("fp32", onnx), ("int8", dst)):
            scores[name]["latency"] = runtime.benchmark(path, classes, src, imgsz=imgsz, max_frames=150,
                                                        images=photos, tiling=tiles)
    except Exception as exc:  # INT8 is an extra: a failure leaves the FP32 package as it was
        dst.unlink(missing_ok=True)
        detail = f"{type(exc).__name__}: {exc}"[:300].rstrip(" .")
        return None, {"code": "failed", "detail": detail, "reason": f"INT8 copy failed: {detail}"}
    why = accel.decide(scores["fp32"], scores["int8"])
    keep = ("map50", "precision", "recall", "images", "objects", "latency")
    return {"path": str(dst), "default": why["model"] == "int8", "reason": why["reason"], "why": why,
            "quantization": quant,
            "fp32": {k: scores["fp32"][k] for k in keep}, "int8": {k: scores["int8"][k] for k in keep}}, {}


def _package_classifier(pid: str, ctx: jobs.JobContext, meta: dict, train_id: str, project: dict, photos: bool,
                        src: Path | None, images: list[Path], out: Path, version: str, train_meta: dict,
                        newest_train: str | None = None) -> dict:
    from .ml import package, runtime

    train_meta["base_weights"] = str(meta.get("base_weights", ""))  # a description, not a path
    region, onnx, classes, imgsz = meta["region"], Path(meta["onnx"]), meta["classes"], int(meta["imgsz"])
    polygon = meta.get("polygon")  # the zone the model was trained with, even if it was redrawn since
    zone = {"points": polygon, "name": (project["zone"] or {}).get("name", "zone")} if polygon else None
    pkg = package.build_package(out, version=version, onnx_path=onnx, classes=classes, imgsz=imgsz,
                                zone=zone, rule=None, dataset_version=str(meta["dataset_version"]),
                                train_meta=train_meta, task="classification", region=region)
    ctx.progress(1, 3, f"Measuring latency on this CPU (150 {'photos' if photos else 'frames of the project video'})")
    bench = runtime.benchmark(onnx, classes, src, imgsz=imgsz, max_frames=150, images=images if photos else None,
                              task="classification", region=region, polygon=polygon)
    if photos:
        ctx.progress(2, 3, "Running the package on the project photos: one class per image")
        run = runtime.run_classifier_images(onnx, classes, images, imgsz=imgsz, region=region, polygon=polygon)
        edge_run = {"task": "classification", "events": [], "frames": run["images"], "counts": run["counts"],
                    "latency": run["latency"]}
    else:
        ctx.progress(2, 3, "Running the package on the project video: state timeline")
        run = runtime.run_classifier_video(onnx, classes, src, region=region, polygon=polygon, imgsz=imgsz)
        edge_run = {"task": "classification", "events": [], "frames": run["frames"], "changes": run["changes"],
                    "seconds_per_class": run["seconds_per_class"], "latency": run["latency"]}
    result_gate = gate.check(pid, Path(pkg["path"]), {**meta, "task": "classification"})
    rid = db.new_id("run")
    result = {"version": version, "package": {k: pkg[k] for k in ("size_bytes", "sha256", "files")},
              "benchmark": bench, "edge_run": edge_run, "task": "classification", "gate": result_gate,
              "train_run": train_id, "newest_train": newest_train, "zone_version": project["zone_version"],
              "rule_version": project["rule_version"]}
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "package", db.dumps({**result, "path": pkg["path"]}), db.now())
    ctx.progress(3, 3, "Done")
    return result


SEG_TOP_IMAGES = 8  # images with the largest measured area kept in the run, outlines included, for the Deploy view


def _package_segmenter(pid: str, ctx: jobs.JobContext, meta: dict, train_id: str, project: dict, photos: bool,
                       src: Path | None, images: list[Path], out: Path, version: str, train_meta: dict,
                       newest_train: str | None = None) -> dict:
    from .ml import package, runtime

    train_meta["base_weights"] = str(meta.get("base_weights", ""))  # a description, not a path
    onnx, classes, imgsz = Path(meta["onnx"]), meta["classes"], int(meta["imgsz"])
    zone = project["zone"] if project["zone"] and len(project["zone"].get("points") or []) >= 3 else None
    polygon = zone["points"] if zone else None
    pkg = package.build_package(out, version=version, onnx_path=onnx, classes=classes, imgsz=imgsz, zone=zone,
                                rule=None, dataset_version=str(meta["dataset_version"]), train_meta=train_meta,
                                task="segmentation")
    infer = package.SEG_INFERENCE
    ctx.progress(1, 3, f"Measuring latency on this CPU (150 {'photos' if photos else 'frames of the project video'})")
    bench = runtime.benchmark(onnx, classes, src, imgsz=imgsz, max_frames=150, images=images if photos else None,
                              task="segmentation", polygon=polygon)
    if photos:
        ctx.progress(2, 3, "Running the package on the project photos: area per class")
        run = runtime.run_segmenter_images(onnx, classes, images, imgsz=imgsz, polygon=polygon,
                                           min_part=infer["min_part"])
        frame_ids = {Path(r["path"]).name: r["id"] for r in
                     db.all_rows("SELECT id, path FROM frames WHERE project_id=?", pid)}
        key = "zone_area" if polygon else "area"  # rank by the share the caption shows
        top = sorted(run["results"], key=lambda r: -sum(r[key].values()))[:SEG_TOP_IMAGES]
        edge_run = {"task": "segmentation", "events": [], "frames": run["images"], "counts": run["counts"],
                    "mean_area": run["mean_area"], "measure": "zone" if polygon else "frame",
                    "top": [{**r, "frame_id": frame_ids.get(r["image"])} for r in top],
                    "latency": run["latency"]}
    else:
        ctx.progress(2, 3, "Running the package on the project video: area timeline")
        run = runtime.run_segmenter_video(onnx, classes, src, polygon=polygon, imgsz=imgsz,
                                          per_second=infer["per_second"], min_area=infer["min_area"],
                                          confirm=infer["confirm"], min_part=infer["min_part"])
        edge_run = {"task": "segmentation", "events": run["events"], "frames": run["frames"],
                    "timeline": run["timeline"], "peak_area": run["peak_area"],
                    "seconds_present": run["seconds_present"], "measure": run["measure"],
                    "min_area": run["min_area"], "per_second": infer["per_second"], "confirm": infer["confirm"],
                    "latency": run["latency"]}
    result_gate = gate.check(pid, Path(pkg["path"]), {**meta, "task": "segmentation"})
    rid = db.new_id("run")
    result = {"version": version, "package": {k: pkg[k] for k in ("size_bytes", "sha256", "files")},
              "benchmark": bench, "edge_run": edge_run, "task": "segmentation", "gate": result_gate,
              "train_run": train_id, "newest_train": newest_train, "zone_version": project["zone_version"],
              "rule_version": project["rule_version"]}
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "package", db.dumps({**result, "path": pkg["path"]}), db.now())
    ctx.progress(3, 3, "Done")
    return result


def package_zip(pid: str, run_id: str) -> Path:
    row = db.one("SELECT meta_json FROM runs WHERE id=? AND project_id=? AND kind='package'", run_id, pid)
    if not row:
        raise service.NotFound(run_id)
    return Path(db.loads(row["meta_json"])["path"])

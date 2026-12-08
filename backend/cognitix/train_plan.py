"""Training plans: Claude's ML engineer picks the architecture and settings for the project's task and data, a human
approves (and may edit) the plan, and only then does training start with it.

A plan is stored as a run of kind 'plan'. It belongs to one dataset version: once the dataset changes it no longer
applies. Status: proposed -> approved (training started with it) | rejected.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, create_model

from . import agents, db, jobs, llm, service

# What this version can really train and package, per task. Every choice here runs end to end; nothing else is offered.
CATALOG: dict[str, dict[str, Any]] = {
    "detection": {
        "archs": [
            {"id": "yolo11n", "params_m": 2.6, "licence": "AGPL-3.0",
             "about": "YOLO11 nano: the smallest and fastest on a CPU; the default"},
            {"id": "yolo11s", "params_m": 9.4, "licence": "AGPL-3.0",
             "about": "YOLO11 small: about 3.6x the parameters of nano, more accurate on small or similar-looking "
                      "objects, slower on a CPU"},
        ],
        "imgsz": [640, 960],
        "tiling": ["auto", "on", "off"],
        "default": {"architecture": "yolo11n", "imgsz": 640, "tiling": "auto", "epochs_max": 300, "patience": 25},
    },
    "classification": {
        "archs": [
            {"id": "resnet18", "params_m": 11.7, "licence": "BSD-3-Clause (torchvision)",
             "about": "ResNet18, ImageNet weights: the default, steady on a few hundred crops"},
            {"id": "mobilenet_v3_small", "params_m": 2.5, "licence": "BSD-3-Clause (torchvision)",
             "about": "MobileNetV3 small, ImageNet weights: faster and smaller on a weak CPU, usually a little less "
                      "accurate"},
        ],
        "imgsz": [224],
        "tiling": ["off"],
        "default": {"architecture": "resnet18", "imgsz": 224, "tiling": "off", "epochs_max": 100, "patience": 15},
    },
    "segmentation": {
        "archs": [
            {"id": "unet_resnet18", "params_m": 11.7, "licence": "BSD-3-Clause (torchvision encoder)",
             "about": "U-Net with a ResNet18 encoder (ImageNet weights): the default"},
            {"id": "unet_resnet34", "params_m": 21.8, "licence": "BSD-3-Clause (torchvision encoder)",
             "about": "U-Net with a ResNet34 encoder: a deeper encoder for varied scenes and more data, slower"},
        ],
        "imgsz": [384, 512, 640],
        "tiling": ["off"],
        "default": {"architecture": "unet_resnet18", "imgsz": 512, "tiling": "off", "epochs_max": 300,
                    "patience": 25},
    },
}
EPOCHS_RANGE = (1, 1000)
PATIENCE_RANGE = (1, 100)
FIELDS = ("architecture", "imgsz", "tiling", "epochs_max", "patience")
PLAN_ESTIMATE_USD = 0.03
# One decision at a time: two approvals of the same plan (double click, two tabs) must not both start training.
_lock = threading.Lock()
# One proposal per project at a time: a request that waited for another gets that plan instead of paying again.
_propose_locks: dict[str, threading.Lock] = {}


def catalog(task: str) -> dict[str, Any]:
    if task not in CATALOG:
        raise service.Invalid(f"Unknown task {task}.")
    return CATALOG[task]


def validate(task: str, values: dict[str, Any]) -> dict[str, Any]:
    """A full, checked set of plan settings for this task. Unknown or out-of-range values are refused, not fixed."""
    cat = catalog(task)
    out = {k: values.get(k, cat["default"][k]) for k in FIELDS}
    if out["architecture"] not in {a["id"] for a in cat["archs"]}:
        raise service.Invalid(f"Architecture {out['architecture']!r} is not available for {task}.")
    try:
        out["imgsz"], out["epochs_max"], out["patience"] = (int(out["imgsz"]), int(out["epochs_max"]),
                                                            int(out["patience"]))
    except (TypeError, ValueError) as e:
        raise service.Invalid("Image size, epochs and patience must be whole numbers.") from e
    if out["imgsz"] not in cat["imgsz"]:
        raise service.Invalid(f"Image size {out['imgsz']} is not available for {task}: {cat['imgsz']}.")
    if out["tiling"] not in cat["tiling"]:
        raise service.Invalid(f"Tiling {out['tiling']!r} is not available for {task}.")
    if not EPOCHS_RANGE[0] <= out["epochs_max"] <= EPOCHS_RANGE[1]:
        raise service.Invalid("The epoch ceiling must be between 1 and 1000.")
    if not PATIENCE_RANGE[0] <= out["patience"] <= PATIENCE_RANGE[1]:
        raise service.Invalid("Patience must be between 1 and 100.")
    return out


# ---------- facts about the data, for the engineer ----------


def _detection_facts(ds_dir: Path, classes: list[str]) -> dict[str, Any]:
    from . import tiling

    images = tiling._dataset_boxes(ds_dir)
    images = [im for im in images if im["w"] and im["h"]]  # a size of 0 is a broken record, not a frame
    sides = [max(im["w"], im["h"]) for im in images]
    shorts = [min(x2 - x1, y2 - y1) / max(im["w"], im["h"]) for im in images for _, (x1, y1, x2, y2) in im["boxes"]]
    per_class: dict[int, int] = {}
    for im in images:
        for c, _ in im["boxes"]:
            per_class[c] = per_class.get(c, 0) + 1
    out: dict[str, Any] = {"images": len(images), "empty_images": sum(1 for im in images if not im["boxes"]),
                           "median_frame_side_px": int(np.median(sides)) if sides else 0}
    if shorts:
        s = np.array(shorts)
        out["box_short_side_share_of_frame"] = {"p10": round(float(np.percentile(s, 10)), 4),
                                                "median": round(float(np.median(s)), 4)}
        for size in CATALOG["detection"]["imgsz"]:
            out[f"boxes_under_12px_at_{size}"] = round(float((s * size < tiling.TINY_PX).mean()), 3)
    # COCO category ids are the indices of the dataset's classes (export.py).
    out["boxes_per_class"] = {classes[c] if 0 <= c < len(classes) else str(c): n for c, n in sorted(per_class.items())}
    return out


def _segmentation_facts(ds_dir: Path, classes: list[str], sample: int = 200) -> dict[str, Any]:
    """Share of the frame each class covers, from up to `sample` training masks."""
    import cv2

    pngs = sorted((ds_dir / "masks" / "train").glob("*.png"))
    step = max(1, len(pngs) // sample)
    cover = np.zeros(len(classes) + 1)
    present = np.zeros(len(classes) + 1)
    small = 0
    n = 0
    for p in pngs[::step][:sample]:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        n += 1
        counts = np.bincount(m.ravel(), minlength=len(classes) + 1)[: len(classes) + 1]
        cover += counts / m.size
        present += counts > 0
        fg = counts[1:].sum() / m.size
        small += 0 < fg < 0.01
    if not n:
        return {"masks_sampled": 0}
    return {"masks_sampled": n,
            "mean_share_of_frame": {c: round(float(cover[i + 1] / n), 4) for i, c in enumerate(classes)},
            "images_with_class": {c: round(float(present[i + 1] / n), 3) for i, c in enumerate(classes)},
            "images_where_objects_cover_under_1pct": round(small / n, 3)}


def _device() -> str:
    try:
        import torch

        return f"GPU {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU only"
    except ImportError:
        return "CPU only (torch is not installed)"


def facts(pid: str) -> dict[str, Any]:
    from . import ml_service

    project = service.get_project(pid)
    ds = ml_service._latest_dataset(pid)
    ds_dir = service.dataset_dir(pid, ds["version"])
    try:
        manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise service.Invalid("The dataset version's files are missing: build a new version in Validate.") from e
    task = project["task"]
    out: dict[str, Any] = {"task": task, "media": project["media_kind"], "classes": manifest.get("classes"),
                           "dataset_version": ds["version"], "dataset_stats": ds["stats"],
                           "training_device": _device(), "target": "the edge package runs on a CPU (ONNX Runtime)"}
    try:
        # What the health check found (the engineer weighs it: few examples, imbalance, copies across the split).
        out["health_findings"] = [{"code": f["code"], **f["params"]} for f in ml_service.health(pid)["findings"]]
    except service.Invalid:
        pass
    try:
        if task == "detection":
            out["boxes"] = _detection_facts(ds_dir, list(manifest.get("classes") or []))
        elif task == "segmentation":
            out["masks"] = _segmentation_facts(ds_dir, list(manifest.get("classes") or []))
    except (OSError, KeyError, ValueError, ZeroDivisionError) as e:  # facts help the engineer; never block it
        out["facts_error"] = str(e)
    return out


# ---------- the engineer ----------


def _schema(task: str) -> type[BaseModel]:
    cat = catalog(task)
    arch_t = Literal[tuple(a["id"] for a in cat["archs"])]  # type: ignore[valid-type]
    size_t = Literal[tuple(cat["imgsz"])]  # type: ignore[valid-type]
    tiling_t = Literal[tuple(cat["tiling"])]  # type: ignore[valid-type]
    return create_model(
        f"TrainPlan_{task}",
        architecture=(arch_t, ...),
        imgsz=(size_t, ...),
        tiling=(tiling_t, ...),
        epochs_max=(int, Field(description="ceiling; training stops earlier when validation stops improving")),
        patience=(int, Field(description="epochs without a better validation score before stopping")),
        reason=(str, Field(description="the user's language, 2-4 sentences: why this model and these settings for "
                                       "this data, and what the alternative would change")),
        risks=(list[str], Field(description="the user's language, at most 4 short data or setup risks to watch")),
    )


def _system(task: str) -> str:
    cat = catalog(task)
    archs = "\n".join(f"- {a['id']} ({a['params_m']}M parameters): {a['about']}" for a in cat["archs"])
    return f"""You are the ML engineer of Cognitix, a no-code computer-vision platform. Plan the training of a {task}
model for the user's dataset. Choose only from what this version can train and package:
{archs}
Image sizes: {cat['imgsz']}. Tiling (detection only; auto = cut frames into tiles when most boxes would shrink below
12 px): {cat['tiling']}. Defaults: {json.dumps(cat['default'])}.

The model ships in an edge package that runs on a CPU, so every step up in model or image size costs latency on the
device: take it only when the facts give a reason (many tiny objects, many classes that look alike, a large and varied
dataset), and say what it costs. Training stops by itself when validation stops improving, so the epoch number is a
ceiling: 100-300 is normal, patience 15-30. Small datasets (under ~100 images) overfit: prefer the smaller model.
Do not invent measurements: reason from the facts you are given. A human approves or edits your plan before anything
runs. Write the reason and risks in the language of the project's description."""


def _default(task: str) -> dict[str, Any]:
    return dict(catalog(task)["default"])


def propose(pid: str, max_hours: float | None = None) -> dict[str, Any]:
    """Ask Claude's ML engineer for a plan for the latest dataset version. If Claude cannot answer, the default plan is
    proposed instead and says why. Either way nothing trains until a human approves. `max_hours` (the pipeline's
    safety limit) is kept with the plan and applied when it is approved."""
    asked_at = db.now()
    with _lock:
        plock = _propose_locks.setdefault(pid, threading.Lock())
    with plock:  # the pipeline and the Train button at the same moment pay for one plan, not two
        last = latest(pid)
        if last and last["current"] and last["status"] == "proposed" and last["created_at"] >= asked_at:
            return last
        return _propose(pid, max_hours)


def _propose(pid: str, max_hours: float | None) -> dict[str, Any]:
    project = service.get_project(pid)
    task = project["task"]
    data = facts(pid)
    prompt = (project.get("prompt") or "").strip()
    text = (f"Project description (its language is the user's): {prompt or '(none)'}\n\nProject spec:\n"
            f"{json.dumps(project['spec'], ensure_ascii=False)}\n\nFacts about the data:\n"
            f"{json.dumps(data, ensure_ascii=False)}")
    meta: dict[str, Any] = {"status": "proposed", "task": task, "dataset_version": data["dataset_version"],
                            "facts": data, "cost_usd": 0.0, "max_hours": max_hours}
    res: llm.CallResult | None = None
    try:
        res = agents.plan_training(pid, _system(task), text, _schema(task), PLAN_ESTIMATE_USD)
        out = res.data
        clamped = {**out, "epochs_max": min(max(int(out["epochs_max"]), EPOCHS_RANGE[0]), EPOCHS_RANGE[1]),
                   "patience": min(max(int(out["patience"]), PATIENCE_RANGE[0]), PATIENCE_RANGE[1])}
        meta.update(source="claude", proposed=validate(task, clamped), reason=str(out.get("reason") or ""),
                    risks=[str(r) for r in (out.get("risks") or [])][:4], cost_usd=res.cost_usd, model=res.model)
    except (llm.LlmError, service.Invalid, KeyError, TypeError, ValueError) as e:
        # A paid answer that is refused (outside the catalog) still cost money: keep its cost on the plan.
        meta.update(source="default", proposed=_default(task), reason="", risks=[], error=str(e)[:500],
                    cost_usd=res.cost_usd if res else 0.0)
    rid = db.new_id("plan")
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "plan", db.dumps(meta), db.now())
    return get(pid, rid)


def _row(pid: str, plan_id: str) -> dict[str, Any]:
    row = db.one("SELECT * FROM runs WHERE id=? AND project_id=? AND kind='plan'", plan_id, pid)
    if not row:
        raise service.NotFound(plan_id)
    return row


def _current_version(pid: str) -> int | None:
    ds = service.list_datasets(pid)
    return ds[0]["version"] if ds else None


def _view(pid: str, row: Any) -> dict[str, Any]:
    meta = db.loads(row["meta_json"])
    project = service.get_project(pid)
    meta["current"] = (meta.get("dataset_version") == _current_version(pid) and meta.get("task") == project["task"])
    return {"id": row["id"], "created_at": row["created_at"], **meta}


def get(pid: str, plan_id: str) -> dict[str, Any]:
    return _view(pid, _row(pid, plan_id))


def latest(pid: str) -> dict[str, Any] | None:
    row = db.one("SELECT * FROM runs WHERE project_id=? AND kind='plan' ORDER BY created_at DESC LIMIT 1", pid)
    return _view(pid, row) if row else None


def approved_for_current(pid: str) -> dict[str, Any] | None:
    """The approved plan of the current dataset version and task, if the latest plan is one."""
    p = latest(pid)
    return p if p and p["current"] and p["status"] == "approved" else None


def decide(pid: str, plan_id: str, approved: bool, edits: dict[str, Any] | None = None) -> dict[str, Any]:
    """Approve (with the human's edits, if any) and start training, or reject. Returns the plan and the train job."""
    with _lock:
        return _decide(pid, plan_id, approved, edits)


def _decide(pid: str, plan_id: str, approved: bool, edits: dict[str, Any] | None) -> dict[str, Any]:
    from . import ml_service

    row = _row(pid, plan_id)
    plan = _view(pid, row)
    if plan["status"] != "proposed":
        raise service.Invalid(f"This plan is already {plan['status']}.")
    latest_plan = latest(pid)
    if not plan["current"] or not latest_plan or latest_plan["id"] != plan_id:
        raise service.Invalid("The dataset or the task changed since this plan was made: ask for a new plan.")
    meta = db.loads(row["meta_json"])
    if not approved:
        meta.update(status="rejected", decided_at=db.now())
        db.execute("UPDATE runs SET meta_json=? WHERE id=?", db.dumps(meta), plan_id)
        return {"plan": get(pid, plan_id), "job": None}
    final = validate(plan["task"], {**meta["proposed"], **{k: v for k, v in (edits or {}).items()
                                                            if k in FIELDS and v is not None}})
    # A running training would be handed back instead of a new one: the plan would say "approved" while
    # something else trains. Approve once it has finished (or stop it first).
    if jobs.active_job(pid, "train") or jobs.active_job(pid, "train_agent"):
        raise service.Invalid("A training is already running: wait for it to finish or stop it, then approve.")
    meta.update(status="approved", final=final, decided_at=db.now(),
                edited=[k for k in FIELDS if final[k] != meta["proposed"][k]])
    job = ml_service.start_training(pid, epochs=final["epochs_max"], patience=final["patience"],
                                    tiling=final["tiling"], arch=final["architecture"], imgsz=final["imgsz"],
                                    plan_id=plan_id, max_hours=meta.get("max_hours"))
    meta["train_job"] = job["id"]
    db.execute("UPDATE runs SET meta_json=? WHERE id=?", db.dumps(meta), plan_id)
    return {"plan": get(pid, plan_id), "job": job}


def summary(pid: str, plan_id: str | None) -> dict[str, Any] | None:
    """What a training run records about the plan it ran with."""
    if not plan_id:
        return None
    p = get(pid, plan_id)
    return {"id": p["id"], "source": p["source"], "proposed": p["proposed"], "final": p.get("final"),
            "edited": p.get("edited", []), "reason": p.get("reason", ""), "risks": p.get("risks", []),
            "error": p.get("error")}


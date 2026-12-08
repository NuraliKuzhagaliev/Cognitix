"""One-click pipeline: run every automatic step in order and stop only where a human decision is needed.

Steps reuse the stage jobs (label, track, train, package), so each stage screen still shows its own progress.
Human gates: upload a video, draw the zone, approve the labeling cost, review the proposals. Segmentation adds an
automatic masks step (a mask for every reviewed box) before the dataset.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from . import db, jobs, ml_service, service, train_plan, zeroshot

_POLL_S = 1.5


@dataclass
class Step:
    id: str
    kind: str  # "auto" | "human"
    status: str  # "done" | "running" | "todo" | "waiting_human"
    stage: str  # UI stage where the user can see or do this step
    detail: dict

    def as_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "status": self.status, "stage": self.stage, "detail": self.detail}


def _active(pid: str, kind: str) -> bool:
    return jobs.active_job(pid, kind) is not None


def _latest_done_job_at(pid: str, kind: str) -> float | None:
    row = db.one("SELECT updated_at FROM jobs WHERE project_id=? AND kind=? AND status='done' "
                 "ORDER BY updated_at DESC LIMIT 1", pid, kind)
    return row["updated_at"] if row else None


def _labels_changed_at(pid: str, classify: bool = False) -> float:
    """Last change that makes the dataset stale. For classification the zone is part of every crop, so a redrawn
    zone counts as a label change (dataset, training and package are rebuilt with it)."""
    targets = "('object','frame','zone')" if classify else "('object','frame')"
    obj = db.one("SELECT MAX(updated_at) t FROM objects WHERE project_id=?", pid)["t"] or 0.0
    rev = db.one(f"SELECT MAX(at) t FROM revisions WHERE project_id=? AND target IN {targets}", pid)["t"] or 0.0
    return max(obj, rev)


def steps(pid: str) -> list[Step]:
    project = service.get_project(pid)
    counts = project["counts"]
    video = project["video"] or {}
    photos = project["media_kind"] == "images"  # no zone, tracks or events for photo projects
    classify = project["task"] == "classification"  # no detector boxes, tracks or events; a zone only if asked for
    segment = project["task"] == "segmentation"  # boxes, then masks; area instead of tracks; a zone only if asked for
    wants_zone = ((project["spec"] or {}).get("question") or {}).get("answer_by_action") == "draw_zone"
    no_zone = photos or ((classify or segment) and not wants_zone)
    out: list[Step] = []

    def add(sid: str, kind: str, done: bool, stage: str, running: bool = False, **detail: object) -> None:
        if done:
            status = "done"
        elif running:
            status = "running"
        else:
            status = "waiting_human" if kind == "human" else "todo"
        out.append(Step(sid, kind, status, stage, dict(detail)))

    add("spec", "auto", bool(project["spec"]), "describe")
    add("video", "human", video.get("status") == "ready", "describe",
        running=_active(pid, "ingest") or _active(pid, "keyframes") or _active(pid, "photos"))
    add("zone", "human", bool(project["zone"]) or no_zone, "describe", skipped=no_zone)

    todo = db.one("SELECT COUNT(*) n FROM frames WHERE project_id=? AND status='pending' AND prelabeled=0", pid)["n"]
    # Free local detector first: confident frames get proposals, only the rest cost Claude money.
    add("prelabel", "auto", classify or (counts["frames"] > 0 and (todo == 0 or not zeroshot.available())), "discover",
        running=_active(pid, "prelabel"), frames_todo=todo, skipped=classify)

    pending = db.one("SELECT COUNT(*) n FROM frames WHERE project_id=? AND status='pending'", pid)["n"]
    # Labeled = nothing pending and, if the free detector labeled frames, Claude has checked it.
    labeled = counts["frames"] > 0 and pending == 0 and (
        service.detector_trust(pid) is not None or not service._unchecked_detector_frames(pid))
    estimate = None
    if not labeled and counts["frames"] > 0 and project["spec"]:
        try:
            estimate = service.labeling_estimate(pid)
        except service.Invalid:
            estimate = None
    add("label", "auto", labeled, "discover", running=_active(pid, "label"),
        estimate_usd=estimate["estimate_usd"] if estimate else 0.0,
        max_usd=estimate["max_usd"] if estimate else 0.0,
        frames_check=estimate["frames_check"] if estimate else 0,
        frames_to_pay=estimate["frames_to_pay"] if estimate else 0)

    add("review", "human", labeled and counts["objects_proposed"] == 0 and counts["frames_validated"] > 0,
        "validate", queue=counts["objects_proposed"], frames_validated=counts["frames_validated"])

    unmasked = db.one(
        "SELECT COUNT(*) n FROM objects o JOIN frames f ON f.id=o.frame_id WHERE o.project_id=? AND f.status='validated' "
        "AND o.state!='rejected' AND o.mask_json IS NULL", pid)["n"] if segment else 0
    masks_at = _latest_done_job_at(pid, "masks")  # frames the segmenter could not read stay unmasked: do not loop
    add("masks", "auto", not segment or unmasked == 0 or bool(masks_at and masks_at >= _labels_changed_at(pid)),
        "validate", running=_active(pid, "masks"), skipped=not segment, boxes_todo=unmasked)

    datasets = service.list_datasets(pid)
    fresh_dataset = bool(datasets) and (
        db.one("SELECT created_at FROM datasets WHERE id=?", datasets[0]["id"])["created_at"]
        >= _labels_changed_at(pid, classify)
        and ml_service._dataset_task(datasets[0]["stats"]) == project["task"])  # built for this task
    add("dataset", "auto", fresh_dataset, "validate", version=datasets[0]["version"] if datasets else None)

    tracked_at = _latest_done_job_at(pid, "track")
    ds_at = db.one("SELECT created_at FROM datasets WHERE id=?", datasets[0]["id"])["created_at"] if datasets else None
    add("events", "auto", photos or classify or segment or bool(fresh_dataset and tracked_at and ds_at
                                                                 and tracked_at >= ds_at),
        "improve", skipped=photos or classify or segment,
        running=_active(pid, "track"), events=counts["events"])

    train_row = db.one("SELECT id, meta_json, created_at FROM runs WHERE project_id=? AND kind='train' "
                       "ORDER BY created_at DESC LIMIT 1", pid)
    train_meta = db.loads(train_row["meta_json"]) if train_row else {}
    trained = bool(fresh_dataset and train_row and train_meta.get("dataset_version") == datasets[0]["version"])
    # Claude's ML engineer proposes the model; a human approves it in Train (approving starts the training).
    plan = train_plan.latest(pid) if fresh_dataset else None
    # A rejected plan also waits for the human (ask again or train with the defaults in Train): re-asking Claude on
    # every run would spend money on a question the human has just said no to.
    plan_waits = bool(plan and plan["current"] and plan["status"] in ("proposed", "rejected"))
    plan_ok = trained or bool(plan and plan["current"] and plan["status"] == "approved")
    add("plan", "human" if plan_waits else "auto", plan_ok, "train", plan_id=plan["id"] if plan_waits else None,
        architecture=(plan or {}).get("proposed", {}).get("architecture") if plan_waits else None,
        rejected=bool(plan_waits and plan and plan["status"] == "rejected"))
    add("train", "auto", trained, "train", running=_active(pid, "train") or _active(pid, "train_agent"))

    pkg_row = db.one("SELECT meta_json, created_at FROM runs WHERE project_id=? AND kind='package' "
                     "ORDER BY created_at DESC LIMIT 1", pid)
    pkg = db.loads(pkg_row["meta_json"]) if pkg_row else {}
    # A package built after the newest training, from any model of the current dataset, counts: Deploy packages the
    # best model (or the one the user picked), not always the newest. A newer training makes it stale again.
    pkg_train = db.one("SELECT meta_json FROM runs WHERE id=? AND project_id=? AND kind='train'", pkg.get("train_run"),
                       pid) if pkg else None
    pkg_version = db.loads(pkg_train["meta_json"]).get("dataset_version") if pkg_train else None
    packaged = bool(trained and pkg and pkg_version == datasets[0]["version"]
                    # built knowing the newest training (older packages: built after it finished)
                    and (pkg["newest_train"] == train_row["id"] if pkg.get("newest_train")
                         else pkg_row["created_at"] >= train_row["created_at"])
                    and (photos or (pkg.get("zone_version") == project["zone_version"]
                                    and pkg.get("rule_version") == project["rule_version"])))
    add("package", "auto", packaged, "deploy", running=_active(pid, "package"), version=pkg.get("version"))
    return out


def status(pid: str) -> dict:
    items = steps(pid)
    nxt = next((s for s in items if s.status != "done"), None)
    return {
        "steps": [s.as_dict() for s in items],
        "next": nxt.as_dict() if nxt else None,
        "job": jobs.active_job(pid, "pipeline"),
        "done": nxt is None,
    }


def start(pid: str, approved_usd: float | None, max_train_hours: float | None = None) -> dict:
    """`max_train_hours` is only a safety limit: training runs until validation stops improving."""
    service.get_project(pid)  # 404 for an unknown project
    params = {"approved_usd": float(approved_usd) if approved_usd is not None else None,
              "max_train_hours": float(max_train_hours) if max_train_hours else None}
    return jobs.start(pid, "pipeline", params)


def _wait(pid: str, job: dict, ctx: jobs.JobContext, index: int, total: int, step_id: str) -> None:
    """Block until a stage job finishes; mirror its progress; cancel it if the pipeline is cancelled."""
    while True:
        row = db.one("SELECT * FROM jobs WHERE id=?", job["id"])
        sub = jobs.to_dict(row)
        if sub["status"] == "done":
            return
        if sub["status"] in ("failed", "cancelled", "interrupted"):
            raise service.Invalid(f"Step '{step_id}' stopped: {sub['error'] or sub['status']}")
        try:
            ctx.progress(index, total, step_id, step_id=step_id, sub=sub["progress"])
        except jobs.JobCancelled:
            jobs.cancel(sub["id"])
            raise
        time.sleep(_POLL_S)


def _run_step(pid: str, step: Step, params: dict) -> dict | None:
    """Start or perform one automatic step. Returns the stage job to wait for, or None if it finished inline."""
    if step.id == "spec":
        service.run_planner(pid)
        return None
    if step.id == "prelabel":
        return service.start_prelabel(pid)
    if step.id == "label":
        return service.start_labeling(pid)
    if step.id == "masks":
        return service.start_masks(pid)
    if step.id == "dataset":
        service.create_dataset_version(pid)
        return None
    if step.id == "events":
        return service.start_tracking(pid)
    if step.id == "plan":
        train_plan.propose(pid, max_hours=params.get("max_train_hours"))  # stops the pipeline at the human's approval on the next round
        return None
    if step.id == "train":
        plan = train_plan.approved_for_current(pid)
        if plan:  # approved earlier, but its training did not finish: run it again with the approved settings
            f = plan["final"]
            return ml_service.start_training(pid, epochs=f["epochs_max"], patience=f["patience"], tiling=f["tiling"],
                                             arch=f["architecture"], imgsz=f["imgsz"], plan_id=plan["id"],
                                             max_hours=params.get("max_train_hours"))
        return ml_service.start_training(pid, max_hours=params.get("max_train_hours"))
    if step.id == "package":
        return ml_service.start_package(pid)
    raise service.Invalid(f"Unknown step {step.id}")


# Stage jobs a running step may be waiting for, in order of preference.
_RUNNING_KINDS = {"video": ("ingest", "photos", "keyframes"), "prelabel": ("prelabel",), "label": ("label",),
                  "masks": ("masks",), "events": ("track",), "train": ("train", "train_agent"), "package": ("package",)}


@jobs.register("pipeline")
def _job_pipeline(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    ran: list[str] = []
    for _ in range(20):  # more than the number of steps: a guard against a step that never reports done
        items = steps(pid)
        total = len(items)
        nxt = next(((i, s) for i, s in enumerate(items) if s.status != "done"), None)
        if nxt is None:
            ctx.progress(total, total, "done", step_id="done")
            return {"stopped_at": None, "ran": ran}
        index, step = nxt
        ctx.progress(index, total, step.id, step_id=step.id)
        if step.status == "running":
            job = next((j for k in _RUNNING_KINDS.get(step.id, ()) if (j := jobs.active_job(pid, k))), None)
            if job:
                _wait(pid, job, ctx, index, total, step.id)
            continue
        if step.kind == "human":
            return {"stopped_at": step.id, "ran": ran}
        if step.id == "label":
            # Approve the worst case: if the detector check fails, Claude labels the detector frames too.
            cost = float(step.detail.get("max_usd") or step.detail.get("estimate_usd") or 0.0)
            approved = params.get("approved_usd")
            if cost > 0 and (approved is None or cost > approved + 1e-9):
                return {"stopped_at": "label_approval", "estimate_usd": cost, "ran": ran}
        job = _run_step(pid, step, params)
        if job:
            _wait(pid, job, ctx, index, total, step.id)
        ran.append(step.id)
    raise service.Invalid("The pipeline did not converge; open the stage screens to see what is blocking it.")

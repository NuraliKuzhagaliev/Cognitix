"""HTTP API. Bind to 127.0.0.1: the MVP is a single-user local app (no auth layer yet)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

from . import (agent_audit, agent_events, agent_ml, config, db, demo, devices, gate, harness, jobs, llm, masks, metrics,
               ml_service, pipeline, service, train_plan, video)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not db.is_initialized():  # tests initialise their own temporary DB first
        db.init()
    harness.init_schema()
    agent_audit.init_schema()
    jobs.mark_interrupted()
    harness.mark_interrupted()
    yield


app = FastAPI(title="Cognitix", version="0.1.0", lifespan=lifespan)

# Local single-user app: refuse foreign Host headers (DNS rebinding) and cross-origin writes.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
ALLOWED_ORIGINS = {"http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8000", "http://127.0.0.1:8000"} | {
    o.strip() for o in os.environ.get("COGNITIX_ALLOWED_ORIGINS", "").split(",") if o.strip()}
MAX_REQUEST_BYTES = config.MAX_UPLOAD_BYTES + 10 * 1024 * 1024
MAX_PHOTOS_REQUEST_BYTES = config.MAX_PHOTOS_UPLOAD_BYTES + 10 * 1024 * 1024


def _request_cap(path: str) -> tuple[int, str]:
    """Photo sets and dataset archives may be larger than a video clip; everything else keeps the video cap."""
    if path.startswith("/api/projects/") and path.endswith(("/photos", "/videos")):
        return MAX_PHOTOS_REQUEST_BYTES, "The upload is larger than 3 GB."
    return MAX_REQUEST_BYTES, "The file is larger than 300 MB."


@app.middleware("http")
async def guard_requests(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD", "OPTIONS") and origin and origin not in ALLOWED_ORIGINS:
        return JSONResponse({"error": "forbidden_origin", "message": "Cross-site request rejected."}, status_code=403)
    length = request.headers.get("content-length")
    cap, message = _request_cap(request.url.path)
    if length and length.isdigit() and int(length) > cap:
        return JSONResponse({"error": "too_large", "message": message}, status_code=413)
    return await call_next(request)


@app.exception_handler(service.NotFound)
async def _not_found(_: Request, exc: service.NotFound) -> JSONResponse:
    return JSONResponse({"error": "not_found", "message": "Not found."}, status_code=404)


@app.exception_handler(service.Invalid)
async def _invalid(_: Request, exc: service.Invalid) -> JSONResponse:
    return JSONResponse({"error": "invalid", "message": str(exc)}, status_code=400)


@app.exception_handler(video.VideoError)
async def _video_error(_: Request, exc: video.VideoError) -> JSONResponse:
    return JSONResponse({"error": "corrupt_video", "message": str(exc)}, status_code=422)


@app.exception_handler(masks.SegmenterError)
async def _segmenter_error(_: Request, exc: masks.SegmenterError) -> JSONResponse:
    return JSONResponse({"error": exc.code, "message": str(exc)}, status_code=503)


@app.exception_handler(llm.LlmError)
async def _llm_error(_: Request, exc: llm.LlmError) -> JSONResponse:
    status = 402 if exc.code == "budget_exceeded" else 502
    return JSONResponse({"error": exc.code, "message": str(exc)}, status_code=status)


# ---------- models ----------

class ProjectIn(BaseModel):
    name: str = Field("", max_length=120)
    prompt: str = Field("", max_length=4000)


class ProjectPatch(BaseModel):
    name: Optional[str] = Field(None, max_length=120)
    prompt: Optional[str] = Field(None, max_length=4000)
    stage: Optional[str] = None
    budget_limit_usd: Optional[float] = Field(None, ge=0, le=10000)
    clear_budget: bool = False


class ObjectIn(BaseModel):
    cls: str = Field(..., max_length=60)
    box: list[float] = Field(..., min_length=4, max_length=4)


class ObjectEdit(BaseModel):
    box: Optional[list[float]] = Field(None, min_length=4, max_length=4)
    cls: Optional[str] = Field(None, max_length=60)


Coord = Annotated[float, Field(ge=0, le=1)]


class LabelTilesIn(BaseModel):
    mode: Literal["auto", "on", "off"]


class ZoneIn(BaseModel):
    points: list[Annotated[list[Coord], Field(min_length=2, max_length=2)]] = Field(..., min_length=3, max_length=32)
    name: Optional[str] = Field(None, max_length=60)


class VerdictIn(BaseModel):
    verdict: Optional[str] = None
    reason: Optional[str] = Field(None, max_length=40)


class MissedIn(BaseModel):
    t: float = Field(..., ge=0, le=86400)


class RuleIn(BaseModel):
    object_class: Optional[str] = Field(None, max_length=40)
    anchor: Optional[str] = Field(None, pattern="^(bottom_center|center)$")
    min_outside_frames: Optional[int] = Field(None, ge=1, le=30)
    min_inside_frames: Optional[int] = Field(None, ge=1, le=30)
    min_motion: Optional[float] = Field(None, ge=0, le=0.5)
    cooldown_s: Optional[float] = Field(None, ge=0, le=600)


class RulesIn(BaseModel):
    rules: list[dict[str, Any]] = Field(..., max_length=20)  # each rule is checked by events.parse_rule


class CopilotIn(BaseModel):
    question: str = Field(..., max_length=2000)
    frame_id: Optional[str] = Field(None, max_length=40)
    object_id: Optional[str] = Field(None, max_length=40)


class RolesIn(BaseModel):
    roles: dict[str, int]


class BillingIn(BaseModel):
    shared_billing: bool
    shared_pool_usd: float = Field(100, ge=0, le=100000)


class TrainIn(BaseModel):
    epochs: Optional[int] = Field(None, ge=1, le=1000)  # ceiling; training stops earlier when it stops improving
    patience: Optional[int] = Field(None, ge=1, le=100)
    max_hours: Optional[float] = Field(None, gt=0, le=72)  # safety limit only
    tiling: Literal["auto", "on", "off"] = "auto"  # small objects on large frames: train and run on tiles


class PackageIn(BaseModel):
    train_run: Optional[str] = Field(None, max_length=40)  # the model to package; default: the best of the dataset


class PlanDecisionIn(BaseModel):
    approved: bool
    # The human's edits to the proposed plan; checked against what the task can train (train_plan.validate).
    architecture: Optional[str] = Field(None, max_length=40)
    imgsz: Optional[int] = Field(None, ge=32, le=2048)
    tiling: Optional[Literal["auto", "on", "off"]] = None
    epochs_max: Optional[int] = Field(None, ge=1, le=1000)
    patience: Optional[int] = Field(None, ge=1, le=100)


class PipelineIn(BaseModel):
    # The labeling cost the user approved in the UI; the pipeline stops if the estimate is higher.
    approved_usd: Optional[float] = Field(None, ge=0, le=1000)
    max_train_hours: Optional[float] = Field(None, gt=0, le=72)  # safety limit; training stops when it converges


class CutsIn(BaseModel):
    cuts: list[float] = Field(..., max_length=50)


class SourceIn(BaseModel):
    source: str = Field(..., max_length=300)


class KeyframesIn(BaseModel):
    count: int = Field(..., ge=4, le=120)


# ---------- settings ----------

@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "keys_configured": sum(k.configured for k in config.key_slots()), "model": config.MODEL}


@app.get("/api/settings/budget")
def budget() -> dict:
    return llm.budget_status()


@app.put("/api/settings/roles")
def put_roles(body: RolesIn) -> dict:
    try:
        llm.set_role_slots(body.roles)
    except ValueError as e:
        raise service.Invalid(str(e)) from e
    return llm.budget_status()


@app.put("/api/settings/billing")
def put_billing(body: BillingIn) -> dict:
    llm.set_billing_settings(body.shared_billing, body.shared_pool_usd)
    return llm.budget_status()


# ---------- projects ----------

@app.get("/api/projects")
def projects() -> list[dict]:
    return service.list_projects()


@app.post("/api/projects")
def create(body: ProjectIn) -> dict:
    return service.create_project(body.name, body.prompt)


@app.get("/api/projects/{pid}")
def project(pid: str) -> dict:
    return service.get_project(pid)


@app.patch("/api/projects/{pid}")
def patch_project(pid: str, body: ProjectPatch) -> dict:
    return service.update_project(pid, name=body.name, prompt=body.prompt, stage=body.stage,
                                  budget_limit_usd=body.budget_limit_usd, clear_budget=body.clear_budget)


@app.delete("/api/projects/{pid}")
def delete_project(pid: str) -> dict:
    service.delete_project(pid)
    return {"ok": True}


@app.post("/api/projects/{pid}/plan")
def plan(pid: str) -> dict:
    return service.run_planner(pid)


@app.put("/api/projects/{pid}/spec")
def put_spec(pid: str, spec: dict[str, Any]) -> dict:
    return service.update_spec(pid, spec)


# ---------- video ----------

@app.post("/api/projects/{pid}/video")
def upload(pid: str, file: UploadFile = File(...)) -> dict:
    return service.save_upload(pid, file.filename or "", file.file)


@app.post("/api/projects/{pid}/videos")
def upload_videos(pid: str, files: list[UploadFile] = File(...), append: bool = Form(False)) -> dict:
    """Several videos for one project (joined on the server), or with append=true more videos for its current one."""
    return service.save_videos(pid, [(f.filename or "", f.file) for f in files], append=append)


@app.post("/api/projects/{pid}/photos")
def upload_photos(pid: str, files: list[UploadFile] = File(...), labels_reviewed: bool = Form(True)) -> dict:
    """Several photos, or one .zip with photos and optional YOLO / COCO labels."""
    return service.save_photos(pid, [(f.filename or "", f.file) for f in files], labels_reviewed=labels_reviewed)


@app.post("/api/projects/{pid}/demo-video")
def demo_video(pid: str) -> dict:
    path = demo.ensure_demo_video(config.DATA_DIR / "demo" / "warehouse_demo.mp4")
    with path.open("rb") as f:
        return service.save_upload(pid, path.name, f, demo=True)


@app.get("/api/projects/{pid}/video/preview")
def preview(pid: str) -> FileResponse:
    return FileResponse(service.preview_path(pid), media_type="video/mp4")


@app.get("/api/projects/{pid}/video/frame")
def video_frame(pid: str, frame_no: int) -> Response:
    return Response(service.video_frame_jpeg(pid, frame_no), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=3600"})


@app.put("/api/projects/{pid}/cuts")
def put_cuts(pid: str, body: CutsIn) -> dict:
    return service.set_cuts(pid, body.cuts)


@app.put("/api/projects/{pid}/video/source")
def put_source(pid: str, body: SourceIn) -> dict:
    return service.set_video_source(pid, body.source)


@app.post("/api/projects/{pid}/keyframes")
def keyframes(pid: str, body: KeyframesIn) -> dict:
    return service.reselect_keyframes(pid, body.count)


# ---------- jobs ----------

@app.get("/api/projects/{pid}/jobs")
def project_jobs(pid: str) -> list[dict]:
    rows = db.all_rows("SELECT * FROM jobs WHERE project_id=? ORDER BY created_at DESC LIMIT 20", pid)
    return [jobs.to_dict(r) for r in rows]


@app.get("/api/jobs/{job_id}")
def job(job_id: str) -> dict:
    row = db.one("SELECT * FROM jobs WHERE id=?", job_id)
    if not row:
        raise service.NotFound(job_id)
    return jobs.to_dict(row)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    if not db.one("SELECT id FROM jobs WHERE id=?", job_id):
        raise service.NotFound(job_id)
    jobs.cancel(job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/resume")
def resume_job(job_id: str) -> dict:
    try:
        return jobs.resume(job_id)
    except KeyError as e:
        raise service.NotFound(job_id) from e
    except ValueError as e:
        raise service.Invalid(str(e)) from e


# ---------- discover / validate ----------

@app.get("/api/projects/{pid}/labeling/estimate")
def estimate(pid: str) -> dict:
    return service.labeling_estimate(pid)


@app.post("/api/projects/{pid}/prelabel")
def prelabel(pid: str) -> dict:
    return service.start_prelabel(pid)


@app.put("/api/projects/{pid}/labeling/tiles")
def put_label_tiles(pid: str, body: LabelTilesIn) -> dict:
    """Label large frames in tiles (small objects): auto, on or off. Returns the resulting plan."""
    return service.set_label_tiles(pid, body.mode)


@app.post("/api/projects/{pid}/labeling")
def labeling(pid: str) -> dict:
    return service.start_labeling(pid)


@app.get("/api/projects/{pid}/frames")
def frames(pid: str) -> dict:
    return {"frames": service.list_frames(pid), "queue": service.review_queue(pid)}


@app.get("/api/projects/{pid}/frames/{fid}")
def frame(pid: str, fid: str) -> dict:
    return service.get_frame(pid, fid)


@app.get("/api/projects/{pid}/frames/{fid}/image")
def frame_image(pid: str, fid: str) -> FileResponse:
    return FileResponse(service.frame_image_path(pid, fid), media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=86400"})


@app.post("/api/projects/{pid}/frames/{fid}/objects")
def add_object(pid: str, fid: str, body: ObjectIn) -> dict:
    return service.add_object(pid, fid, body.cls, body.box)


class FrameClassIn(BaseModel):
    cls: str = Field(..., max_length=60)


@app.post("/api/projects/{pid}/frames/{fid}/class")
def frame_class(pid: str, fid: str, body: FrameClassIn) -> dict:
    """Classification projects: set the frame's class (accepts or corrects Claude's label)."""
    return service.set_frame_class(pid, fid, body.cls)


class MasksIn(BaseModel):
    object_ids: list[str] | None = Field(None, max_length=500)
    redo: bool = False


@app.post("/api/projects/{pid}/frames/{fid}/masks")
def frame_masks(pid: str, fid: str, body: MasksIn) -> dict:
    """Masks from the boxes of one frame (local segmenter, CPU; seconds)."""
    return service.make_frame_masks(pid, fid, body.object_ids, body.redo)


class MaskEditIn(BaseModel):
    # The box the editor was opened on. A NaN is refused by the service with a 400 (refusing it here would put the
    # NaN into the 422 body, which cannot be serialised as JSON).
    box: list[float] = Field(min_length=4, max_length=4)
    png_base64: str = Field(max_length=22_400_000)  # PNG of the box region, painted pixels opaque (~16 MB decoded)
    updated_at: Optional[float] = None  # the object's version when the editor opened: a change since is refused


@app.put("/api/projects/{pid}/objects/{oid}/mask")
def save_mask(pid: str, oid: str, body: MaskEditIn) -> dict:
    """A mask edited by hand (brush, eraser, polygon); an empty one removes the mask."""
    import base64
    import binascii

    try:
        png = base64.b64decode(body.png_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise service.Invalid("The mask is not valid base64.") from exc
    return service.save_object_mask(pid, oid, body.box, png, body.updated_at)


@app.post("/api/projects/{pid}/masks")
def project_masks(pid: str) -> dict:
    """Background job: masks for every reviewed box that has none yet."""
    return service.start_masks(pid)


@app.post("/api/projects/{pid}/frames/{fid}/reviewed")
def reviewed(pid: str, fid: str) -> dict:
    return service.mark_frame_reviewed(pid, fid)


@app.post("/api/projects/{pid}/objects/{oid}/{action}")
def object_action(pid: str, oid: str, action: str, body: ObjectEdit | None = None) -> dict:
    body = body or ObjectEdit()
    return service.object_action(pid, oid, action, body.box, body.cls)


@app.post("/api/projects/{pid}/undo")
def undo(pid: str) -> dict:
    return service.undo(pid)


@app.get("/api/projects/{pid}/datasets")
def datasets(pid: str) -> list[dict]:
    return service.list_datasets(pid)


@app.post("/api/projects/{pid}/datasets")
def create_dataset(pid: str) -> dict:
    return service.create_dataset_version(pid)


@app.get("/api/projects/{pid}/datasets/{did}/download")
def download_dataset(pid: str, did: str) -> FileResponse:
    path = service.dataset_zip(pid, did)
    return FileResponse(path, media_type="application/zip", filename=Path(path).name)


# ---------- zone / rule / events ----------

@app.put("/api/projects/{pid}/zone")
def put_zone(pid: str, body: ZoneIn) -> dict:
    return service.set_zone(pid, body.points, body.name)


@app.put("/api/projects/{pid}/rules")
def put_rules(pid: str, body: RulesIn) -> dict:
    return service.set_rules(pid, body.rules)


@app.put("/api/projects/{pid}/rule")
def put_rule(pid: str, rule: RuleIn) -> dict:
    return service.set_rule(pid, rule.model_dump(exclude_none=True))


@app.post("/api/projects/{pid}/tracks")
def tracks(pid: str) -> dict:
    return service.start_tracking(pid)


@app.get("/api/projects/{pid}/tracks/at")
def tracks_at(pid: str, frame_no: int) -> list[dict]:
    return service.track_at(pid, frame_no)


@app.get("/api/projects/{pid}/events")
def events_list(pid: str) -> list[dict]:
    return service.list_events(pid)


@app.post("/api/projects/{pid}/events/{eid}/verdict")
def verdict(pid: str, eid: str, body: VerdictIn) -> dict:
    return service.event_verdict(pid, eid, body.verdict, body.reason)


@app.post("/api/projects/{pid}/events/missed")
def missed(pid: str, body: MissedIn) -> dict:
    return service.mark_missed_event(pid, body.t)


@app.post("/api/projects/{pid}/copilot")
def copilot(pid: str, body: CopilotIn) -> dict:
    return service.ask_copilot(pid, body.question, body.frame_id, body.object_id)


# ---------- train / deploy ----------

@app.get("/api/projects/{pid}/train")
def train_status(pid: str) -> dict:
    return ml_service.training_status(pid)


@app.post("/api/projects/{pid}/train")
def train(pid: str, body: TrainIn) -> dict:
    return ml_service.start_training(pid, body.epochs, body.max_hours, body.patience, body.tiling)


@app.get("/api/projects/{pid}/dataset-health")
def dataset_health(pid: str, version: Optional[int] = Query(None, ge=1, le=100000)) -> dict:
    """Checks of a dataset version before training (the latest by default); cached with the version."""
    return ml_service.health(pid, version)


@app.post("/api/projects/{pid}/train/plan")
def propose_train_plan(pid: str) -> dict:
    """Claude's ML engineer proposes a model and settings for the latest dataset; nothing trains until approved."""
    return train_plan.propose(pid)


@app.post("/api/projects/{pid}/train/plan/{plan_id}/decision")
def decide_train_plan(pid: str, plan_id: str, body: PlanDecisionIn) -> dict:
    edits = body.model_dump(exclude={"approved"}, exclude_none=True)
    return train_plan.decide(pid, plan_id, body.approved, edits)


@app.get("/api/projects/{pid}/pipeline")
def pipeline_status(pid: str) -> dict:
    return pipeline.status(pid)


@app.post("/api/projects/{pid}/pipeline")
def pipeline_run(pid: str, body: PipelineIn) -> dict:
    return pipeline.start(pid, body.approved_usd, body.max_train_hours)


@app.post("/api/projects/{pid}/package")
def package(pid: str, body: Optional[PackageIn] = None) -> dict:
    return ml_service.start_package(pid, body.train_run if body else None)


@app.get("/api/projects/{pid}/packages/{rid}/download")
def download_package(pid: str, rid: str) -> FileResponse:
    path = ml_service.package_zip(pid, rid)
    return FileResponse(path, media_type="application/zip", filename=path.name)


# ---------- devices in the field (the devices themselves talk to device_api.py) ----------

class DeviceIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)


class DeviceTargetIn(BaseModel):
    version: Optional[str] = Field(None, max_length=20)


@app.get("/api/projects/{pid}/devices")
def project_devices(pid: str) -> dict:
    return devices.list_devices(pid)


@app.get("/api/projects/{pid}/registry")
def project_registry(pid: str) -> dict:
    return ml_service.registry(pid)


@app.post("/api/projects/{pid}/packages/{version}/release")
def release_package(pid: str, version: str) -> dict:
    """Let a package the quality gate held go to the devices that follow the newest version."""
    service._project_row(pid)
    return gate.release(pid, version)


@app.get("/api/projects/{pid}/drift")
def project_drift(pid: str, days: int = Query(30, ge=1, le=365)) -> dict:
    return devices.drift(pid, days)


@app.post("/api/projects/{pid}/devices")
def add_device(pid: str, body: DeviceIn) -> dict:
    return devices.add_device(pid, body.name)


@app.delete("/api/projects/{pid}/devices/{did}")
def revoke_device(pid: str, did: str) -> dict:
    return devices.revoke_device(pid, did)


@app.put("/api/projects/{pid}/devices/target")
def device_target(pid: str, body: DeviceTargetIn) -> dict:
    return devices.set_target(pid, body.version)


# ---------- agents ----------

class DecisionIn(BaseModel):
    approved: bool
    note: str = Field("", max_length=1000)


class ResolveIn(BaseModel):
    action: str = Field(..., pattern="^(apply|dismiss)$")


def _agent_call(fn, *args):
    try:
        return fn(*args)
    except KeyError as e:
        raise service.NotFound(str(e)) from e
    except ValueError as e:
        raise service.Invalid(str(e)) from e


@app.get("/api/projects/{pid}/agents/runs")
def agent_runs(pid: str) -> list[dict]:
    service.get_project(pid)
    rows = db.all_rows("SELECT * FROM agent_runs WHERE project_id=? ORDER BY created_at DESC LIMIT 30", pid)
    return [harness.run_dict(r) for r in rows]


@app.get("/api/agents/runs/{rid}")
def agent_run(rid: str, after: int = 0) -> dict:
    return _agent_call(lambda: harness.run_dict(harness._run_row(rid), with_steps_after=after))


@app.post("/api/projects/{pid}/agents/{agent}/start")
def agent_start(pid: str, agent: str) -> dict:
    service.get_project(pid)
    return _agent_call(harness.start, pid, agent, {})


@app.post("/api/agents/runs/{rid}/cancel")
def agent_cancel(rid: str) -> dict:
    return _agent_call(harness.cancel, rid)


@app.post("/api/agents/runs/{rid}/resume")
def agent_resume(rid: str) -> dict:
    return _agent_call(harness.resume, rid)


@app.post("/api/agents/runs/{rid}/decision")
def agent_decision(rid: str, body: DecisionIn) -> dict:
    return _agent_call(harness.decide, rid, body.approved, body.note)


@app.get("/api/agents/runs/{rid}/images/{name}")
def agent_image(rid: str, name: str) -> FileResponse:
    if not db.one("SELECT id FROM agent_runs WHERE id=?", rid):
        raise service.NotFound(rid)
    if not name.endswith(".jpg") or not name[:-4].replace("_", "").isalnum():
        raise service.NotFound(name)
    path = agent_audit.image_dir(rid) / name
    if not path.is_file():
        raise service.NotFound(name)
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/projects/{pid}/agents/findings")
def findings(pid: str) -> list[dict]:
    service.get_project(pid)
    return agent_audit.list_findings(pid)


@app.post("/api/agents/findings/{fid}/resolve")
def resolve_finding(fid: str, body: ResolveIn) -> dict:
    return agent_audit.resolve(fid, body.action)


class TrialIn(BaseModel):
    frames: int = Field(..., ge=1, le=100)
    seconds_per_frame: float = Field(..., ge=0, le=3600)
    mean_iou: Optional[float] = Field(None, ge=0, le=1)
    missed: int = Field(0, ge=0, le=10000)
    extra: int = Field(0, ge=0, le=10000)


@app.post("/api/projects/{pid}/manual-trial")
def manual_trial(pid: str, body: TrialIn) -> dict:
    service.get_project(pid)
    return metrics.save_manual_trial(pid, body.frames, body.seconds_per_frame, body.mean_iou, body.missed, body.extra)


@app.get("/api/projects/{pid}/value")
def value(pid: str) -> dict:
    service.get_project(pid)
    return metrics.value_metrics(pid)


@app.get("/api/{rest:path}")
def api_404(rest: str) -> None:
    raise HTTPException(404)


_dist = config.ROOT / "web" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="web")

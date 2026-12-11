"""Project operations: the pipeline Describe -> Discover -> Validate -> Train -> Deploy -> Improve."""

from __future__ import annotations

import re
import shutil
import threading
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import BinaryIO, Iterator

from . import (agents, config, db, dataset_health, events, export, jobs, labeltiles, llm, masks, media_import, tracking,
               video, zeroshot)

STAGES = ("describe", "discover", "validate", "train", "deploy", "improve")
DISPUTE_CONFIDENCE = 0.6
LABEL_WORKERS = 4
# Trust check of the free detector: Claude labels this many detector frames; the detector is trusted only if at
# least DETECTOR_CHECK_MIN_EXACT of them match Claude exactly (same boxes per class, IoU >= 0.5). Simulated on
# Construction-PPE with ground truth in place of Claude: a 94%-exact detector (person) passes 96% of the time, a
# 66%-exact one (person + helmet + vest + forklift) about a third of the time.
# Smaller projects get a smaller check (a quarter of the detector frames, at least 3) and must match on every frame.
DETECTOR_CHECK_FRAMES = 6
DETECTOR_CHECK_MIN_EXACT = 5
DETECTOR_CHECK_MIN_FRAMES = 3


class NotFound(KeyError):
    pass


class Invalid(ValueError):
    pass


# ---------- helpers ----------

def project_dir(pid: str) -> Path:
    return config.DATA_DIR / "projects" / pid


def _project_row(pid: str):
    row = db.one("SELECT * FROM projects WHERE id=?", pid)
    if not row:
        raise NotFound(pid)
    return row


def _touch(pid: str, **fields: object) -> None:
    sets = ", ".join(f"{k}=?" for k in fields)
    db.execute(f"UPDATE projects SET {sets}{', ' if sets else ''}updated_at=? WHERE id=?", *fields.values(), db.now(), pid)


def _mask_json(mask: list | None) -> str | None:
    """SQL NULL (not the JSON text "null") when there is no mask, so `mask_json IS NULL` means "box only"."""
    return db.dumps(mask) if mask else None


def _object_dict(row) -> dict:
    return {
        "id": row["id"],
        "frame_id": row["frame_id"],
        "cls": row["cls"],
        "box": db.loads(row["box_json"]),
        "original_box": db.loads(row["original_box_json"]),
        "source": row["source"],
        "state": row["state"],
        "confidence": row["confidence"],
        "note": row["note"],
        "provenance": db.loads(row["provenance_json"]),
        "mask": db.loads(row["mask_json"]),
        "updated_at": row["updated_at"],
    }


def _frame_dict(row, counts: dict | None = None) -> dict:
    d = {
        "id": row["id"],
        "frame_no": row["frame_no"],
        "t": row["t"],
        "width": row["width"],
        "height": row["height"],
        "status": row["status"],
        "disputed": bool(row["disputed"]),
        "dispute_reason": row["dispute_reason"],
        "note": row["note"],
        "url": f"/api/projects/{row['project_id']}/frames/{row['id']}/image",
    }
    origin = db.loads(row["origin_json"]) if "origin_json" in row.keys() else None
    if origin:  # a frame a device sent: which device and camera, when, and why
        d["origin"] = origin
    if counts is not None:
        d["counts"] = counts
    return d


def project_rules(row) -> list[dict]:
    """The project's rule list. Projects from before rule lists keep their one zone-entry rule (rule_json)."""
    stored = db.loads(row["rules_json"]) if "rules_json" in row.keys() else None
    if stored is not None:  # an empty list is a choice: no rules
        return stored
    legacy = _clamped_zone_rule(db.loads(row["rule_json"]) or default_rule(db.loads(row["spec_json"])))
    return [events.parse_rule({"id": "r1", "type": "zone_entry", **legacy})]


def _num_or(v: object, default: float, lo: float, hi: float) -> float:
    """A number from the planner or an old rule, clamped to the range the rules accept; junk -> default."""
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return default if x != x or x in (float("inf"), float("-inf")) else max(lo, min(hi, x))


def _clamped_zone_rule(rule: dict) -> dict:
    """Old rule_json and planner numbers were never range-checked: bring them into the zone-entry rule's ranges so
    an old project or an odd plan still opens."""
    keep = {k: rule[k] for k in ("object_class", "dedupe_radius") if k in rule}
    out = {**keep, "anchor": rule.get("anchor") if rule.get("anchor") in ("bottom_center", "center") else
           "bottom_center",
           "min_outside_frames": int(_num_or(rule.get("min_outside_frames"), 2, 1, 30)),
           "min_inside_frames": int(_num_or(rule.get("min_inside_frames"), 2, 1, 30)),
           "min_motion": _num_or(rule.get("min_motion"), 0.01, 0, 0.5),
           "cooldown_s": _num_or(rule.get("cooldown_s"), 5.0, 0, 600)}
    if "dedupe_radius" in out:
        out["dedupe_radius"] = _num_or(out["dedupe_radius"], 0.08, 0, 0.5)
    if not isinstance(out.get("object_class"), str) or not out["object_class"].strip():
        out["object_class"] = "object"
    return out


def first_zone_rule(rules: list[dict], spec: dict | None) -> dict:
    """The first zone-entry rule's settings (what the zone-boundary checks and the event agent tune)."""
    for r in rules:
        if r["type"] == "zone_entry":
            return {k: v for k, v in r.items() if k not in ("id", "type", "name")}
    return default_rule(spec)


def default_rule(spec: dict | None) -> dict:
    ev = (spec or {}).get("event") or {}
    objects = (spec or {}).get("objects") or [{"name": "object"}]
    base = events.EventRule(object_class=ev.get("subject") or objects[0]["name"])
    return _clamped_zone_rule({
        "object_class": base.object_class,
        "anchor": ev.get("anchor", base.anchor),
        "min_outside_frames": ev.get("min_outside_frames", base.min_outside_frames),
        "min_inside_frames": ev.get("min_inside_frames", base.min_inside_frames),
        "min_motion": base.min_motion,
        "cooldown_s": ev.get("cooldown_s", base.cooldown_s),
    })


def default_rules(spec: dict | None) -> list[dict]:
    """The first rule from the planner's spec: its event type and numbers, else a zone entry for the subject."""
    ev = (spec or {}).get("event") or {}
    base = {"id": "r1", "type": "zone_entry", **default_rule(spec)}
    kind = ev.get("type")
    rule: dict = {"id": "r1", "type": kind, "object_class": base["object_class"]}
    if kind == "dwell":
        rule["min_seconds"] = _num_or(ev.get("min_seconds") or 30, 30, 1, 86400)
    elif kind == "line_cross":
        rule["line"] = [[0.1, 0.6], [0.9, 0.6]]  # a starting line across the frame; the user moves it in Improve
    elif kind == "count":
        rule["min_count"] = int(_num_or(ev.get("min_count") or 2, 2, 1, 1000))
    elif kind == "missing":
        rule["required_class"] = ev.get("other_class")
    elif kind == "proximity":
        rule["other_class"] = ev.get("other_class")
    else:
        return [events.parse_rule(base)]
    try:
        return [events.parse_rule(rule)]
    except ValueError:  # e.g. the planner named no second class: fall back to the zone entry
        return [events.parse_rule(base)]


# ---------- projects ----------

def create_project(name: str, prompt: str) -> dict:
    name = (name or "").strip()[:120] or "New project"
    prompt = (prompt or "").strip()[:4000]
    pid = db.new_id("prj")
    ts = db.now()
    db.execute(
        "INSERT INTO projects(id, name, prompt, stage, created_at, updated_at) VALUES(?,?,?,?,?,?)",
        pid, name, prompt, "describe", ts, ts,
    )
    project_dir(pid).mkdir(parents=True, exist_ok=True)
    return get_project(pid)


def _counts(pid: str) -> dict:
    fr = db.one(
        "SELECT COUNT(*) n, SUM(status='validated') v, SUM(disputed=1 AND status!='validated') d, SUM(status='proposed') p "
        "FROM frames WHERE project_id=?",
        pid,
    )
    ob = db.one(
        "SELECT SUM(state='proposed') p, SUM(state='accepted') a, SUM(state='corrected') c, SUM(state='rejected') r, "
        "SUM(state='added') ad, SUM(state IN ('accepted','corrected','added') AND mask_json IS NOT NULL) m "
        "FROM objects WHERE project_id=?",
        pid,
    )
    ev = db.one("SELECT COUNT(*) n FROM events WHERE project_id=?", pid)
    return {
        "frames": fr["n"] or 0,
        "frames_validated": fr["v"] or 0,
        "frames_disputed_open": fr["d"] or 0,
        "frames_proposed": fr["p"] or 0,
        "objects_proposed": ob["p"] or 0,
        "objects_accepted": ob["a"] or 0,
        "objects_corrected": ob["c"] or 0,
        "objects_rejected": ob["r"] or 0,
        "objects_added": ob["ad"] or 0,
        "objects_masked": ob["m"] or 0,
        "events": ev["n"] or 0,
    }


def _next_action(stage: str, counts: dict, has_video: bool, has_spec: bool) -> str:
    if not has_spec:
        return "Describe the task"
    if not has_video:
        return "Upload a video or photos"
    if counts["frames_proposed"] == 0 and counts["frames_validated"] == 0:
        return "Get Claude proposals"
    if counts["objects_proposed"] > 0:
        return f"Review labels ({counts['objects_proposed']} in queue)"
    if stage in ("describe", "discover", "validate"):
        return "Build a dataset version"
    return "Continue"


def get_project(pid: str) -> dict:
    row = _project_row(pid)
    counts = _counts(pid)
    vid = db.loads(row["video_json"])
    spec = db.loads(row["spec_json"])
    thumb = db.one("SELECT id FROM frames WHERE project_id=? ORDER BY t LIMIT 1", pid)
    return {
        "id": row["id"],
        "name": row["name"],
        "prompt": row["prompt"],
        "stage": row["stage"],
        "spec": spec,
        "spec_version": row["spec_version"],
        "zone": db.loads(row["zone_json"]),
        "task": task_of(spec),
        "class_region": class_region(db.loads(row["zone_json"])) if task_of(spec) == "classification" else None,
        "zone_version": row["zone_version"],
        "rule": first_zone_rule(project_rules(row), spec),
        "rules": project_rules(row),
        "rule_version": row["rule_version"],
        "video": vid,
        "media_kind": (vid or {}).get("kind", "video"),
        "cuts": db.loads(row["cuts_json"]) or [],
        "budget_limit_usd": row["budget_limit_usd"],
        "spent_usd": round(llm.spent_by_project(pid), 4),
        "is_demo": bool(row["is_demo"]),
        "counts": counts,
        "next_action": _next_action(row["stage"], counts, bool(vid and vid.get("status") == "ready"), bool(spec)),
        "thumb_url": f"/api/projects/{pid}/frames/{thumb['id']}/image" if thumb else None,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def list_projects() -> list[dict]:
    rows = db.all_rows("SELECT id FROM projects ORDER BY updated_at DESC LIMIT 50")
    return [get_project(r["id"]) for r in rows]


def update_project(pid: str, *, name: str | None = None, prompt: str | None = None, stage: str | None = None,
                   budget_limit_usd: float | None = None, clear_budget: bool = False) -> dict:
    _project_row(pid)
    fields: dict[str, object] = {}
    if name is not None:
        fields["name"] = name.strip()[:120] or "Untitled"
    if prompt is not None:
        fields["prompt"] = prompt.strip()[:4000]
    if stage is not None:
        if stage not in STAGES:
            raise Invalid("Unknown stage.")
        fields["stage"] = stage
    if budget_limit_usd is not None:
        if budget_limit_usd < 0:
            raise Invalid("The spend limit cannot be negative.")
        fields["budget_limit_usd"] = float(budget_limit_usd)
    if clear_budget:
        fields["budget_limit_usd"] = None
    _touch(pid, **fields)
    return get_project(pid)


def delete_project(pid: str) -> None:
    _project_row(pid)
    for table in ("objects", "frames", "revisions", "datasets", "jobs", "runs", "events", "devices", "device_runs",
                  "drift_days"):
        db.execute(f"DELETE FROM {table} WHERE project_id=?", pid)
    db.execute("DELETE FROM projects WHERE id=?", pid)
    shutil.rmtree(project_dir(pid), ignore_errors=True)


# ---------- Describe ----------

CLASS_NAME = re.compile(r"[a-z0-9_]{1,40}", re.ASCII)
PROMPT_WORDS = re.compile(r"[a-z0-9][a-z0-9 \-]{0,39}", re.ASCII)
MAX_SPEC_BYTES = 16_000
TASKS = ("detection", "classification", "segmentation")
REGION_PAD = 0.05  # the classified area: the zone's bounding box plus this margin (share of the frame)


def task_of(spec: dict | None) -> str:
    """detection (boxes), segmentation (boxes with masks; the model outlines every pixel and the package measures area)
    or classification (one class per frame or per zone crop)."""
    task = (spec or {}).get("task")
    return task if task in TASKS else "detection"


def class_region(zone: dict | None) -> list[float]:
    """What a classification project looks at: the zone's bounding box (padded) or the whole frame."""
    if not zone or not zone.get("points"):
        return [0.0, 0.0, 1.0, 1.0]
    xs = [float(p[0]) for p in zone["points"]]
    ys = [float(p[1]) for p in zone["points"]]
    return [round(max(0.0, min(xs) - REGION_PAD), 4), round(max(0.0, min(ys) - REGION_PAD), 4),
            round(min(1.0, max(xs) + REGION_PAD), 4), round(min(1.0, max(ys) + REGION_PAD), 4)]


def _clean_prompts(raw: object, name: str) -> list[str]:
    """Detector words: short lowercase English phrases; the class id as words is always first."""
    words = [name.replace("_", " ")]
    if isinstance(raw, list):
        for w in raw:
            w = " ".join(str(w).strip().lower().split())
            if w and PROMPT_WORDS.fullmatch(w) and w not in words:  # the regex also caps the length at 40
                words.append(w)
    return words[:6]


def clean_spec(spec: dict) -> dict:
    """Class names reach data.yaml and the training toolchain: only short snake_case ids are allowed."""
    objects = spec.get("objects") or []
    if not isinstance(objects, list) or not objects or len(objects) > 20:
        raise Invalid("The spec needs 1 to 20 objects.")
    cleaned = []
    for o in objects:
        if not isinstance(o, dict):
            raise Invalid("Invalid object in the spec.")
        name = "_".join(str(o.get("name", "")).strip().lower().split())[:40]
        if not CLASS_NAME.fullmatch(name):
            raise Invalid(f"Class id '{name[:40]}' may only contain a-z, 0-9 and _.")
        cleaned.append({"name": name, "label_ru": str(o.get("label_ru", name))[:60],
                        "description": str(o.get("description", ""))[:300],
                        "prompts": _clean_prompts(o.get("prompts") or o.get("detector_prompts"), name)})
    if len({o["name"] for o in cleaned}) != len(cleaned):
        raise Invalid("Class ids must be unique.")
    task = task_of(spec)
    if task == "classification" and len(cleaned) < 2:
        raise Invalid("Classification needs at least 2 classes (e.g. occupied and free).")
    spec = {**spec, "objects": cleaned, "task": task}
    if len(db.dumps(spec).encode()) > MAX_SPEC_BYTES:
        raise Invalid("The spec is too large.")
    return spec


def run_planner(pid: str) -> dict:
    row = _project_row(pid)
    if not row["prompt"].strip():
        raise Invalid("Describe what the camera should notice.")
    first = db.one("SELECT path FROM frames WHERE project_id=? ORDER BY t LIMIT 1", pid)
    jpeg = video.jpeg_for_model(Path(first["path"]), 768) if first else None
    spec, result = agents.plan(pid, row["prompt"], jpeg)
    spec = clean_spec(_keep_imported_classes(pid, row, spec))
    fields: dict[str, object] = {
        "spec_json": db.dumps(spec),
        "spec_version": row["spec_version"] + 1,
        "name": spec.get("title") or row["name"],
    }
    if row["rule_version"] == 0:
        fields["rule_json"] = db.dumps(default_rule(spec))
        fields["rules_json"] = db.dumps(default_rules(spec))
    _touch(pid, **fields)
    return {"project": get_project(pid), "cost_usd": result.cost_usd}


def _keep_imported_classes(pid: str, row, spec: dict) -> dict:
    """A re-plan must not drop classes that imported dataset labels use: their boxes would lose their class."""
    used = [r["cls"] for r in db.all_rows("SELECT DISTINCT cls FROM objects WHERE project_id=? AND source='import'", pid)]
    have = {o["name"] for o in spec.get("objects", [])}
    old = {o["name"]: o for o in (db.loads(row["spec_json"]) or {}).get("objects", [])}
    extra = [old.get(c) or {"name": c, "label_ru": c, "description": "", "prompts": []} for c in used if c not in have]
    return {**spec, "objects": [*spec.get("objects", []), *extra]} if extra else spec


def update_spec(pid: str, spec: dict) -> dict:
    row = _project_row(pid)
    spec = clean_spec(spec)
    # Detection and segmentation share the labels (boxes, with masks for segmentation); frame classes are another kind.
    before_task = task_of(db.loads(row["spec_json"]))
    if (task_of(spec) == "classification") != (before_task == "classification") and (
            db.one("SELECT id FROM objects WHERE project_id=? AND state!='rejected' LIMIT 1", pid)
            or db.one("SELECT id FROM datasets WHERE project_id=? LIMIT 1", pid)):
        raise Invalid("The task type cannot change once frames are labeled: boxes and frame classes are different "
                      "labels. Start a new project from the same video for the other task type.")
    old = [o["name"] for o in (db.loads(row["spec_json"]) or {}).get("objects", [])]
    new = [o["name"] for o in spec["objects"]]
    if len(old) == len(new):  # same list, edited in place: carry existing boxes over to the renamed class
        renamed = {b: a for b, a in zip(old, new) if b != a and a not in old}
        for before_name, after_name in renamed.items():
            db.execute("UPDATE objects SET cls=? WHERE project_id=? AND cls=?", after_name, pid, before_name)
        stored = db.loads(row["rules_json"])
        if renamed and stored:  # rules name classes too: keep them on the renamed class
            moved = [{k: renamed.get(v, v) if k in ("object_class", "other_class", "required_class") else v
                      for k, v in r.items()} for r in stored]
            _touch(pid, rules_json=db.dumps(moved), rule_json=db.dumps(first_zone_rule(moved, spec)))
    _touch(pid, spec_json=db.dumps(spec), spec_version=row["spec_version"] + 1)
    # New object names or detector words: the free detector may look at still-unlabeled frames again.
    db.execute("UPDATE frames SET prelabeled=0 WHERE project_id=? AND status='pending'", pid)
    _record(pid, "spec", pid, "edit_spec", db.loads(row["spec_json"]), spec)
    return get_project(pid)


# ---------- photos and datasets ----------

_media_locks: dict[str, threading.RLock] = {}
_media_locks_guard = threading.Lock()


@contextmanager
def _media_change(pid: str) -> Iterator[None]:
    """One media change per project at a time: concurrent uploads must not reset or overwrite each other's work."""
    with _media_locks_guard:
        lock = _media_locks.setdefault(pid, threading.RLock())
    if not lock.acquire(blocking=False):
        raise Invalid("Another upload to this project is in progress; wait until it is done.")
    try:
        if jobs.active_job(pid, "ingest") or jobs.active_job(pid, "photos"):
            raise Invalid("A video or photos are still being processed; wait until it is done.")
        yield
    finally:
        lock.release()


def _reset_media(pid: str) -> None:
    """New media invalidates frames, proposals, tracks and runs of the old one."""
    for table in ("objects", "frames", "runs", "events"):
        db.execute(f"DELETE FROM {table} WHERE project_id=?", pid)
    db.execute("UPDATE revisions SET undone=1 WHERE project_id=? AND target IN ('object','frame')", pid)
    db.set_setting(f"label_tiles_evidence:{pid}", {"boxes": 0, "tiny": 0})
    d = project_dir(pid)
    for sub in ("frames", "clips"):
        shutil.rmtree(d / sub, ignore_errors=True)
    for f in d.glob("source-*clips.mp4"):
        f.unlink(missing_ok=True)


def save_photos(pid: str, files: list[tuple[str, BinaryIO]], *, labels_reviewed: bool = True) -> dict:
    """Photos (several images) or one .zip with photos and optional YOLO / COCO labels become the project's frames."""
    _project_row(pid)
    with _media_change(pid):
        return _save_photos(pid, files, labels_reviewed=labels_reviewed)


def _save_photos(pid: str, files: list[tuple[str, BinaryIO]], *, labels_reviewed: bool) -> dict:
    if not files:
        raise Invalid("Choose photos or a .zip archive.")
    d = project_dir(pid)
    d.mkdir(parents=True, exist_ok=True)
    dst = d / "photos.zip"
    tmp = d / "photos.zip.part"
    size = 0

    def guard(n: int) -> None:
        if n > config.MAX_PHOTOS_UPLOAD_BYTES:
            tmp.unlink(missing_ok=True)
            raise Invalid("The upload is larger than 3 GB.")

    single_zip = len(files) == 1 and Path(files[0][0] or "").suffix.lower() == ".zip"
    if single_zip:
        with tmp.open("wb") as out:
            while chunk := files[0][1].read(1024 * 1024):
                size += len(chunk)
                guard(size)
                out.write(chunk)
        name = Path(files[0][0]).name
    else:  # loose images are packed into one archive so both paths share the same reader
        import zipfile

        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
            for i, (fname, stream) in enumerate(files):
                ext = Path(fname or "").suffix.lower()
                if ext not in media_import.IMAGE_EXT:
                    continue
                data = stream.read(media_import.MAX_IMAGE_BYTES + 1)
                if len(data) > media_import.MAX_IMAGE_BYTES:
                    raise Invalid(f"{Path(fname).name} is larger than 40 MB.")
                size += len(data)
                guard(size)
                zf.writestr(f"{i:05d}_{media_import.class_id(Path(fname).stem)}{ext}", data)
        name = f"{len(files)} photos"
    if size == 0:
        tmp.unlink(missing_ok=True)
        raise Invalid("The upload is empty.")
    tmp.replace(dst)
    _reset_media(pid)
    _touch(pid, video_json=db.dumps({"status": "processing", "kind": "images", "filename": name, "size": size,
                                     "path": str(dst)}), is_demo=0)
    return jobs.start(pid, "photos", {"labels_reviewed": bool(labels_reviewed)})


@jobs.register("photos")
def _job_photos(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    row = _project_row(pid)
    media = db.loads(row["video_json"]) or {}
    src = Path(media["path"])
    ctx.progress(0, 1, "Reading the archive")
    try:
        plan = media_import.read_zip(src)
    except media_import.ImportError_ as e:
        media.update(status="error", error=str(e))
        _touch(pid, video_json=db.dumps(media))
        raise Invalid(str(e)) from e
    reviewed = bool(params.get("labels_reviewed", True)) and plan.label_format is not None
    classes = _merge_dataset_classes(pid, plan.class_names) if plan.class_names else {}
    total, boxes, skipped, imported_masks = len(plan.images), 0, 0, 0
    out_dir = project_dir(pid) / "frames"
    ts = db.now()
    for i, (im, data) in enumerate(media_import.iter_image_bytes(src, plan)):
        try:
            img = media_import.decode_image(data)
        except media_import.ImportError_:
            skipped += 1
            continue
        path = out_dir / f"{i:06d}.jpg"
        sha = video.save_jpeg(img, path)
        h, w = img.shape[:2]
        fid = db.new_id("frm")
        # An image the label files do not mention has no labels at all (not "nothing here"): it waits for review.
        status = "validated" if reviewed and im.listed else ("proposed" if im.boxes else "pending")
        db.execute(
            "INSERT INTO frames(id, project_id, frame_no, t, path, sha, width, height, status, note, prelabeled) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            fid, pid, i, float(i), str(path), sha, w, h, status, im.name[-200:], 1 if im.boxes else 0,
        )
        for k, (cls, box) in enumerate(im.boxes):
            if cls not in classes:
                continue
            seg = im.segs[k] if k < len(im.segs) else None
            # COCO masks come along as our rings (the imported dataset's own outline, kept as drawn).
            mask = masks.coco_segmentation_to_rings(seg[0], seg[1], seg[2], w, h) if seg else []
            db.execute(
                "INSERT INTO objects(id, project_id, frame_id, cls, box_json, original_box_json, source, state, "
                "confidence, note, provenance_json, mask_json, created_at, updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                db.new_id("obj"), pid, fid, classes[cls], db.dumps(box), db.dumps(box), "import",
                "accepted" if reviewed else "proposed", None, None,
                db.dumps({"agent": "import", "format": plan.label_format, "file": im.name[-200:],
                          "class": cls, "frame_no": i, "t": float(i), "at": ts}),
                _mask_json(mask), ts, ts,
            )
            boxes += 1
            imported_masks += bool(mask)
        if i % 10 == 0 or i == total - 1:
            ctx.progress(i + 1, total, f"Saving photos: {i + 1} of {total}")
    info = {"images": total - skipped, "skipped": skipped, "label_format": plan.label_format,
            "imported_boxes": boxes, "imported_masks": imported_masks, "labels_reviewed": reviewed,
            "classes": sorted(set(classes.values()))}
    media.update(status="ready", info=info)
    _touch(pid, video_json=db.dumps(media), stage="validate" if reviewed else "discover")
    return info


def _merge_dataset_classes(pid: str, names: list[str]) -> dict[str, str]:
    """Add the dataset's classes to the spec (creating a spec if there is none). Returns dataset name -> class id."""
    row = _project_row(pid)
    spec = db.loads(row["spec_json"]) or {"title": row["name"] or "Imported dataset", "objects": [], "event": None,
                                          "expected_output": "", "question": None, "assumptions": []}
    have = {o["name"] for o in spec["objects"]}
    mapping: dict[str, str] = {}
    for n in names:
        cid = media_import.class_id(n)
        mapping[n] = cid
        if cid not in have and len(spec["objects"]) < 20:
            spec["objects"].append({"name": cid, "label_ru": n[:60], "description": "", "prompts": []})
            have.add(cid)
    spec = clean_spec(spec)
    kept = {o["name"] for o in spec["objects"]}
    _touch(pid, spec_json=db.dumps(spec), spec_version=row["spec_version"] + (0 if row["spec_json"] else 1))
    return {n: c for n, c in mapping.items() if c in kept}


def media_kind(pid: str) -> str:
    return (db.loads(_project_row(pid)["video_json"]) or {}).get("kind", "video")


def _require_media(pid: str) -> None:
    media = db.loads(_project_row(pid)["video_json"]) or {}
    if media.get("status") != "ready":
        raise Invalid("Upload a video or photos first.")


# ---------- video ----------

def save_upload(pid: str, filename: str, stream: BinaryIO, *, demo: bool = False) -> dict:
    _project_row(pid)
    with _media_change(pid):
        return _save_upload(pid, filename, stream, demo=demo)


def _save_upload(pid: str, filename: str, stream: BinaryIO, *, demo: bool = False) -> dict:
    ext = Path(filename or "").suffix.lower()
    if ext not in config.ALLOWED_VIDEO_EXT:
        raise Invalid(f"Format {ext or '(no extension)'} is not supported. Use: {', '.join(sorted(config.ALLOWED_VIDEO_EXT))}.")
    d = project_dir(pid)
    d.mkdir(parents=True, exist_ok=True)
    dst = d / f"source{ext}"
    size = 0
    with dst.open("wb") as out:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            if size > config.MAX_UPLOAD_BYTES:
                out.close()
                dst.unlink(missing_ok=True)
                raise Invalid("The file is larger than 300 MB. A short clip (up to 2 minutes) is enough for a first project.")
            out.write(chunk)
    if size == 0:
        dst.unlink(missing_ok=True)
        raise Invalid("The file is empty.")
    _reset_media(pid)
    _touch(pid, video_json=db.dumps({"status": "processing", "filename": Path(filename).name, "size": size,
                                     "path": str(dst)}), is_demo=1 if demo else 0)
    return jobs.start(pid, "ingest", {"keyframes": 16})


def save_videos(pid: str, files: list[tuple[str, BinaryIO]], *, append: bool = False) -> dict:
    """Several clips (or one more clip for an existing video project) become one project video. The server joins them;
    the joins become cut points, so tracks never cross clips and validation takes whole clips."""
    _project_row(pid)
    if not files:
        raise Invalid("Choose one or more videos.")
    with _media_change(pid):
        return _save_videos(pid, files, append=append)


def _save_videos(pid: str, files: list[tuple[str, BinaryIO]], *, append: bool) -> dict:
    current = db.loads(_project_row(pid)["video_json"]) or {}
    if append:
        if current.get("kind") == "images":
            raise Invalid("This project is made of photos; videos cannot be added to it.")
        if current.get("status") != "ready":
            raise Invalid("Upload a video first, then add more.")
    elif len(files) == 1:
        name, stream = files[0]
        return _save_upload(pid, name, stream)
    existing = len(current.get("clips") or [1]) if append else 0
    if existing + len(files) > config.MAX_CLIPS:
        raise Invalid(f"A project holds at most {config.MAX_CLIPS} videos.")
    for name, _ in files:
        ext = Path(name or "").suffix.lower()
        if ext not in config.ALLOWED_VIDEO_EXT:
            raise Invalid(f"{Path(name).name or 'A file'}: format {ext or '(no extension)'} is not supported. "
                          f"Use: {', '.join(sorted(config.ALLOWED_VIDEO_EXT))}.")
    up = project_dir(pid) / "uploads" / db.new_id("up")
    up.mkdir(parents=True)
    saved: list[dict] = []
    for i, (name, stream) in enumerate(files):
        dst = up / f"{i:02d}{Path(name).suffix.lower()}"
        size = 0
        with dst.open("wb") as out:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                if size > config.MAX_UPLOAD_BYTES:
                    out.close()
                    shutil.rmtree(up, ignore_errors=True)
                    raise Invalid(f"{Path(name).name} is larger than 300 MB.")
                out.write(chunk)
        if size == 0:
            shutil.rmtree(up, ignore_errors=True)
            raise Invalid(f"{Path(name).name} is empty.")
        saved.append({"path": str(dst), "name": Path(name).name, "size": size})
    if not append:
        _reset_media(pid)
        _touch(pid, video_json=db.dumps({"status": "processing", "filename": f"{len(saved)} videos",
                                         "size": sum(f["size"] for f in saved)}), cuts_json=db.dumps([]), is_demo=0)
    return jobs.start(pid, "ingest", {"keyframes": 16, "uploads": saved, "append": append, "upload_dir": str(up)})


def _clip_keyframes(total: int, durations: list[float]) -> list[int]:
    """Keyframes per clip: proportional to duration, at least MIN_CLIP_KEYFRAMES each."""
    whole = sum(durations) or 1.0
    return [max(config.MIN_CLIP_KEYFRAMES, round(total * d / whole)) for d in durations]


def _discard_failed_clips(pid: str, params: dict, error: str) -> None:
    """A failed join leaves the project as it was: an append keeps the current video, frames and labels; files and
    frames made for the failed clips are removed."""
    d = project_dir(pid)
    shutil.rmtree(params.get("upload_dir") or d / "uploads", ignore_errors=True)
    vid = db.loads(_project_row(pid)["video_json"]) or {}
    keep_parts = {Path(c["part"]).name for c in vid.get("clips") or []} if params.get("append") else set()
    for f in (d / "clips").glob("*.mp4"):
        if f.name not in keep_parts:
            f.unlink(missing_ok=True)
    for f in d.glob("source-*clips.mp4"):
        if str(f) != vid.get("path"):
            f.unlink(missing_ok=True)
    if params.get("append"):
        total = (vid.get("info") or {}).get("frame_count", 0)
        # The failed clip's frames only: frames sent back by devices (origin_json) are numbered far above any clip.
        for fr in db.all_rows("SELECT id, path FROM frames WHERE project_id=? AND frame_no>=? AND origin_json IS NULL",
                              pid, total):
            db.execute("DELETE FROM objects WHERE frame_id=?", fr["id"])
            db.execute("DELETE FROM frames WHERE id=?", fr["id"])
            Path(fr["path"]).unlink(missing_ok=True)
    else:
        _touch(pid, video_json=db.dumps({**vid, "status": "error", "error": error}))


def _ingest_clips(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    vid = db.loads(_project_row(pid)["video_json"]) or {}
    append = bool(params.get("append"))
    d = project_dir(pid)
    parts_dir = d / "clips"
    parts_dir.mkdir(parents=True, exist_ok=True)
    clips: list[dict] = list(vid.get("clips") or []) if append else []
    uploads = params["uploads"]
    steps = len(uploads) + 4
    ctx.progress(0, steps, "Checking the videos")
    if append and not clips:  # the project had one video: it becomes the first clip, frame for frame
        info0 = vid["info"]
        part = parts_dir / "00.mp4"
        n = video.normalize_clip(Path(vid["path"]), part, info0["width"], info0["height"], info0["fps"])
        if n != info0["frame_count"]:
            part.unlink(missing_ok=True)
            raise video.VideoError("The first video cannot be extended without shifting its labeled frames. "
                                   "Create a new project and upload all videos together.")
        clips.append({"name": vid.get("filename", "video"), "part": str(part), "start_frame": 0, "frames": n,
                      "source": {k: info0[k] for k in ("width", "height", "fps")}})
    probes = []
    for up in uploads:  # check every file before spending time on conversion
        try:
            probes.append(video.probe(Path(up["path"])))
        except video.VideoError as e:
            raise video.VideoError(f"{up['name']}: {e}") from e
    total_s = sum(p.duration_s for p in probes) + (vid["info"]["duration_s"] if append else 0.0)
    if total_s > config.MAX_VIDEO_TOTAL_S:
        raise video.VideoError(f"All videos together are {total_s / 60:.0f} min long; a project holds up to "
                               f"{config.MAX_VIDEO_TOTAL_S // 60} min.")
    if shutil.disk_usage(d).free < config.MIN_FREE_DISK_BYTES:
        raise video.VideoError("Not enough free disk space to convert the videos.")
    if append:  # keep the current frame size and rate: labeled frames must not move
        width, height, fps = vid["info"]["width"], vid["info"]["height"], vid["info"]["fps"]
    else:
        first = probes[0]
        scale = min(1.0, config.MAX_CLIP_SIDE / max(first.width, first.height))
        width, height, fps = int(first.width * scale) // 2 * 2, int(first.height * scale) // 2 * 2, first.fps
    new: list[dict] = []
    for i, (up, info) in enumerate(zip(uploads, probes)):
        ctx.progress(1 + i, steps, f"Converting {up['name']} ({i + 1}/{len(uploads)})")
        src = Path(up["path"])
        part = parts_dir / f"{len(clips) + len(new):02d}.mp4"
        n = video.normalize_clip(src, part, width, height, fps)
        new.append({"name": up["name"], "part": str(part), "frames": n,
                    "source": {"width": info.width, "height": info.height, "fps": info.fps}})
    ctx.progress(len(uploads) + 1, steps, "Joining the clips")
    start = sum(c["frames"] for c in clips)
    for c in new:
        c["start_frame"] = start
        start += c["frames"]
    clips += new
    joined = d / f"source-{len(clips)}clips.mp4"
    total = video.concat([Path(c["part"]) for c in clips], joined)
    if total != start:
        raise video.VideoError(f"Joined video has {total} frames instead of {start}; the clips were not changed.")
    info = video.probe(joined)
    for c in clips:
        c["start_s"] = round(c["start_frame"] / info.fps, 3)
        c["duration_s"] = round(c["frames"] / info.fps, 3)
    ctx.progress(len(uploads) + 2, steps, "Preparing a browser preview")
    has_preview = video.make_preview(joined, d / "preview.mp4")
    ctx.progress(len(uploads) + 3, steps, "Selecting diverse keyframes in every clip")
    picks = [no for c, k in zip(new, _clip_keyframes(int(params.get("keyframes", 16)), [c["duration_s"] for c in new]))
             for no in video.select_keyframes(joined, info, k, start=c["start_frame"], end=c["start_frame"] + c["frames"])]
    for no in picks:  # only after every clip was read: a failure above leaves no frames behind
        _insert_frame(pid, joined, no, info.fps)
    added = len(picks)
    row = _project_row(pid)
    cuts = sorted({c["start_s"] for c in clips[1:]} | set(db.loads(row["cuts_json"]) or []))
    old_path = vid.get("path")
    vid = {**{k: v for k, v in vid.items() if k in ("source",)}, "status": "ready", "kind": "video",
           "filename": f"{len(clips)} videos", "size": sum(Path(c["part"]).stat().st_size for c in clips),
           "path": str(joined), "info": info.to_dict(), "preview": has_preview,
           "clips": [{k: c[k] for k in ("name", "part", "start_frame", "frames", "start_s", "duration_s", "source")}
                     for c in clips]}
    _touch(pid, video_json=db.dumps(vid), cuts_json=db.dumps(cuts), stage="discover")
    if old_path and Path(old_path) != joined and Path(old_path).parent == d and Path(old_path).name.startswith("source"):
        Path(old_path).unlink(missing_ok=True)
    shutil.rmtree(params.get("upload_dir") or d / "uploads", ignore_errors=True)
    ctx.progress(steps, steps, "Done")
    return {"frames": added, "clips": len(clips), "added_clips": len(new), "info": info.to_dict()}


@jobs.register("ingest")
def _job_ingest(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    if params.get("uploads"):
        try:
            return _ingest_clips(pid, params, ctx)
        except Exception as e:
            _discard_failed_clips(pid, params, str(e))
            raise
    row = _project_row(pid)
    vid = db.loads(row["video_json"]) or {}
    src = Path(vid["path"])
    ctx.progress(0, 4, "Checking the video")
    try:
        info = video.probe(src)
    except video.VideoError as e:
        vid.update(status="error", error=str(e))
        _touch(pid, video_json=db.dumps(vid))
        raise
    ctx.progress(1, 4, "Preparing a browser preview")
    preview = project_dir(pid) / "preview.mp4"
    has_preview = video.make_preview(src, preview)
    ctx.progress(2, 4, "Selecting diverse keyframes")
    nos = video.select_keyframes(src, info, int(params.get("keyframes", 16)))
    ctx.progress(3, 4, f"Saving {len(nos)} frames")
    for no in nos:
        _insert_frame(pid, src, no, info.fps)
    vid.update(status="ready", info=info.to_dict(), preview=has_preview)
    _touch(pid, video_json=db.dumps(vid), stage="discover")
    ctx.progress(4, 4, "Done")
    return {"frames": len(nos), "info": info.to_dict()}


def _insert_frame(pid: str, src: Path, frame_no: int, fps: float, note: str | None = None) -> dict:
    existing = db.one("SELECT * FROM frames WHERE project_id=? AND frame_no=?", pid, frame_no)
    if existing:
        return _frame_dict(existing)
    frame = video.read_frame(src, frame_no)
    fid = db.new_id("frm")
    path = project_dir(pid) / "frames" / f"{frame_no:06d}.jpg"
    sha = video.save_jpeg(frame, path)
    h, w = frame.shape[:2]
    db.execute(
        "INSERT INTO frames(id, project_id, frame_no, t, path, sha, width, height, status, note) VALUES(?,?,?,?,?,?,?,?,?,?)",
        fid, pid, frame_no, frame_no / fps, str(path), sha, w, h, "pending", note,
    )
    return _frame_dict(db.one("SELECT * FROM frames WHERE id=?", fid))


def _video_info(pid: str) -> tuple[Path, dict]:
    vid = db.loads(_project_row(pid)["video_json"]) or {}
    if vid.get("kind") == "images":
        raise Invalid("This step needs a video; this project is made of photos.")
    if vid.get("status") != "ready":
        raise Invalid("Upload a video first.")
    return Path(vid["path"]), vid["info"]


def set_cuts(pid: str, cuts: list[float]) -> dict:
    """Cut points (s) of a video glued from several clips: tracks never cross them, val takes whole clips."""
    _, info = _video_info(pid)
    clean = sorted({round(float(c), 3) for c in cuts if 0 < float(c) < info["duration_s"]})[:50]
    row = _project_row(pid)
    _record(pid, "video", pid, "edit_cuts", db.loads(row["cuts_json"]), clean)
    _touch(pid, cuts_json=db.dumps(clean))
    return get_project(pid)


def set_video_source(pid: str, source: str) -> dict:
    row = _project_row(pid)
    vid = db.loads(row["video_json"]) or {}
    if not vid:
        raise Invalid("Upload a video first.")
    vid["source"] = source.strip()[:300]
    _touch(pid, video_json=db.dumps(vid))
    return get_project(pid)


def reselect_keyframes(pid: str, count: int) -> dict:
    _video_info(pid)
    if db.one("SELECT id FROM frames WHERE project_id=? AND status!='pending' LIMIT 1", pid):
        raise Invalid("Frames are already labeled: the keyframe set can only be rebuilt before labeling.")
    if not 4 <= count <= 120:
        raise Invalid("Frame count must be between 4 and 120.")
    return jobs.start(pid, "keyframes", {"keyframes": count})


@jobs.register("keyframes")
def _job_keyframes(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    src, info = _video_info(pid)
    ctx.progress(0, 2, "Selecting diverse keyframes")
    nos = video.select_keyframes(src, video.VideoInfo(**info), int(params["keyframes"]))
    db.execute("DELETE FROM frames WHERE project_id=? AND status='pending'", pid)
    shutil.rmtree(project_dir(pid) / "frames", ignore_errors=True)
    ctx.progress(1, 2, f"Saving {len(nos)} frames")
    for no in nos:
        _insert_frame(pid, src, no, info["fps"])
    ctx.progress(2, 2, "Done")
    return {"frames": len(nos)}


# ---------- Discover ----------

def _classes(pid: str) -> list[dict]:
    spec = db.loads(_project_row(pid)["spec_json"])
    if not spec or not spec.get("objects"):
        raise Invalid("Describe the task first: a list of objects is needed.")
    return spec["objects"]


def detector_trust(pid: str) -> dict | None:
    """Result of the Claude check of the free detector for the current spec version, or None if not checked yet."""
    trust = db.get_setting(f"detector_trust:{pid}", None)
    return trust if trust and trust.get("spec_version") == _project_row(pid)["spec_version"] else None


def _unchecked_detector_frames(pid: str) -> list:
    """Frames whose proposals all come from the detector and nobody has touched yet."""
    return db.all_rows(
        "SELECT f.* FROM frames f WHERE f.project_id=? AND f.status='proposed' "
        "AND EXISTS (SELECT 1 FROM objects o WHERE o.frame_id=f.id AND o.source='detector') "
        "AND NOT EXISTS (SELECT 1 FROM objects o WHERE o.frame_id=f.id AND (o.source!='detector' OR o.state!='proposed')) "
        "ORDER BY f.t", pid)


def _check_sample(frames: list) -> list:
    k = min(len(frames), max(DETECTOR_CHECK_MIN_FRAMES, min(DETECTOR_CHECK_FRAMES, -(-len(frames) // 4))))
    return [frames[int(i * len(frames) / k)] for i in range(k)] if k else []


def _claude_boxes(data: dict, names: set[str]) -> list[dict]:
    """Claude's proposals as normalized boxes, with the same validation as when they are stored."""
    out = []
    for p in data.get("objects", []):
        if p["label"] not in names or len(p["box"]) != 4:
            continue
        x1, y1, x2, y2 = (min(1000, max(0, int(v))) / 1000 for v in p["box"])
        if x2 - x1 < 0.005 or y2 - y1 < 0.005:
            continue
        out.append({**p, "box": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)],
                    "confidence": float(min(1.0, max(0.0, p.get("confidence", 0.5))))})
    return out


def _same_boxes(a: list[tuple[str, list[float]]], b: list[tuple[str, list[float]]]) -> bool:
    if len(a) != len(b):
        return False
    for cls in {c for c, _ in a} | {c for c, _ in b}:
        xs, ys, used = [x for c, x in a if c == cls], [y for c, y in b if c == cls], set()
        if len(xs) != len(ys):
            return False
        for x in xs:
            best = max(((zeroshot._iou(x, y), i) for i, y in enumerate(ys) if i not in used), default=(0.0, -1))
            if best[0] < 0.5:
                return False
            used.add(best[1])
    return True


def labeling_estimate(pid: str) -> dict:
    row = _project_row(pid)
    classes = _classes(pid)
    frames = db.all_rows("SELECT * FROM frames WHERE project_id=? AND status='pending'", pid)
    class_lines = "\n".join(f"- {c['name']}: {c.get('description', '')}" for c in classes)
    cached = sum(
        1 for f in frames
        if llm.cache_get(llm.cache_key("labeler", f["sha"], config.MODEL, config.PROMPT_VERSION,
                                       str(row["spec_version"]), class_lines))
    )
    to_pay = len(frames) - cached
    unchecked = _unchecked_detector_frames(pid) if detector_trust(pid) is None else []
    check = len(_check_sample(unchecked))
    slot = llm.role_slots()["labeler"]
    tiles = label_tiles_plan(pid)
    # A tiled frame costs one call for the whole frame plus one per tile.
    calls = 1 + (tiles["tiles_per_frame"] if tiles["active"] else 0)
    classify = task_of(db.loads(row["spec_json"])) == "classification"
    per = agents.CLASSIFIER_ESTIMATE_USD if classify else agents.LABELER_ESTIMATE_USD * calls
    return {
        "frames_selected": len(frames),
        "frames_cached": cached,
        "frames_to_pay": to_pay + check,
        "frames_check": check,
        "per_frame_usd": per,
        "label_tiles": tiles,
        "estimate_usd": round((to_pay + check) * per, 2),
        # If the check fails, Claude also labels the rest of the detector frames.
        "max_usd": round((to_pay + len(unchecked)) * per, 2),
        "detector_check": detector_trust(pid),
        "model": config.MODEL,
        "key_slot": slot,
        "key_remaining_usd": round(llm.remaining_for_slot(slot), 2),
        "project_limit_usd": row["budget_limit_usd"],
        "project_spent_usd": round(llm.spent_by_project(pid), 4),
        "prelabel": prelabel_status(pid),
    }


def prelabel_status(pid: str) -> dict:
    """How many pending frames the free local detector has not looked at yet."""
    n = db.one("SELECT COUNT(*) n FROM frames WHERE project_id=? AND status='pending' AND prelabeled=0", pid)["n"]
    done = db.one("SELECT COUNT(*) n FROM objects WHERE project_id=? AND source='detector'", pid)["n"]
    return {"available": zeroshot.available(), "frames_todo": n, "detector_boxes": done,
            "model": zeroshot.MODEL_NAME}


def start_prelabel(pid: str) -> dict:
    spec = _project_row(pid)["spec_json"]
    if not db.loads(spec):
        raise Invalid("Describe the task first: the detector needs the object names.")
    if task_of(db.loads(spec)) == "classification":
        raise Invalid("The free detector draws boxes; a classification project is labeled by Claude.")
    _require_media(pid)
    if not zeroshot.available():
        raise Invalid("The local detector needs the ML extras (pip install -r backend/requirements-ml.txt).")
    return jobs.start(pid, "prelabel", {})


@jobs.register("prelabel")
def _job_prelabel(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    row = _project_row(pid)
    spec = db.loads(row["spec_json"]) or {}
    class_prompts = zeroshot.prompts_for(spec)
    frames = db.all_rows("SELECT * FROM frames WHERE project_id=? AND status='pending' AND prelabeled=0 ORDER BY t", pid)
    total, confident, boxes, ms_total = len(frames), 0, 0, 0.0
    ctx.progress(0, total, "Loading the local detector (first run downloads ~350 MB)")
    tile_mode = label_tiles_mode(pid)
    seen = db.get_setting(f"label_tiles_evidence:{pid}", {"boxes": 0, "tiny": 0})
    for i, fr in enumerate(frames):
        dets, ms = zeroshot.detect(Path(fr["path"]), class_prompts)
        wins = labeltiles.windows(fr["width"], fr["height"]) if tile_mode != "off" else []
        sizes = [((d.box[2] - d.box[0]) * fr["width"], (d.box[3] - d.box[1]) * fr["height"]) for d in dets]
        share = labeltiles.tiny_share(sizes, [max(fr["width"], fr["height"])] * len(sizes))
        if share is not None:
            seen = {"boxes": seen["boxes"] + len(sizes), "tiny": seen["tiny"] + round(share * len(sizes))}
            db.set_setting(f"label_tiles_evidence:{pid}", seen)
        if wins and (tile_mode == "on" or (share or 0.0) >= labeltiles.MIN_TINY_SHARE):
            dets, extra_ms = zeroshot.detect_tiles(Path(fr["path"]), class_prompts, wins, dets)
            ms += extra_ms
        ms_total += ms
        if zeroshot.is_confident(dets):
            _store_detector_proposals(pid, fr, dets, row["spec_version"])
            confident += 1
            boxes += len(dets)
        db.execute("UPDATE frames SET prelabeled=1 WHERE id=?", fr["id"])
        ctx.progress(i + 1, total, f"Local detector: {i + 1} of {total} frames, {confident} labeled for free")
    if confident:
        flag_disputes(pid)
        _touch(pid, stage="validate")
    return {"frames": total, "confident": confident, "to_claude": total - confident, "boxes": boxes,
            "ms_per_frame": round(ms_total / total) if total else None, "model": zeroshot.MODEL_NAME}


def _store_detector_proposals(pid: str, fr, dets: list, spec_version: int) -> None:
    ts = db.now()
    for d in dets:
        db.execute(
            "INSERT INTO objects(id, project_id, frame_id, cls, box_json, original_box_json, source, state, confidence, "
            "note, provenance_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            db.new_id("obj"), pid, fr["id"], d.cls, db.dumps(d.box), db.dumps(d.box), "detector", "proposed",
            d.confidence, None,
            db.dumps({"agent": "detector", "model": zeroshot.MODEL_NAME, "prompt": d.prompt,
                      "spec_version": spec_version, "frame_no": fr["frame_no"], "t": fr["t"], "at": ts}),
            ts, ts,
        )
    db.execute("UPDATE frames SET status='proposed' WHERE id=?", fr["id"])


def label_tiles_mode(pid: str) -> str:
    return db.get_setting(f"label_tiles:{pid}", "auto")


def set_label_tiles(pid: str, mode: str) -> dict:
    _project_row(pid)
    if mode not in labeltiles.MODES:
        raise Invalid(f"Tile labeling is one of: {', '.join(labeltiles.MODES)}.")
    db.set_setting(f"label_tiles:{pid}", mode)
    return label_tiles_plan(pid)


def label_tiles_plan(pid: str) -> dict:
    """Whether pending frames are labeled in tiles. auto: only large frames, and only when the boxes known so far
    (free detector, imports, reviewed frames) are mostly tiny in the image Claude gets."""
    mode = label_tiles_mode(pid)
    if task_of(db.loads(_project_row(pid)["spec_json"])) == "classification":
        return {"mode": mode, "active": False, "reason": "classification", "large_frames": 0, "tiles_per_frame": 0,
                "tiny_share": None, "tile_px": labeltiles.TILE}
    sizes = [(f["width"], f["height"]) for f in
             db.all_rows("SELECT width, height FROM frames WHERE project_id=? AND status='pending'", pid)]
    large = [wh for wh in sizes if labeltiles.windows(*wh)]
    per_frame = len(labeltiles.windows(*large[0])) if large else 0
    rows = db.all_rows("SELECT o.box_json, f.width, f.height FROM objects o JOIN frames f ON f.id=o.frame_id "
                       "WHERE o.project_id=? AND o.state!='rejected'", pid)
    boxes, sides = [], []
    for r in rows:
        b = db.loads(r["box_json"])
        boxes.append(((b[2] - b[0]) * r["width"], (b[3] - b[1]) * r["height"]))
        sides.append(max(r["width"], r["height"]))
    share = labeltiles.tiny_share(boxes, sides)
    # Sizes the free detector saw on frames it was not sure enough to label: evidence even without stored boxes.
    seen = db.get_setting(f"label_tiles_evidence:{pid}", {"boxes": 0, "tiny": 0})
    if seen["boxes"]:
        known_tiny = round((share or 0.0) * len(boxes))
        share = (known_tiny + seen["tiny"]) / (len(boxes) + seen["boxes"])
    if not large:
        active, reason = False, "small_frames"
    elif mode == "on":
        active, reason = True, "on"
    elif mode == "off":
        active, reason = False, "off"
    elif share is None:
        active, reason = False, "no_boxes_yet"
    else:
        active = share >= labeltiles.MIN_TINY_SHARE
        reason = "tiny_objects" if active else "large_objects"
    return {"mode": mode, "active": active, "reason": reason, "large_frames": len(large),
            "tiles_per_frame": per_frame, "tiny_share": None if share is None else round(share, 3),
            "tile_px": labeltiles.TILE}


def _label_in_tiles(pid: str, fr, classes: list[dict], row, full: llm.CallResult) -> llm.CallResult:
    """Claude on every tile of a large frame; merged with the full-frame answer into one result."""
    import cv2

    img = cv2.imread(str(fr["path"]), cv2.IMREAD_COLOR)
    if img is None:
        raise video.VideoError(f"Frame {Path(fr['path']).name} cannot be read.")
    h, w = img.shape[:2]
    parts, cost, cached = [], full.cost_usd, full.cached
    for win in labeltiles.windows(w, h):
        jpeg, size = labeltiles.crop_jpeg(img, win)
        tag = f"{fr['sha']}:tile:{labeltiles.TILE}:{','.join(map(str, win))}"
        r = agents.label_frame(pid, jpeg, tag, classes, row["spec_version"], size, row["prompt"])
        parts.append((win, r.data.get("objects", [])))
        cost += r.cost_usd
        cached = cached and r.cached
    objects = labeltiles.merge(full.data.get("objects", []), parts, w, h)
    return llm.CallResult(data={**full.data, "objects": objects}, cached=cached, cost_usd=cost,
                          key_slot=full.key_slot, model=full.model)


def start_labeling(pid: str) -> dict:
    _classes(pid)
    _require_media(pid)
    return jobs.start(pid, "label", {})


def _region_jpeg(path: str, region: list[float], polygon: list[list[float]] | None = None,
                 max_side: int = 768) -> tuple[bytes, str]:
    """JPEG of the classified area of a frame (outside the zone greyed, exactly what the model will see) and a hash
    that identifies it (frame + area + zone)."""
    import hashlib

    import cv2

    from .ml.runtime import zone_crop

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise video.VideoError(f"Frame {Path(path).name} cannot be read.")
    crop = zone_crop(img, region, polygon)
    jpeg, _ = labeltiles.crop_jpeg(crop, (0, 0, crop.shape[1], crop.shape[0]), max_side)
    return jpeg, hashlib.sha256(jpeg).hexdigest()


def _job_classify(pid: str, row, classes: list[dict], ctx: jobs.JobContext) -> dict:
    """Classification projects: Claude picks one class per frame (or per zone crop); stored as one whole-area box."""
    names = {c["name"] for c in classes}
    zone = db.loads(row["zone_json"])
    region, polygon = class_region(zone), (zone or {}).get("points")
    box = [round(v * 1000) for v in region]
    frames = db.all_rows("SELECT * FROM frames WHERE project_id=? AND status='pending' ORDER BY t", pid)
    total, cost, cached, done = len(frames), 0.0, 0, 0

    def classify(fr) -> llm.CallResult:
        jpeg, sha = _region_jpeg(fr["path"], region, polygon)
        r = agents.classify_frame(pid, jpeg, sha, classes, row["spec_version"], row["prompt"], zoned=bool(polygon))
        obj = {"label": r.data.get("label"), "box": box, "confidence": r.data.get("confidence", 0.5),
               "uncertain": bool(r.data.get("uncertain")), "note": r.data.get("note", "")}
        return llm.CallResult(data={"objects": [obj], "frame_note": ""}, cached=r.cached, cost_usd=r.cost_usd,
                              key_slot=r.key_slot, model=r.model)

    ctx.progress(0, total, f"Claude is classifying frames ({LABEL_WORKERS} in parallel)", cost_usd=0.0, cached=0)
    with ThreadPoolExecutor(max_workers=LABEL_WORKERS) as pool:
        futures = {pool.submit(classify, fr): fr for fr in frames}
        try:
            for fut in as_completed(futures):
                result = fut.result()
                _store_proposals(pid, futures[fut], result, names, row["spec_version"])
                cost += result.cost_usd
                cached += result.cached
                done += 1
                ctx.progress(done, total, f"Claude is classifying frames: {done} of {total} done",
                             cost_usd=round(cost, 4), cached=cached)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    flag_disputes(pid)
    _touch(pid, stage="validate")
    ctx.progress(total, total, "Done", cost_usd=round(cost, 4), cached=cached)
    return {"frames": total, "cost_usd": round(cost, 4), "cached": cached, "detector_check": None}


@jobs.register("label")
def _job_label(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    row = _project_row(pid)
    classes = _classes(pid)
    if task_of(db.loads(row["spec_json"])) == "classification":
        return _job_classify(pid, row, classes, ctx)
    names = {c["name"] for c in classes}
    cost, cached, done = 0.0, 0, 0

    tiles = label_tiles_plan(pid)["active"]

    def label(fr) -> llm.CallResult:
        jpeg = video.jpeg_for_model(Path(fr["path"]))
        size = video.model_image_size(fr["width"], fr["height"])
        full = agents.label_frame(pid, jpeg, fr["sha"], classes, row["spec_version"], size, row["prompt"])
        if tiles and labeltiles.windows(fr["width"], fr["height"]):
            return _label_in_tiles(pid, fr, classes, row, full)
        return full

    check = None
    if detector_trust(pid) is None and (unchecked := _unchecked_detector_frames(pid)):
        check, check_cost = _check_detector(pid, row, unchecked, names, label, ctx)
        cost += check_cost
    frames = db.all_rows("SELECT * FROM frames WHERE project_id=? AND status='pending' ORDER BY t", pid)
    total = len(frames)

    ctx.progress(0, total, f"Claude is labeling frames ({LABEL_WORKERS} in parallel)", cost_usd=0.0, cached=0)
    # Each finished frame is stored at once, so a budget stop or crash keeps the work already paid for.
    with ThreadPoolExecutor(max_workers=LABEL_WORKERS) as pool:
        futures = {pool.submit(label, fr): fr for fr in frames}
        try:
            for fut in as_completed(futures):
                result = fut.result()
                _store_proposals(pid, futures[fut], result, names, row["spec_version"])
                cost += result.cost_usd
                cached += result.cached
                done += 1
                ctx.progress(done, total, f"Claude is labeling frames: {done} of {total} done",
                             cost_usd=round(cost, 4), cached=cached)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    ctx.progress(total, total, "Looking for disputed frames", cost_usd=round(cost, 4), cached=cached)
    flag_disputes(pid)
    _touch(pid, stage="validate")
    ctx.progress(total, total, "Done", cost_usd=round(cost, 4), cached=cached)
    return {"frames": total, "cost_usd": round(cost, 4), "cached": cached, "detector_check": check}


def _check_detector(pid: str, row, unchecked: list, names: set[str], label, ctx: jobs.JobContext) -> tuple[dict, float]:
    """Claude labels a spread sample of detector frames; the detector is trusted only if they match."""
    sample = _check_sample(unchecked)
    ctx.progress(0, len(sample), f"Claude is checking the free detector on {len(sample)} frames", cost_usd=0.0)
    with ThreadPoolExecutor(max_workers=LABEL_WORKERS) as pool:
        results = list(pool.map(label, sample))
    exact, cost = 0, 0.0
    for fr, result in zip(sample, results):
        cost += result.cost_usd
        det = [(o["cls"], db.loads(o["box_json"])) for o in db.all_rows(
            "SELECT cls, box_json FROM objects WHERE frame_id=? AND source='detector'", fr["id"])]
        if _same_boxes(det, [(p["label"], p["box"]) for p in _claude_boxes(result.data, names)]):
            exact += 1
            continue
        # Paid for anyway: on a disagreement Claude's boxes replace the detector's, and the frame is disputed.
        db.execute("DELETE FROM objects WHERE frame_id=? AND source='detector' AND state='proposed'", fr["id"])
        _store_proposals(pid, fr, result, names, row["spec_version"])
        db.execute("UPDATE frames SET disputed=1, dispute_reason=? WHERE id=?",
                   "Claude and the free detector disagree on this frame", fr["id"])
    allowed_misses = len(sample) - DETECTOR_CHECK_MIN_EXACT if len(sample) >= DETECTOR_CHECK_FRAMES else 0
    passed = exact >= len(sample) - allowed_misses
    trust = {"spec_version": row["spec_version"], "checked": len(sample), "exact": exact, "passed": passed,
             "at": db.now()}
    db.set_setting(f"detector_trust:{pid}", trust)
    if not passed:  # not reliable on this video: the remaining detector frames go to Claude as well
        checked = {fr["id"] for fr in sample}
        for fr in unchecked:
            if fr["id"] not in checked:
                db.execute("DELETE FROM objects WHERE frame_id=? AND source='detector' AND state='proposed'", fr["id"])
                db.execute("UPDATE frames SET status='pending', disputed=0, dispute_reason=NULL WHERE id=?", fr["id"])
    return trust, cost


def _store_proposals(pid: str, fr, result: llm.CallResult, names: set[str], spec_version: int) -> None:
    data = result.data
    disputed, reasons = False, []
    ts = db.now()
    for p in _claude_boxes(data, names):
        box, conf = p["box"], p["confidence"]
        if p.get("uncertain") or conf < DISPUTE_CONFIDENCE:
            disputed = True
            reasons.append(p.get("note") or f"low confidence {conf:.2f}")
        db.execute(
            "INSERT INTO objects(id, project_id, frame_id, cls, box_json, original_box_json, source, state, confidence, "
            "note, provenance_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            db.new_id("obj"), pid, fr["id"], p["label"], db.dumps(box), db.dumps(box), "claude", "proposed", conf,
            p.get("note") or None,
            db.dumps({"agent": "labeler", "model": result.model, "key_slot": result.key_slot,
                      "prompt_version": config.PROMPT_VERSION, "spec_version": spec_version,
                      "frame_no": fr["frame_no"], "t": fr["t"], "cached": result.cached, "at": ts}),
            ts, ts,
        )
    db.execute(
        "UPDATE frames SET status='proposed', disputed=?, dispute_reason=?, note=COALESCE(note, ?) WHERE id=?",
        int(disputed), "; ".join(reasons)[:500] or None, data.get("frame_note") or None, fr["id"],
    )


def _flag_class_disputes(pid: str) -> None:
    """Classification: besides Claude's doubt, a frame is disputed when both neighbours agree on another class
    (a one-frame flip is more often a labeling slip than a real change)."""
    frames = db.all_rows("SELECT * FROM frames WHERE project_id=? AND status='proposed' ORDER BY t", pid)
    cls = {}
    for f in frames:
        o = db.one("SELECT cls FROM objects WHERE frame_id=? AND state!='rejected' LIMIT 1", f["id"])
        cls[f["id"]] = o["cls"] if o else None
    for i, fr in enumerate(frames):
        if not (0 < i < len(frames) - 1):
            continue
        prev, nxt, mine = cls[frames[i - 1]["id"]], cls[frames[i + 1]["id"]], cls[fr["id"]]
        if prev is not None and prev == nxt and mine != prev:
            reasons = [r for r in [fr["dispute_reason"], f"{mine} here, {prev} on both neighbouring frames"] if r]
            db.execute("UPDATE frames SET disputed=1, dispute_reason=? WHERE id=?", "; ".join(reasons)[:500], fr["id"])


def _segment_distance(p: tuple[float, float], a: list[float], b: list[float]) -> float:
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return ((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2) ** 0.5


def flag_disputes(pid: str) -> None:
    """Besides Claude's own doubt, a frame is disputed when its proposals disagree with neighbouring frames,
    an object is cut by the frame edge, or an object stands on the zone boundary (where the box decides the event)."""
    row = _project_row(pid)
    if task_of(db.loads(row["spec_json"])) == "classification":
        return _flag_class_disputes(pid)
    zone = db.loads(row["zone_json"])
    rule = first_zone_rule(project_rules(row), db.loads(row["spec_json"]))
    frames = db.all_rows("SELECT * FROM frames WHERE project_id=? AND status='proposed' ORDER BY t", pid)
    objs = {f["id"]: [_object_dict(o) for o in db.all_rows("SELECT * FROM objects WHERE frame_id=? AND state!='rejected'", f["id"])]
            for f in frames}
    for i, fr in enumerate(frames):
        reasons = [fr["dispute_reason"]] if fr["dispute_reason"] else []
        mine = len(objs[fr["id"]])
        if 0 < i < len(frames) - 1:
            prev, nxt = len(objs[frames[i - 1]["id"]]), len(objs[frames[i + 1]["id"]])
            if prev == nxt and prev != mine:
                reasons.append(f"Claude found {mine} object(s) here but {prev} on neighbouring frames")
        for o in objs[fr["id"]]:
            x1, y1, x2, y2 = o["box"]
            if x1 < 0.005 or x2 > 0.995 or y2 > 0.995:
                reasons.append("object is cut by the frame edge")
            if zone and o["cls"] == rule.get("object_class"):
                anchor = events.anchor_point(tuple(o["box"]), rule.get("anchor", "bottom_center"))
                pts = zone["points"]
                d = min(_segment_distance(anchor, pts[k], pts[(k + 1) % len(pts)]) for k in range(len(pts)))
                if d < 0.03:
                    reasons.append("object on the zone boundary: the event depends on this box")
        unique = list(dict.fromkeys(reasons))
        if unique:
            db.execute("UPDATE frames SET disputed=1, dispute_reason=? WHERE id=?", "; ".join(unique)[:500], fr["id"])


# ---------- Validate ----------

def list_frames(pid: str) -> list[dict]:
    _project_row(pid)
    rows = db.all_rows("SELECT * FROM frames WHERE project_id=? ORDER BY t", pid)
    agg = {
        r["frame_id"]: dict(r)
        for r in db.all_rows(
            "SELECT frame_id, COUNT(*) total, SUM(state='proposed') proposed, SUM(state='rejected') rejected "
            "FROM objects WHERE project_id=? GROUP BY frame_id",
            pid,
        )
    }
    out = []
    for r in rows:
        a = agg.get(r["id"], {})
        out.append(_frame_dict(r, {"total": a.get("total", 0) or 0, "proposed": a.get("proposed", 0) or 0,
                                   "rejected": a.get("rejected", 0) or 0}))
    return out


def review_queue(pid: str) -> list[str]:
    """Frames with open auditor findings first (even if already reviewed), then disputed unreviewed frames,
    then the rest of unreviewed frames, by time."""
    frames = list_frames(pid)
    try:
        flagged = {r["frame_id"] for r in db.all_rows(
            "SELECT frame_id FROM agent_findings WHERE project_id=? AND status='open'", pid)}
    except Exception:  # noqa: BLE001 - findings table appears with the agents module
        flagged = set()
    open_frames = [f for f in frames if f["status"] == "proposed" or f["id"] in flagged]
    # Unreviewed frames come first (flagged ones at the very top); already reviewed frames that the auditor
    # flagged come after them, so "next" never loops over frames that are already done.
    open_frames.sort(key=lambda f: (f["status"] != "proposed", f["id"] not in flagged, not f["disputed"], f["t"]))
    return [f["id"] for f in open_frames]


def get_frame(pid: str, fid: str) -> dict:
    row = db.one("SELECT * FROM frames WHERE id=? AND project_id=?", fid, pid)
    if not row:
        raise NotFound(fid)
    objs = db.all_rows("SELECT * FROM objects WHERE frame_id=? ORDER BY created_at", fid)
    frame = _frame_dict(row)
    frame["objects"] = [_object_dict(o) for o in objs]
    frame["history"] = frame_history(pid, fid)
    return frame


def frame_image_path(pid: str, fid: str) -> Path:
    row = db.one("SELECT path FROM frames WHERE id=? AND project_id=?", fid, pid)
    if not row:
        raise NotFound(fid)
    return Path(row["path"])


def _record(pid: str, target: str, target_id: str, action: str, before: object, after: object) -> None:
    db.execute(
        "INSERT INTO revisions(project_id, target, target_id, action, before_json, after_json, at) VALUES(?,?,?,?,?,?,?)",
        pid, target, target_id, action, db.dumps(before), db.dumps(after), db.now(),
    )


def _snapshot(obj_id: str) -> dict | None:
    row = db.one("SELECT * FROM objects WHERE id=?", obj_id)
    return _object_dict(row) if row else None


def _validate_box(box: list) -> list[float]:
    if not isinstance(box, list) or len(box) != 4:
        raise Invalid("A box needs 4 coordinates.")
    x1, y1, x2, y2 = (min(1.0, max(0.0, float(v))) for v in box)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if x2 - x1 < 0.003 or y2 - y1 < 0.003:
        raise Invalid("The box is too small.")
    return [x1, y1, x2, y2]


def _refresh_frame_status(fid: str) -> None:
    pending = db.one("SELECT COUNT(*) n FROM objects WHERE frame_id=? AND state='proposed'", fid)["n"]
    row = db.one("SELECT status FROM frames WHERE id=?", fid)
    if pending == 0 and row["status"] == "proposed":
        db.execute("UPDATE frames SET status='validated' WHERE id=?", fid)
    elif pending > 0 and row["status"] == "validated":
        db.execute("UPDATE frames SET status='proposed' WHERE id=?", fid)


def object_action(pid: str, obj_id: str, action: str, box: list | None = None, cls: str | None = None) -> dict:
    if not db.one("SELECT id FROM objects WHERE id=? AND project_id=?", obj_id, pid):
        raise NotFound(obj_id)
    before = _snapshot(obj_id)
    if cls is not None and cls not in {c["name"] for c in _classes(pid)}:
        raise Invalid("The class is not in the project spec.")
    ts = db.now()
    if action == "accept":
        state = "accepted" if before["source"] == "claude" and before["box"] == before["original_box"] else before["state"]
        if state == "proposed":
            state = "accepted"
        db.execute("UPDATE objects SET state=?, updated_at=? WHERE id=?", state, ts, obj_id)
    elif action == "correct":
        new_box = _validate_box(box) if box is not None else before["box"]
        new_cls = cls or before["cls"]
        state = "added" if before["source"] == "user" else "corrected"
        # A mask follows the box it was made from: a moved box drops it (make it again from the new box).
        mask = before["mask"] if new_box == before["box"] else None
        db.execute("UPDATE objects SET box_json=?, cls=?, state=?, mask_json=?, updated_at=? WHERE id=?",
                   db.dumps(new_box), new_cls, state, _mask_json(mask), ts, obj_id)
    elif action == "reject":
        if before["source"] == "user":
            db.execute("DELETE FROM objects WHERE id=?", obj_id)
        else:
            db.execute("UPDATE objects SET state='rejected', updated_at=? WHERE id=?", ts, obj_id)
    else:
        raise Invalid("Unknown action.")
    after = _snapshot(obj_id)
    _record(pid, "object", obj_id, action, before, after)
    _refresh_frame_status(before["frame_id"])
    return {"object": after, "frame": get_frame(pid, before["frame_id"]), "counts": _counts(pid)}


def add_object(pid: str, fid: str, cls: str, box: list) -> dict:
    row = db.one("SELECT * FROM frames WHERE id=? AND project_id=?", fid, pid)
    if not row:
        raise NotFound(fid)
    names = {c["name"] for c in _classes(pid)}
    if cls not in names:
        raise Invalid("The class is not in the project spec.")
    box = _validate_box(box)
    oid, ts = db.new_id("obj"), db.now()
    db.execute(
        "INSERT INTO objects(id, project_id, frame_id, cls, box_json, original_box_json, source, state, confidence, note, "
        "provenance_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        oid, pid, fid, cls, db.dumps(box), None, "user", "added", None, None,
        db.dumps({"agent": "user", "frame_no": row["frame_no"], "t": row["t"], "at": ts}), ts, ts,
    )
    _record(pid, "object", oid, "add", None, {**(_snapshot(oid) or {}), "frame_status_before": row["status"]})
    if row["status"] == "pending":
        db.execute("UPDATE frames SET status='proposed' WHERE id=?", fid)
    _refresh_frame_status(fid)
    return {"object": _snapshot(oid), "frame": get_frame(pid, fid), "counts": _counts(pid)}


def set_frame_class(pid: str, fid: str, cls: str) -> dict:
    """Classification: the frame's class as decided by a human. Claude's label is accepted (same class) or corrected,
    any extra labels are rejected, a frame without a label gets one; the frame counts as reviewed."""
    row = db.one("SELECT * FROM frames WHERE id=? AND project_id=?", fid, pid)
    if not row:
        raise NotFound(fid)
    project = get_project(pid)
    if project["task"] != "classification":
        raise Invalid("Frame classes are for classification projects; draw boxes instead.")
    if cls not in {c["name"] for c in _classes(pid)}:
        raise Invalid("The class is not in the project spec.")
    labels = db.all_rows("SELECT * FROM objects WHERE frame_id=? AND state!='rejected' ORDER BY created_at", fid)
    if not labels:
        add_object(pid, fid, cls, project["class_region"])
    else:
        first, *extra = labels
        if first["cls"] != cls:
            object_action(pid, first["id"], "correct", cls=cls)
        elif first["state"] == "proposed":  # the same class again keeps an earlier human decision as it was
            object_action(pid, first["id"], "accept")
        for o in extra:
            object_action(pid, o["id"], "reject")
    _refresh_frame_status(fid)
    if db.one("SELECT status FROM frames WHERE id=?", fid)["status"] != "validated":
        db.execute("UPDATE frames SET status='validated' WHERE id=?", fid)
    return {"frame": get_frame(pid, fid), "counts": _counts(pid)}


# ---------- Masks from boxes ----------

def _require_masks(pid: str) -> None:
    if get_project(pid)["task"] == "classification":
        raise Invalid("Masks are made from object boxes; a classification project has one class per frame instead.")
    if not masks.available():
        raise Invalid("The local segmenter needs ultralytics: pip install -r backend/requirements.txt")


def _segment_frame(fr, objs: list) -> tuple[int, float]:
    """Masks for `objs` (rows of one frame) from their boxes; returns how many were stored and the model time."""
    import cv2

    img = cv2.imread(str(fr["path"]), cv2.IMREAD_COLOR)
    if img is None:
        raise video.VideoError(f"Frame {Path(fr['path']).name} cannot be read.")
    polys, ms = masks.segment_boxes(img, [db.loads(o["box_json"]) for o in objs])
    ts, stored = db.now(), 0
    for o, rings in zip(objs, polys):
        if not rings:
            continue
        # The model takes seconds: if meanwhile the box was moved, rejected or undone, or its mask was edited by hand,
        # this result is stale and is not written (it would land on another box or wipe the hand edit).
        with db.tx() as c:
            n = c.execute("UPDATE objects SET mask_json=?, updated_at=? WHERE id=? AND box_json=? AND mask_json IS ? "
                          "AND state!='rejected'",
                          (_mask_json(rings), ts, o["id"], o["box_json"], o["mask_json"])).rowcount
        stored += n
        if n and o["mask_json"] is not None:  # a mask made again replaces one: Ctrl+Z brings the old one back
            _record(fr["project_id"], "object", o["id"], "remask", _object_dict(o), _snapshot(o["id"]))
    return stored, ms


def make_frame_masks(pid: str, fid: str, object_ids: list[str] | None = None, redo: bool = False) -> dict:
    """Masks for the boxes of one frame (seconds on a CPU). Without `object_ids`: every box that has none yet;
    `redo` makes them again. Rejected boxes never get one."""
    _require_masks(pid)
    fr = db.one("SELECT * FROM frames WHERE id=? AND project_id=?", fid, pid)
    if not fr:
        raise NotFound(fid)
    objs = db.all_rows("SELECT * FROM objects WHERE frame_id=? AND state!='rejected' ORDER BY created_at", fid)
    if object_ids is not None:
        unknown = set(object_ids) - {o["id"] for o in objs}
        if unknown:
            raise Invalid("Some objects are not on this frame or are rejected.")
        objs = [o for o in objs if o["id"] in set(object_ids)]
    if not redo:
        objs = [o for o in objs if o["mask_json"] is None]
    stored, ms = _segment_frame(fr, objs) if objs else (0, 0.0)
    return {"frame": get_frame(pid, fid), "counts": _counts(pid), "masks": stored, "model_ms": round(ms, 1),
            "model": masks.MODEL_NAME}


def save_object_mask(pid: str, obj_id: str, box: list[float], png: bytes, updated_at: float | None = None) -> dict:
    """A mask edited by hand (brush, eraser, polygon): a PNG of the box region. `box` is the box the editor was
    opened on and `updated_at` the object's version then; if either has changed since (a moved box, a mask made or
    edited in another tab), the edit is refused rather than pasted over it. An empty mask removes it. Recorded as a
    revision, so Ctrl+Z brings the previous mask back."""
    if get_project(pid)["task"] == "classification":
        raise Invalid("Masks are made from object boxes; a classification project has one class per frame instead.")
    before = _snapshot(obj_id)
    if not before or not db.one("SELECT id FROM objects WHERE id=? AND project_id=?", obj_id, pid):
        raise NotFound(obj_id)
    if before["state"] == "rejected":
        raise Invalid("A rejected box has no mask; restore the box first.")
    # `not (d <= eps)` rather than `d > eps`: a NaN coordinate must count as changed.
    if len(box) != 4 or any(not abs(float(a) - b) <= 1e-6 for a, b in zip(box, before["box"])):
        raise Invalid("The box changed while the mask was being edited; open the editor again.")
    stale = "The mask was changed elsewhere (another tab or the segmenter) while you edited it; open the editor again."
    if updated_at is not None and before["updated_at"] != updated_at:
        raise Invalid(stale)
    if len(png) > masks.MAX_PNG_BYTES:
        raise Invalid("The mask image is too large.")
    fr = db.one("SELECT width, height FROM frames WHERE id=?", before["frame_id"])
    try:
        full = masks.mask_from_png(png, before["box"], fr["width"], fr["height"])
    except ValueError as exc:
        raise Invalid(str(exc)) from exc
    mask = _mask_json(masks.mask_to_polygons(full, hand=True))
    with db.tx() as c:  # the same checks again, inside the write: nothing can slip in between
        n = c.execute("UPDATE objects SET mask_json=?, updated_at=? WHERE id=? AND box_json=? AND updated_at=? "
                      "AND state!='rejected'",
                      (mask, db.now(), obj_id, db.dumps(before["box"]), before["updated_at"])).rowcount
    if not n:
        raise Invalid(stale)
    after = _snapshot(obj_id)
    _record(pid, "object", obj_id, "mask", before, after)
    return {"object": after, "frame": get_frame(pid, before["frame_id"]), "counts": _counts(pid)}


def start_masks(pid: str) -> dict:
    """Background job: masks for every box on reviewed frames that has none yet."""
    _require_masks(pid)
    return jobs.start(pid, "masks", {})


@jobs.register("masks")
def _job_masks(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    frames = db.all_rows(
        "SELECT f.* FROM frames f WHERE f.project_id=? AND f.status='validated' AND EXISTS (SELECT 1 FROM objects o "
        "WHERE o.frame_id=f.id AND o.state!='rejected' AND o.mask_json IS NULL) ORDER BY f.t", pid)
    total, made, model_ms = len(frames), 0, 0.0
    ctx.progress(0, total, f"Making masks from the reviewed boxes ({masks.MODEL_NAME}, CPU)")
    skipped: list[str] = []
    for i, fr in enumerate(frames):
        objs = db.all_rows("SELECT * FROM objects WHERE frame_id=? AND state!='rejected' AND mask_json IS NULL "
                           "ORDER BY created_at", fr["id"])
        try:
            n, ms = _segment_frame(fr, objs)
        except (video.VideoError, RuntimeError) as exc:
            if isinstance(exc, masks.SegmenterError):
                raise  # no model at all: every frame would fail the same way
            skipped.append(f"{Path(fr['path']).name}: {exc}")  # one broken frame must not stop the job or a resume
            continue
        made += n
        model_ms += ms
        ctx.progress(i + 1, total, f"Masks: {i + 1} of {total} frames, {made} masks")
    done = total - len(skipped)
    return {"frames": done, "masks": made, "skipped_frames": skipped, "model": masks.MODEL_NAME,
            "model_ms_per_frame": round(model_ms / done, 1) if done else None}


def mark_frame_reviewed(pid: str, fid: str) -> dict:
    """Confirm a frame as fully checked, e.g. an empty frame (negative example) or after adding missed objects."""
    row = db.one("SELECT * FROM frames WHERE id=? AND project_id=?", fid, pid)
    if not row:
        raise NotFound(fid)
    pending = db.one("SELECT COUNT(*) n FROM objects WHERE frame_id=? AND state='proposed'", fid)["n"]
    if pending:
        raise Invalid(f"{pending} proposal(s) on this frame still need a decision.")
    _record(pid, "frame", fid, "mark_reviewed", {"status": row["status"]}, {"status": "validated"})
    db.execute("UPDATE frames SET status='validated' WHERE id=?", fid)
    return {"frame": get_frame(pid, fid), "counts": _counts(pid)}


def undo(pid: str) -> dict:
    rev = db.one(
        "SELECT * FROM revisions WHERE project_id=? AND undone=0 AND target IN ('object','frame') ORDER BY id DESC LIMIT 1",
        pid,
    )
    if not rev:
        raise Invalid("Nothing to undo.")
    before = db.loads(rev["before_json"])
    frame_id: str
    restore_status: str | None = None
    if not db.one("SELECT id FROM frames WHERE id=?", (before or db.loads(rev["after_json"]) or {}).get("frame_id", rev["target_id"])):
        db.execute("UPDATE revisions SET undone=1 WHERE id=?", rev["id"])
        raise Invalid("This action belongs to a deleted frame and cannot be undone.")
    if rev["target"] == "frame":
        frame_id = rev["target_id"]
        restore_status = before["status"]
    elif before is None:  # undo "add"
        after = db.loads(rev["after_json"])
        db.execute("DELETE FROM objects WHERE id=?", rev["target_id"])
        frame_id = after["frame_id"]
        restore_status = after.get("frame_status_before")
    else:
        exists = db.one("SELECT box_json, mask_json FROM objects WHERE id=?", before["id"])
        if exists:
            # A mask from the segmenter is not an undoable action: if the box stays the same, a mask made after this
            # action stays too; if the box goes back, the mask that belonged to that box comes back with it.
            # Undoing a hand edit of the mask ("mask") brings the previous mask back.
            same_box = db.loads(exists["box_json"]) == before["box"]
            keep = same_box and exists["mask_json"] and rev["action"] not in ("mask", "remask")
            mask_json = exists["mask_json"] if keep else _mask_json(before.get("mask"))
            db.execute("UPDATE objects SET cls=?, box_json=?, state=?, mask_json=?, updated_at=? WHERE id=?",
                       before["cls"], db.dumps(before["box"]), before["state"], mask_json, db.now(), before["id"])
        else:
            db.execute(
                "INSERT INTO objects(id, project_id, frame_id, cls, box_json, original_box_json, source, state, confidence, "
                "note, provenance_json, mask_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                before["id"], pid, before["frame_id"], before["cls"], db.dumps(before["box"]),
                db.dumps(before["original_box"]), before["source"], before["state"], before["confidence"],
                before["note"], db.dumps(before["provenance"]), _mask_json(before.get("mask")), db.now(), db.now(),
            )
        frame_id = before["frame_id"]
    db.execute("UPDATE revisions SET undone=1 WHERE id=?", rev["id"])
    _refresh_frame_status(frame_id)
    if restore_status is not None:
        remaining = db.one("SELECT COUNT(*) n FROM objects WHERE frame_id=?", frame_id)["n"]
        if rev["target"] == "frame" or remaining == 0:
            db.execute("UPDATE frames SET status=? WHERE id=?", restore_status, frame_id)
    return {"undone": rev["action"], "frame": get_frame(pid, frame_id), "counts": _counts(pid)}


def frame_history(pid: str, fid: str) -> list[dict]:
    obj_ids = [r["id"] for r in db.all_rows("SELECT id FROM objects WHERE frame_id=?", fid)]
    rows = db.all_rows(
        "SELECT * FROM revisions WHERE project_id=? AND ((target='frame' AND target_id=?) OR target='object') "
        "ORDER BY id DESC LIMIT 200",
        pid, fid,
    )
    out = []
    for r in rows:
        before, after = db.loads(r["before_json"]), db.loads(r["after_json"])
        ref = after or before or {}
        if r["target"] == "object" and ref.get("frame_id") != fid and r["target_id"] not in obj_ids:
            continue
        out.append({"id": r["id"], "action": r["action"], "target": r["target"], "target_id": r["target_id"],
                    "before": before, "after": after, "undone": bool(r["undone"]), "at": r["at"]})
    return out[:50]


# ---------- dataset ----------

def create_dataset_version(pid: str) -> dict:
    project = get_project(pid)
    classes = [o["name"] for o in (project["spec"] or {}).get("objects", [])]
    if not classes:
        raise Invalid("The spec has no classes.")
    frames = [dict(r) for r in db.all_rows("SELECT * FROM frames WHERE project_id=? AND status='validated'", pid)]
    if not frames:
        raise Invalid("No reviewed frames yet. Accept, fix or reject the proposals on at least one frame.")
    objs: dict[str, list[dict]] = {}
    for r in db.all_rows("SELECT * FROM objects WHERE project_id=?", pid):
        objs.setdefault(r["frame_id"], []).append(_object_dict(r))
    last = db.one("SELECT MAX(version) v FROM datasets WHERE project_id=?", pid)
    version = (last["v"] or 0) + 1
    out_dir = project_dir(pid) / "datasets" / f"v{version}"
    # Photo sets often hold copies of one picture (re-uploads, resaves): keep each copy group in one split. Video
    # frames are split by time already; a fixed camera's similar frames are not copies.
    groups = None
    if project["media_kind"] == "images":
        crop = None
        if project["task"] == "classification":  # the dataset keeps the region only: compare that part
            from .ml.runtime import zone_crop

            region, polygon = project["class_region"], (project["zone"] or {}).get("points")
            crop = lambda img: zone_crop(img, region, polygon)  # noqa: E731
        groups = dataset_health.duplicate_groups({f["id"]: Path(f["path"]) for f in frames}, crop=crop)
    if project["task"] == "classification":
        counts = export.build_classification_dataset(out_dir, version=version, project=project, classes=classes,
                                                     frames=frames, objects_by_frame=objs,
                                                     region=project["class_region"], cuts=project["cuts"],
                                                     polygon=(project["zone"] or {}).get("points"), groups=groups)
        if counts["images"] == 0:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise Invalid("No reviewed frame has a class yet.")
    else:
        counts = export.build_dataset(out_dir, version=version, project=project, classes=classes, frames=frames,
                                      objects_by_frame=objs, cuts=project["cuts"], task=project["task"],
                                      groups=groups)
        if project["task"] == "segmentation" and not counts.get("mask_images"):
            shutil.rmtree(out_dir, ignore_errors=True)
            raise Invalid("Segmentation learns from masks: no reviewed frame has a mask on every box yet. Make the "
                          "masks in Validate (M on a box, or Masks for reviewed boxes) and check them.")
    zip_path = export.zip_dir(out_dir, project_dir(pid) / "datasets" / f"cognitix-{pid}-v{version}.zip")
    did = db.new_id("ds")
    db.execute("INSERT INTO datasets(id, project_id, version, stats_json, path, created_at) VALUES(?,?,?,?,?,?)",
               did, pid, version, db.dumps({**counts, "classes": classes}), str(zip_path), db.now())
    _record(pid, "dataset", did, "create_dataset", None, {"version": version, **counts})
    return list_datasets(pid)[0]


def list_datasets(pid: str) -> list[dict]:
    rows = db.all_rows("SELECT * FROM datasets WHERE project_id=? ORDER BY version DESC", pid)
    return [{"id": r["id"], "version": r["version"], "stats": db.loads(r["stats_json"]), "created_at": r["created_at"],
             "download_url": f"/api/projects/{pid}/datasets/{r['id']}/download"} for r in rows]


def dataset_zip(pid: str, did: str) -> Path:
    row = db.one("SELECT path FROM datasets WHERE id=? AND project_id=?", did, pid)
    if not row:
        raise NotFound(did)
    return Path(row["path"])


def dataset_dir(pid: str, version: int) -> Path:
    return project_dir(pid) / "datasets" / f"v{version}"


# ---------- zone, rule, tracks, events ----------

MIN_ZONE_AREA = 0.001  # same floor as the runtime (ml/runtime.py): a zone of 0.1% of the frame at least


def _polygon_area(points: list[list[float]]) -> float:
    """Shoelace area of a normalised polygon, as a share of the frame."""
    n = len(points)
    return abs(sum(points[i][0] * points[(i + 1) % n][1] - points[(i + 1) % n][0] * points[i][1]
                   for i in range(n))) / 2.0


def set_zone(pid: str, points: list, name: str | None = None) -> dict:
    row = _project_row(pid)
    if not isinstance(points, list) or len(points) < 3:
        raise Invalid("A zone needs at least 3 points.")
    pts = [[min(1.0, max(0.0, float(p[0]))), min(1.0, max(0.0, float(p[1])))] for p in points][:32]
    if _polygon_area(pts) < MIN_ZONE_AREA:
        raise Invalid("The zone is too small or flat: draw an area, not a line.")
    zone = {"points": pts, "name": (name or "Pedestrian zone")[:60]}
    _record(pid, "zone", pid, "edit_zone", db.loads(row["zone_json"]), zone)
    _touch(pid, zone_json=db.dumps(zone), zone_version=row["zone_version"] + 1)
    return {"project": get_project(pid), "recheck": recheck_events(pid)}


def set_rule(pid: str, rule: dict) -> dict:
    """Edits the first zone-entry rule (the original single-rule editor and API); other rules stay as they are."""
    row = _project_row(pid)
    rules = project_rules(row)
    idx = next((i for i, r in enumerate(rules) if r["type"] == "zone_entry"), None)
    current = rules[idx] if idx is not None else {"id": _free_rule_id(rules), "type": "zone_entry",
                                                  **default_rule(db.loads(row["spec_json"]))}
    merged = {**current}
    for k in ("min_outside_frames", "min_inside_frames"):
        if k in rule:
            merged[k] = max(1, min(30, int(rule[k])))
    for k, lo, hi in (("cooldown_s", 0.0, 600.0), ("min_motion", 0.0, 0.5)):
        if k in rule:
            merged[k] = max(lo, min(hi, float(rule[k])))
    if rule.get("anchor") in ("bottom_center", "center"):
        merged["anchor"] = rule["anchor"]
    if rule.get("object_class"):
        merged["object_class"] = str(rule["object_class"])
    new = list(rules)
    if idx is None:
        new.insert(0, merged)
    else:
        new[idx] = merged
    return set_rules(pid, new)


def _free_rule_id(rules: list[dict]) -> str:
    used = {r.get("id") for r in rules}
    return next(f"r{n}" for n in range(1, 1000) if f"r{n}" not in used)


def set_rules(pid: str, rules: list) -> dict:
    """Replaces the project's rule list (checked by events.parse_rules) and re-checks events on cached tracks."""
    row = _project_row(pid)
    spec = db.loads(row["spec_json"])
    if not isinstance(rules, list):
        raise Invalid("rules must be a list")
    for r in rules:  # rules without an id get the first free one
        if isinstance(r, dict) and not r.get("id"):
            r["id"] = _free_rule_id([x for x in rules if isinstance(x, dict)])
    try:
        parsed = events.parse_rules(rules)  # a rule that needs a zone may wait for one (recheck says so)
    except ValueError as exc:
        raise Invalid(str(exc)) from None
    known = {o["name"] for o in (spec or {}).get("objects") or []}
    for i, r in enumerate(parsed):
        for key in ("object_class", "other_class", "required_class"):
            if key in r and known and r[key] not in known:
                raise Invalid(f"rule {i + 1}: '{r[key]}' is not a class of this project ({', '.join(sorted(known))})")
    current = project_rules(row)
    _record(pid, "rule", pid, "edit_rules", current, parsed)
    _touch(pid, rules_json=db.dumps(parsed), rule_json=db.dumps(first_zone_rule(parsed, spec)),
           rule_version=row["rule_version"] + 1)
    return {"project": get_project(pid), "recheck": recheck_events(pid)}


def start_tracking(pid: str) -> dict:
    _video_info(pid)
    if not db.one("SELECT id FROM frames WHERE project_id=? AND status='validated' LIMIT 1", pid):
        raise Invalid("At least one reviewed frame with objects is needed.")
    return jobs.start(pid, "track", {})


@jobs.register("track")
def _job_track(pid: str, params: dict, ctx: jobs.JobContext) -> dict:
    src, info = _video_info(pid)
    keyframes: dict[int, list[dict]] = {}
    for fr in db.all_rows("SELECT * FROM frames WHERE project_id=? AND status='validated'", pid):
        objs = db.all_rows("SELECT * FROM objects WHERE frame_id=? AND state IN ('accepted','corrected','added')", fr["id"])
        keyframes[fr["frame_no"]] = [{"cls": o["cls"], "box": db.loads(o["box_json"])} for o in objs]
    ctx.progress(0, 1, "Linking object positions across frames")
    cuts = db.loads(_project_row(pid)["cuts_json"]) or []
    tracks = tracking.build_tracks(
        src, info["fps"], keyframes,
        cut_frames={int(round(c * info["fps"])) for c in cuts},
        progress=lambda done, total: ctx.progress(done, total, "Tracking: going through the video") if done % 30 == 0 else None,
    )
    rid = db.new_id("run")
    meta = {"source": "verified_annotations+opencv_mil", "keyframes": len(keyframes), "tracks": len(tracks)}
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, tracks_json, created_at) VALUES(?,?,?,?,?,?)",
               rid, pid, "tracks", db.dumps(meta), db.dumps(tracks), db.now())
    result = recheck_events(pid)
    _touch(pid, stage="improve")
    return {**meta, **result}


def latest_tracks(pid: str) -> tuple[str, list[dict]] | None:
    row = db.one("SELECT id, tracks_json FROM runs WHERE project_id=? AND kind='tracks' ORDER BY created_at DESC LIMIT 1", pid)
    return (row["id"], db.loads(row["tracks_json"])) if row else None


def _event_key(rule_id: str | None, kind: str, track_id: str | None, frame: int, detail: dict,
               object_class: str | None = None) -> tuple:
    """Events from before rule lists stored no class: "*" matches any."""
    return rule_id, kind, object_class or detail.get("object_class") or "*", track_id, frame, detail.get("other_track")


def recheck_events(pid: str) -> dict:
    """Re-evaluate the project's rules on cached tracks: no detector, no tracker, no Claude call. Rules that need a
    zone wait until one is drawn."""
    row = _project_row(pid)
    latest = latest_tracks(pid)
    zone = db.loads(row["zone_json"])
    rules = project_rules(row)
    usable = [r for r in rules if zone or not events.needs_zone(r)]
    waiting = [r["id"] for r in rules if r not in usable]
    if not latest:
        return {"events": 0, "skipped": "no tracks", "waiting_for_zone": waiting}
    run_id, tracks = latest
    z = events.Zone(points=tuple(tuple(p) for p in zone["points"]), name=zone.get("name", "zone")) if zone else None
    track_objs = [
        events.Track(id=t["id"], object_class=t["cls"],
                     points=[events.TrackPoint(frame=p["frame"], t=p["t"], box=tuple(p["box"])) for p in t["points"]])
        for t in tracks
    ]
    found = events.detect_rule_events(track_objs, z, usable)
    first_id = next((r["id"] for r in rules if r["type"] == "zone_entry"), None)
    # A verdict belongs to one event: the rule (id, kind and class, as an id can be reused by a new rule), the
    # track, the frame and, for proximity, the other object (one person near two forklifts: two events, one frame).
    verdicts = {_event_key(r["rule_id"] or first_id, r["type"] or "zone_entry", r["track_id"], r["frame_no"],
                           db.loads(r["detail_json"]) or {}): r["verdict"] for r in
                db.all_rows("SELECT rule_id, type, track_id, frame_no, verdict, detail_json FROM events WHERE "
                            "project_id=? AND origin='rule' AND verdict IS NOT NULL", pid)}
    db.execute("DELETE FROM events WHERE project_id=? AND origin='rule'", pid)
    for ev in found:
        db.execute(
            "INSERT INTO events(id, project_id, run_id, track_id, frame_no, t, origin, verdict, zone_version, rule_version, "
            "created_at, rule_id, type, detail_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            db.new_id("evt"), pid, run_id, ev.track_id, ev.frame, ev.t, "rule",
            verdicts.get(_event_key(ev.rule_id, ev.type, ev.track_id, ev.frame, ev.detail, ev.object_class),
                         verdicts.get(_event_key(ev.rule_id, ev.type, ev.track_id, ev.frame, ev.detail, "*"))),
            row["zone_version"], row["rule_version"], db.now(),
            ev.rule_id, ev.type, db.dumps({**ev.detail, "object_class": ev.object_class, "anchor": ev.anchor}),
        )
    per_rule = {r["id"]: sum(e.rule_id == r["id"] for e in found) for r in usable}
    return {"events": len(found), "per_rule": per_rule, "tracks": len(tracks), "zone_version": row["zone_version"],
            "rule_version": row["rule_version"], "waiting_for_zone": waiting}


def list_events(pid: str) -> list[dict]:
    rows = db.all_rows("SELECT * FROM events WHERE project_id=? ORDER BY t", pid)
    first_id = next((r["id"] for r in project_rules(_project_row(pid)) if r["type"] == "zone_entry"), None)
    return [{"id": r["id"], "track_id": r["track_id"], "frame_no": r["frame_no"], "t": r["t"], "origin": r["origin"],
             "verdict": r["verdict"], "zone_version": r["zone_version"], "rule_version": r["rule_version"],
             "rule_id": r["rule_id"] or (first_id if r["origin"] == "rule" else None),
             "type": r["type"] or ("zone_entry" if r["origin"] == "rule" else None),
             "detail": db.loads(r["detail_json"]) or {},
             "thumb_url": f"/api/projects/{pid}/video/frame?frame_no={r['frame_no']}"} for r in rows]


def track_at(pid: str, frame_no: int) -> list[dict]:
    latest = latest_tracks(pid)
    if not latest:
        return []
    out = []
    for t in latest[1]:
        pts = [p for p in t["points"] if p["frame"] <= frame_no]
        if pts and frame_no - pts[-1]["frame"] <= 10:
            out.append({"track_id": t["id"], "cls": t["cls"], "box": pts[-1]["box"]})
    return out


def event_verdict(pid: str, eid: str, verdict: str | None, reason: str | None) -> dict:
    row = db.one("SELECT * FROM events WHERE id=? AND project_id=?", eid, pid)
    if not row:
        raise NotFound(eid)
    if verdict not in (None, "false_positive", "confirmed"):
        raise Invalid("Unknown event verdict.")
    db.execute("UPDATE events SET verdict=? WHERE id=?", verdict, eid)
    _record(pid, "event", eid, f"verdict:{verdict}:{reason}", {"verdict": row["verdict"]}, {"verdict": verdict, "reason": reason})
    added = None
    if verdict == "false_positive" and reason == "detection":
        src, info = _video_info(pid)
        added = _insert_frame(pid, src, row["frame_no"], info["fps"], note="From a false positive: check the boxes")
    return {"event": next(e for e in list_events(pid) if e["id"] == eid), "queued_frame": added}


def mark_missed_event(pid: str, t: float) -> dict:
    src, info = _video_info(pid)
    frame_no = max(0, min(int(info["frame_count"]) - 1, int(round(t * info["fps"]))))
    eid = db.new_id("evt")
    row = _project_row(pid)
    run = latest_tracks(pid)
    db.execute(
        "INSERT INTO events(id, project_id, run_id, track_id, frame_no, t, origin, verdict, zone_version, rule_version, "
        "created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        eid, pid, run[0] if run else "", None, frame_no, frame_no / info["fps"], "user_missed", "missed",
        row["zone_version"], row["rule_version"], db.now(),
    )
    added = _insert_frame(pid, src, frame_no, info["fps"], note="Missed event: mark the object")
    _record(pid, "event", eid, "mark_missed", None, {"t": t, "frame_no": frame_no})
    return {"events": list_events(pid), "queued_frame": added}


def video_frame_jpeg(pid: str, frame_no: int, max_side: int = 640) -> bytes:
    import cv2

    src, info = _video_info(pid)
    frame = video.read_frame(src, max(0, min(int(info["frame_count"]) - 1, frame_no)))
    h, w = frame.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise Invalid("The frame cannot be read.")
    return buf.tobytes()


def preview_path(pid: str) -> Path:
    vid = db.loads(_project_row(pid)["video_json"]) or {}
    p = project_dir(pid) / "preview.mp4"
    if vid.get("preview") and p.exists():
        return p
    if vid.get("path") and Path(vid["path"]).exists():
        return Path(vid["path"])
    raise NotFound("video")


# ---------- Copilot ----------

def copilot_context(pid: str, frame_id: str | None, object_id: str | None) -> dict:
    p = get_project(pid)
    ctx = {"stage": p["stage"], "spec": p["spec"], "counts": p["counts"], "rule": p["rule"],
           "zone_defined": bool(p["zone"]), "spent_usd": p["spent_usd"], "budget_limit_usd": p["budget_limit_usd"],
           "dataset_versions": [{"version": d["version"], **d["stats"]} for d in list_datasets(pid)[:3]],
           "runs": [{"kind": r["kind"], **{k: v for k, v in db.loads(r["meta_json"]).items()
                                           if k in ("metrics", "epochs", "dataset_version", "benchmark", "version")}}
                    for r in db.all_rows("SELECT kind, meta_json FROM runs WHERE project_id=? AND kind IN ('train','package') "
                                         "ORDER BY created_at DESC LIMIT 4", pid)]}
    if frame_id:
        try:
            f = get_frame(pid, frame_id)
            ctx["selected_frame"] = {k: f[k] for k in ("id", "frame_no", "t", "status", "disputed", "dispute_reason", "note")}
            ctx["selected_frame"]["objects"] = [
                {k: o[k] for k in ("id", "cls", "state", "confidence", "source", "note")} for o in f["objects"]
            ]
        except NotFound:
            pass
    if object_id:
        ctx["selected_object_id"] = object_id
    return ctx


def ask_copilot(pid: str, question: str, frame_id: str | None, object_id: str | None) -> dict:
    q = (question or "").strip()[:2000]
    if not q:
        raise Invalid("Empty question.")
    result = agents.copilot(pid, q, copilot_context(pid, frame_id, object_id))
    return {**result.data, "cost_usd": result.cost_usd}

"""Devices in the field: tokens, the uncertain frames they send, the package version they must run, their status.

A device belongs to one project. Its token is shown once when the device is added; only its SHA-256 is stored, so
a leaked database does not leak working tokens. Revoking a device makes its token useless at once.

Frames a device sends become frames of the project waiting for review: "proposed" with the device model's boxes
(state "proposed", source "device") when it saw something, the device, camera, time and the reason (the detection
it was unsure of) in `origin_json`. They take t = 0, so the time-based split puts them in training, never in the
validation clips that let model versions be compared.

The package a device must run is the project's `device_target` version when one is pinned (a manual roll back),
else the newest package. The device reports what it runs and whether it had to roll back (device.py).
"""

from __future__ import annotations

import base64
import binascii
from datetime import datetime
import hashlib
import math
import re
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import db, service
from .ml.health import ISSUES as HEALTH_ISSUES

TOKEN_PREFIX = "cgx_"
MAX_FRAME_BYTES = 8 * 1024 * 1024  # a JPEG; frames are sent at most 1920 px wide (feedback.py)
MAX_SIDE = 4096
MAX_DETECTIONS = 100
FRAMES_PER_HOUR = 600  # per device; a device sends at most 60 per camera per hour by default
MAX_DEVICES = 50  # per project
HISTORY = 50  # status changes kept per device
_NAME = re.compile(r"^[\w .-]{1,40}$")
_VERSION = re.compile(r"^\d{1,6}\.\d{1,6}\.\d{1,6}$")
_CAMERA = re.compile(r"^[\w.-]{1,40}$")
STATES = ("running", "updating", "rolled_back", "update_failed", "stopped", "starting")

_recent: dict[str, deque[float]] = {}
_recent_lock = threading.Lock()


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _clean_name(name: Any) -> str:
    text = str(name or "").strip()
    if not _NAME.fullmatch(text):
        raise service.Invalid("Device name: 1-40 letters, digits, spaces, dots, dashes or underscores.")
    return text


def _device_dict(row: Any) -> dict[str, Any]:
    status = db.loads(row["status_json"]) or {}
    return {"id": row["id"], "name": row["name"], "created_at": row["created_at"], "revoked": row["revoked_at"] is not None,
            "last_seen": row["last_seen"], "version": row["version"], "state": row["state"],
            "frames_received": row["frames_received"], "status": status,
            "history": db.loads(row["history_json"]) or []}


def add_device(pid: str, name: Any) -> dict[str, Any]:
    """A new device and its token. The token is in this reply only."""
    service._project_row(pid)
    clean = _clean_name(name)
    live = db.all_rows("SELECT name FROM devices WHERE project_id=? AND revoked_at IS NULL", pid)
    if len(live) >= MAX_DEVICES:
        raise service.Invalid(f"A project can have at most {MAX_DEVICES} devices.")
    if clean.lower() in {r["name"].lower() for r in live}:
        raise service.Invalid(f"There is already a device called {clean}.")
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    did = db.new_id("dev")
    db.execute("INSERT INTO devices(id, project_id, name, token_hash, created_at) VALUES(?,?,?,?,?)",
               did, pid, clean, _hash(token), db.now())
    row = db.one("SELECT * FROM devices WHERE id=?", did)
    return {"device": _device_dict(row), "token": token}


def list_devices(pid: str) -> dict[str, Any]:
    row = service._project_row(pid)
    devices = [_device_dict(r) for r in db.all_rows(
        "SELECT * FROM devices WHERE project_id=? ORDER BY revoked_at IS NOT NULL, created_at", pid)]
    waiting = db.one("SELECT COUNT(*) n FROM frames WHERE project_id=? AND origin_json IS NOT NULL "
                     "AND status != 'validated'", pid)["n"]
    reviewed = db.one("SELECT COUNT(*) n FROM frames WHERE project_id=? AND origin_json IS NOT NULL "
                      "AND status = 'validated'", pid)["n"]
    newest = _newest_package(pid)
    return {"devices": devices, "target": row["device_target"], "newest": newest["version"] if newest else None,
            "packages": [p["version"] for p in _packages(pid)], "frames_waiting": waiting,
            "frames_reviewed": reviewed}


def revoke_device(pid: str, did: str) -> dict[str, Any]:
    row = db.one("SELECT * FROM devices WHERE id=? AND project_id=?", did, pid)
    if row is None:
        raise service.NotFound(did)
    if row["revoked_at"] is None:
        db.execute("UPDATE devices SET revoked_at=? WHERE id=?", db.now(), did)
    return _device_dict(db.one("SELECT * FROM devices WHERE id=?", did))


def _packages(pid: str) -> list[dict[str, Any]]:
    """The project's packages that still exist on disk, oldest first."""
    out = []
    for r in db.all_rows("SELECT id, meta_json, created_at FROM runs WHERE project_id=? AND kind='package' "
                         "ORDER BY created_at", pid):
        meta = db.loads(r["meta_json"]) or {}
        path = Path(str(meta.get("path") or ""))
        if meta.get("version") and path.is_file():
            out.append({"run": r["id"], "version": str(meta["version"]), "path": path,
                        "sha256": (meta.get("package") or {}).get("sha256"),
                        "size_bytes": (meta.get("package") or {}).get("size_bytes"), "created_at": r["created_at"],
                        "gate": meta.get("gate")})
    return out


def _newest_package(pid: str) -> dict[str, Any] | None:
    """The newest package devices may follow: the quality gate let it through, or a person released it."""
    from .gate import allows

    return next((p for p in reversed(_packages(pid)) if allows(p.get("gate"))), None)


def set_target(pid: str, version: Any) -> dict[str, Any]:
    """Pin the version every device of the project must run (a roll back), or None to follow the newest package."""
    service._project_row(pid)
    if version is not None:
        version = str(version)
        if version not in {p["version"] for p in _packages(pid)}:
            raise service.Invalid(f"There is no package {version} in this project.")
    db.execute("UPDATE projects SET device_target=? WHERE id=?", version, pid)
    return list_devices(pid)


# --------------------------------------------------------------------------- the device gateway's side


def authenticate(header: str | None) -> Any:
    """The device row of an `Authorization: Bearer <token>` header; NotAllowed if missing, unknown or revoked."""
    if not header or not header.startswith("Bearer "):
        raise NotAllowed("missing device token")
    token = header[len("Bearer "):].strip()
    if not token.startswith(TOKEN_PREFIX) or len(token) > 200:
        raise NotAllowed("unknown device token")
    row = db.one("SELECT * FROM devices WHERE token_hash=?", _hash(token))
    if row is None or not secrets.compare_digest(row["token_hash"], _hash(token)):
        raise NotAllowed("unknown device token")
    if row["revoked_at"] is not None:
        raise NotAllowed("this device was removed from the project")
    return row


class NotAllowed(Exception):
    pass


class TooMany(Exception):
    pass


def _rate_ok(did: str, now: float) -> bool:
    """Room for one more stored frame this hour (only stored frames count, see _rate_count)."""
    with _recent_lock:
        times = _recent.setdefault(did, deque())
        while times and now - times[0] > 3600.0:
            times.popleft()
        return len(times) < FRAMES_PER_HOUR


def _rate_count(did: str, now: float) -> None:
    with _recent_lock:
        _recent.setdefault(did, deque()).append(now)


REQUESTS_PER_HOUR_FACTOR = 10  # all frame requests of a device (resends and invalid ones too): 10x the stored limit
_requests: dict[str, deque[float]] = {}


STATUS_PER_HOUR = 240  # an agent reports every few minutes and on each change


def count_request(did: str, now: float | None = None, kind: str = "frames") -> None:
    """Raise TooMany when a device sends far more requests than it should: frames (resends and invalid ones too,
    10x the stored limit) or status reports."""
    now = time.monotonic() if now is None else now
    limit = FRAMES_PER_HOUR * REQUESTS_PER_HOUR_FACTOR if kind == "frames" else STATUS_PER_HOUR
    with _recent_lock:
        times = _requests.setdefault(f"{kind}:{did}", deque())
        while times and now - times[0] > 3600.0:
            times.popleft()
        if len(times) >= limit:
            raise TooMany(f"at most {limit} {kind} requests per hour per device")
        times.append(now)


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from the JPEG's frame header, read before decoding: a small file can declare a huge image."""
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker == 0xFF:  # fill byte
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seg = int.from_bytes(data[i + 2:i + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # start of frame
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        if marker == 0xDA or seg < 2:  # image data before any frame header
            return None
        i += 2 + seg
    return None


def _num(v: Any, lo: float, hi: float, what: str) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise service.Invalid(f"{what} must be a number") from None
    if not math.isfinite(x) or not lo <= x <= hi:
        raise service.Invalid(f"{what} must be within {lo}..{hi}")
    return x


def _detections(raw: Any, classes: set[str]) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or len(raw) > MAX_DETECTIONS:
        raise service.Invalid(f"detections must be a list of at most {MAX_DETECTIONS}")
    out = []
    for d in raw:
        if not isinstance(d, dict) or not isinstance(d.get("box"), list) or len(d["box"]) != 4:
            raise service.Invalid("each detection needs cls, conf and box [x1, y1, x2, y2] in 0..1")
        x1, y1, x2, y2 = (_num(v, 0.0, 1.0, "box") for v in d["box"])
        if not (x1 < x2 and y1 < y2):
            raise service.Invalid("box must have x1 < x2 and y1 < y2")
        cls = str(d.get("cls", ""))
        if cls not in classes:
            continue  # a class the project no longer has: the reviewer draws it again if needed
        out.append({"cls": cls, "conf": _num(d.get("conf"), 0.0, 1.0, "conf"), "box": [x1, y1, x2, y2]})
    return out


def _decode(b64: Any) -> tuple[bytes, np.ndarray]:
    if not isinstance(b64, str) or len(b64) > MAX_FRAME_BYTES * 4 // 3 + 4:
        raise service.Invalid(f"image_b64 must be a base64 JPEG of at most {MAX_FRAME_BYTES // 2**20} MB")
    try:
        data = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise service.Invalid("image_b64 is not valid base64") from None
    if not data.startswith(b"\xff\xd8"):
        raise service.Invalid("the image must be a JPEG")
    size = _jpeg_size(data)
    if size is None:
        raise service.Invalid("the image could not be decoded")
    if max(size) > MAX_SIDE or min(size) < 16:
        raise service.Invalid(f"the image must be 16..{MAX_SIDE} px on each side")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise service.Invalid("the image could not be decoded")
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE or min(h, w) < 16:
        raise service.Invalid(f"the image must be 16..{MAX_SIDE} px on each side")
    return data, img


def receive_frame(device: Any, body: Any) -> dict[str, Any]:
    """An uncertain frame from a device -> a frame of the project waiting for review."""
    if not isinstance(body, dict):
        raise service.Invalid("the body must be a JSON object")
    pid = device["project_id"]
    project = service._project_row(pid)
    if not _rate_ok(device["id"], time.monotonic()):
        raise TooMany(f"at most {FRAMES_PER_HOUR} frames per hour per device")
    camera = str(body.get("camera", ""))
    if not _CAMERA.match(camera):
        raise service.Invalid("camera must be 1-40 letters, digits, dots, dashes or underscores")
    data, img = _decode(body.get("image_b64"))
    spec = db.loads(project["spec_json"]) or {}
    classes = {o["name"] for o in spec.get("objects", [])}
    dets = _detections(body.get("detections", []), classes)
    reason = body.get("reason") if isinstance(body.get("reason"), dict) else {}
    origin = {"device": device["name"], "device_id": device["id"], "camera": camera,
              "time": str(body.get("time", ""))[:40], "package_version": str(body.get("package_version", ""))[:20],
              "reason": {"cls": str(reason.get("cls", ""))[:60],
                         "conf": round(_num(reason.get("conf", 0), 0.0, 1.0, "reason.conf"), 3)},
              "received_at": db.now()}
    sha = hashlib.sha256(data).hexdigest()
    h, w = img.shape[:2]
    fid = db.new_id("frm")
    path = service.project_dir(pid) / "frames" / "devices" / f"{fid}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = db.now()
    try:
        dup = _store_frame(device, pid, fid, path, data, sha, w, h, dets, camera, origin, ts)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    if dup is not None:  # the device resent a frame whose reply it lost
        return {"frame_id": dup, "duplicate": True}
    _rate_count(device["id"], time.monotonic())
    return {"frame_id": fid, "duplicate": False, "boxes": len(dets)}


def _store_frame(device: Any, pid: str, fid: str, path: Path, data: bytes, sha: str, w: int, h: int,
                 dets: list[dict[str, Any]], camera: str, origin: dict[str, Any], ts: float) -> str | None:
    """Insert the frame and its proposed boxes in one transaction; the id of the stored copy if it is a resend."""
    with db.tx() as c:
        dup = c.execute("SELECT id FROM frames WHERE project_id=? AND origin_json IS NOT NULL AND sha=?",
                        (pid, sha)).fetchone()
        if dup is not None:
            return str(dup["id"])
        path.write_bytes(data)  # the device's own JPEG, as it saw it
        top = c.execute("SELECT MAX(frame_no) n FROM frames WHERE project_id=?", (pid,)).fetchone()["n"]
        frame_no = max(DEVICE_FRAME_BASE, (top or 0) + 1)
        c.execute("INSERT INTO frames(id, project_id, frame_no, t, path, sha, width, height, status, note, prelabeled, "
                  "origin_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                  (fid, pid, frame_no, 0.0, str(path), sha, w, h, "proposed" if dets else "pending",
                   f"{device['name']} / {camera}", 1 if dets else 0, db.dumps(origin)))
        for d in dets:
            c.execute("INSERT INTO objects(id, project_id, frame_id, cls, box_json, original_box_json, source, state, "
                      "confidence, note, provenance_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (db.new_id("obj"), pid, fid, d["cls"], db.dumps(d["box"]), db.dumps(d["box"]), "device",
                       "proposed", round(d["conf"], 4), None,
                       db.dumps({"agent": "device", "device": device["name"], "camera": camera,
                                 "package_version": origin["package_version"], "at": ts}), ts, ts))
        c.execute("UPDATE devices SET frames_received = frames_received + 1, last_seen=? WHERE id=?",
                  (ts, device["id"]))
    return None


DEVICE_FRAME_BASE = 2_000_000_000  # frame numbers of device frames: far above any video's own frame index


MAX_COUNT = 10**12
_RUN_ID = re.compile(r"[0-9a-f]{8,32}", re.ASCII)


MAX_FPS_PER_CAMERA = 60.0  # running totals above uptime x cameras x this are not believed
NEW_RUNS_PER_DAY = 50  # runs (run.py starts) a device may open per day; more is a bug, not a camera
RUNS_KEPT = 500  # per-run baselines kept per device
DEFAULT_BAND = (0.25, 0.5)


def _drift_counts(device: Any, stats: dict[str, Any], now: float) -> dict[str, Any] | None:
    """The running totals of one run.py run in a report, checked: None if the report has none, the project is not a
    detection project, the version is not one of the project's packages, or the totals are not plausible."""
    if not (stats.get("run_id") and stats.get("run_version")) or "samples" not in stats:
        return None  # an older agent, a report without stats, or no run yet
    project = service._project_row(device["project_id"])
    if (db.loads(project["spec_json"]) or {}).get("task", "detection") != "detection":
        return None  # classification and segmentation packages have no detections to be unsure of
    if stats["run_version"] not in _package_versions(device["project_id"]):
        return None
    samples = int(stats.get("samples", 0))
    uptime = float(stats.get("uptime_s", 0.0))
    if samples > (uptime + 120.0) * max(1, int(stats.get("cameras", 1))) * MAX_FPS_PER_CAMERA:
        return None
    detected = min(int(stats.get("detected", 0)), samples)
    unsure = min(int(stats.get("unsure", 0)), detected)
    band = stats.get("band") or list(DEFAULT_BAND)
    return {"run_id": stats["run_id"], "version": stats["run_version"], "band": f"{band[0]:g}:{band[1]:g}",
            "samples": samples, "detected": detected, "unsure": unsure, "day": _report_day(stats.get("at"), now)}


def _report_day(at: Any, now: float) -> str:
    """The local day the counts were taken: the time of the device's stats line, if it is recent, else now."""
    when = now
    if isinstance(at, str):
        try:
            t = datetime.fromisoformat(at).timestamp()
            if now - 2 * 86400 <= t <= now + 600:
                when = t
        except (ValueError, OSError, OverflowError):  # not a date, or one Windows cannot turn into a timestamp
            pass
    return time.strftime("%Y-%m-%d", time.localtime(when))


def _package_versions(pid: str) -> set[str]:
    return {str((db.loads(r["meta_json"]) or {}).get("version")) for r in db.all_rows(
        "SELECT meta_json FROM runs WHERE project_id=? AND kind='package'", pid)}


def _add_drift(c: Any, device: Any, counts: dict[str, Any], now: float) -> None:
    """Add what is new since this run's last report (inside the report's transaction, so two reports in flight
    cannot both add the same frames). A stale or repeated report adds nothing."""
    keys = ("samples", "detected", "unsure")
    run = c.execute("SELECT * FROM device_runs WHERE device_id=? AND run_id=?",
                    (device["id"], counts["run_id"])).fetchone()
    if run is None:
        opened = c.execute("SELECT COUNT(*) n FROM device_runs WHERE device_id=? AND created_at > ?",
                           (device["id"], now - 86400)).fetchone()["n"]
        if opened >= NEW_RUNS_PER_DAY:
            return
        c.execute("INSERT INTO device_runs(device_id, run_id, project_id, version, band, samples, detected, unsure, "
                  "created_at, updated_at) VALUES(?,?,?,?,?,0,0,0,?,?)",
                  (device["id"], counts["run_id"], device["project_id"], counts["version"], counts["band"], now, now))
        before = {k: 0 for k in keys}
    else:
        if run["version"] != counts["version"]:
            return  # one run is one version
        before = {k: run[k] for k in keys}
    delta = {k: max(0, counts[k] - before[k]) for k in keys}
    if delta["samples"] == 0:
        return
    c.execute("UPDATE device_runs SET samples=?, detected=?, unsure=?, updated_at=? WHERE device_id=? AND run_id=?",
              (*(max(counts[k], before[k]) for k in keys), now, device["id"], counts["run_id"]))
    c.execute("INSERT INTO drift_days(project_id, device_id, day, version, band, samples, detected, unsure) "
              "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(project_id, device_id, day, version, band) DO UPDATE SET "
              "samples = samples + excluded.samples, detected = detected + excluded.detected, "
              "unsure = unsure + excluded.unsure",
              (device["project_id"], device["id"], counts["day"], counts["version"], counts["band"],
               delta["samples"], min(delta["detected"], delta["samples"]),
               min(delta["unsure"], delta["detected"], delta["samples"])))
    # Keep the newest runs of the device (a run back after a month offline still has its baseline).
    c.execute("DELETE FROM device_runs WHERE device_id=? AND run_id NOT IN (SELECT run_id FROM device_runs "
              "WHERE device_id=? ORDER BY updated_at DESC LIMIT ?)", (device["id"], device["id"], RUNS_KEPT))


def drift(pid: str, days: int = 30) -> dict[str, Any]:
    """The share of frames the model was unsure of, per day and model version, from the devices' reports."""
    service._project_row(pid)
    days = max(1, min(365, int(days)))
    since = time.strftime("%Y-%m-%d", time.localtime(time.time() - (days - 1) * 86400))
    rows = db.all_rows("SELECT day, version, SUM(samples) samples, SUM(detected) detected, SUM(unsure) unsure, "
                       "COUNT(DISTINCT device_id) devices FROM drift_days WHERE project_id=? AND day >= ? "
                       "GROUP BY day, version ORDER BY day, version", pid, since)
    bands = [r["band"] for r in db.all_rows("SELECT DISTINCT band FROM drift_days WHERE project_id=? AND day >= ? "
                                            "ORDER BY band", pid, since)]
    points = [{"day": r["day"], "version": r["version"], "samples": r["samples"], "detected": r["detected"],
               "unsure": r["unsure"], "devices": r["devices"],
               "share": round(r["unsure"] / r["samples"], 5) if r["samples"] else None} for r in rows]
    return {"days": days, "since": since, "today": time.strftime("%Y-%m-%d"),
            "bands": bands or [f"{DEFAULT_BAND[0]:g}:{DEFAULT_BAND[1]:g}"], "points": points,
            "totals": drift_totals(pid)}


def drift_totals(pid: str) -> dict[str, dict[str, int]]:
    """Frames and unsure frames per model version, all days."""
    return {r["version"]: {"samples": r["samples"], "unsure": r["unsure"]} for r in db.all_rows(
        "SELECT version, SUM(samples) samples, SUM(unsure) unsure FROM drift_days WHERE project_id=? "
        "GROUP BY version", pid)}


def target_version(pid: str) -> str | None:
    """The version the project's devices are told to run now (the pinned one if its file is there, else the newest)."""
    pkg = _target_package(pid)
    return pkg["version"] if pkg else None


def target_for(device: Any) -> dict[str, Any] | None:
    """The package this device must run: version, sha256, size and download path."""
    pid = device["project_id"]
    project = service._project_row(pid)
    pkg = _target_package(pid)
    if pkg is None:
        return None
    pinned = project["device_target"]
    return {"version": pkg["version"], "sha256": pkg["sha256"], "size_bytes": pkg["size_bytes"],
            "pinned": bool(pinned) and pkg["version"] == pinned, "path": pkg["path"]}


def _target_package(pid: str) -> dict[str, Any] | None:
    project = service._project_row(pid)
    pkgs = _packages(pid)
    if not pkgs:
        return None
    pinned = project["device_target"]
    pkg = next((p for p in pkgs if p["version"] == pinned), None) if pinned else None
    if pkg is not None:
        return pkg  # a person chose this version: the quality gate does not apply
    # A pinned package whose file was deleted falls back to this too.
    return _newest_package(pid)


def package_path(device: Any, version: str) -> Path:
    if not _VERSION.match(version):
        raise service.NotFound(version)
    pkg = next((p for p in _packages(device["project_id"]) if p["version"] == version), None)
    if pkg is None:
        raise service.NotFound(version)
    return pkg["path"]


def record_status(device: Any, body: Any) -> dict[str, Any]:
    """What the device runs now and how it went: kept as the device's status; changes go to its history."""
    if not isinstance(body, dict):
        raise service.Invalid("the body must be a JSON object")
    state = str(body.get("state", ""))
    if state not in STATES:
        raise service.Invalid(f"state must be one of {', '.join(STATES)}")
    version = body.get("version")
    if version is not None and not (isinstance(version, str) and _VERSION.match(version)):
        raise service.Invalid("version must look like 2.0.0")
    status: dict[str, Any] = {"state": state, "version": version}
    for key in ("previous_version", "failed_version"):
        v = body.get(key)
        if isinstance(v, str) and _VERSION.match(v):
            status[key] = v
    if body.get("reason") is not None:
        status["reason"] = str(body["reason"])[:300]
    stats = body.get("stats")
    if isinstance(stats, dict):
        status["stats"] = {k: stats[k] for k in ("samples", "uncertain", "events", "errors", "cameras", "uptime_s",
                                                 "detected", "unsure", "lost_alerts", "camera_issues")
                           if isinstance(stats.get(k), (int, float)) and not isinstance(stats[k], bool)
                           and math.isfinite(stats[k]) and 0 <= stats[k] <= MAX_COUNT}
        for key in ("lost_alerts", "camera_issues"):  # counts: whole numbers
            if key in status["stats"]:
                status["stats"][key] = int(status["stats"][key])
        issues = stats.get("issues")
        if isinstance(issues, list) and all(isinstance(i, str) for i in issues):
            status["stats"]["issues"] = sorted(set(issues) & set(HEALTH_ISSUES))
        if isinstance(stats.get("run_id"), str) and _RUN_ID.fullmatch(stats["run_id"]):
            status["stats"]["run_id"] = stats["run_id"]
        if isinstance(stats.get("run_version"), str) and _VERSION.match(stats["run_version"]):
            status["stats"]["run_version"] = stats["run_version"]
        band = stats.get("band")
        if (isinstance(band, list) and len(band) == 2 and all(isinstance(b, (int, float)) and not isinstance(b, bool)
                                                              for b in band) and 0.0 <= band[0] < band[1] <= 1.0):
            status["stats"]["band"] = [round(float(band[0]), 4), round(float(band[1]), 4)]
        if isinstance(stats.get("at"), str) and len(stats["at"]) <= 40:
            status["stats"]["at"] = stats["at"]
    now = db.now()
    history = db.loads(device["history_json"]) or []
    if state != device["state"] or version != device["version"]:
        history.append({"at": now, "state": state, "version": version, "reason": status.get("reason"),
                        "failed_version": status.get("failed_version")})
        history = history[-HISTORY:]
    counts = _drift_counts(device, status.get("stats") or {}, now)
    with db.tx() as c:
        c.execute("UPDATE devices SET last_seen=?, version=?, state=?, status_json=?, history_json=? WHERE id=?",
                  (now, version, state, db.dumps(status), db.dumps(history), device["id"]))
        if counts is not None:
            _add_drift(c, device, counts, now)
    target = target_for(device)
    return {"ok": True, "target": target["version"] if target else None}

"""Background jobs with persisted progress, so the user may leave the page and a crash can be resumed."""

from __future__ import annotations

import threading
import traceback
from typing import Callable

from . import db

_registry: dict[str, Callable[[str, dict, "JobContext"], dict]] = {}
_cancel: set[str] = set()


class JobCancelled(Exception):
    pass


class JobContext:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id

    def progress(self, done: int, total: int, step: str, **extra: object) -> None:
        if self.job_id in _cancel:
            raise JobCancelled()
        payload = {"done": done, "total": total, "step": step, **extra}
        db.execute("UPDATE jobs SET progress_json=?, updated_at=? WHERE id=?", db.dumps(payload), db.now(), self.job_id)


def register(kind: str) -> Callable:
    def deco(fn: Callable[[str, dict, JobContext], dict]) -> Callable:
        _registry[kind] = fn
        return fn

    return deco


def to_dict(row) -> dict:
    return {
        "id": row["id"],
        "project_id": row["project_id"],
        "kind": row["kind"],
        "status": row["status"],
        "progress": db.loads(row["progress_json"]) or {},
        "params": db.loads(row["params_json"]) or {},
        "result": db.loads(row["result_json"]),
        "error": row["error"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def active_job(project_id: str, kind: str) -> dict | None:
    row = db.one(
        "SELECT * FROM jobs WHERE project_id=? AND kind=? AND status IN ('queued','running') ORDER BY created_at DESC LIMIT 1",
        project_id, kind,
    )
    return to_dict(row) if row else None


def start(project_id: str, kind: str, params: dict | None = None, job_id: str | None = None) -> dict:
    existing = active_job(project_id, kind)
    if existing:
        return existing
    params = params or {}
    if job_id is None:
        job_id = db.new_id("job")
        db.execute(
            "INSERT INTO jobs(id, project_id, kind, status, params_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?)",
            job_id, project_id, kind, "queued", db.dumps(params), db.now(), db.now(),
        )
    else:
        db.execute("UPDATE jobs SET status='queued', error=NULL, updated_at=? WHERE id=?", db.now(), job_id)
    threading.Thread(target=_run, args=(job_id, project_id, kind, params), daemon=True).start()
    row = db.one("SELECT * FROM jobs WHERE id=?", job_id)
    return to_dict(row)


def cancel(job_id: str) -> None:
    _cancel.add(job_id)


def _run(job_id: str, project_id: str, kind: str, params: dict) -> None:
    db.execute("UPDATE jobs SET status='running', updated_at=? WHERE id=?", db.now(), job_id)
    try:
        result = _registry[kind](project_id, params, JobContext(job_id))
        db.execute(
            "UPDATE jobs SET status='done', result_json=?, updated_at=? WHERE id=?", db.dumps(result), db.now(), job_id
        )
    except JobCancelled:
        db.execute("UPDATE jobs SET status='cancelled', updated_at=? WHERE id=?", db.now(), job_id)
    except Exception as e:  # noqa: BLE001 - every failure must reach the UI as a readable job error
        code = getattr(e, "code", "error")
        traceback.print_exc()
        db.execute(
            "UPDATE jobs SET status='failed', error=?, result_json=?, updated_at=? WHERE id=?",
            str(e), db.dumps({"code": code}), db.now(), job_id,
        )
    finally:
        _cancel.discard(job_id)


def mark_interrupted() -> None:
    """On server start, jobs that were running when the process died become 'interrupted' (resumable)."""
    db.execute("UPDATE jobs SET status='interrupted', updated_at=? WHERE status IN ('queued','running')", db.now())


def resume(job_id: str) -> dict:
    row = db.one("SELECT * FROM jobs WHERE id=?", job_id)
    if not row:
        raise KeyError(job_id)
    if row["status"] not in ("failed", "interrupted", "cancelled"):
        raise ValueError("Only a failed, interrupted or cancelled job can be resumed.")
    return start(row["project_id"], row["kind"], db.loads(row["params_json"]) or {}, job_id=job_id)

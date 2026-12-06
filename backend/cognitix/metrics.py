"""Value metrics computed only from recorded data; anything not measured is returned as None."""

from __future__ import annotations

from . import db


def value_metrics(pid: str) -> dict:
    ob = db.one(
        "SELECT SUM(source='claude') total, SUM(source='claude' AND state='accepted') acc, "
        "SUM(source='claude' AND state='corrected') corr, SUM(source='claude' AND state='rejected') rej, "
        "SUM(source='user') added, SUM(source='detector') det, SUM(source='detector' AND state='accepted') det_acc, "
        "COUNT(DISTINCT CASE WHEN source='detector' THEN frame_id END) det_frames "
        "FROM objects WHERE project_id=?", pid)
    decided = (ob["acc"] or 0) + (ob["corr"] or 0) + (ob["rej"] or 0)
    cost = db.one("SELECT SUM(cost_usd) c FROM usage WHERE project_id=? AND role='labeler'", pid)["c"] or 0.0
    lat = db.one("SELECT AVG(latency_ms) lat FROM usage WHERE project_id=? AND role='labeler' AND latency_ms > 0", pid)
    frames_labeled = db.one("SELECT COUNT(*) n FROM frames WHERE project_id=? AND status!='pending'", pid)["n"]
    pkg = db.one("SELECT meta_json FROM runs WHERE project_id=? AND kind='package' ORDER BY created_at DESC LIMIT 1", pid)
    bench = (db.loads(pkg["meta_json"]) or {}).get("benchmark") if pkg else None
    return {
        "claude_boxes_total": ob["total"] or 0,
        "accepted_without_edit": ob["acc"] or 0,
        "corrected": ob["corr"] or 0,
        "rejected": ob["rej"] or 0,
        "added_by_user": ob["added"] or 0,
        "detector_boxes_total": ob["det"] or 0,
        "detector_accepted": ob["det_acc"] or 0,
        "detector_frames": ob["det_frames"] or 0,
        "acceptance_rate": round((ob["acc"] or 0) / decided, 3) if decided else None,
        "labeling_cost_usd": round(cost, 4),
        "cost_per_frame_usd": round(cost / frames_labeled, 4) if frames_labeled and cost else None,
        "claude_latency_ms_per_frame": round(lat["lat"]) if lat and lat["lat"] else None,
        "local_model_ms_per_frame": bench["mean_ms"] if bench else None,
        "local_fps": bench["fps"] if bench else None,
        "local_cpu": bench["cpu_name"] if bench else None,
        "manual_trial": db.get_setting(f"manual_trial:{pid}", None),
        "review_seconds_per_frame": _review_seconds_per_frame(pid),
    }


def _review_seconds_per_frame(pid: str) -> float | None:
    """Active review time from edit timestamps: gaps under 60 s between consecutive edits, per reviewed frame."""
    times = [r["at"] for r in db.all_rows(
        "SELECT at FROM revisions WHERE project_id=? AND target IN ('object','frame') ORDER BY at", pid)]
    reviewed = db.one("SELECT COUNT(*) n FROM frames WHERE project_id=? AND status='validated'", pid)["n"]
    if len(times) < 2 or not reviewed:
        return None
    active = sum(b - a for a, b in zip(times, times[1:]) if b - a < 60)
    return round(active / reviewed, 1)


def save_manual_trial(pid: str, frames: int, seconds_per_frame: float, mean_iou: float | None, missed: int,
                      extra: int) -> dict:
    db.set_setting(f"manual_trial:{pid}", {"frames": frames, "seconds_per_frame": round(seconds_per_frame, 1),
                                            "mean_iou": None if mean_iou is None else round(mean_iou, 3),
                                            "missed": missed, "extra": extra, "at": db.now()})
    return value_metrics(pid)

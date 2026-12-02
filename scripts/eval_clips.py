"""Run a project's trained model + zone rule on held-out clips and save evidence for a visual check.

Usage (from repo root):
    .venv/Scripts/python scripts/eval_clips.py <project_id> data/external/safety-clips/3_te1.mp4 [...more clips]

For every clip it prints events (time, track), number of tracks, measured CPU latency, and writes to
data/eval/<project_id>/<clip>/: one JPEG per event (with boxes and the zone) and a contact sheet of
every 25th frame, so the result can be checked by eye instead of trusted blindly.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from cognitix.events import ZoneEventMachine  # noqa: E402
from cognitix.ml import runtime  # noqa: E402


def load_project(pid: str) -> tuple[dict, dict, dict]:
    conn = sqlite3.connect(ROOT / "data" / "cognitix.sqlite3")
    row = conn.execute(
        "SELECT meta_json FROM runs WHERE project_id=? AND kind='train' ORDER BY created_at DESC LIMIT 1", (pid,)
    ).fetchone()
    if not row:
        raise SystemExit("no training run for this project")
    zone_json, rule_json = conn.execute("SELECT zone_json, rule_json FROM projects WHERE id=?", (pid,)).fetchone()
    rule = json.loads(rule_json) if rule_json else {"object_class": "forklift", "anchor": "bottom_center",
                                                     "min_outside_frames": 2, "min_inside_frames": 2,
                                                     "min_motion": 0.01, "cooldown_s": 5.0}
    return json.loads(row[0]), json.loads(zone_json) if zone_json else None, rule


def draw(frame: np.ndarray, dets: list[dict], zone: dict) -> np.ndarray:
    h, w = frame.shape[:2]
    out = frame.copy()
    pts = np.array([(int(x * w), int(y * h)) for x, y in zone["points"]], np.int32)
    cv2.polylines(out, [pts], True, (0, 140, 255), 3)
    for d in dets:
        x1, y1, x2, y2 = (int(v * s) for v, s in zip(d["box"], (w, h, w, h)))
        cv2.rectangle(out, (x1, y1), (x2, y2), (80, 220, 80), 3)
        cv2.putText(out, f"{d.get('track_id', '')} {d['conf']:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 220, 80), 2)
    return out


def evaluate(meta: dict, zone: dict, rule: dict, clip: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    detector = runtime.Detector(meta["onnx"], meta["classes"], imgsz=int(meta["imgsz"]))
    tracker = runtime.IouTracker()
    machine = ZoneEventMachine(runtime.zone_from_dict(zone), runtime.rule_from_dict(rule))
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    events, sheet, tracks, lat = [], [], set(), []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = cv2.getTickCount()
        dets = tracker.update(detector.detect(frame))
        lat.append((cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000)
        for d in dets:
            tracks.add(d["track_id"])
            ev = machine.update(d["track_id"], d["cls"], i, i / fps, tuple(d["box"]))
            if ev:
                events.append({"t": round(i / fps, 2), "frame": i, "track_id": d["track_id"]})
                cv2.imwrite(str(out_dir / f"event_{i:05d}.jpg"), draw(frame, dets, zone))
        if i % 25 == 0:
            sheet.append(cv2.resize(draw(frame, dets, zone), (480, 270)))
        i += 1
    cap.release()
    if sheet:
        rows = [np.hstack(sheet[k:k + 4] + [np.zeros_like(sheet[0])] * (4 - len(sheet[k:k + 4])))
                for k in range(0, len(sheet), 4)]
        cv2.imwrite(str(out_dir / "contact_sheet.jpg"), np.vstack(rows))
    lat_sorted = sorted(lat)
    return {"clip": clip.name, "frames": i, "events": events, "tracks": len(tracks),
            "mean_ms": round(float(np.mean(lat)), 1) if lat else None,
            "p95_ms": round(lat_sorted[int(len(lat_sorted) * 0.95) - 1], 1) if lat else None,
            "cpu": runtime.cpu_name()}


def main() -> None:
    args = sys.argv[1:]
    zone_override = None
    if "--zone" in args:  # --zone x1,y1,x2,y2 : evaluate with a rectangle instead of the project zone
        i = args.index("--zone")
        x1, y1, x2, y2 = (float(v) for v in args[i + 1].split(","))
        zone_override = {"name": "eval zone", "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]}
        del args[i:i + 2]
    pid, clips = args[0], [Path(c) for c in args[1:]]
    meta, zone, rule = load_project(pid)
    if zone_override:
        zone = zone_override
    print(f"model: {meta['onnx']}  epochs={meta.get('epochs')}  metrics={meta.get('metrics')}")
    print(f"zone={zone['points']}  rule={rule}")
    for clip in clips:
        r = evaluate(meta, zone, rule, clip, ROOT / "data" / "eval" / pid / clip.stem)
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()

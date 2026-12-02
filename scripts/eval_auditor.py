"""Measure the label auditor: copy a validated project, corrupt N boxes on purpose, run the agent, count hits.

Usage: .venv/Scripts/python scripts/eval_auditor.py <source_project_id> [n_corrupt=5] [seed=7]
A corruption counts as found when the agent filed a finding on that object, or flagged that frame.
Every other finding is a false alarm. Prints the numbers and the run id (open it in the Agents screen).
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from cognitix import agent_audit, db, harness, service  # noqa: E402


def clone(pid: str) -> str:
    src = db.one("SELECT * FROM projects WHERE id=?", pid)
    new = db.new_id("prj")
    cols = [k for k in src.keys() if k not in ("id", "name", "created_at", "updated_at")]
    db.execute(f"INSERT INTO projects(id, name, created_at, updated_at, {', '.join(cols)}) VALUES(?,?,?,?,{','.join('?' * len(cols))})",
               new, f"[auditor test] {src['name']}", db.now(), db.now(), *[src[c] for c in cols])
    for fr in db.all_rows("SELECT * FROM frames WHERE project_id=?", pid):
        fid = db.new_id("frm")
        db.execute("INSERT INTO frames(id, project_id, frame_no, t, path, sha, width, height, status, disputed, dispute_reason, note) "
                   "VALUES(?,?,?,?,?,?,?,?,?,0,NULL,?)", fid, new, fr["frame_no"], fr["t"], fr["path"], fr["sha"],
                   fr["width"], fr["height"], fr["status"], fr["note"])
        for o in db.all_rows("SELECT * FROM objects WHERE frame_id=?", fr["id"]):
            db.execute("INSERT INTO objects(id, project_id, frame_id, cls, box_json, original_box_json, source, state, confidence, "
                       "note, provenance_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       db.new_id("obj"), new, fid, o["cls"], o["box_json"], o["original_box_json"], o["source"], o["state"],
                       o["confidence"], o["note"], o["provenance_json"], o["created_at"], o["updated_at"])
    return new


def corrupt(pid: str, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    objs = db.all_rows("SELECT o.* FROM objects o JOIN frames f ON f.id=o.frame_id WHERE o.project_id=? "
                       "AND o.state IN ('accepted','corrected','added')", pid)
    picked = rng.sample(list(objs), min(n, len(objs)))
    kinds = ["shift", "shrink", "grow", "cut_bottom", "shift"]
    out = []
    for o, kind in zip(picked, kinds):
        x1, y1, x2, y2 = db.loads(o["box_json"])
        w, h = x2 - x1, y2 - y1
        if kind == "shift":
            x1, x2 = x1 + 0.45 * w, x2 + 0.45 * w
        elif kind == "shrink":
            x1, y1, x2, y2 = x1 + 0.25 * w, y1 + 0.25 * h, x2 - 0.25 * w, y2 - 0.25 * h
        elif kind == "grow":
            x1, y1, x2, y2 = x1 - 0.4 * w, y1 - 0.4 * h, x2 + 0.4 * w, y2 + 0.4 * h
        elif kind == "cut_bottom":
            y2 = y1 + 0.55 * h
        box = [min(1, max(0, v)) for v in (x1, y1, x2, y2)]
        # Silent corruption: looks like an accepted label, no history entry.
        db.execute("UPDATE objects SET box_json=? WHERE id=?", db.dumps(box), o["id"])
        out.append({"object_id": o["id"], "frame_id": o["frame_id"], "kind": kind})
    return out


def main() -> None:
    src = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    db.init()
    harness.init_schema()
    agent_audit.init_schema()
    pid = clone(src)
    bad = corrupt(pid, n, seed)
    print("copy:", pid, "corrupted:", json.dumps(bad))
    run = harness.start(pid, "label_auditor", {})
    rid = run["id"]
    print("run:", rid)
    while True:
        row = harness.run_dict(harness._run_row(rid))
        if row["status"] not in ("queued", "running"):
            break
        time.sleep(5)
    print("status:", row["status"], "steps:", row["steps_count"], "cost: $%.3f" % row["cost_usd"], row.get("error") or "")
    findings = agent_audit.list_findings(pid)
    bad_objs = {b["object_id"] for b in bad}
    bad_frames = {b["frame_id"] for b in bad}
    found = {b["object_id"] for b in bad
             if any(f["object_id"] == b["object_id"] or (f["frame_id"] == b["frame_id"] and not f["object_id"]) for f in findings)}
    false_alarms = [f for f in findings if f["object_id"] not in bad_objs and not (f["frame_id"] in bad_frames and not f["object_id"])]
    print(f"found {len(found)}/{len(bad)} corrupted boxes; findings total {len(findings)}; false alarms {len(false_alarms)}")
    for f in findings:
        mark = "HIT " if f["object_id"] in bad_objs or (f["frame_id"] in bad_frames and not f["object_id"]) else "FA  "
        print(mark, f["kind"], f["frame_no"], f["reason"][:140])
    print("result:", json.dumps(row.get("result"), ensure_ascii=False)[:500])


if __name__ == "__main__":
    main()

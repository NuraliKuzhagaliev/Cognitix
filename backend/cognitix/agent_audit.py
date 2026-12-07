"""Label auditor agent: reads the whole annotation set at once (long context), looks at the frames it chooses,
re-checks its own conclusions and files findings. It never edits labels: findings wait for a human in Validate."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import config, db, harness, service

FINDINGS_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_findings (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  project_id TEXT NOT NULL,
  frame_id TEXT NOT NULL,
  object_id TEXT,
  kind TEXT NOT NULL,
  reason TEXT NOT NULL,
  proposed_box_json TEXT,
  status TEXT NOT NULL DEFAULT 'open',
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_findings_project ON agent_findings(project_id);
"""


def init_schema() -> None:
    with db.tx() as c:
        c.executescript(FINDINGS_SCHEMA)


def image_dir(rid: str) -> Path:
    return config.DATA_DIR / "agent_runs" / rid


SYSTEM = """You are the label auditor of Cognitix, a no-code computer-vision platform.
Goal: find annotation mistakes before a detector is trained on them, so a human can fix them first.
You get the task spec and EVERY box of the project up front. Plan which frames deserve a look (suspicious sizes,
aspect ratios, boxes that differ from neighbouring frames, missing objects where neighbours have them, rejected or
corrected Claude proposals, disputed frames), then call view_frames to actually look; boxes are drawn and numbered.
Typical mistakes: box too small/large or shifted, box missing part of the object (e.g. the load of a forklift),
a missed object, a box on something that is not the class, a duplicate box.
Before filing a finding, re-check it: look at the frame again or compare with a neighbouring frame. Only file what
you can defend. For a wrong box, call propose_box_fix with a corrected box; for anything else, flag_frame.
You cannot change labels; a human reviews your findings. Use check_events when the zone rule exists to see whether
label errors would change events. Finish with a short summary of what you checked and found."""


def _frame(pid: str, fid: str):
    row = db.one("SELECT * FROM frames WHERE id=? AND project_id=?", fid, pid)
    if not row:
        raise ValueError(f"unknown frame_id {fid}")
    return row


def _render(pid: str, fr, rid: str) -> tuple[bytes, str, str]:
    img = cv2.imread(fr["path"])
    h, w = img.shape[:2]
    objs = db.all_rows("SELECT * FROM objects WHERE frame_id=? ORDER BY created_at", fr["id"])
    zone = db.loads(db.one("SELECT zone_json FROM projects WHERE id=?", pid)["zone_json"])
    if zone:
        pts = np.array([(int(x * w), int(y * h)) for x, y in zone["points"]], np.int32)
        cv2.polylines(img, [pts], True, (0, 140, 255), max(2, w // 500))
    legend = []
    for i, o in enumerate(objs, start=1):
        x1, y1, x2, y2 = db.loads(o["box_json"])
        color = (80, 80, 255) if o["state"] == "rejected" else (80, 230, 80)
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        cv2.rectangle(img, p1, p2, color, max(2, w // 400))
        cv2.putText(img, str(i), (p1[0] + 4, p1[1] + max(28, h // 25)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.9, w / 1200), color, max(2, w // 500))
        legend.append(f"  #{i} object_id={o['id']} class={o['cls']} state={o['state']} "
                      f"box={[round(v, 3) for v in db.loads(o['box_json'])]}")
    scale = min(1.0, 1024 / max(h, w))
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    jpeg = buf.tobytes()
    d = image_dir(rid)
    d.mkdir(parents=True, exist_ok=True)
    name = f"{fr['frame_no']:06d}_{len(list(d.glob('*.jpg')))}.jpg"
    (d / name).write_bytes(jpeg)
    text = f"frame_id={fr['id']} frame_no={fr['frame_no']} t={fr['t']:.2f}s status={fr['status']}\n" + (
        "\n".join(legend) if legend else "  (no boxes)")
    return jpeg, f"/api/agents/runs/{rid}/images/{name}", text


def _view_frames(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    ids = list(dict.fromkeys(args["frame_ids"]))[:6]
    images, texts = [], []
    for fid in ids:
        jpeg, url, text = _render(ctx.project_id, _frame(ctx.project_id, fid), ctx.run_id)
        images.append((jpeg, url))
        texts.append(text)
    ctx.state["viewed"] = sorted(set(ctx.state.get("viewed", [])) | set(ids))
    return harness.ToolResult(text="Images follow in the same order. Coordinates are normalised 0..1.\n" +
                              "\n".join(texts), images=images)


def _add_finding(ctx: harness.RunContext, fid: str, oid: str | None, kind: str, reason: str, box: list | None) -> str:
    fr = _frame(ctx.project_id, fid)
    if oid and not db.one("SELECT id FROM objects WHERE id=? AND frame_id=?", oid, fid):
        raise ValueError(f"object {oid} is not on frame {fid}")
    finding_id = db.new_id("fnd")
    db.execute(
        "INSERT INTO agent_findings(id, run_id, project_id, frame_id, object_id, kind, reason, proposed_box_json, status, "
        "created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
        finding_id, ctx.run_id, ctx.project_id, fid, oid or None, kind, reason[:500], db.dumps(box) if box else None,
        "open", db.now(),
    )
    # Bring the frame to the top of Validate; labels themselves stay untouched until a human decides.
    prev = fr["dispute_reason"] or ""
    db.execute("UPDATE frames SET disputed=1, dispute_reason=? WHERE id=?",
               (f"Auditor: {reason}" + (f"; {prev}" if prev else ""))[:500], fid)
    return finding_id


def _flag(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    fid = _add_finding(ctx, args["frame_id"], args["object_id"] or None, "flag", args["reason"], None)
    return harness.ToolResult(text=f"Flag {fid} filed for a human to review.")


def _propose(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    obj = db.one("SELECT * FROM objects WHERE id=? AND project_id=?", args["object_id"], ctx.project_id)
    if not obj:
        raise ValueError("unknown object_id")
    box = service._validate_box(args["box"])
    fid = _add_finding(ctx, obj["frame_id"], obj["id"], "box_fix", args["reason"], box)
    return harness.ToolResult(text=f"Box fix {fid} proposed: {[round(v, 3) for v in box]} (human decides).")


def _check_events(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    res = service.recheck_events(ctx.project_id)
    evs = service.list_events(ctx.project_id)
    lines = [f"{e['t']:.2f}s track={e['track_id']} origin={e['origin']} verdict={e['verdict']}" for e in evs]
    return harness.ToolResult(text=f"Recheck on cached tracks: {res}\nEvents:\n" + ("\n".join(lines) or "(none)"))


def _finish(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    n = db.one("SELECT COUNT(*) n FROM agent_findings WHERE run_id=?", ctx.run_id)["n"]
    return harness.ToolResult(text="Done.", finish={"summary": args["summary"], "findings": n,
                                                     "frames_viewed": len(ctx.state.get("viewed", []))})


def _str_schema(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or list(props), "additionalProperties": False}


TOOLS = [
    harness.Tool("view_frames", "Look at up to 6 frames with all boxes drawn and numbered (zone in orange).",
                 _str_schema({"frame_ids": {"type": "array", "items": {"type": "string"}}}), _view_frames),
    harness.Tool("flag_frame", "File a finding for a human: a missed object, a wrong class, a duplicate or another "
                               "problem. object_id may be an empty string when the problem is not a single box.",
                 _str_schema({"frame_id": {"type": "string"}, "object_id": {"type": "string"},
                              "reason": {"type": "string"}}), _flag),
    harness.Tool("propose_box_fix", "Propose a corrected box [x1,y1,x2,y2] (normalised 0..1) for one object. "
                                    "A human accepts or dismisses it.",
                 _str_schema({"object_id": {"type": "string"},
                              "box": {"type": "array", "items": {"type": "number"}},
                              "reason": {"type": "string"}}), _propose),
    harness.Tool("check_events", "Re-run the zone rule on cached tracks and list events (no model training).",
                 _str_schema({}), _check_events),
    harness.Tool("finish", "End the audit with a short summary for the human.",
                 _str_schema({"summary": {"type": "string"}}), _finish),
]


def _annotation_dump(pid: str) -> str:
    p = service.get_project(pid)
    lines = [f"Task: {p['prompt']}", f"Spec objects: {[(o['name'], o['description']) for o in (p['spec'] or {}).get('objects', [])]}",
             f"Zone: {p['zone']}", f"Rule: {p['rule']}", f"Video cut points (s): {p['cuts']}", "",
             "All frames and boxes (normalised x1,y1,x2,y2):"]
    for fr in db.all_rows("SELECT * FROM frames WHERE project_id=? ORDER BY t", pid):
        objs = db.all_rows("SELECT * FROM objects WHERE frame_id=? ORDER BY created_at", fr["id"])
        lines.append(f"frame_id={fr['id']} t={fr['t']:.2f}s status={fr['status']} disputed={bool(fr['disputed'])}"
                     + (f" note={fr['dispute_reason']}" if fr["dispute_reason"] else ""))
        for o in objs:
            box = [round(v, 3) for v in db.loads(o["box_json"])]
            orig = db.loads(o["original_box_json"])
            extra = f" claude_original={[round(v, 3) for v in orig]}" if orig and orig != db.loads(o["box_json"]) else ""
            lines.append(f"   object_id={o['id']} class={o['cls']} state={o['state']} source={o['source']} box={box}{extra}")
    return "\n".join(lines)


@harness.register("label_auditor")
def make(pid: str, params: dict) -> tuple[harness.AgentSpec, str]:
    if service.task_of(service.get_project(pid)["spec"]) == "classification":
        raise ValueError("The auditor checks boxes; a classification project is reviewed frame by frame in Validate.")
    if not db.one("SELECT id FROM objects WHERE project_id=? LIMIT 1", pid):
        raise ValueError("Nothing to audit yet: get Claude proposals in Discover first.")
    spec = harness.AgentSpec(name="label_auditor", system=SYSTEM, tools=TOOLS, effort="high", max_steps=25,
                             budget_usd=25.0, goal="Find label mistakes before training and file them for a human")
    first = _annotation_dump(pid) + "\n\nAudit these labels. Look before you judge; re-check before you file."
    return spec, first


def list_findings(pid: str) -> list[dict]:
    rows = db.all_rows(
        "SELECT f.*, fr.frame_no, fr.t FROM agent_findings f JOIN frames fr ON fr.id=f.frame_id "
        "WHERE f.project_id=? ORDER BY f.created_at", pid)
    return [{"id": r["id"], "run_id": r["run_id"], "frame_id": r["frame_id"], "object_id": r["object_id"],
             "kind": r["kind"], "reason": r["reason"], "proposed_box": db.loads(r["proposed_box_json"]),
             "status": r["status"], "created_at": r["created_at"], "frame_no": r["frame_no"], "t": r["t"],
             "frame_url": f"/api/projects/{pid}/frames/{r['frame_id']}/image"} for r in rows]


def resolve(finding_id: str, action: str) -> dict:
    row = db.one("SELECT * FROM agent_findings WHERE id=?", finding_id)
    if not row:
        raise service.NotFound(finding_id)
    if row["status"] != "open":
        raise service.Invalid("This finding is already resolved.")
    if action == "apply":
        if row["kind"] != "box_fix" or not row["object_id"]:
            raise service.Invalid("Only a proposed box fix can be applied.")
        service.object_action(row["project_id"], row["object_id"], "correct", db.loads(row["proposed_box_json"]))
        status = "applied"
    elif action == "dismiss":
        status = "dismissed"
    else:
        raise service.Invalid("Unknown action.")
    db.execute("UPDATE agent_findings SET status=? WHERE id=?", status, finding_id)
    return next(f for f in list_findings(row["project_id"]) if f["id"] == finding_id)

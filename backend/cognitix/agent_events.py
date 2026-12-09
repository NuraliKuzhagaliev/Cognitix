"""Event investigator agent: explains false positives and misses, tests hypotheses by re-running the zone rule on
cached tracks (what-if, nothing saved), and proposes a zone, rule or labeling change for a human to accept."""

from __future__ import annotations

import json

import cv2
import numpy as np

from . import agent_audit, db, events, harness, service, video

SYSTEM = """You are the event investigator of Cognitix. Events come from: detector/annotation boxes -> tracker ->
zone-entry rule (an object's anchor point moves from outside to inside the zone polygon). The human marked some
events as false positives (with a reason: detection or rule) or marked missed events.
Goal: find the cause of each wrong or missed event and propose the smallest fix: change the zone polygon, change a
rule parameter, or send frames for re-labeling. Look at frames around the event (view_event), form a hypothesis, and
TEST it with whatif_events (re-runs the rule on the cached tracks without saving) before proposing it. A good fix
removes the false positives / recovers the misses without breaking confirmed events. You cannot change anything
yourself: propose_fix files a proposal for the human. Finish with a short explanation."""


def _tracks(pid: str) -> list[events.Track]:
    latest = service.latest_tracks(pid)
    if not latest:
        raise ValueError("No tracks yet: build tracks in Improve first.")
    return [events.Track(id=t["id"], object_class=t["cls"],
                         points=[events.TrackPoint(frame=p["frame"], t=p["t"], box=tuple(p["box"])) for p in t["points"]])
            for t in latest[1]]


def _list_events(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    p = service.get_project(ctx.project_id)
    evs = service.list_events(ctx.project_id)
    lines = [f"event_id={e['id']} t={e['t']:.2f}s frame={e['frame_no']} track={e['track_id']} origin={e['origin']} "
             f"verdict={e['verdict']}" for e in evs]
    notes = [r["action"] for r in db.all_rows(
        "SELECT action FROM revisions WHERE project_id=? AND target='event' ORDER BY id", ctx.project_id)]
    return harness.ToolResult(text=f"Zone: {p['zone']}\nRule: {p['rule']}\nCuts: {p['cuts']}\nEvents:\n" +
                              ("\n".join(lines) or "(none)") + f"\nHuman verdict log: {notes}")


def _view_event(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    src, info = service._video_info(ctx.project_id)
    p = service.get_project(ctx.project_id)
    t = float(args["t"])
    offsets = [-2.0, -0.5, 0.0, 1.0]
    images, notes = [], []
    tracks = service.latest_tracks(ctx.project_id)
    for off in offsets:
        no = max(0, min(int(info["frame_count"]) - 1, int(round((t + off) * info["fps"]))))
        frame = video.read_frame(src, no)
        h, w = frame.shape[:2]
        if p["zone"]:
            pts = np.array([(int(x * w), int(y * h)) for x, y in p["zone"]["points"]], np.int32)
            cv2.polylines(frame, [pts], True, (0, 140, 255), 4)
        for tr in (tracks[1] if tracks else []):
            near = [pt for pt in tr["points"] if abs(pt["frame"] - no) <= max(2, int(info["fps"] / 4))]
            if near:
                x1, y1, x2, y2 = near[0]["box"]
                cv2.rectangle(frame, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (80, 230, 80), 4)
                cv2.circle(frame, (int((x1 + x2) / 2 * w), int(y2 * h)), 10, (80, 230, 80), -1)
                cv2.putText(frame, tr["id"], (int(x1 * w) + 6, int(y1 * h) + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                            (80, 230, 80), 3)
        small = cv2.resize(frame, (960, int(960 * h / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
        d = agent_audit.image_dir(ctx.run_id)
        d.mkdir(parents=True, exist_ok=True)
        name = f"ev_{no:06d}_{len(list(d.glob('*.jpg')))}.jpg"
        (d / name).write_bytes(buf.tobytes())
        images.append((buf.tobytes(), f"/api/agents/runs/{ctx.run_id}/images/{name}"))
        notes.append(f"t={no / info['fps']:.2f}s (offset {off:+.1f}s)")
    return harness.ToolResult(text="Frames (zone orange, tracked boxes green with anchor dot): " + "; ".join(notes),
                              images=images)


def _whatif(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    p = service.get_project(ctx.project_id)
    overrides = json.loads(args["rule_overrides_json"] or "{}")
    rules = [dict(r) for r in p["rules"]]
    idx = next((i for i, r in enumerate(rules) if r["type"] == "zone_entry"), None)
    if idx is not None:  # the overrides tune the zone-entry rule; the project's other rules run unchanged
        rules[idx].update({k: v for k, v in overrides.items() if k in rules[idx] and k not in ("id", "type")})
    zone_pts = args["zone_points"] or (p["zone"] or {}).get("points")
    zone = events.Zone(points=tuple(tuple(pt) for pt in zone_pts)) if zone_pts else None
    try:
        found = events.detect_rule_events(_tracks(ctx.project_id), zone,
                                          [r for r in rules if zone or not events.needs_zone(r)])
    except ValueError as exc:
        return harness.ToolResult(text=f"What-if rejected: {exc}")
    marked = service.list_events(ctx.project_id)
    fp = [e["t"] for e in marked if e["verdict"] == "false_positive"]
    ok = [e["t"] for e in marked if e["verdict"] == "confirmed"]
    missed = [e["t"] for e in marked if e["origin"] == "user_missed"]
    ts = [ev.t for ev in found]

    def near(t: float) -> bool:
        return any(abs(t - x) < 1.5 for x in ts)

    return harness.ToolResult(text=(
        f"What-if (nothing saved): {len(found)} events at {[round(x, 2) for x in ts]}\n"
        f"false positives still firing: {[x for x in fp if near(x)]} of {fp}\n"
        f"confirmed events kept: {[x for x in ok if near(x)]} of {ok}\n"
        f"missed events now found: {[x for x in missed if near(x)]} of {missed}"))


def _propose(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    evs = service.list_events(ctx.project_id)
    frames = db.all_rows("SELECT id, t FROM frames WHERE project_id=? ORDER BY t", ctx.project_id)
    t = float(args["t"])
    fr = min(frames, key=lambda f: abs(f["t"] - t)) if frames else None
    if not fr:
        raise ValueError("project has no frames")
    reason = f"[{args['kind']}] {args['explanation']} | proposal: {args['proposal']}"
    fid = agent_audit._add_finding(ctx, fr["id"], None, "flag", reason, None)
    return harness.ToolResult(text=f"Proposal {fid} filed for the human ({len(evs)} events currently).")


def _finish(args: dict, ctx: harness.RunContext) -> harness.ToolResult:
    return harness.ToolResult(text="Done.", finish={"summary": args["summary"]})


def _schema(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


TOOLS = [
    harness.Tool("list_events", "Current zone, rule, cut points, events and the human's verdicts.", _schema({}),
                 _list_events),
    harness.Tool("view_event", "Look at 4 frames around time t (s): -2 s, -0.5 s, 0, +1 s with zone and tracks drawn.",
                 _schema({"t": {"type": "number"}}), _view_event),
    harness.Tool("whatif_events", "Re-run the rule on cached tracks with an optional new zone polygon (empty list = "
                                  "keep) and rule overrides as a JSON object string, e.g. '{\"min_inside_frames\": 4}' "
                                  "('{}' = keep). Nothing is saved.",
                 _schema({"zone_points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                          "rule_overrides_json": {"type": "string"}}), _whatif),
    harness.Tool("propose_fix", "File a proposal for the human (kind: zone | rule | relabel), tied to time t.",
                 _schema({"kind": {"type": "string", "enum": ["zone", "rule", "relabel"]}, "t": {"type": "number"},
                          "explanation": {"type": "string"}, "proposal": {"type": "string"}}), _propose),
    harness.Tool("finish", "End with a short explanation for the human.", _schema({"summary": {"type": "string"}}),
                 _finish),
]


@harness.register("event_investigator")
def make(pid: str, params: dict) -> tuple[harness.AgentSpec, str]:
    if not service.latest_tracks(pid):
        raise ValueError("No tracks yet: build tracks and events in Improve first.")
    spec = harness.AgentSpec(name="event_investigator", system=SYSTEM, tools=TOOLS, effort="high", max_steps=20,
                             budget_usd=25.0, goal="Explain wrong and missed events; test fixes on cached tracks")
    return spec, "Investigate this project's events and the human's verdicts. Start with list_events."

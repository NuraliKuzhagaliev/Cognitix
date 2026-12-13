"""MEVA baseline: what the pipeline reports on 8 real fixed cameras (48 five-minute clips, 4 h), with both trackers.

    python scripts/bench_events.py detect --set meva --model data/bench/models/yolo11n-coco.onnx \\
        --out data/bench/dets/meva-yolo11n-coco
    python scripts/bench_meva.py sample --dets data/bench/dets/meva-yolo11n-coco   # events + review pictures
    (review: benchmarks/meva_review.json, one verdict per sampled event)
    python scripts/bench_meva.py report --dets data/bench/dets/meva-yolo11n-coco

MEVA boxes exist only for actors of annotated activities while the activity lasts, so a reference made by running
the rules on them would call every passer-by a false alarm. Instead:
- events per camera-hour of each rule are counted exactly, for the motion tracker (the default) and the IoU tracker;
  intervals resample whole cameras (events are far from evenly spread over them);
- whether an event lies on an annotated actor is counted (then a real object was there, not that the event is right);
- false alarms are estimated from a random sample of events whose pictures were reviewed (benchmarks/meva_review.json
  says who reviewed them): per rule, events per hour x the reviewed share of false ones; the interval draws cameras
  (bootstrap) and the false share (Jeffreys beta) together. "unclear" verdicts are read both ways (left out; false);
- review pictures get neutral, shuffled names, so the picture does not tell which set or tracker it came from;
- the trackers are compared on the events only one of them reports (reviewed samples of both sides);
- misses are counted only where the annotation is complete: an annotated actor staying in the zone through a long
  activity (talking, texting) must get a "person in the zone 20 s" event on a track that covers them, within
  min_inside_s + tol_s of the stay's start; counted per actor and per activity (the actors of one talk are not
  independent), with the delay of each find.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_events as E  # noqa: E402
from cognitix import event_bench as B  # noqa: E402
from cognitix.events import RuleEvent, anchor_point  # noqa: E402
from cognitix.ml.runtime import zone_from_dict  # noqa: E402

OUT = ROOT / "data" / "bench" / "reports" / "meva"
REVIEW = ROOT / "benchmarks" / "meva_review.json"
TRACKERS = ("motion", "iou")
SEED = 0
N_BOOT = 4000
VERDICTS = ("true", "false", "unclear")
MIN_INSIDE_S = float(E.load_config("meva")["long_stay"]["min_inside_s"])
PER_RULE = 10  # reviewed events of each rule, default tracker
PER_SIDE = 15  # reviewed events reported by only one tracker, each side
ON_ACTOR_IOU = 0.3
STRIP = {"enter": (-2.0, -1.0, 0.0, 1.0), "car": (-2.0, -1.0, 0.0, 1.0), "dwell": (-20.0, -10.0, 0.0),
         "crowd": (-3.0, 0.0)}


def event_id(tracker: str, clip: str, e: RuleEvent) -> str:
    return f"{tracker}|{clip}|{e.rule_id}|{e.frame}|{e.track_id}"


def run(dets_dir: Path) -> dict[str, Any]:
    """Events of both trackers on every clip, with the tracked boxes (trace) for pictures and recall."""
    cfg = E.load_config("meva")
    zone = zone_from_dict(cfg["zone"])
    out: dict[str, Any] = {"cfg": cfg, "zone": zone, "clips": []}
    for clip, video in E.meva_clips():
        path = dets_dir / E._cache_name(clip)
        if not path.is_file():
            raise FileNotFoundError(f"no detections for {clip.name}: run detect first")
        dets = E.load_detections(path)
        row: dict[str, Any] = {"clip": clip, "video": video, "events": {}, "trace": {}}
        for tracker in TRACKERS:
            trace: dict[int, list[B.Obj]] = {}
            row["events"][tracker] = B.pipeline_events(clip, dets, zone, cfg["rules"], min_h=cfg["min_h"],
                                                       conf=cfg["conf"], tracker=tracker, trace=trace)
            row["trace"][tracker] = trace
        out["clips"].append(row)
    return out


def on_actor(e: RuleEvent, clip: B.Clip, rules: dict[str, dict[str, Any]]) -> bool:
    """A real object was there: the event's box overlaps an annotated actor of its class, or (count rules) the
    annotation alone has enough objects in that frame."""
    rule = rules[e.rule_id]
    gt = clip.gt.get(e.frame, [])
    if rule["type"] == "count":
        return sum(1 for o in gt if o.object_class == rule["object_class"]) >= rule["min_count"]
    box = e.detail.get("box")
    return box is not None and any(o.object_class == rule["object_class"] and B.iou(box, o.box) >= ON_ACTOR_IOU
                                   for o in gt)


def long_stays(clip: B.Clip, zone: Any, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Annotated actors of a long activity whose anchor stayed in the zone at least min_inside_s without a break
    (on the sampled frames): each should get a dwell event."""
    want = set(cfg["long_stay"]["activities"])
    dwell = next(r for r in cfg["rules"] if r["type"] == "dwell")
    anchor = dwell.get("anchor", "bottom")
    out = []
    for act in E.meva_activities(clip.name):
        if act["name"] not in want:
            continue
        for actor in act["actors"]:
            run_start, best = None, (0.0, None, None)
            for f in clip.frames:
                if not act["start"] <= f <= act["end"]:
                    continue
                box = next((o.box for o in clip.gt.get(f, []) if o.track_id == actor), None)
                inside = box is not None and zone.contains(anchor_point(box, anchor))
                if inside:
                    run_start = f if run_start is None else run_start
                    length = (f - run_start) / clip.fps
                    if length > best[0]:
                        best = (length, run_start, f)
                else:
                    run_start = None
            if best[0] >= cfg["long_stay"]["min_inside_s"]:
                out.append({"activity": act["name"], "actor": actor, "start": best[1], "end": best[2],
                            "seconds": round(best[0], 1), "act": (act["name"], act["start"], act["end"])})
    return out


def stay_found(stay: dict[str, Any], clip: B.Clip, events: list[RuleEvent], trace: dict[int, list[B.Obj]],
               tol_s: float, min_inside_s: float = MIN_INSIDE_S) -> bool:
    return stay_delay(stay, clip, events, trace, tol_s, min_inside_s) is not None


def stay_delay(stay: dict[str, Any], clip: B.Clip, events: list[RuleEvent], trace: dict[int, list[B.Obj]],
               tol_s: float, min_inside_s: float = MIN_INSIDE_S) -> float | None:
    """Seconds from the stay's start to the first dwell event on a pipeline track that covered the actor during the
    stay, if it came in time: not before the stay began, at most min_inside_s + tol_s after. None: not found."""
    tracks = set()
    for f in clip.frames:
        if stay["start"] <= f <= stay["end"]:
            box = next((o.box for o in clip.gt.get(f, []) if o.track_id == stay["actor"]), None)
            if box is not None:
                tracks |= {o.track_id for o in trace.get(f, []) if o.object_class == "person"
                           and B.iou(box, o.box) >= ON_ACTOR_IOU}
    start_t = clip.t(stay["start"])
    delays = [e.t - start_t for e in events
              if e.rule_id == "dwell" and e.track_id in tracks and 0.0 <= e.t - start_t <= min_inside_s + tol_s]
    return round(min(delays), 1) if delays else None


def _boot_rates(per_cam: dict[str, dict[str, Any]], rids: list[str], rng: np.random.Generator,
                n: int = N_BOOT) -> dict[str, np.ndarray]:
    """Events per hour of each rule over n draws: whole cameras resampled (with replacement), then the count's own
    Poisson uncertainty on top (Jeffreys: gamma(count + 0.5)), which the resample alone misses when counts are small."""
    cams = sorted(per_cam)
    secs = np.array([per_cam[c]["seconds"] for c in cams])
    ev = {r: np.array([per_cam[c]["events"].get(r, 0) for c in cams]) for r in rids}
    pick = rng.integers(0, len(cams), size=(n, len(cams)))
    hours = secs[pick].sum(axis=1) / 3600
    return {r: rng.gamma(ev[r][pick].sum(axis=1) + 0.5) / hours for r in rids}


def _ci(xs: np.ndarray) -> list[float]:
    return [round(float(np.percentile(xs, 2.5)), 1), round(float(np.percentile(xs, 97.5)), 1)]


def counts(data: dict[str, Any]) -> dict[str, Any]:
    cfg = data["cfg"]
    rules = {r["id"]: r for r in cfg["rules"]}
    hours = sum(r["clip"].seconds for r in data["clips"]) / 3600
    out: dict[str, Any] = {"hours": round(hours, 3), "clips": len(data["clips"]),
                           "cameras": len({r["clip"].camera for r in data["clips"]}), "trackers": {}}
    stays = [(row, s) for row in data["clips"] for s in long_stays(row["clip"], data["zone"], cfg)]
    rng = np.random.default_rng(SEED)
    for tracker in TRACKERS:
        per_cam: dict[str, dict[str, Any]] = {}
        for row in data["clips"]:
            cam = per_cam.setdefault(row["clip"].camera, {"seconds": 0.0, "events": {}})
            cam["seconds"] += row["clip"].seconds
            for e in row["events"][tracker]:
                cam["events"][e.rule_id] = cam["events"].get(e.rule_id, 0) + 1
        boot = _boot_rates(per_cam, list(rules), rng)
        per_rule = {}
        for rid in rules:
            evs = [(row["clip"], e) for row in data["clips"] for e in row["events"][tracker] if e.rule_id == rid]
            lo, hi = B.poisson_ci(len(evs))
            per_rule[rid] = {"events": len(evs), "per_hour": round(len(evs) / hours, 1),
                             "per_hour_ci95_cameras": _ci(boot[rid]),
                             "per_hour_ci95_poisson": [round(lo / hours, 1), round(hi / hours, 1)],
                             "on_annotated_actor": sum(on_actor(e, c, rules) for c, e in evs),
                             "by_camera": {c: v["events"].get(rid, 0) for c, v in sorted(per_cam.items())}}
        delays = [stay_delay(s, row["clip"], row["events"][tracker], row["trace"][tracker], cfg["tol_s"],
                             cfg["long_stay"]["min_inside_s"]) for row, s in stays]
        acts: dict[tuple, bool] = {}
        for (row, s), d in zip(stays, delays):
            key = (row["clip"].name, *s["act"])
            acts[key] = acts.get(key, False) or d is not None
        found = sum(d is not None for d in delays)
        lo, hi = B.wilson_ci(len(acts) - sum(acts.values()), len(acts)) if acts else (None, None)
        out["trackers"][tracker] = {
            "rules": per_rule, "per_camera": per_cam,
            "events_per_hour": round(sum(v["events"] for v in per_rule.values()) / hours, 1),
            "long_stays": {"actors": len(stays), "actors_found": found,
                           "activities": len(acts), "activities_found": sum(acts.values()),
                           "activities_missed_share_ci95": [None if lo is None else round(lo, 3),
                                                            None if hi is None else round(hi, 3)],
                           "cameras": sorted({row["clip"].camera for row, _ in stays}),
                           "delays_s": sorted(d for d in delays if d is not None),
                           "within_s": cfg["long_stay"]["min_inside_s"] + cfg["tol_s"]}}
    only = {"motion": 0, "iou": 0}
    for row in data["clips"]:
        m = B.match_events(row["events"]["motion"], row["events"]["iou"], tol_s=cfg["tol_s"], radius=cfg["radius"])
        only["motion"] += len(m.missed)
        only["iou"] += len(m.false_alarms)
    out["only_one_tracker"] = only
    return out


def diff_events(data: dict[str, Any]) -> dict[str, list[tuple[Any, RuleEvent]]]:
    cfg = data["cfg"]
    out: dict[str, list[tuple[Any, RuleEvent]]] = {"motion": [], "iou": []}
    for row in data["clips"]:
        m = B.match_events(row["events"]["motion"], row["events"]["iou"], tol_s=cfg["tol_s"], radius=cfg["radius"])
        out["motion"] += [(row, e) for e in m.missed]
        out["iou"] += [(row, e) for e in m.false_alarms]
    return out


def sample(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The events to review: PER_RULE of each rule from the default tracker, PER_SIDE reported by only one tracker
    on each side. Fixed seed: the same sample every run."""
    rng = random.Random(SEED)
    picked: list[dict[str, Any]] = []
    for rid in (r["id"] for r in data["cfg"]["rules"]):
        pool = [(row, e) for row in data["clips"] for e in row["events"]["motion"] if e.rule_id == rid]
        for row, e in rng.sample(pool, min(PER_RULE, len(pool))):
            picked.append({"set": "baseline", "tracker": "motion", "row": row, "event": e})
    for side, pool in diff_events(data).items():
        for row, e in rng.sample(pool, min(PER_SIDE, len(pool))):
            picked.append({"set": f"only_{side}", "tracker": side, "row": row, "event": e})
    for p in picked:
        p["id"] = event_id(p["tracker"], p["row"]["clip"].name, p["event"])
    order = list(range(len(picked)))
    random.Random(SEED + 1).shuffle(order)  # picture names: shuffled numbers that say nothing about set or tracker
    for name, k in enumerate(order):
        picked[k]["picture"] = f"{name:03d}.jpg"
    return picked


def read_frame(video: Path, frame: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame))
        ok, img = cap.read()
        return img if ok else None
    finally:
        cap.release()


def strip(p: dict[str, Any], zone_pts: list[list[float]]) -> np.ndarray:
    """Pictures of the event: the zone (yellow), the event's track (red; count rules: every tracked person)."""
    row, e = p["row"], p["event"]
    clip: B.Clip = row["clip"]
    trace = row["trace"][p["tracker"]]
    panels = []
    for dt in STRIP[e.rule_id]:
        f = min(clip.frames, key=lambda x: abs(x - (e.frame + dt * clip.fps)))
        img = read_frame(row["video"], f)
        if img is None:
            continue
        h, w = img.shape[:2]
        pts = np.int32([[x * w, y * h] for x, y in zone_pts])
        cv2.polylines(img, [pts], True, (0, 220, 255), 3)
        for o in trace.get(f, []):
            mine = (o.track_id == e.track_id) if e.rule_id != "crowd" else o.object_class == "person"
            if mine:
                x1, y1, x2, y2 = (int(v) for v in (o.box[0] * w, o.box[1] * h, o.box[2] * w, o.box[3] * h))
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 4)
        cv2.putText(img, f"{dt:+.0f} s", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
        panels.append(cv2.resize(img, (640, round(640 * h / w)), interpolation=cv2.INTER_AREA))
    return np.hstack(panels) if panels else np.zeros((10, 10, 3), np.uint8)


def cmd_sample(dets: Path) -> None:
    data = run(dets)
    OUT.mkdir(parents=True, exist_ok=True)
    rep = counts(data)
    (OUT / "counts.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    pics = OUT / "review"
    pics.mkdir(exist_ok=True)
    listing = []
    for old in pics.glob("*.jpg"):
        old.unlink()
    for p in sample(data):
        e = p["event"]
        name = p["picture"]
        cv2.imwrite(str(pics / name), strip(p, data["cfg"]["zone"]["points"]), [cv2.IMWRITE_JPEG_QUALITY, 80])
        listing.append({"id": p["id"], "set": p["set"], "rule": e.rule_id, "picture": name,
                        "clip": p["row"]["clip"].name, "t": round(e.t, 1),
                        "on_annotated_actor": on_actor(e, p["row"]["clip"], {r["id"]: r for r in data["cfg"]["rules"]})})
    (OUT / "sample.json").write_text(json.dumps(listing, indent=1), encoding="utf-8")
    print(f"{len(listing)} pictures in {pics}")


def share(verdicts: list[str], unclear_false: bool = False) -> dict[str, Any]:
    bad = sorted({v for v in verdicts if v not in VERDICTS})
    if bad:
        raise ValueError(f"unknown verdicts {bad}: use one of {VERDICTS}")
    if unclear_false:
        verdicts = ["false" if v == "unclear" else v for v in verdicts]
    judged = [v for v in verdicts if v in ("true", "false")]
    k = sum(v == "false" for v in judged)
    lo, hi = B.wilson_ci(k, len(judged)) if judged else (None, None)
    return {"reviewed": len(verdicts), "judged": len(judged), "false": k, "unclear": len(verdicts) - len(judged),
            "false_share": round(k / len(judged), 3) if judged else None,
            "false_share_ci95": [None if lo is None else round(lo, 3), None if hi is None else round(hi, 3)]}


def false_alarms(rep: dict[str, Any], listing: list[dict[str, Any]], verdict: dict[str, str],
                 unclear_false: bool) -> dict[str, Any]:
    """Per rule and in total: events per hour x false share. The interval draws whole cameras (when counts.json
    has them, else Poisson counts) and the false share (Jeffreys beta) together."""
    rng = np.random.default_rng(SEED)
    motion = rep["trackers"]["motion"]
    base = motion["rules"]
    rids = list(base)
    if "per_camera" in motion:
        boot = _boot_rates(motion["per_camera"], rids, rng)
    else:
        boot = {r: rng.gamma(base[r]["events"] + 0.5, size=N_BOOT) / rep["hours"] for r in rids}
    est: dict[str, Any] = {}
    total = 0.0
    total_draws = np.zeros(N_BOOT)
    for rid in rids:
        sh = share([verdict[s["id"]] for s in listing if s["set"] == "baseline" and s["rule"] == rid], unclear_false)
        rate = base[rid]["events"] / rep["hours"]
        if sh["false_share"] is None:  # no events, so nothing reviewed: no false alarms of this rule
            est[rid] = {**sh, "events_per_hour": base[rid]["per_hour"], "false_alarms_per_hour": None,
                        "false_alarms_per_hour_ci95": None}
            continue
        k, n = sh["false"], sh["judged"]
        draws = boot[rid] * rng.beta(k + 0.5, n - k + 0.5, N_BOOT)
        total += rate * k / n
        total_draws += draws
        est[rid] = {**sh, "events_per_hour": base[rid]["per_hour"], "false_alarms_per_hour": round(rate * k / n, 1),
                    "false_alarms_per_hour_ci95": _ci(draws)}
    return {"rules": est, "false_alarms_per_hour": round(total, 1), "false_alarms_per_hour_ci95": _ci(total_draws)}


def cmd_report(dets: Path) -> None:
    rep = json.loads((OUT / "counts.json").read_text(encoding="utf-8"))
    listing = json.loads((OUT / "sample.json").read_text(encoding="utf-8"))
    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    verdict = {k: v["verdict"] for k, v in review["verdicts"].items()}
    missing = [s["id"] for s in listing if s["id"] not in verdict]
    if missing:
        raise SystemExit(f"{len(missing)} sampled events have no verdict in {REVIEW}")
    main = false_alarms(rep, listing, verdict, unclear_false=False)
    worst = false_alarms(rep, listing, verdict, unclear_false=True)
    sides = {side: share([verdict[s["id"]] for s in listing if s["set"] == f"only_{side}"]) for side in TRACKERS}
    out = {"reviewer": review.get("reviewer"), "counts": rep, "baseline_motion": main["rules"],
           "false_alarms_per_hour_motion": main["false_alarms_per_hour"],
           "false_alarms_per_hour_motion_ci95": main["false_alarms_per_hour_ci95"],
           "unclear_as_false": {"baseline_motion": worst["rules"],
                                "false_alarms_per_hour_motion": worst["false_alarms_per_hour"],
                                "false_alarms_per_hour_motion_ci95": worst["false_alarms_per_hour_ci95"]},
           "only_one_tracker": {side: {"events": rep["only_one_tracker"][side], **sides[side],
                                       "false_estimate": None if sides[side]["false_share"] is None else
                                       round(rep["only_one_tracker"][side] * sides[side]["false_share"])}
                                for side in TRACKERS}}
    (OUT / "report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sample", "report"])
    ap.add_argument("--dets", type=Path, required=True)
    a = ap.parse_args()
    cmd_sample(a.dets) if a.cmd == "sample" else cmd_report(a.dets)


if __name__ == "__main__":
    main()

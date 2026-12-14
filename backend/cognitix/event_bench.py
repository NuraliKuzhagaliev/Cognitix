"""Event benchmark: how many false alarms and missed events the deployed pipeline gives on cameras it never saw.

The reference events come from a dataset's own per-frame boxes and track ids, run through the same rules
(`events.RuleSet`) at the same sampled frames as the pipeline. The pipeline is what a camera runs: the detector's boxes
-> the tracker (`runtime.MotionTracker`, as in `stream.RulesMonitor`; `IouTracker` for comparison) -> the rules, with
the rule state of lost tracks dropped. A pipeline event that has no reference event of the same rule close in time
(and place) is a false alarm; a reference event with no pipeline event is a miss.

Pure computation: loading frames and running the detector live in `scripts/bench_events.py`.
"""

from __future__ import annotations

import math
import random
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Iterable

from .events import Box, Obj, RuleEvent, RuleSet, Zone, anchor_point
from .ml.runtime import TRACKERS

# --------------------------------------------------------------------------------------------------------------------
# Clips: a stretch of one camera with reference boxes on every sampled frame
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Clip:
    name: str  # unique, e.g. "MVI_40771" or "MVI_39811#2" (second annotated stretch) or "Warehouse_020/Camera_0003"
    camera: str  # the camera it was filmed by: clips of one camera are resampled together in the bootstrap
    fps: float  # of the source video
    step: int  # every step-th source frame is used
    frames: list[int]  # the sampled source frame numbers, ascending, `step` apart
    gt: dict[int, list[Obj]]  # reference objects per sampled frame (normalised boxes); frames without objects absent
    ignore: list[Box] = field(default_factory=list)  # areas the dataset left unannotated (normalised)

    @property
    def seconds(self) -> float:
        return len(self.frames) * self.step / self.fps

    def t(self, frame: int) -> float:
        return (frame - self.frames[0]) / self.fps


def _safe_xml(text: str) -> ET.Element:
    if "<!DOCTYPE" in text or "<!ENTITY" in text:  # downloaded file: no entity expansion tricks
        raise ValueError("XML with a DOCTYPE or entities is not accepted")
    return ET.fromstring(text)


def detrac_clips(xml_text: str, *, fps: float = 25.0, step: int = 5, size: tuple[int, int] = (960, 540),
                 min_seconds: float = 2.0) -> list[Clip]:
    """The clip of one UA-DETRAC sequence, from its first to its last annotated frame (empty if shorter than
    min_seconds). Frames the XML leaves out inside that range are empty road: checked on all 26 such gaps (a single
    vehicle with a different id on each side, an empty road on the frames looked at). Frames after the last annotated
    one are not used. All vehicle types are one class, "vehicle"."""
    root = _safe_xml(xml_text)
    seq = root.get("name") or "seq"
    w, h = size
    ignore = [_norm_ltwh(b, w, h) for b in root.iterfind("ignored_region/box")]
    boxes: dict[int, list[Obj]] = {}
    for fr in root.iterfind("frame"):
        num = int(fr.get("num", "0"))
        objs = boxes.setdefault(num, [])
        for tg in fr.iterfind("target_list/target"):
            b = tg.find("box")
            if b is not None:
                objs.append(Obj(f"{seq}:{tg.get('id')}", "vehicle", _norm_ltwh(b, w, h)))
    if not boxes:
        return []
    frames = list(range(min(boxes), max(boxes) + 1, step))
    if len(frames) * step / fps < min_seconds:
        return []
    return [Clip(seq, detrac_site(seq), fps, step, frames, {f: boxes[f] for f in frames if boxes.get(f)}, ignore)]


# Sequences filmed at one place under different four-digit prefixes: background correlation ~0.81, same place by eye.
_SAME_PLACE = {"MVI_3981": "MVI_3980", "MVI_3982": "MVI_3980", "MVI_4075": "MVI_4073", "MVI_3951": "MVI_3950"}


def detrac_site(seq: str) -> str:
    """The place a UA-DETRAC sequence was filmed: sequences of one site and session share the first four digits
    (MVI_40771 ... MVI_40775), plus the known prefixes of one place. One camera for the bootstrap."""
    m = re.match(r"(MVI_\d{4})", seq)
    site = m.group(1) if m else seq
    return _SAME_PLACE.get(site, site)


def _norm_ltwh(el: ET.Element, w: int, h: int) -> Box:
    x, y = float(el.get("left", 0)), float(el.get("top", 0))
    bw, bh = float(el.get("width", 0)), float(el.get("height", 0))
    return (_clip01(x / w), _clip01(y / h), _clip01((x + bw) / w), _clip01((y + bh) / h))


def _clip01(v: float) -> float:
    return min(1.0, max(0.0, v))


NVIDIA_CLASSES = {"Person": "person", "Forklift": "forklift", "PalletTruck": "pallet_truck"}


def nvidia_camera_boxes(gt: dict[str, list[dict[str, Any]]], camera: str, size: tuple[int, int] = (1920, 1080)
                        ) -> dict[int, list[tuple[str, str, Box]]]:
    """(track id, class, normalised box) per frame for one camera of an NVIDIA PhysicalAI-SmartSpaces scene; the box
    is the visible part of the object. Unknown object types are skipped."""
    w, h = size
    out: dict[int, list[tuple[str, str, Box]]] = {}
    for key, objs in gt.items():
        frame = int(key)
        for o in objs:
            cls = NVIDIA_CLASSES.get(o.get("object type", ""))
            bb = (o.get("2d bounding box visible") or {}).get(camera)
            if cls is None or not bb:
                continue
            x1, y1, x2, y2 = (float(v) for v in bb)
            if x2 <= x1 or y2 <= y1:
                continue
            out.setdefault(frame, []).append(
                (f"{cls}:{o.get('object id')}", cls, (_clip01(x1 / w), _clip01(y1 / h), _clip01(x2 / w), _clip01(y2 / h))))
    return out


def nvidia_clip(name: str, boxes: dict[int, list[tuple[str, str, Box]]], n_frames: int, *, fps: float = 30.0,
                step: int = 6) -> Clip:
    frames = list(range(0, n_frames, step))
    gt = {f: [Obj(t, c, b) for t, c, b in boxes[f]] for f in frames if boxes.get(f)}
    return Clip(name, name, fps, step, frames, gt)


# --------------------------------------------------------------------------------------------------------------------
# What counts: the same size and ignored-area filter on both sides
# --------------------------------------------------------------------------------------------------------------------


def keep_box(box: Box | list[float], ignore: list[Box], min_h: float) -> bool:
    """Boxes smaller than min_h (share of the frame height) or centred in an area the dataset did not annotate are
    left out on both sides, the reference and the pipeline: the dataset does not say what is there."""
    x1, y1, x2, y2 = box
    if y2 - y1 < min_h:
        return False
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return not any(a <= cx <= c and b <= cy <= d for a, b, c, d in ignore)


# --------------------------------------------------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------------------------------------------------


MAX_AGE = 15  # samples a lost track is kept: the trackers' default, used for the reference too


class _Recent:
    """Ids the rules saw within the last max_age samples. An object the rules have not seen for longer is forgotten on
    both sides: the dataset keeps ids through long occlusions (no camera can tell that a person invisible for 18 s
    stayed in the zone meanwhile), and the tracker may keep a track whose box the rules skip (too small)."""

    def __init__(self, max_age: int) -> None:
        self.max_age, self.seen = max_age, {}  # type: dict[str, int]

    def update(self, k: int, ids: Iterable[str]) -> set[str]:
        for tid in ids:
            self.seen[tid] = k
        self.seen = {tid: s for tid, s in self.seen.items() if k - s <= self.max_age}
        return set(self.seen)


def reference_events(clip: Clip, zone: Zone | None, rules: list[dict], *, min_h: float, max_age: int = MAX_AGE
                     ) -> list[RuleEvent]:
    """The rules over the dataset's own tracks at the sampled frames (empty frames included); an object unseen for
    more than max_age samples is forgotten, as the pipeline forgets a lost track."""
    rs = RuleSet(zone, rules)
    recent = _Recent(max_age)
    events: list[RuleEvent] = []
    for k, f in enumerate(clip.frames):
        objs = sorted((o for o in clip.gt.get(f, []) if keep_box(o.box, clip.ignore, min_h)), key=lambda o: o.track_id)
        events.extend(rs.step(f, clip.t(f), objs))
        rs.forget_except(recent.update(k, (o.track_id for o in objs)))
    return events


def pipeline_events(clip: Clip, detections: dict[int, list[dict[str, Any]]], zone: Zone | None, rules: list[dict], *,
                    min_h: float, conf: float = 0.25, iou_threshold: float = 0.3, max_age: int = MAX_AGE,
                    tracker: str = "motion", trace: dict[int, list[Obj]] | None = None) -> list[RuleEvent]:
    """What a camera reports: detections (conf) -> IoU tracker -> rules, the rule state of tracks the tracker dropped
    is forgotten, as `stream.RulesMonitor` does. The tracker sees every box, as on a camera; only the rules skip the
    boxes the reference leaves out (too small, in an unannotated area), so both sides judge the same objects, and a
    track the rules have not seen for max_age samples is forgotten like on the reference side."""
    trk = TRACKERS[tracker](iou_threshold=iou_threshold, max_age=max_age)
    rs = RuleSet(zone, rules)
    recent = _Recent(max_age)
    events: list[RuleEvent] = []
    for k, f in enumerate(clip.frames):
        tracked = trk.update([d for d in detections.get(f, []) if float(d["conf"]) >= conf])
        if trace is not None:  # every tracked box, for telling the causes of errors apart
            trace[f] = [Obj(d["track_id"], d["cls"], tuple(float(v) for v in d["box"]))  # type: ignore[misc]
                        for d in tracked]
        objs = [Obj(d["track_id"], d["cls"], tuple(float(v) for v in d["box"]))  # type: ignore[misc]
                for d in tracked if keep_box(d["box"], clip.ignore, min_h)]
        events.extend(rs.step(f, clip.t(f), objs))
        rs.forget_except(trk.live_ids() & recent.update(k, (o.track_id for o in objs)))
    return events


def oracle_detections(clip: Clip) -> dict[int, list[dict[str, Any]]]:
    """The reference boxes as if a perfect detector had found them (ids dropped): what the tracker and rules alone
    add to the errors."""
    return {f: [{"cls": o.object_class, "conf": 1.0, "box": list(o.box)} for o in objs] for f, objs in clip.gt.items()}


# --------------------------------------------------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Matched:
    pairs: list[tuple[RuleEvent, RuleEvent]]  # (reference, pipeline)
    false_alarms: list[RuleEvent]
    missed: list[RuleEvent]


def _compatible(ref: RuleEvent, got: RuleEvent, tol_s: float, radius: float) -> float | None:
    """The time gap when the pipeline event can stand for the reference event, else None."""
    if ref.rule_id != got.rule_id:
        return None
    dt = abs(ref.t - got.t)
    if dt > tol_s:
        return None
    if ref.detail.get("direction") != got.detail.get("direction"):
        return None
    if ref.anchor is not None and got.anchor is not None and math.dist(ref.anchor, got.anchor) > radius:
        return None
    return dt


def match_events(reference: list[RuleEvent], pipeline: list[RuleEvent], *, tol_s: float = 2.0, radius: float = 0.1
                 ) -> Matched:
    """One-to-one and as many pairs as possible: closest in time first, then augmenting paths where a greedy choice
    left a pair out. Same rule; within tol_s seconds; anchors (where the event happened) within radius of each other
    when both have one (a count event has none); a line crossing also in the same direction."""
    adj: list[list[int]] = []
    cands = []
    for i, ref in enumerate(reference):
        row = []
        for j, got in enumerate(pipeline):
            dt = _compatible(ref, got, tol_s, radius)
            if dt is not None:
                row.append((dt, j))
                cands.append((dt, i, j))
        adj.append([j for _, j in sorted(row)])
    cands.sort()
    ref_of: dict[int, int] = {}  # pipeline index -> reference index
    pipe_of: dict[int, int] = {}
    for _, i, j in cands:
        if i not in pipe_of and j not in ref_of:
            pipe_of[i], ref_of[j] = j, i

    def augment(start: int) -> None:
        """Depth-first search for an augmenting path from an unmatched reference event, with an explicit stack (a
        long chain of close events must not hit the recursion limit)."""
        seen: set[int] = set()
        stack = [(start, iter(adj[start]))]
        path: list[tuple[int, int]] = []  # (reference, pipeline) edges taken so far
        while stack:
            i, it = stack[-1]
            j = next((j for j in it if j not in seen), None)
            if j is None:
                stack.pop()
                if path:
                    path.pop()
                continue
            seen.add(j)
            path.append((i, j))
            if j not in ref_of:
                for pi, pj in path:  # flip the path: every reference on it takes its next pipeline event
                    ref_of[pj], pipe_of[pi] = pi, pj
                return
            stack.append((ref_of[j], iter(adj[ref_of[j]])))

    for i in range(len(reference)):
        if i not in pipe_of and adj[i]:
            augment(i)
    pairs = [(reference[i], pipeline[j]) for i, j in sorted(pipe_of.items())]
    return Matched(pairs, [e for j, e in enumerate(pipeline) if j not in ref_of],
                   [e for i, e in enumerate(reference) if i not in pipe_of])


# --------------------------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------------------------


def _poisson_cdf(k: int, lam: float) -> float:
    """P(X <= k) for X ~ Poisson(lam), summed in log space."""
    if lam <= 0:
        return 1.0
    total, log_lam = 0.0, math.log(lam)
    for i in range(k + 1):
        total += math.exp(i * log_lam - lam - math.lgamma(i + 1))
    return min(1.0, total)


def _bisect(f, lo: float, hi: float, iters: int = 200) -> float:
    for _ in range(iters):
        mid = (lo + hi) / 2
        if f(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def poisson_ci(k: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Garwood) interval for a Poisson count k."""
    if k < 0:
        raise ValueError("k must be >= 0")
    hi_bound = k + 20 * math.sqrt(k + 1) + 20
    lower = 0.0 if k == 0 else _bisect(lambda lam: 1 - _poisson_cdf(k - 1, lam) >= alpha / 2, 0.0, hi_bound)
    upper = _bisect(lambda lam: _poisson_cdf(k, lam) <= alpha / 2, 0.0, hi_bound)
    return lower, upper


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


@dataclass
class ClipResult:
    clip: str
    camera: str
    seconds: float
    reference: int  # reference events
    pipeline: int  # pipeline events
    matched: int
    false_alarms: int
    missed: int


def summarize(results: list[ClipResult], *, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Totals with 95% intervals: false alarms per camera-hour (exact Poisson, and a bootstrap over cameras, which
    also covers cameras differing from each other) and the share of missed events (Wilson, and the same bootstrap)."""
    hours = sum(r.seconds for r in results) / 3600
    ref = sum(r.reference for r in results)
    fa = sum(r.false_alarms for r in results)
    miss = sum(r.missed for r in results)
    out: dict[str, Any] = {
        "clips": len(results), "cameras": len({r.camera for r in results}), "hours": round(hours, 3),
        "reference": ref, "pipeline": sum(r.pipeline for r in results), "matched": sum(r.matched for r in results),
        "false_alarms": fa, "missed": miss,
    }
    if hours > 0:
        lo, hi = poisson_ci(fa)
        out["fa_per_hour"] = fa / hours
        out["fa_per_hour_ci_poisson"] = (lo / hours, hi / hours)
    if ref > 0:
        out["miss_rate"] = miss / ref
        out["miss_rate_ci_wilson"] = wilson_ci(miss, ref)
    pipe = out["pipeline"]
    if pipe > 0:
        out["precision"] = out["matched"] / pipe
    cams: dict[str, list[ClipResult]] = {}
    for r in results:
        cams.setdefault(r.camera, []).append(r)
    groups = list(cams.values())
    if len(groups) >= 2 and n_boot > 0:
        rng = random.Random(seed)
        fa_rates, miss_rates = [], []
        for _ in range(n_boot):
            pick = [r for _ in groups for r in rng.choice(groups)]
            h = sum(r.seconds for r in pick) / 3600
            if h > 0:
                fa_rates.append(sum(r.false_alarms for r in pick) / h)
            n = sum(r.reference for r in pick)
            if n > 0:
                miss_rates.append(sum(r.missed for r in pick) / n)
        if fa_rates and hours > 0:
            out["fa_per_hour_ci_boot"] = _percentiles(fa_rates)
        if miss_rates and ref > 0:
            out["miss_rate_ci_boot"] = _percentiles(miss_rates)
    return out


def _percentiles(xs: list[float], lo: float = 0.025, hi: float = 0.975) -> tuple[float, float]:
    s = sorted(xs)
    return s[int(lo * (len(s) - 1))], s[int(math.ceil(hi * (len(s) - 1)))]


def clip_result(clip: Clip, matched: Matched, rule_id: str | None = None) -> ClipResult:
    """Counts of one clip, for all rules or one rule."""
    def keep(e: RuleEvent) -> bool:
        return rule_id is None or e.rule_id == rule_id
    pairs = [p for p in matched.pairs if keep(p[0])]
    fa = [e for e in matched.false_alarms if keep(e)]
    miss = [e for e in matched.missed if keep(e)]
    return ClipResult(clip.name, clip.camera, clip.seconds, len(pairs) + len(miss), len(pairs) + len(fa), len(pairs),
                      len(fa), len(miss))



# --------------------------------------------------------------------------------------------------------------------
# Causes: why an event was false or missed
# --------------------------------------------------------------------------------------------------------------------

# detector: the box was not there (a false or misplaced box; a real object not found, or found in fewer than half of
#           the samples before the event)
# id_switch: the object was found, but the tracker gave it (or the other object of a pair) a new id, so a rule fired
#           again or its timer restarted
# duplicate: one event more than the reference has at that place and time: the same object under two tracks at
#           once, or one of several close objects (a crowd) whose events the matching could pair either way
# rule: the objects were found under the same ids, and the rule still decided otherwise than on the reference tracks
#       (a box a little off at a zone edge or line, a timer a sample apart); against a human reference it would be a
#       rule error proper
# unjudged: on an object the reference does not judge (smaller than min_h, in an unannotated area): the runtime has
#       no such filter, the benchmark's reference does
CAUSES = ("detector", "id_switch", "duplicate", "rule", "unjudged")
MISS_CAUSES = ("detector", "id_switch", "rule")
MATCH_IOU = 0.5


def iou(a: Box | list[float], b: Box | list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _best(box: Box | list[float] | None, cls: str | None, objs: Iterable[Obj]) -> Obj | None:
    """The object of class cls (any class when None) overlapping box most, at IoU >= MATCH_IOU."""
    if box is None:
        return None
    best, best_iou = None, MATCH_IOU
    for o in objs:
        if cls is None or o.object_class == cls:
            v = iou(box, o.box)
            if v >= best_iou:
                best, best_iou = o, v
    return best


def _gt(clip: Clip, frame: int, track: str | None) -> Obj | None:
    return next((o for o in clip.gt.get(frame, []) if o.track_id == track), None)


def _assign(clip: Clip, frame: int, trace: dict[int, list[Obj]]) -> dict[str, str]:
    """Reference track -> pipeline track at a frame, one to one, best overlap first (IoU >= MATCH_IOU, same class):
    one pipeline box cannot stand for two reference objects."""
    pairs = sorted(((iou(g.box, o.box), g.track_id, o.track_id) for g in clip.gt.get(frame, [])
                    for o in trace.get(frame, []) if g.object_class == o.object_class), reverse=True)
    out: dict[str, str] = {}
    taken: set[str] = set()
    for v, gid, pid in pairs:
        if v < MATCH_IOU:
            break
        if gid not in out and pid not in taken:
            out[gid] = pid
            taken.add(pid)
    return out


def _count_cause(e: RuleEvent, clip: Clip, trace: dict[int, list[Obj]], min_h: float, zone: Zone | None) -> str:
    """A count event has no object: the detector is to blame when the boxes of that class in the rule's area (the zone
    or the frame, as the count rule takes them) differ in number."""
    in_zone = e.detail.get("area", "zone") == "zone" and zone is not None

    def n(objs: Iterable[Obj]) -> int:
        return sum(1 for o in objs if o.object_class == e.object_class and keep_box(o.box, clip.ignore, min_h)
                   and (not in_zone or zone.contains(anchor_point(o.box, "bottom_center"))))  # type: ignore[union-attr]
    return "detector" if n(clip.gt.get(e.frame, [])) != n(trace.get(e.frame, [])) else "rule"


def _lookback(clip: Clip, frame: int, seconds: float) -> list[int]:
    return [f for f in clip.frames if frame - seconds * clip.fps <= f <= frame]


def _span(rule: dict[str, Any], tol_s: float) -> float:
    """How far back an event's cause can lie: the rule's own wait (dwell time, confirmation) plus the match window."""
    return tol_s + float(rule.get("min_seconds", rule.get("confirm_s", 0.0)) or 0.0)


def _pipeline_ids(clip: Clip, frame: int, gt_track: str | None, trace: dict[int, list[Obj]]) -> set[str]:
    """The pipeline tracks overlapping a reference object at a frame (two when the object got two boxes)."""
    g = _gt(clip, frame, gt_track)
    if g is None:
        return set()
    return {o.track_id for o in trace.get(frame, []) if o.object_class == g.object_class
            and iou(g.box, o.box) >= MATCH_IOU}


def _ids_changed(ref: RuleEvent, e: RuleEvent, clip: Clip, trace: dict[int, list[Obj]]) -> bool:
    """Whether the pipeline followed the reference event's objects under other ids than the ones in e."""
    if e.track_id not in _pipeline_ids(clip, ref.frame, ref.track_id, trace):
        return True
    other = ref.detail.get("other_track")
    return other is not None and e.detail.get("other_track") not in _pipeline_ids(clip, ref.frame, other, trace)


def _young(track: str | None, frame: int, seconds: float, clip: Clip, trace: dict[int, list[Obj]]) -> bool:
    """Whether a pipeline track first appeared within `seconds` before frame: a fresh id, whose rule state is new."""
    if track is None:
        return False
    first = next((f for f in sorted(trace) if any(o.track_id == track for o in trace[f])), None)
    return first is not None and first >= frame - seconds * clip.fps


def _same_tracks(a: RuleEvent, b: RuleEvent) -> bool:
    return a.track_id == b.track_id and a.detail.get("other_track") == b.detail.get("other_track")


def cause_of_false_alarm(e: RuleEvent, clip: Clip, matched: Matched, reference: list[RuleEvent],
                         trace: dict[int, list[Obj]], *, tol_s: float, radius: float, min_h: float,
                         rules: dict[str, dict] | None = None, zone: Zone | None = None) -> str:
    if e.track_id is None:
        return _count_cause(e, clip, trace, min_h, zone)
    box = e.detail.get("box")
    if box is None:
        return "rule"
    if not keep_box(box, clip.ignore, min_h):
        return "unjudged"
    g = _best(box, e.object_class, clip.gt.get(e.frame, []))
    if g is None:
        return "detector"
    g_other = None
    if "other_box" in e.detail:
        g_other = _best(e.detail["other_box"], e.detail.get("other_class"), clip.gt.get(e.frame, []))
        if g_other is None:
            return "detector"
    span = _span((rules or {}).get(e.rule_id, {}), tol_s)
    got_of = {id(r): got for r, got in matched.pairs}
    # the same objects' event of this rule in the reference, latest first
    same = [r for r in reference if r.rule_id == e.rule_id and r.track_id == g.track_id and r.t <= e.t + tol_s
            and (g_other is None or r.detail.get("other_track") == g_other.track_id)]
    for ref in sorted(same, key=lambda r: -r.t):
        fresh = _young(e.track_id, e.frame, span, clip, trace) or _young(
            e.detail.get("other_track"), e.frame, span, clip, trace)
        if fresh and _ids_changed(ref, e, clip, trace):
            return "id_switch"  # a new id on an object that already had this event: the rule fired again
        got = got_of.get(id(ref))
        if got is not None and abs(ref.t - e.t) <= tol_s:
            return "rule" if _same_tracks(got, e) else "duplicate"
        break
    if any(_compatible(ref, e, tol_s, radius) is not None and not _same_tracks(got, e) for ref, got in matched.pairs):
        return "duplicate"  # a real event close by (another object) was already reported
    return "rule"


def cause_of_miss(m: RuleEvent, clip: Clip, pipeline: list[RuleEvent], trace: dict[int, list[Obj]],
                  rules: dict[str, dict], *, tol_s: float, min_h: float, zone: Zone | None = None) -> str:
    if m.track_id is None:
        return _count_cause(m, clip, trace, min_h, zone)
    span = _span(rules.get(m.rule_id, {}), tol_s)
    subjects = [m.track_id] + ([m.detail["other_track"]] if m.detail.get("other_track") is not None else [])
    frames = _lookback(clip, m.frame, span)
    assigned = {f: _assign(clip, f, trace) for f in {*frames, m.frame}}
    ids_of: list[set[str]] = []
    for track in subjects:
        ids, found, seen = set(), 0, 0
        for f in frames:
            g = _gt(clip, f, track)
            if g is None or not keep_box(g.box, clip.ignore, min_h):
                continue  # the reference does not judge the object here either
            seen += 1
            if track in assigned[f]:
                found += 1
                ids.add(assigned[f][track])
        if track not in assigned[m.frame] or found * 2 < seen:
            return "detector"
        ids_of.append(ids)
    for e in pipeline:  # the same tracks fired near this time: too far in time or place to count, the rule's timing
        if e.rule_id == m.rule_id and abs(e.t - m.t) <= span and e.track_id in ids_of[0] and (
                len(ids_of) == 1 or e.detail.get("other_track") in ids_of[1]):
            return "rule"
    return "id_switch" if any(len(ids) > 1 for ids in ids_of) else "rule"


def attribute(clip: Clip, matched: Matched, reference: list[RuleEvent], pipeline: list[RuleEvent],
              trace: dict[int, list[Obj]], rules: list[dict], *, tol_s: float, radius: float, min_h: float,
              zone: Zone | None = None) -> list[dict[str, Any]]:
    """One entry per false alarm and per miss, with its likely cause (CAUSES). Heuristic, on IoU >= 0.5 between the
    pipeline's tracked boxes and the reference boxes: it tells where to look, not a verdict."""
    by_id = {r["id"]: r for r in rules}
    out = []
    for e in matched.false_alarms:
        out.append({"kind": "false_alarm", "event": e, "cause": cause_of_false_alarm(
            e, clip, matched, reference, trace, tol_s=tol_s, radius=radius, min_h=min_h, rules=by_id, zone=zone)})
    for m in matched.missed:
        out.append({"kind": "missed", "event": m, "cause": cause_of_miss(
            m, clip, pipeline, trace, by_id, tol_s=tol_s, min_h=min_h, zone=zone)})
    return out


def cause_counts(entries: Iterable[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """{"false_alarm": {cause: n}, "missed": {cause: n}} with every possible cause present, zeros included."""
    out = {"false_alarm": {c: 0 for c in CAUSES}, "missed": {c: 0 for c in MISS_CAUSES}}
    for x in entries:
        out[x["kind"]][x["cause"]] += 1
    return out


def uncovered(matched: Matched, rules: list[dict], *, tol_s: float, radius: float) -> dict[str, int]:
    """Errors of whole situations, not of reminders: a miss with no event of its rule on the pipeline side within the
    rule's cooldown (at least tol_s) and radius, and a false alarm with no reference event so close. A rule that
    repeats while a situation lasts (once per pair per cooldown) is counted per reminder above; a reminder a few
    seconds off is a false alarm and a miss there, while here the situation was reported."""
    from .events import parse_rule

    window = {r["id"]: max(tol_s, float(parse_rule(r).get("cooldown_s") or 0.0)) for r in rules}  # with defaults
    ref = [r for r, _ in matched.pairs] + matched.missed
    got = [g for _, g in matched.pairs] + matched.false_alarms

    def near(e: RuleEvent, side: list[RuleEvent]) -> bool:
        w = window.get(e.rule_id, tol_s)
        return any(o.rule_id == e.rule_id and abs(o.t - e.t) <= w and (
            e.anchor is None or o.anchor is None or math.dist(e.anchor, o.anchor) <= radius) for o in side)

    return {"missed_uncovered": sum(not near(e, got) for e in matched.missed),
            "false_alarms_uncovered": sum(not near(e, ref) for e in matched.false_alarms)}


# --------------------------------------------------------------------------------------------------------------------
# Box level: how many reference objects the detector finds, by size, and what its boxes hit
# --------------------------------------------------------------------------------------------------------------------

SIZE_BINS = (("small", 0.0, 0.05), ("medium", 0.05, 0.15), ("large", 0.15, 1.01))  # box height / frame height


def size_bin(box: Box | list[float]) -> str:
    h = box[3] - box[1]
    return next(name for name, lo, hi in SIZE_BINS if lo <= h < hi)


def box_report(frames: Iterable[tuple[list[Obj], list[dict[str, Any]]]], classes: list[str], *, conf: float,
               min_h: float = 0.0, iou_thr: float = 0.5) -> dict[str, Any]:
    """Box recall and what the boxes hit, per class of `classes`, from (reference objects, detections) per frame.

    A reference object is found when a box of its class at or above `conf` overlaps it by IoU >= iou_thr (one box per
    object, surest first). Boxes of other classes the detector knows (e.g. robots) are left out. A box that finds
    nothing is counted as a duplicate (on an object of its class already found), on another reference class (a pallet
    truck taken for a forklift) or on nothing. Objects and
    boxes lower than `min_h` of the frame are left out on both sides, as in the event reference."""
    objects = {c: {name: 0 for name, _, _ in SIZE_BINS} for c in classes}
    found = {c: {name: 0 for name, _, _ in SIZE_BINS} for c in classes}
    hits = {c: {"boxes": 0, "right": 0, "duplicate": 0, "other_class": 0, "nothing": 0} for c in classes}
    for ref, dets in frames:
        gt = [o for o in ref if o.object_class in objects and o.box[3] - o.box[1] >= min_h]
        boxes = sorted((d for d in dets if d["cls"] in hits and d["conf"] >= conf
                        and d["box"][3] - d["box"][1] >= min_h), key=lambda d: -d["conf"])
        taken: set[int] = set()
        for d in boxes:
            h = hits[d["cls"]]
            h["boxes"] += 1
            best, best_iou = None, iou_thr
            for i, o in enumerate(gt):
                if i not in taken and o.object_class == d["cls"] and (v := iou(d["box"], o.box)) >= best_iou:
                    best, best_iou = i, v
            if best is not None:
                taken.add(best)
                h["right"] += 1
            elif any(o.object_class == d["cls"] and iou(d["box"], o.box) >= iou_thr for o in gt):
                h["duplicate"] += 1
            elif any(iou(d["box"], o.box) >= iou_thr for o in gt):
                h["other_class"] += 1
            else:
                h["nothing"] += 1
        for i, o in enumerate(gt):
            b = size_bin(o.box)
            objects[o.object_class][b] += 1
            found[o.object_class][b] += i in taken
    out: dict[str, Any] = {}
    for c in classes:
        n, f = sum(objects[c].values()), sum(found[c].values())
        h = hits[c]
        out[c] = {"objects": n, "recall": round(f / n, 3) if n else None,
                  "by_size": {b: {"objects": objects[c][b],
                                  "recall": round(found[c][b] / objects[c][b], 3) if objects[c][b] else None}
                              for b in objects[c]},
                  "boxes": h["boxes"], "precision": round(h["right"] / h["boxes"], 3) if h["boxes"] else None,
                  "duplicate_boxes": h["duplicate"], "boxes_on_other_class": h["other_class"],
                  "boxes_on_nothing": h["nothing"]}
    return out

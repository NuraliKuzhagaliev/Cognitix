"""Event rules: zone entry, dwell time, line crossing, object count, a missing object, proximity of classes.

Pure Python, no third-party imports: the same module runs on the server
(re-checking events on cached tracks) and inside the edge runtime package.

Object recognition (detector + tracker) is kept separate from the event rule:
this module only sees tracks of boxes and decides when a track *enters* a zone.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Iterable, Literal

Point = tuple[float, float]
Box = tuple[float, float, float, float]  # x1, y1, x2, y2, normalised 0..1


@dataclass(frozen=True)
class Zone:
    """Polygon in normalised image coordinates (0..1)."""

    points: tuple[Point, ...]
    name: str = "zone"

    def contains(self, p: Point) -> bool:
        return point_in_polygon(p, self.points)


@dataclass(frozen=True)
class EventRule:
    """When does a track count as having *entered* the zone.

    - anchor: which point of the box decides "inside" (bottom_center = wheels on floor).
    - min_outside_frames: the track must be confirmed outside first; an object that
      is already parked inside when first seen never fires.
    - min_inside_frames: frames inside before the entry is confirmed (debounce).
    - min_motion: minimal anchor displacement (normalised) over the frames around
      the crossing; a parked object whose box jitters on the boundary does not fire.
    - cooldown_s: after an entry, the same track cannot fire again for this long. The same applies to a
      *different* track id entering within `dedupe_radius` of a recent entry: when a tracker loses an object and
      re-acquires it under a new id, it is still the same entry.
    """

    object_class: str = "forklift"
    anchor: Literal["bottom_center", "center"] = "bottom_center"
    min_outside_frames: int = 2
    min_inside_frames: int = 2
    min_motion: float = 0.01
    cooldown_s: float = 5.0
    dedupe_radius: float = 0.08


@dataclass
class ZoneEvent:
    track_id: str
    object_class: str
    frame: int
    t: float
    anchor: Point
    type: str = "zone_entry"

    def to_dict(self) -> dict:
        return asdict(self)


def point_in_polygon(p: Point, poly: Iterable[Point]) -> bool:
    pts = list(poly)
    if len(pts) < 3:
        return False
    x, y = p
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def anchor_point(box: Box, anchor: str) -> Point:
    x1, y1, x2, y2 = box
    if anchor == "center":
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    return ((x1 + x2) / 2, y2)


@dataclass
class _TrackState:
    confirmed: bool | None = None  # True = inside, False = outside, None = unknown
    run_value: bool | None = None
    run_len: int = 0
    history: list[tuple[int, float, Point]] = field(default_factory=list)
    last_event_t: float | None = None


class ZoneEventMachine:
    """Incremental per-track state machine; feed observations in time order."""

    def __init__(self, zone: Zone, rule: EventRule) -> None:
        self.zone = zone
        self.rule = rule
        self._states: dict[str, _TrackState] = {}
        self._recent: list[tuple[float, Point]] = []

    def update(self, track_id: str, object_class: str, frame: int, t: float, box: Box) -> ZoneEvent | None:
        if object_class != self.rule.object_class:
            return None
        st = self._states.setdefault(track_id, _TrackState())
        p = anchor_point(box, self.rule.anchor)
        st.history.append((frame, t, p))
        if len(st.history) > 64:
            st.history = st.history[-64:]
        inside = self.zone.contains(p)

        if inside == st.run_value:
            st.run_len += 1
        else:
            st.run_value = inside
            st.run_len = 1

        needed = self.rule.min_inside_frames if inside else self.rule.min_outside_frames
        if st.run_len < needed or st.confirmed == inside:
            return None

        previous = st.confirmed
        st.confirmed = inside
        if not (previous is False and inside):
            return None
        if st.last_event_t is not None and t - st.last_event_t < self.rule.cooldown_s:
            return None
        if self._motion(st) < self.rule.min_motion or self._duplicate(t, p):
            return None
        st.last_event_t = t
        self._recent.append((t, p))
        return ZoneEvent(track_id=track_id, object_class=object_class, frame=frame, t=t, anchor=p)

    def forget_except(self, live: set[str]) -> None:
        """Drop the state of tracks the tracker no longer follows: on an endless stream it would otherwise grow with
        every object that ever passed. A dropped track that comes back starts over, like a new track."""
        for track_id in [k for k in self._states if k not in live]:
            del self._states[track_id]

    def _duplicate(self, t: float, p: Point) -> bool:
        self._recent = [(rt, rp) for rt, rp in self._recent if t - rt < self.rule.cooldown_s]
        r = self.rule.dedupe_radius
        return any((p[0] - rp[0]) ** 2 + (p[1] - rp[1]) ** 2 < r * r for _, rp in self._recent)

    def _motion(self, st: _TrackState) -> float:
        window = self.rule.min_inside_frames + self.rule.min_outside_frames + 2
        pts = [h[2] for h in st.history[-window:]]
        if len(pts) < 2:
            return 0.0
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        return ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5


@dataclass
class TrackPoint:
    frame: int
    t: float
    box: Box


@dataclass
class Track:
    id: str
    object_class: str
    points: list[TrackPoint]


def detect_events(tracks: Iterable[Track], zone: Zone, rule: EventRule) -> list[ZoneEvent]:
    """Offline evaluation on complete tracks (used to re-check a new zone without retraining)."""
    machine = ZoneEventMachine(zone, rule)
    observations = [
        (pt.t, pt.frame, tr.id, tr.object_class, pt.box) for tr in tracks for pt in tr.points
    ]
    observations.sort(key=lambda o: (o[0], o[2]))
    events: list[ZoneEvent] = []
    for t, frame, tid, cls, box in observations:
        ev = machine.update(tid, cls, frame, t, box)
        if ev:
            events.append(ev)
    return events


# =====================================================================================================================
# Rule set: several rules of different kinds over the same tracked objects.
#
# Every rule sees, frame by frame, all tracked objects of that frame (track id, class, normalised box) and returns
# events. The new kinds wait in seconds, not frames, so they behave the same on the server (tracks sampled at
# ~6 FPS) and on a camera (any --max-fps); zone_entry keeps its original frame counts, which are counts of processed
# samples: at a detection package's 5 samples a second "2 frames" are 0.4 s on any video. Kinds:
#   zone_entry  an object of a class moves from outside the zone to inside (the original rule, above)
#   dwell       an object stays inside the zone for at least min_seconds (once per visit)
#   line_cross  an object's anchor crosses a drawn line; direction both / forward / backward
#   count       at least min_count objects of a class are in the zone (or the frame) for confirm_s
#   missing     an object of a class has no object of required_class on it (a person without a helmet)
#   proximity   an object of a class is within max_distance of an object of other_class (person near forklift)
# Distances are in normalised image units (share of the frame width / height), not metres.
# =====================================================================================================================

RULE_TYPES = ("zone_entry", "dwell", "line_cross", "count", "missing", "proximity")
MAX_RULES = 20


@dataclass
class Obj:
    track_id: str
    object_class: str
    box: Box


@dataclass
class RuleEvent:
    rule_id: str
    type: str
    track_id: str | None
    object_class: str
    frame: int
    t: float
    anchor: Point | None
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _num(d: dict, key: str, default: float, lo: float, hi: float, *, integer: bool = False) -> float:
    v = d.get(key, default)
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and (isinstance(v, int) or math.isfinite(v)) and lo <= v <= hi
    if ok and integer and not float(v).is_integer():
        ok = False
    if not ok:
        raise ValueError(f"{key} must be a {'whole ' if integer else ''}number from {lo:g} to {hi:g}")
    return int(v) if integer else float(v)


def _choice(d: dict, key: str, default: str, options: tuple[str, ...]) -> str:
    v = d.get(key, default)
    if v not in options:
        raise ValueError(f"{key} must be one of: {', '.join(options)}")
    return str(v)


def _cls(d: dict, key: str) -> str:
    v = d.get(key)
    if not isinstance(v, str) or not v.strip() or len(v) > 60:
        raise ValueError(f"{key} is required (a class name)")
    return v.strip()


_ALLOWED = {
    "zone_entry": {"anchor", "min_outside_frames", "min_inside_frames", "min_motion", "cooldown_s", "dedupe_radius"},
    "dwell": {"anchor", "min_seconds"},
    "line_cross": {"anchor", "line", "direction", "cooldown_s", "band", "skip_cut"},
    "count": {"min_count", "area", "confirm_s"},
    "missing": {"required_class", "part", "area", "anchor", "confirm_s", "cooldown_s"},
    "proximity": {"other_class", "max_distance", "area", "anchor", "confirm_s", "cooldown_s", "dedupe_radius",
                  "other_min_speed"},
}
_COMMON = {"id", "type", "name", "object_class"}


def parse_rule(d: dict, index: int = 0) -> dict:
    """A rule dict checked and filled with defaults; raises ValueError with a plain message. A dict without "type"
    is the original zone-entry rule."""
    if not isinstance(d, dict):
        raise ValueError("a rule must be an object")
    kind = d.get("type", "zone_entry")
    if kind not in RULE_TYPES:
        raise ValueError(f"type must be one of: {', '.join(RULE_TYPES)}")
    unknown = set(d) - _COMMON - _ALLOWED[kind]
    if unknown:
        raise ValueError(f"unknown setting(s) for {kind}: {sorted(unknown)}")
    rid = d.get("id", f"r{index + 1}")
    if not isinstance(rid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", rid):
        raise ValueError("id: 1 to 20 latin letters, digits, _ or -")
    name = d.get("name", "")
    if name is None:
        name = ""
    if not isinstance(name, str) or len(name) > 80:
        raise ValueError("name: text up to 80 characters")
    out: dict = {"id": rid, "type": kind, "name": name.strip(), "object_class": _cls(d, "object_class")}
    anchors = ("bottom_center", "center")
    if kind == "zone_entry":
        out.update(anchor=_choice(d, "anchor", "bottom_center", anchors),
                   min_outside_frames=_num(d, "min_outside_frames", 2, 1, 30, integer=True),
                   min_inside_frames=_num(d, "min_inside_frames", 2, 1, 30, integer=True),
                   min_motion=_num(d, "min_motion", 0.01, 0, 0.5), cooldown_s=_num(d, "cooldown_s", 5.0, 0, 600),
                   dedupe_radius=_num(d, "dedupe_radius", 0.08, 0, 0.5))
    elif kind == "dwell":
        out.update(anchor=_choice(d, "anchor", "bottom_center", anchors),
                   min_seconds=_num(d, "min_seconds", 30.0, 1, 86400))
    elif kind == "line_cross":
        line = d.get("line")
        ok = (isinstance(line, list) and len(line) == 2 and all(
            isinstance(p, (list, tuple)) and len(p) == 2 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 for v in p) for p in line))
        if not ok:
            raise ValueError("line must be two points [[x1, y1], [x2, y2]] inside 0..1")
        (x1, y1), (x2, y2) = line
        if ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 < 0.02:
            raise ValueError("the line is too short: draw it across the passage")
        skip_cut = d.get("skip_cut", False)
        if not isinstance(skip_cut, bool):
            raise ValueError("skip_cut must be true or false")
        out.update(anchor=_choice(d, "anchor", "bottom_center", anchors),
                   line=[[float(x1), float(y1)], [float(x2), float(y2)]],
                   direction=_choice(d, "direction", "both", ("both", "forward", "backward")),
                   cooldown_s=_num(d, "cooldown_s", 2.0, 0, 600), band=_num(d, "band", LINE_BAND, 0, 0.2),
                   skip_cut=skip_cut)
    elif kind == "count":
        out.update(min_count=_num(d, "min_count", 2, 1, 1000, integer=True),
                   area=_choice(d, "area", "zone", ("zone", "frame")), confirm_s=_num(d, "confirm_s", 2.0, 0, 600))
    elif kind == "missing":
        out.update(required_class=_cls(d, "required_class"), part=_choice(d, "part", "top", ("top", "whole")),
                   area=_choice(d, "area", "frame", ("zone", "frame")),
                   anchor=_choice(d, "anchor", "bottom_center", anchors),
                   confirm_s=_num(d, "confirm_s", 2.0, 0, 600), cooldown_s=_num(d, "cooldown_s", 60.0, 0, 86400))
        if out["required_class"] == out["object_class"]:
            raise ValueError("required_class must differ from object_class")
    elif kind == "proximity":
        out.update(other_class=_cls(d, "other_class"), max_distance=_num(d, "max_distance", 0.05, 0, 0.5),
                   area=_choice(d, "area", "frame", ("zone", "frame")),
                   anchor=_choice(d, "anchor", "bottom_center", anchors),
                   confirm_s=_num(d, "confirm_s", 0.5, 0, 600), cooldown_s=_num(d, "cooldown_s", 10.0, 0, 86400),
                   dedupe_radius=_num(d, "dedupe_radius", DEDUPE_RADIUS, 0, 0.5),
                   other_min_speed=_num(d, "other_min_speed", 0.0, 0, 5))
        if out["other_class"] == out["object_class"]:
            raise ValueError("other_class must differ from object_class")
    return out


def needs_zone(rule: dict) -> bool:
    return rule["type"] in ("zone_entry", "dwell") or rule.get("area") == "zone"


def parse_rules(rules: list, *, has_zone: bool = True) -> list[dict]:
    """Checks a project's rule list: ids unique, at most MAX_RULES, a zone where a rule needs one."""
    if not isinstance(rules, list):
        raise ValueError("rules must be a list")
    if len(rules) > MAX_RULES:
        raise ValueError(f"at most {MAX_RULES} rules")
    out = []
    for i, r in enumerate(rules):
        try:
            rule = parse_rule(r, i)
        except ValueError as exc:
            raise ValueError(f"rule {i + 1}: {exc}") from None
        if needs_zone(rule) and not has_zone:
            raise ValueError(f"rule {i + 1} ({rule['type']}) needs a zone: draw one first")
        out.append(rule)
    ids = [r["id"] for r in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"rule ids must be unique: {ids}")
    return out


def _side(p: Point, a: Point, b: Point) -> float:
    """> 0 on the right-hand side of a -> b in image coordinates (y down), < 0 on the left."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _step_crosses(p: Point, q: Point, a: Point, b: Point) -> bool:
    """p and q are on opposite sides of the line a-b (neither on it): does the step p -> q pass between a and b
    (ends included) rather than across the line's extension?"""
    d3, d4 = _side(a, p, q), _side(b, p, q)
    return d3 == 0 or d4 == 0 or (d3 > 0) != (d4 > 0)


def _box_distance(p: Point, box: Box) -> float:
    x1, y1, x2, y2 = box
    dx = max(x1 - p[0], 0.0, p[0] - x2)
    dy = max(y1 - p[1], 0.0, p[1] - y2)
    return (dx * dx + dy * dy) ** 0.5


class _Base:
    def __init__(self, rule: dict, zone: Zone | None) -> None:
        self.rule, self.zone = rule, zone
        self.id, self.type, self.cls = rule["id"], rule["type"], rule["object_class"]

    def _ev(self, track_id: str | None, frame: int, t: float, anchor: Point | None, **detail: object) -> RuleEvent:
        return RuleEvent(self.id, self.type, track_id, self.cls, frame, t,
                         (round(anchor[0], 4), round(anchor[1], 4)) if anchor else None, dict(detail))

    def _in_area(self, p: Point) -> bool:
        return self.rule.get("area", "zone") != "zone" or (self.zone is not None and self.zone.contains(p))

    def step(self, frame: int, t: float, objs: list[Obj]) -> list[RuleEvent]:
        raise NotImplementedError

    def forget_except(self, live: set[str]) -> None:
        pass

    def gap(self) -> None:
        """The stream broke off (reconnect, stall, file loop): nothing that spans time carries over. Guards against
        re-identified objects that work by place stay."""
        self.forget_except(set())


class _ZoneEntry(_Base):
    def __init__(self, rule: dict, zone: Zone | None) -> None:
        super().__init__(rule, zone)
        params = {k: v for k, v in rule.items() if k in EventRule.__dataclass_fields__}
        self.machine = ZoneEventMachine(zone, EventRule(**params))  # type: ignore[arg-type]

    def step(self, frame: int, t: float, objs: list[Obj]) -> list[RuleEvent]:
        out = []
        for o in objs:
            ev = self.machine.update(o.track_id, o.object_class, frame, t, o.box)
            if ev is not None:
                out.append(self._ev(ev.track_id, frame, t, ev.anchor, box=list(o.box)))
        return out

    def forget_except(self, live: set[str]) -> None:
        self.machine.forget_except(live)


class _Dwell(_Base):
    """Inside since when, per track; a step outside ends the visit. One event per visit."""

    def __init__(self, rule: dict, zone: Zone | None) -> None:
        super().__init__(rule, zone)
        self.since: dict[str, float] = {}
        self.fired: set[str] = set()

    def step(self, frame: int, t: float, objs: list[Obj]) -> list[RuleEvent]:
        out = []
        for o in objs:
            if o.object_class != self.cls:
                continue
            p = anchor_point(o.box, self.rule["anchor"])
            if not (self.zone and self.zone.contains(p)):
                self.since.pop(o.track_id, None)
                self.fired.discard(o.track_id)
                continue
            start = self.since.setdefault(o.track_id, t)
            if t - start >= self.rule["min_seconds"] and o.track_id not in self.fired:
                self.fired.add(o.track_id)
                out.append(self._ev(o.track_id, frame, t, p, seconds=round(t - start, 1), box=list(o.box)))
        return out

    def forget_except(self, live: set[str]) -> None:
        for k in [k for k in self.since if k not in live]:
            del self.since[k]
        self.fired &= live


LINE_BAND = 0.0  # share of the frame the anchor must get past the line for a crossing to count (off by default)
CUT_EDGE = 0.005  # a box this close to the frame border is cut by it: its bottom and centre are not the object's


def _cut_by_frame(box: Box) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= CUT_EDGE or y1 <= CUT_EDGE or x2 >= 1 - CUT_EDGE or y2 >= 1 - CUT_EDGE


class _LineCross(_Base):
    """The anchor moves from one side of the drawn line to the other between two observations of a track, and the
    step crosses the segment itself (not its extension). forward = from the left of point 1 -> point 2 to its right
    (image coordinates); totals per direction are counted.
    - With `band` > 0 a side counts only once the anchor is more than `band` (share of the frame) away from the
      line: a box whose bottom jitters on the line does not cross back and forth.
    - With `skip_cut`, a box cut by the frame border does not move the track: its anchor jumps while the object comes
      into view, which is not the object moving.
    - After a reported crossing the same track is not counted again for cooldown_s (someone standing on the line).
    Both options are off by default: on the event benchmark (docs/BENCHMARK_EVENTS.md) skip_cut cut false crossings
    from 257 to 42 per hour on unseen roads but missed 18% of real crossings instead of 5% (a line across the whole
    frame: vehicles coming in at the sides cross it while still cut), and band 0.02 did not help on fast roads."""

    def __init__(self, rule: dict, zone: Zone | None) -> None:
        super().__init__(rule, zone)
        (ax, ay), (bx, by) = rule["line"]
        self.a, self.b = (ax, ay), (bx, by)
        self.length = math.dist(self.a, self.b)
        self.band = float(rule.get("band", 0.0))
        self.skip_cut = bool(rule.get("skip_cut", False))
        self.last: dict[str, Point] = {}  # the last position clearly on one side
        self.last_event: dict[str, float] = {}
        self.totals = {"forward": 0, "backward": 0}

    def step(self, frame: int, t: float, objs: list[Obj]) -> list[RuleEvent]:
        out = []
        for o in objs:
            if o.object_class != self.cls or (self.skip_cut and _cut_by_frame(o.box)):
                continue
            p = anchor_point(o.box, self.rule["anchor"])
            side = _side(p, self.a, self.b)
            if side == 0 or abs(side) / self.length <= self.band:  # on the line or inside the band: wait
                continue
            prev = self.last.get(o.track_id)
            self.last[o.track_id] = p
            if prev is None or (_side(prev, self.a, self.b) > 0) == (side > 0) or not _step_crosses(
                    prev, p, self.a, self.b):
                continue
            direction = "forward" if side > 0 else "backward"
            last = self.last_event.get(o.track_id)
            if last is not None and t - last < self.rule["cooldown_s"]:
                continue  # a wobble on the line right after a reported crossing
            self.totals[direction] += 1
            if self.rule["direction"] in ("both", direction):
                self.last_event[o.track_id] = t  # only a reported crossing starts the cooldown
                out.append(self._ev(o.track_id, frame, t, p, direction=direction, box=list(o.box),
                                    total_forward=self.totals["forward"], total_backward=self.totals["backward"]))
        return out

    def forget_except(self, live: set[str]) -> None:
        for d in (self.last, self.last_event):
            for k in [k for k in d if k not in live]:
                del d[k]


class _Count(_Base):
    """How many objects of the class are in the area; an event when it stays at min_count or more for confirm_s,
    again only after it stayed below for confirm_s."""

    def __init__(self, rule: dict, zone: Zone | None) -> None:
        super().__init__(rule, zone)
        self.state = False  # confirmed "at or above"
        self.pending_since: float | None = None

    def step(self, frame: int, t: float, objs: list[Obj]) -> list[RuleEvent]:
        inside = [o for o in objs if o.object_class == self.cls and self._in_area(anchor_point(o.box, "bottom_center"))]
        above = len(inside) >= self.rule["min_count"]
        if above == self.state:
            self.pending_since = None
            return []
        if self.pending_since is None:
            self.pending_since = t
        if t - self.pending_since < self.rule["confirm_s"]:
            return []
        self.state, self.pending_since = above, None
        if not above:
            return []
        return [self._ev(None, frame, t, None, count=len(inside), min_count=self.rule["min_count"],
                         area=self.rule["area"],
                         track_ids=sorted(o.track_id for o in inside), boxes=[list(o.box) for o in inside])]

    def gap(self) -> None:
        self.pending_since = None  # a count not confirmed before the gap is not confirmed by the time it lasted


DEDUPE_RADIUS = 0.08  # a new track id this close to a recent event is the same object re-identified
MAX_RECENT = 500


class _Missing(_Base):
    """An object of the class (in the area) with no object of required_class on its top part (or anywhere on its
    box) for confirm_s. Once per track per cooldown_s; a re-identified object (new id, same place) waits too."""

    def __init__(self, rule: dict, zone: Zone | None) -> None:
        super().__init__(rule, zone)
        self.since: dict[str, float] = {}
        self.last_event: dict[str, float] = {}
        self.recent: list[tuple[float, Point]] = []  # (t, anchor) of recent events, newest last

    def _near_recent(self, t: float, p: Point) -> bool:
        cd = self.rule["cooldown_s"]
        self.recent = [(rt, rp) for rt, rp in self.recent if t - rt < cd][-MAX_RECENT:]
        return any(math.dist(p, rp) <= DEDUPE_RADIUS for _, rp in self.recent)

    def _region(self, box: Box) -> Box:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        if self.rule["part"] == "top":
            return (x1 - 0.1 * w, y1 - 0.15 * h, x2 + 0.1 * w, y1 + 0.4 * h)
        return (x1 - 0.1 * w, y1 - 0.1 * h, x2 + 0.1 * w, y2 + 0.1 * h)

    def step(self, frame: int, t: float, objs: list[Obj]) -> list[RuleEvent]:
        req = [((o.box[0] + o.box[2]) / 2, (o.box[1] + o.box[3]) / 2) for o in objs
               if o.object_class == self.rule["required_class"]]
        out = []
        for o in objs:
            if o.object_class != self.cls:
                continue
            p = anchor_point(o.box, self.rule["anchor"])
            rx1, ry1, rx2, ry2 = self._region(o.box)
            has = any(rx1 <= cx <= rx2 and ry1 <= cy <= ry2 for cx, cy in req)
            if has or not self._in_area(p):
                self.since.pop(o.track_id, None)
                continue
            start = self.since.setdefault(o.track_id, t)
            last = self.last_event.get(o.track_id)
            if t - start >= self.rule["confirm_s"] and (last is None or t - last >= self.rule["cooldown_s"]):
                self.last_event[o.track_id] = t
                if last is None and self._near_recent(t, p):
                    continue  # the same person under a new track id
                self.recent.append((t, p))
                out.append(self._ev(o.track_id, frame, t, p, required=self.rule["required_class"],
                                    seconds=round(t - start, 1), box=list(o.box)))
        return out

    def forget_except(self, live: set[str]) -> None:
        for d in (self.since, self.last_event):
            for k in [k for k in d if k not in live]:
                del d[k]


SPEED_WINDOW_S = 1.0  # the other object's speed is measured over about this long


class _Proximity(_Base):
    """An object of the class whose anchor is within max_distance of the box of an object of other_class for
    confirm_s. An alarm, then a reminder every cooldown_s while it lasts.

    The alarms belong to a situation, not to a pair of track ids. A new pair whose object stands within dedupe_radius
    of a situation alarmed in the last cooldown_s joins it: a tracker that renames the person or the vehicle makes a
    new pair at the same place, and that is the same situation. A situation's place follows its people, and it reminds
    once per cooldown_s whichever of its pairs is there; so a second person at the very same spot, or one person
    between two vehicles, gets no alarm of their own. dedupe_radius 0: every pair is its own situation (per pair, as
    before).

    other_min_speed > 0: only while the other object moves at least that fast (share of the frame per second in
    normalised x and y), measured over about SPEED_WINDOW_S; with fewer than half of that followed, it counts as not
    moving yet. A slow sampling rate uses one older position, up to twice the window back."""

    def __init__(self, rule: dict, zone: Zone | None) -> None:
        super().__init__(rule, zone)
        self.since: dict[tuple[str, str], float] = {}
        self.situations: list[list] = []  # [time of its last alarm, current place] of recent situations, newest last
        self.of_pair: dict[tuple[str, str], list] = {}  # the situation a pair belongs to
        self.path: dict[str, list[tuple[float, Point]]] = {}  # other objects' centres, for their speed

    def _join(self, t: float, p: Point) -> list | None:
        """The situation alarmed in the last cooldown_s nearest in time within dedupe_radius of p (None: none)."""
        r = self.rule["dedupe_radius"]
        if r <= 0:
            return None
        near = [sit for sit in self.situations if t - sit[0] < self.rule["cooldown_s"] and math.dist(p, sit[1]) <= r]
        return max(near, key=lambda sit: sit[0], default=None)

    def _speed(self, track: str, t: float, box: Box) -> float | None:
        """Speed of an other-class object (None: not followed long enough)."""
        c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        w = SPEED_WINDOW_S
        old = [(pt, pc) for pt, pc in self.path.get(track, []) if pt < t and t - pt <= 2 * w]
        self.path[track] = old + [(t, c)]
        inside = [x for x in old if t - x[0] <= w]
        if inside and t - inside[0][0] >= w / 2:
            t0, c0 = inside[0]
        elif len(inside) < len(old):  # sampled more rarely than the window: the newest position before it
            t0, c0 = old[len(old) - len(inside) - 1]
        else:
            return None
        return math.dist(c, c0) / (t - t0)

    def step(self, frame: int, t: float, objs: list[Obj]) -> list[RuleEvent]:
        others = [o for o in objs if o.object_class == self.rule["other_class"]]
        if self.rule["other_min_speed"] > 0:
            speeds = {o.track_id: self._speed(o.track_id, t, o.box) for o in others}
            others = [o for o in others if (speeds[o.track_id] or 0.0) >= self.rule["other_min_speed"]]
        cd = self.rule["cooldown_s"]
        self.situations = [sit for sit in self.situations if t - sit[0] < cd][-MAX_RECENT:]
        out = []
        close_now: set[tuple[str, str]] = set()
        for o in objs:
            if o.object_class != self.cls:
                continue
            p = anchor_point(o.box, self.rule["anchor"])
            if not self._in_area(p):
                continue
            for other in others:
                if other is o:
                    continue
                dist = _box_distance(p, other.box)
                if dist > self.rule["max_distance"]:
                    continue
                pair = (o.track_id, other.track_id)
                close_now.add(pair)
                start = self.since.setdefault(pair, t)
                sit = self.of_pair.get(pair)
                if sit is not None:
                    sit[1] = p  # the situation's place follows its people
                if t - start < self.rule["confirm_s"]:
                    continue
                if sit is None:
                    sit = self._join(t, p)
                    if sit is not None:  # the same situation under a new person or vehicle id: it carries on
                        self.of_pair[pair] = sit
                        sit[1] = p
                if sit is not None and t - sit[0] < cd:
                    continue  # alarmed or reminded within the cooldown
                if sit is None:
                    sit = [t, p]
                    self.of_pair[pair] = sit
                if not any(s is sit for s in self.situations):
                    self.situations.append(sit)
                sit[0] = t
                out.append(self._ev(o.track_id, frame, t, p, other_class=other.object_class,
                                    other_track=other.track_id, distance=round(dist, 4), box=list(o.box),
                                    other_box=list(other.box)))
        for pair in [k for k in self.since if k not in close_now]:
            del self.since[pair]
        return out

    def forget_except(self, live: set[str]) -> None:
        for pair in [k for k in self.of_pair if k[0] not in live or k[1] not in live]:
            del self.of_pair[pair]
        for track in [k for k in self.path if k not in live]:
            del self.path[track]

    def gap(self) -> None:
        """Unlike the place guards of other rules, the situations go too: time may start over after a gap (a file
        played again), and a cooldown must not span the outage."""
        self.since.clear()  # pairs still close after the gap start their confirm time over
        self.situations.clear()
        self.of_pair.clear()
        self.path.clear()  # a speed must not span the outage


_KINDS = {"zone_entry": _ZoneEntry, "dwell": _Dwell, "line_cross": _LineCross, "count": _Count,
          "missing": _Missing, "proximity": _Proximity}


class RuleSet:
    """All of a project's rules over one stream of frames. Feed every frame's tracked objects in time order."""

    def __init__(self, zone: Zone | None, rules: list[dict]) -> None:
        parsed = parse_rules(rules, has_zone=zone is not None)
        self.rules = [_KINDS[r["type"]](r, zone) for r in parsed]

    def step(self, frame: int, t: float, objs: list[Obj]) -> list[RuleEvent]:
        out: list[RuleEvent] = []
        for rule in self.rules:
            out.extend(rule.step(frame, t, objs))
        return out

    def forget_except(self, live: set[str]) -> None:
        for rule in self.rules:
            rule.forget_except(live)

    def gap(self) -> None:
        for rule in self.rules:
            rule.gap()


def detect_rule_events(tracks: Iterable[Track], zone: Zone | None, rules: list[dict]) -> list[RuleEvent]:
    """Offline evaluation of a rule set on complete tracks, frame by frame (tracks share sampled frames)."""
    rs = RuleSet(zone, rules)
    by_frame: dict[int, tuple[float, list[Obj]]] = {}
    for tr in tracks:
        for pt in tr.points:
            t0, objs = by_frame.setdefault(pt.frame, (pt.t, []))
            objs.append(Obj(tr.id, tr.object_class, tuple(pt.box)))  # type: ignore[arg-type]
    events: list[RuleEvent] = []
    for frame, t in _sampled_frames(by_frame):
        objs = sorted(by_frame[frame][1], key=lambda o: o.track_id) if frame in by_frame else []
        events.extend(rs.step(frame, t, objs))
    return events


MAX_FILLED_FRAMES = 500_000


def _sampled_frames(by_frame: dict[int, tuple[float, list]]) -> list[tuple[int, float]]:
    """The frames the tracker looked at, empty ones included: tracks only hold frames where something was seen, but
    a rule must also see the frames where nothing was (a count drops, a pair separates). The sampling step is the
    greatest common divisor of the gaps; times of empty frames are interpolated between their neighbours."""
    known = sorted((f, v[0]) for f, v in by_frame.items())
    if len(known) < 2:
        return known
    step = 0
    for (a, _), (b, _) in zip(known, known[1:]):
        step = math.gcd(step, b - a)
    if step <= 0 or (known[-1][0] - known[0][0]) // step > MAX_FILLED_FRAMES:
        return known
    out: list[tuple[int, float]] = []
    for (fa, ta), (fb, tb) in zip(known, known[1:]):
        for f in range(fa, fb, step):
            out.append((f, ta + (tb - ta) * (f - fa) / (fb - fa)))
    out.append(known[-1])
    return out

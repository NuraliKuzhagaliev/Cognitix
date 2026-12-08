"""Zone-entry event rules.

Pure Python, no third-party imports: the same module runs on the server
(re-checking events on cached tracks) and inside the edge runtime package.

Object recognition (detector + tracker) is kept separate from the event rule:
this module only sees tracks of boxes and decides when a track *enters* a zone.
"""

from __future__ import annotations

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

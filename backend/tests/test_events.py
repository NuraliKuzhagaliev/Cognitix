from cognitix.events import EventRule, Track, TrackPoint, Zone, detect_events, point_in_polygon

ZONE = Zone(points=((0.4, 0.5), (0.7, 0.5), (0.7, 1.0), (0.4, 1.0)))
RULE = EventRule(object_class="forklift", min_outside_frames=2, min_inside_frames=2, cooldown_s=2.0)


def _track(xs: list[float], tid: str = "t1", cls: str = "forklift", fps: float = 5.0) -> Track:
    pts = [TrackPoint(frame=i, t=i / fps, box=(x - 0.05, 0.6, x + 0.05, 0.8)) for i, x in enumerate(xs)]
    return Track(id=tid, object_class=cls, points=pts)


def test_point_in_polygon() -> None:
    assert point_in_polygon((0.5, 0.7), ZONE.points)
    assert not point_in_polygon((0.2, 0.7), ZONE.points)


def test_entry_creates_one_event() -> None:
    events = detect_events([_track([0.1, 0.2, 0.3, 0.45, 0.5, 0.55, 0.55])], ZONE, RULE)
    assert len(events) == 1
    assert events[0].frame == 4  # confirmed after 2 frames inside


def test_parking_inside_does_not_repeat() -> None:
    xs = [0.1, 0.2, 0.3, 0.5, 0.55] + [0.55] * 50
    assert len(detect_events([_track(xs)], ZONE, RULE)) == 1


def test_object_first_seen_inside_never_fires() -> None:
    assert detect_events([_track([0.55] * 30)], ZONE, RULE) == []


def test_parked_outside_near_boundary_never_fires() -> None:
    assert detect_events([_track([0.36, 0.37, 0.36, 0.37] * 10)], ZONE, RULE) == []


def test_other_class_ignored() -> None:
    assert detect_events([_track([0.1, 0.2, 0.5, 0.55, 0.55], cls="person")], ZONE, RULE) == []


def test_reentry_after_leaving_fires_again() -> None:
    xs = [0.1, 0.2, 0.5, 0.55, 0.55] + [0.3] * 15 + [0.5, 0.55, 0.55]
    assert len(detect_events([_track(xs)], ZONE, RULE)) == 2


def test_new_zone_changes_events_without_new_tracks() -> None:
    track = _track([0.1, 0.2, 0.3, 0.45, 0.5, 0.55, 0.55])
    far_zone = Zone(points=((0.8, 0.5), (0.95, 0.5), (0.95, 1.0), (0.8, 1.0)))
    assert len(detect_events([track], ZONE, RULE)) == 1
    assert detect_events([track], far_zone, RULE) == []


def test_track_fragment_does_not_duplicate_entry() -> None:
    first = _track([0.1, 0.2, 0.3, 0.45, 0.5])
    # Tracker lost the object and re-acquired it as t2 right at the entry point: same entry, no new event.
    second = Track(id="t2", object_class="forklift",
                   points=[TrackPoint(frame=5 + i, t=(5 + i) / 5.0, box=(x - 0.05, 0.6, x + 0.05, 0.8))
                           for i, x in enumerate([0.36, 0.37, 0.46, 0.5, 0.52])])
    assert len(detect_events([first, second], ZONE, RULE)) == 1

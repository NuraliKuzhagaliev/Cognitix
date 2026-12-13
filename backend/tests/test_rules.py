"""Rule set: every kind of rule on synthetic tracks (fires when it should, stays quiet when it should not), the
checks on rule settings, and the frame-by-frame offline evaluation."""

from __future__ import annotations

import pytest

from cognitix.events import (Obj, RuleSet, Track, TrackPoint, Zone, detect_rule_events, parse_rule, parse_rules)

ZONE = Zone(points=((0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.5, 1.0)))  # bottom-right quarter
FPS = 5.0


def box_at(x: float, y: float, w: float = 0.08, h: float = 0.2) -> tuple[float, float, float, float]:
    """A box whose bottom-centre (the anchor) is at (x, y)."""
    return (x - w / 2, y - h, x + w / 2, y)


def track(tid: str, cls: str, positions: list[tuple[float, float]], start: int = 0, **kw: float) -> Track:
    return Track(tid, cls, [TrackPoint(start + i, (start + i) / FPS, box_at(x, y, **kw)) for i, (x, y) in
                            enumerate(positions)])


def run(tracks: list[Track], rules: list[dict], zone: Zone | None = ZONE) -> list:
    return detect_rule_events(tracks, zone, rules)


# ---------- zone entry (the original rule, now one kind among others) ----------

def test_zone_entry_still_fires_once_on_the_way_in() -> None:
    walk = [(0.2 + 0.06 * i, 0.8) for i in range(12)]  # left of the zone -> into it
    evs = run([track("t1", "forklift", walk)], [{"type": "zone_entry", "object_class": "forklift"}])
    assert len(evs) == 1 and evs[0].type == "zone_entry" and evs[0].rule_id == "r1" and evs[0].anchor[0] > 0.5


# ---------- dwell ----------

def test_dwell_fires_once_after_min_seconds_inside() -> None:
    stay = [(0.7, 0.8)] * int(12 * FPS)  # 12 s inside
    rule = {"type": "dwell", "object_class": "person", "min_seconds": 10}
    evs = run([track("t1", "person", stay)], [rule])
    assert len(evs) == 1 and evs[0].t == pytest.approx(10.0, abs=0.21) and evs[0].detail["seconds"] >= 10
    short = run([track("t1", "person", [(0.7, 0.8)] * int(8 * FPS))], [rule])
    assert short == []


def test_dwell_restarts_after_leaving_the_zone() -> None:
    inside, outside = [(0.7, 0.8)] * int(6 * FPS), [(0.2, 0.8)] * 3
    rule = {"type": "dwell", "object_class": "person", "min_seconds": 5}
    evs = run([track("t1", "person", inside + outside + inside)], [rule])
    assert len(evs) == 2  # two visits, two events
    broken = run([track("t1", "person", [(0.7, 0.8)] * 15 + outside + [(0.7, 0.8)] * 15)], [rule])
    assert broken == []  # 3 s + 3 s: the step outside resets the clock


# ---------- line crossing ----------

LINE = [[0.5, 0.1], [0.5, 0.9]]  # vertical line, point 1 at the top: forward = left -> right? see below


def test_line_cross_direction_and_totals() -> None:
    # In image coordinates (y down) the right-hand side of top -> bottom is the left of the picture.
    left_to_right = [(0.3 + 0.05 * i, 0.6) for i in range(9)]
    right_to_left = [(0.7 - 0.05 * i, 0.6) for i in range(9)]
    rule = {"type": "line_cross", "object_class": "person", "line": LINE}
    evs = run([track("a", "person", left_to_right), track("b", "person", right_to_left, start=20)], [rule], None)
    assert [e.detail["direction"] for e in evs] == ["backward", "forward"]
    assert evs[-1].detail["total_forward"] == 1 and evs[-1].detail["total_backward"] == 1
    only = run([track("a", "person", left_to_right), track("b", "person", right_to_left, start=20)],
               [{**rule, "direction": "forward"}], None)
    assert len(only) == 1 and only[0].track_id == "b"


def test_line_cross_ignores_the_line_extension_and_jitter() -> None:
    rule = {"type": "line_cross", "object_class": "person", "line": [[0.5, 0.4], [0.5, 0.6]], "cooldown_s": 2}
    below = [(0.3 + 0.05 * i, 0.9) for i in range(9)]  # crosses x=0.5 well below the drawn segment
    assert run([track("a", "person", below)], [rule], None) == []
    jitter = [(0.49, 0.5), (0.51, 0.5)] * 10  # back and forth on the line every 0.2 s
    evs = run([track("a", "person", jitter)], [rule], None)
    assert 1 <= len(evs) <= 3  # the per-track cooldown keeps a wobble from counting 19 times
    assert run([track("a", "person", jitter)], [{**rule, "band": 0.02}], None) == []  # inside the band: never a side


def test_line_cross_band_counts_a_real_crossing_once() -> None:
    rule = {"type": "line_cross", "object_class": "person", "line": [[0.5, 0.1], [0.5, 0.9]], "band": 0.03}
    # walks over, wobbles inside the band on the far side, then walks on: one crossing
    path = [(0.40, 0.6), (0.45, 0.6), (0.49, 0.6), (0.52, 0.6), (0.51, 0.6), (0.52, 0.6), (0.56, 0.6), (0.6, 0.6)]
    evs = run([track("a", "person", path)], [rule], None)
    assert len(evs) == 1 and evs[0].t == pytest.approx(6 / FPS)  # counted where it left the band


def test_line_cross_skips_boxes_cut_by_the_frame() -> None:
    # A car coming into view at the bottom edge: its box is cut, its bottom sits on the frame border and jumps.
    rule = {"type": "line_cross", "object_class": "car", "line": [[0.0, 0.7], [1.0, 0.7]], "skip_cut": True,
            "band": 0.02}
    boxes = [(0.4, 0.5, 0.5, 1.0), (0.4, 0.55, 0.5, 1.0), (0.4, 0.62, 0.5, 0.69), (0.4, 0.58, 0.5, 0.66)]
    tr = Track("a", "car", [TrackPoint(i, i / FPS, b) for i, b in enumerate(boxes)])
    assert run([tr], [rule], None) == []  # the first two are cut: no "backward" crossing from y=1.0 to 0.69
    assert len(run([tr], [{**rule, "skip_cut": False}], None)) == 1
    assert parse_rule({k: v for k, v in rule.items() if k not in ("skip_cut", "band")})["skip_cut"] is False
    with pytest.raises(ValueError):
        parse_rule({**rule, "skip_cut": "yes"})


# ---------- count ----------

def test_count_fires_when_enough_objects_stay_in_the_zone() -> None:
    rule = {"type": "count", "object_class": "person", "min_count": 3, "confirm_s": 1}
    people = [track(f"p{i}", "person", [(0.6 + 0.1 * i, 0.8)] * 20, start=5 * i) for i in range(3)]
    evs = run(people, [rule])
    assert len(evs) == 1 and evs[0].detail["count"] == 3 and evs[0].track_id is None
    assert evs[0].t == pytest.approx(10 / FPS + 1.0, abs=0.21)  # the third arrives at frame 10, then confirm_s
    outside = [track(f"p{i}", "person", [(0.2, 0.8)] * 20) for i in range(3)]
    assert run(outside, [rule]) == []
    assert len(run(outside, [{**rule, "area": "frame"}], None)) == 1


def test_count_fires_again_only_after_dropping_below() -> None:
    rule = {"type": "count", "object_class": "person", "min_count": 2, "confirm_s": 0.5}
    a = track("a", "person", [(0.7, 0.8)] * 60)
    b1 = track("b", "person", [(0.8, 0.8)] * 15)  # frames 0..14
    b2 = track("c", "person", [(0.8, 0.8)] * 15, start=30)  # frames 30..44
    evs = run([a, b1, b2], [rule])
    assert len(evs) == 2


# ---------- missing (no helmet) ----------

def helmet_on(person: Track) -> Track:
    pts = []
    for p in person.points:
        x1, y1, x2, _ = p.box
        cx, w = (x1 + x2) / 2, (x2 - x1) * 0.5
        pts.append(TrackPoint(p.frame, p.t, (cx - w / 2, y1, cx + w / 2, y1 + 0.04)))
    return Track("h" + person.id, "helmet", pts)


def test_missing_fires_for_a_person_without_a_helmet_only() -> None:
    rule = {"type": "missing", "object_class": "person", "required_class": "helmet", "confirm_s": 2}
    with_h = track("p1", "person", [(0.3, 0.8)] * 20)
    without = track("p2", "person", [(0.7, 0.8)] * 20)
    evs = run([with_h, helmet_on(with_h), without], [rule])
    assert [e.track_id for e in evs] == ["p2"] and evs[0].detail["required"] == "helmet"
    assert evs[0].t == pytest.approx(2.0, abs=0.21)
    low = Track("hlow", "helmet", [TrackPoint(i, i / FPS, (0.66, 0.75, 0.74, 0.79)) for i in range(20)])
    assert [e.track_id for e in run([without, low], [rule])] == ["p2"]  # a helmet at the feet does not count
    assert run([without, low], [{**rule, "part": "whole"}]) == []


def test_missing_respects_confirm_cooldown_and_area() -> None:
    rule = {"type": "missing", "object_class": "person", "required_class": "helmet", "confirm_s": 1,
            "cooldown_s": 5}
    long = track("p", "person", [(0.7, 0.8)] * int(14 * FPS))
    assert [round(e.t) for e in run([long], [rule])] == [1, 6, 11]
    blink = track("p", "person", [(0.7, 0.8)] * 4)  # 0.8 s: not long enough
    assert run([blink], [rule]) == []
    assert run([track("p", "person", [(0.2, 0.8)] * 20)], [{**rule, "area": "zone"}]) == []


# ---------- proximity ----------

def test_proximity_person_near_forklift() -> None:
    rule = {"type": "proximity", "object_class": "person", "other_class": "forklift", "max_distance": 0.05,
            "confirm_s": 0.4, "cooldown_s": 30}
    forklift = Track("f", "forklift", [TrackPoint(i, i / FPS, (0.5, 0.5, 0.7, 0.8)) for i in range(30)])
    approaching = track("p", "person", [(0.95 - 0.02 * i, 0.8) for i in range(30)])  # walks towards it
    evs = run([forklift, approaching], [rule], None)
    assert len(evs) == 1 and evs[0].detail["other_track"] == "f" and evs[0].detail["distance"] <= 0.05
    far = track("p", "person", [(0.95, 0.8)] * 30)
    assert run([forklift, far], [rule], None) == []
    passing = track("p", "person", [(0.95, 0.8)] * 10 + [(0.74, 0.8)] + [(0.95, 0.8)] * 10)  # one frame close
    assert run([forklift, passing], [rule], None) == []  # shorter than confirm_s


def test_proximity_pairs_are_separate() -> None:
    rule = {"type": "proximity", "object_class": "person", "other_class": "forklift", "max_distance": 0.05,
            "confirm_s": 0, "cooldown_s": 60}
    f1 = Track("f1", "forklift", [TrackPoint(i, i / FPS, (0.1, 0.5, 0.3, 0.8)) for i in range(10)])
    f2 = Track("f2", "forklift", [TrackPoint(i, i / FPS, (0.6, 0.5, 0.8, 0.8)) for i in range(10)])
    p = track("p", "person", [(0.45, 0.8)] * 10, w=0.5)  # anchor between both, 0.15 away from each
    assert run([f1, f2, p], [rule], None) == []
    near_both = track("p", "person", [(0.32, 0.8)] * 5 + [(0.58, 0.8)] * 5)
    assert sorted(e.detail["other_track"] for e in run([f1, f2, near_both], [rule], None)) == ["f1", "f2"]


# ---------- several rules, settings, memory ----------

def test_several_rules_run_together_with_their_ids() -> None:
    walk = [(0.2 + 0.05 * i, 0.8) for i in range(16)]
    rules = [{"type": "zone_entry", "object_class": "person", "id": "in"},
             {"type": "line_cross", "object_class": "person", "line": [[0.4, 0.6], [0.4, 1.0]], "id": "gate"},
             {"type": "missing", "object_class": "person", "required_class": "helmet", "confirm_s": 0.5,
              "id": "ppe"}]
    evs = run([track("t1", "person", walk)], rules)
    assert {e.rule_id for e in evs} == {"in", "gate", "ppe"}
    assert all(e.object_class == "person" for e in evs)


@pytest.mark.parametrize("bad, msg", [
    ({"type": "teleport", "object_class": "a"}, "type must be"),
    ({"type": "dwell"}, "object_class is required"),
    ({"type": "dwell", "object_class": "a", "min_seconds": 0}, "min_seconds"),
    ({"type": "dwell", "object_class": "a", "min_seconds": True}, "min_seconds"),
    ({"type": "line_cross", "object_class": "a"}, "line must be"),
    ({"type": "line_cross", "object_class": "a", "line": [[0.5, 0.5], [0.505, 0.5]]}, "too short"),
    ({"type": "line_cross", "object_class": "a", "line": [[0, 0], [2, 2]]}, "line must be"),
    ({"type": "count", "object_class": "a", "min_count": 1.5}, "whole number"),
    ({"type": "missing", "object_class": "a"}, "required_class"),
    ({"type": "missing", "object_class": "a", "required_class": "a"}, "differ"),
    ({"type": "proximity", "object_class": "a", "other_class": "b", "max_distance": 2}, "max_distance"),
    ({"type": "proximity", "object_class": "a", "other_class": "b", "radius": 2}, "unknown setting"),
    ({"type": "count", "object_class": "a", "id": "bad id!"}, "id:"),
])
def test_rule_settings_are_checked(bad: dict, msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        parse_rule(bad)


def test_rule_list_checks() -> None:
    legacy = parse_rule({"object_class": "forklift", "cooldown_s": 3})  # the original rule had no type
    assert legacy["type"] == "zone_entry" and legacy["cooldown_s"] == 3 and legacy["min_inside_frames"] == 2
    with pytest.raises(ValueError, match="needs a zone"):
        parse_rules([{"type": "dwell", "object_class": "a"}], has_zone=False)
    assert parse_rules([{"type": "count", "object_class": "a", "area": "frame"}], has_zone=False)
    with pytest.raises(ValueError, match="unique"):
        parse_rules([{"type": "count", "object_class": "a", "id": "x"}, {"type": "dwell", "object_class": "a",
                                                                          "id": "x"}])
    with pytest.raises(ValueError, match="at most"):
        parse_rules([{"type": "count", "object_class": "a"}] * 21)


def test_state_stays_bounded_on_an_endless_stream() -> None:
    rules = [{"type": t, "object_class": "person", **extra} for t, extra in [
        ("dwell", {"min_seconds": 1}), ("line_cross", {"line": [[0.5, 0.0], [0.5, 1.0]]}),
        ("missing", {"required_class": "helmet", "confirm_s": 0}),
        ("proximity", {"other_class": "forklift", "confirm_s": 0})]]
    rs = RuleSet(ZONE, rules)
    for n in range(3000):  # a new person every 10 frames, each seen for 10 frames, then gone
        tid = f"p{n // 10}"
        objs = [Obj(tid, "person", box_at(0.45 + 0.01 * (n % 10), 0.8)),
                Obj("f", "forklift", (0.5, 0.6, 0.7, 0.9))]
        rs.step(n, n / FPS, objs)
        rs.forget_except({tid, "f"})
    sizes = [len(getattr(r, name)) for r in rs.rules for name in ("since", "last", "last_event", "fired", "of_pair")
             if hasattr(r, name)]
    assert max(sizes) <= 2, sizes

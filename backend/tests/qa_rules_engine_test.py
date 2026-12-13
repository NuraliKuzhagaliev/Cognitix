"""QA probes for the rule engine (events.py RuleSet): edge cases and defects found in review, now regression
tests."""

from __future__ import annotations

import math
import sys

import pytest

from cognitix.events import (Obj, RuleSet, Track, TrackPoint, Zone, detect_rule_events, parse_rule, parse_rules)

ZONE = Zone(points=((0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.5, 1.0)))


def box_at(x: float, y: float, w: float = 0.08, h: float = 0.2) -> tuple[float, float, float, float]:
    return (x - w / 2, y - h, x + w / 2, y)


def tr(tid: str, cls: str, pts: list[tuple[int, float, float, float]]) -> Track:
    """pts: (frame, t, x, y) with the anchor at (x, y)."""
    return Track(tid, cls, [TrackPoint(f, t, box_at(x, y)) for f, t, x, y in pts])


# ---------- line crossing ----------

LINE = {"id": "g", "type": "line_cross", "object_class": "person", "line": [[0.2, 0.5], [0.8, 0.5]], "cooldown_s": 0}


def _line_events(path: list[tuple[float, float]], **kw: object) -> list:
    rs = RuleSet(None, [{**LINE, **kw}])
    out = []
    for i, (x, y) in enumerate(path):
        out += rs.step(i, i / 6, [Obj("p", "person", box_at(x, y))])
    return out


def test_line_cross_through_an_end_point_counts() -> None:
    assert len(_line_events([(0.2, 0.4), (0.2, 0.6)])) == 1


def test_line_cross_just_past_the_end_does_not_count() -> None:
    assert _line_events([(0.19, 0.4), (0.19, 0.6)]) == []


def test_line_cross_via_a_point_exactly_on_the_line() -> None:
    evs = _line_events([(0.5, 0.4), (0.5, 0.5), (0.5, 0.5), (0.5, 0.6)])
    assert [e.detail["direction"] for e in evs] == ["forward"]


def test_line_touch_and_back_is_not_a_crossing() -> None:
    assert _line_events([(0.5, 0.4), (0.5, 0.5), (0.5, 0.4)]) == []


def test_line_walk_along_the_line_is_not_a_crossing() -> None:
    assert _line_events([(0.25, 0.5), (0.4, 0.5), (0.6, 0.5), (0.75, 0.5)]) == []


def test_line_direction_filter_and_totals() -> None:
    evs = _line_events([(0.5, 0.4), (0.5, 0.6), (0.5, 0.4), (0.5, 0.6)], direction="backward")
    assert len(evs) == 1 and evs[0].detail["total_forward"] == 1 and evs[0].detail["total_backward"] == 1


def test_line_track_that_disappears_and_returns_offline() -> None:
    # Offline (server re-check) state is never forgotten: a track seen above the line, lost for 10 s, then seen
    # below it, counts as one crossing.
    evs = detect_rule_events([tr("p", "person", [(0, 0, 0.5, 0.4), (60, 10, 0.5, 0.6)])], None, [LINE])
    assert len(evs) == 1


def test_line_forward_crossing_after_an_unreported_backward_one_is_kept() -> None:
    """direction=forward, cooldown 2 s: a backward crossing (not reported) does not start the cooldown, so a real
    forward crossing 1 s later is reported, and both are in the totals."""
    path = [(0.5, 0.6), (0.5, 0.4), (0.5, 0.4), (0.5, 0.4), (0.5, 0.4), (0.5, 0.4), (0.5, 0.4), (0.5, 0.6)]
    rs = RuleSet(None, [{**LINE, "direction": "forward", "cooldown_s": 2}])
    out = []
    for i, (x, y) in enumerate(path):
        out += rs.step(i, i / 6, [Obj("p", "person", box_at(x, y))])
    assert len(out) == 1 and out[0].detail["total_backward"] == 1 and out[0].detail["total_forward"] == 1


# ---------- dwell ----------

def test_dwell_counts_time_while_a_track_was_unseen_offline() -> None:
    rule = {"id": "d", "type": "dwell", "object_class": "person", "min_seconds": 30}
    evs = detect_rule_events([tr("p", "person", [(0, 0, 0.7, 0.7), (300, 50, 0.7, 0.7)])], ZONE, [rule])
    assert len(evs) == 1 and evs[0].detail["seconds"] == 50


def test_dwell_once_per_visit_and_again_after_leaving() -> None:
    rule = {"id": "d", "type": "dwell", "object_class": "person", "min_seconds": 1}
    pts = [(i, i / 6, 0.7, 0.7) for i in range(12)] + [(12, 2.0, 0.2, 0.2)] + \
          [(13 + i, (13 + i) / 6, 0.7, 0.7) for i in range(12)]
    assert len(detect_rule_events([tr("p", "person", pts)], ZONE, [rule])) == 2


# ---------- count ----------

COUNT = {"id": "c", "type": "count", "object_class": "person", "min_count": 2, "area": "frame", "confirm_s": 1}


def _crowd(start: int, n: int, tids: tuple[str, ...]) -> list[Track]:
    return [tr(t, "person", [(f, f / 6, 0.3 + 0.1 * k, 0.6) for f in range(start, start + n)]) for k, t in
            enumerate(tids)]


def test_count_re_arms_after_the_scene_was_empty_offline() -> None:
    # Two people for 3 s, nobody for 10 s, two other people for 3 s: two separate crowd events expected.
    tracks = _crowd(0, 18, ("a", "b")) + _crowd(78, 18, ("c", "d"))
    assert len(detect_rule_events(tracks, None, [COUNT])) == 2


def test_count_re_arms_on_a_stream_that_feeds_empty_frames() -> None:
    rs = RuleSet(None, [COUNT])
    out = []
    for f in range(100):
        t = f / 6
        objs = [Obj(x, "person", box_at(0.3 + 0.1 * k, 0.6)) for k, x in enumerate("ab")] if f < 18 or f >= 78 else []
        out += rs.step(f, t, objs)
    assert len(out) == 2


def test_count_one_missed_detection_restarts_the_confirm_timer() -> None:
    """A single dropped detection (one frame every second) resets confirm_s, so a crowd that is really there for
    5 s with confirm_s=2 never fires. Documented as a robustness finding."""
    rs = RuleSet(None, [{**COUNT, "confirm_s": 2}])
    out = []
    for f in range(30):  # 5 s at 6 FPS
        objs = [Obj("a", "person", box_at(0.3, 0.6))]
        if f % 6 != 5:
            objs.append(Obj("b", "person", box_at(0.5, 0.6)))
        out += rs.step(f, f / 6, objs)
    assert out == []  # current behaviour


# ---------- missing ----------

MISSING = {"id": "m", "type": "missing", "object_class": "person", "required_class": "helmet", "confirm_s": 1,
           "cooldown_s": 60}


def test_missing_helmet_flicker_does_not_fire() -> None:
    rs = RuleSet(None, [MISSING])
    out = []
    for f in range(60):
        objs = [Obj("p", "person", box_at(0.5, 0.8, 0.1, 0.4))]
        if f % 3 == 0:  # helmet detected every third frame (every 0.5 s)
            objs.append(Obj("h", "helmet", (0.48, 0.4, 0.52, 0.44)))
        out += rs.step(f, f / 6, objs)
    assert out == []


def test_missing_fires_once_per_cooldown_while_still_missing() -> None:
    rs = RuleSet(None, [{**MISSING, "cooldown_s": 5}])
    out = []
    for f in range(6 * 12):
        out += rs.step(f, f / 6, [Obj("p", "person", box_at(0.5, 0.8, 0.1, 0.4))])
    assert len(out) == 3  # t=1, 6, 11


def test_missing_re_identified_person_waits_for_the_cooldown() -> None:
    """When the tracker re-identifies a person (new id, same place), no new alert inside cooldown_s."""
    rs = RuleSet(None, [MISSING])
    out = []
    for f in range(60):
        tid = "p1" if f < 30 else "p2"
        out += rs.step(f, f / 6, [Obj(tid, "person", box_at(0.5, 0.8, 0.1, 0.4))])
        rs.forget_except({tid})
    assert len(out) == 1


# ---------- proximity ----------

PROX = {"id": "x", "type": "proximity", "object_class": "person", "other_class": "forklift", "confirm_s": 0.5,
        "cooldown_s": 10}


def test_proximity_same_track_id_in_both_classes_is_still_a_pair() -> None:
    # Track ids are global on the server and the edge ("t1", "t2"...), but nothing forbids equal ids across classes.
    rs = RuleSet(None, [PROX])
    out = []
    for f in range(6):
        out += rs.step(f, f / 6, [Obj("1", "person", box_at(0.5, 0.8)), Obj("1", "forklift", (0.52, 0.6, 0.7, 0.85))])
    assert len(out) == 1, "an object of another class with the same id is skipped"


def test_proximity_many_pairs_one_event_each() -> None:
    """Per pair (dedupe_radius 0): every person-forklift pair alarms. By default: once per person's place."""
    lifts = [Obj(f"f{k}", "forklift", (0.05, 0.55, 0.95, 0.85)) for k in range(3)]

    def run(rule: dict, gap: float) -> int:
        rs = RuleSet(None, [rule])
        people = [Obj(f"p{k}", "person", box_at(0.1 + gap * k, 0.8)) for k in range(8)]
        return sum(len(rs.step(f, f / 6, people + lifts)) for f in range(6))

    assert run({**PROX, "dedupe_radius": 0}, 0.08) == 24
    assert run(PROX, 0.1) == 8, "8 people 0.1 apart: one alarm each, not one per forklift"


def test_proximity_same_class_is_rejected() -> None:
    """other_class == object_class would give two events (a->b and b->a) for one meeting."""
    with pytest.raises(ValueError, match="differ"):
        parse_rule({**PROX, "other_class": "person"})


def test_proximity_confirm_is_skipped_after_a_gap_with_no_frames_offline() -> None:
    """Offline: close for one frame at t=0, then no objects at all for 100 s, then close for one frame again. The
    empty sampled frames in between (the step comes from the other tracks, here every 6th frame) are stepped too,
    so the pair was not close for confirm_s: no event."""
    rule = {**PROX, "confirm_s": 3}
    tracks = [tr("p", "person", [(0, 0, 0.5, 0.8), (600, 100, 0.5, 0.8)]),
              Track("f", "forklift", [TrackPoint(0, 0, (0.52, 0.6, 0.7, 0.85)),
                                      TrackPoint(600, 100, (0.52, 0.6, 0.7, 0.85))]),
              tr("z", "helmet", [(6, 1, 0.1, 0.1), (12, 2, 0.1, 0.1)])]
    assert detect_rule_events(tracks, None, [rule]) == []


# ---------- memory on an endless stream ----------

def test_every_kind_stays_bounded_with_new_ids_forever() -> None:
    rules = [
        {"id": "z", "type": "zone_entry", "object_class": "person"},
        {"id": "d", "type": "dwell", "object_class": "person", "min_seconds": 1},
        {**LINE, "id": "l"},
        {**COUNT, "id": "c"},
        {**MISSING, "id": "m"},
        {**PROX, "id": "x"},
    ]
    rs = RuleSet(ZONE, rules)
    for f in range(20000):
        live = {f"p{f}", f"f{f}"}
        y = 0.4 if f % 2 else 0.7
        rs.step(f, f / 6, [Obj(f"p{f}", "person", box_at(0.6, y)), Obj(f"f{f}", "forklift", (0.55, 0.5, 0.7, 0.8))])
        rs.forget_except(live)
    sizes = []
    for r in rs.rules:
        for k, v in vars(r).items():
            if k not in ("rule", "totals") and isinstance(v, (dict, set, list)):
                sizes.append(len(v))
        if hasattr(r, "machine"):
            sizes += [len(r.machine._states), len(r.machine._recent)]
    assert max(sizes) <= 4, sizes


# ---------- validation ----------

@pytest.mark.parametrize("bad", [
    {"type": "dwell", "object_class": "person", "min_seconds": math.nan},
    {"type": "dwell", "object_class": "person", "min_seconds": math.inf},
    {"type": "line_cross", "object_class": "person", "line": [[math.nan, 0.5], [0.8, 0.5]]},
    {"type": "count", "object_class": "person", "min_count": 10 ** 400},
    {"type": "count", "object_class": "person", "min_count": True},
    {"type": "count", "object_class": "person", "min_count": "3"},
    {"type": "proximity", "object_class": "person"},
    {"type": "missing", "object_class": "person", "required_class": " person "},
    {"type": "zone_entry", "object_class": "person", "line": [[0, 0], [1, 1]]},
    {"type": "dwell", "object_class": "x" * 61},
    {"type": "dwell", "object_class": "person", "id": "a b"},
    {"type": "dwell", "object_class": "person", "id": "x" * 21},
    {"type": "dwell", "object_class": "person", "name": 5},
    {"type": None, "object_class": "person"},
])
def test_bad_rules_are_rejected(bad: dict) -> None:
    with pytest.raises(ValueError):
        parse_rule(bad)


def test_non_ascii_ids_are_rejected() -> None:
    for rid in ("р1", "r²", "١٢"):
        with pytest.raises(ValueError, match="id"):
            parse_rule({"type": "dwell", "object_class": "person", "id": rid})


def test_falsy_values_of_the_wrong_type_are_rejected() -> None:
    for bad in ({"id": 0}, {"name": []}, {"id": ""}):
        with pytest.raises(ValueError):
            parse_rule({"type": "dwell", "object_class": "person", **bad}, 4)
    assert parse_rule({"type": "dwell", "object_class": "person", "name": None}, 4)["id"] == "r5"


def test_parse_rules_rejects_a_non_list_and_too_many() -> None:
    with pytest.raises(ValueError):
        parse_rules({"a": 1})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        parse_rules([{"type": "count", "object_class": "p", "id": f"r{i}"} for i in range(21)])


def test_zone_rule_without_zone_cannot_build_a_ruleset() -> None:
    with pytest.raises(ValueError):
        RuleSet(None, [{"type": "dwell", "object_class": "person"}])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

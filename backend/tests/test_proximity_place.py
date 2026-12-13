"""Person near a vehicle: a new id at the same place carries the situation on instead of alarming again, and the
"only while the vehicle moves" option."""

from __future__ import annotations

import pytest

from cognitix.events import Obj, RuleSet, parse_rule

FORK = (0.50, 0.40, 0.70, 0.70)


def _person(x: float, y: float = 0.70) -> tuple[float, float, float, float]:
    return (x - 0.03, y - 0.20, x + 0.03, y)  # bottom centre at (x, y)


def _rules(**kw: object) -> RuleSet:
    rule = {"id": "near", "type": "proximity", "object_class": "person", "other_class": "forklift",
            "max_distance": 0.05, "confirm_s": 0.5, "cooldown_s": 10, **kw}
    return RuleSet(None, [rule])


def _run(rs: RuleSet, frames: list[tuple[float, list[Obj]]]) -> list[float]:
    out = []
    for k, (t, objs) in enumerate(frames):
        out += [e.t for e in rs.step(k, t, objs)]
    return out


def _stay(t0: float, t1: float, person_id: str, fork_id: str = "f1", x: float = 0.48, step: float = 0.2,
          fork: tuple[float, float, float, float] = FORK) -> list[tuple[float, list[Obj]]]:
    n = int(round((t1 - t0) / step))
    return [(round(t0 + i * step, 3), [Obj(person_id, "person", _person(x)), Obj(fork_id, "forklift", fork)])
            for i in range(n)]


def test_a_new_person_id_at_the_same_place_does_not_alarm_again() -> None:
    frames = _stay(0, 4, "p1") + _stay(4, 9, "p2")  # the tracker renamed the person at 4 s
    assert _run(_rules(), frames) == [0.6]
    assert _run(_rules(dedupe_radius=0), frames) == [0.6, 4.6], "per pair, as before"


def test_a_new_vehicle_id_at_the_same_place_does_not_alarm_again() -> None:
    frames = _stay(0, 4, "p1", "f1") + _stay(4, 9, "p1", "f2")
    assert _run(_rules(), frames) == [0.6]


def test_the_situation_reminds_on_the_cooldown_of_the_event_it_continues() -> None:
    # renamed at 4 s; the reminder comes 10 s after the first alarm, as it would have without the new id
    frames = _stay(0, 4, "p1") + _stay(4, 12, "p2")
    assert _run(_rules(), frames) == [0.6, 10.6]


def test_another_place_alarms_at_once() -> None:
    far = _stay(2, 4, "p2", x=0.72)  # the forklift's other side, 0.24 away from the first person
    frames = [(t, a + b) for (t, a), (_, b) in zip(_stay(2, 4, "p1"), far)]
    assert sorted(_run(_rules(), _stay(0, 2, "p1") + frames)) == [0.6, 2.6]


def test_a_gap_forgets_the_places() -> None:
    rs = _rules()
    assert _run(rs, _stay(0, 2, "p1")) == [0.6]
    rs.gap()
    assert [e.t for k, (t, objs) in enumerate(_stay(2, 4, "p2")) for e in rs.step(100 + k, t, objs)] == [2.6]


def _moving(t0: float, t1: float, speed: float, step: float = 0.2) -> list[tuple[float, list[Obj]]]:
    out = []
    for i in range(int(round((t1 - t0) / step))):
        t = round(t0 + i * step, 3)
        dx = speed * t
        fork = (FORK[0] + dx, FORK[1], FORK[2] + dx, FORK[3])
        out.append((t, [Obj("p1", "person", _person(0.48 + dx)), Obj("f1", "forklift", fork)]))
    return out


def test_only_while_the_vehicle_moves() -> None:
    assert _run(_rules(other_min_speed=0.02), _stay(0, 5, "p1")) == [], "a parked forklift"
    got = _run(_rules(other_min_speed=0.02), _moving(0, 5, 0.05))
    assert got and got[0] >= 1.0, "speed is known after half a second, then confirm_s"
    assert _run(_rules(other_min_speed=0.1), _moving(0, 5, 0.05)) == [], "slower than asked"


def test_the_new_settings_are_checked() -> None:
    base = {"id": "near", "type": "proximity", "object_class": "person", "other_class": "forklift"}
    assert parse_rule(base)["dedupe_radius"] == 0.08 and parse_rule(base)["other_min_speed"] == 0.0
    for bad in ({"dedupe_radius": -0.1}, {"dedupe_radius": 0.6}, {"other_min_speed": 6}, {"other_min_speed": "x"}):
        with pytest.raises(ValueError):
            parse_rule({**base, **bad})


def test_one_person_between_two_vehicles_gets_one_alarm() -> None:
    fork2 = (0.26, 0.40, 0.46, 0.70)  # on the person's other side
    frames = [(round(i * 0.2, 3), [Obj("p1", "person", _person(0.48)), Obj("f1", "forklift", FORK),
                                   Obj("f2", "forklift", fork2)]) for i in range(10)]
    assert _run(_rules(), frames) == [0.6]
    assert _run(_rules(dedupe_radius=0), frames) == [0.6, 0.6]

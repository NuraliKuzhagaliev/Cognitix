"""QA of the proximity rule's place pause (dedupe_radius), "only while the other moves" (other_min_speed) and
event_bench.uncovered(). Real bugs are pinned as xfail(strict=True) with the reason."""

from __future__ import annotations

import random

import pytest

from cognitix import event_bench as B
from cognitix.events import MAX_RECENT, Obj, RuleEvent, RuleSet

FORK = (0.50, 0.40, 0.70, 0.70)
FORK2 = (0.26, 0.40, 0.46, 0.70)  # on the person's other side


def _person(x: float, y: float = 0.70) -> tuple[float, float, float, float]:
    return (x - 0.03, y - 0.20, x + 0.03, y)


def _rule(**kw: object) -> dict:
    return {"id": "near", "type": "proximity", "object_class": "person", "other_class": "forklift",
            "max_distance": 0.05, "confirm_s": 0.5, "cooldown_s": 10, **kw}


def _times(rs: RuleSet, frames: list[tuple[float, list[Obj]]], *, forget: bool = True) -> list[float]:
    """Steps like stream.RulesMonitor: the rule state of ids not in the frame is dropped after every step."""
    out: list[float] = []
    for k, (t, objs) in enumerate(frames):
        out += [round(e.t, 3) for e in rs.step(k, t, objs)]
        if forget:
            rs.forget_except({o.track_id for o in objs})
    return out


def _frames(t1: float, make, step: float = 0.2) -> list[tuple[float, list[Obj]]]:
    return [(round(i * step, 3), make(round(i * step, 3))) for i in range(int(round(t1 / step)))]


# ---------------------------------------------------------------------------------------------------------------------
# Old behaviour when both options are off: a reference implementation of the per-pair rule before the change.


class _OldProximity:
    def __init__(self, rule: dict) -> None:
        self.r, self.since, self.last = rule, {}, {}

    def step(self, t: float, objs: list[Obj]) -> list[tuple[float, str, str]]:
        r, out, close = self.r, [], set()
        others = [o for o in objs if o.object_class == r["other_class"]]
        for o in objs:
            if o.object_class != r["object_class"]:
                continue
            x1, y1, x2, y2 = o.box
            p = ((x1 + x2) / 2, y2)
            for other in others:
                ox1, oy1, ox2, oy2 = other.box
                dx, dy = max(ox1 - p[0], 0.0, p[0] - ox2), max(oy1 - p[1], 0.0, p[1] - oy2)
                if (dx * dx + dy * dy) ** 0.5 > r["max_distance"]:
                    continue
                pair = (o.track_id, other.track_id)
                close.add(pair)
                start = self.since.setdefault(pair, t)
                last = self.last.get(pair)
                if t - start >= r["confirm_s"] and (last is None or t - last >= r["cooldown_s"]):
                    self.last[pair] = t
                    out.append((t, o.track_id, other.track_id))
        for pair in [k for k in self.since if k not in close]:
            del self.since[pair]
        return out

    def forget_except(self, live: set[str]) -> None:
        for pair in [k for k in self.last if k[0] not in live or k[1] not in live]:
            del self.last[pair]

    def gap(self) -> None:
        self.since.clear()
        self.last.clear()


@pytest.mark.parametrize("seed", range(40))
def test_both_options_off_is_the_old_per_pair_rule(seed: int) -> None:
    rnd = random.Random(seed)
    ids = [f"p{i}" for i in range(4)] + [f"f{i}" for i in range(3)]
    pos = {i: (rnd.random(), rnd.random()) for i in ids}
    base = _rule(max_distance=rnd.choice([0.05, 0.15]), confirm_s=rnd.choice([0, 0.5, 2]),
                 cooldown_s=rnd.choice([0, 3, 10]))
    new, old = RuleSet(None, [{**base, "dedupe_radius": 0, "other_min_speed": 0}]), _OldProximity(base)
    t, got, want = 0.0, [], []
    for k in range(150):
        t = round(t + rnd.choice([0.2, 0.2, 0.5, 1.0, 3.0]), 3)
        objs = []
        for i in ids:
            if rnd.random() < 0.75:
                x, y = pos[i]
                pos[i] = x, y = x + rnd.uniform(-0.02, 0.02), y + rnd.uniform(-0.02, 0.02)
                box = (x - 0.02, y - 0.1, x + 0.02, y) if i[0] == "p" else (x - 0.1, y - 0.1, x + 0.1, y + 0.1)
                objs.append(Obj(i, "person" if i[0] == "p" else "forklift", box))
        op = rnd.choice([None] * 12 + ["gap", "forget"])
        if op == "gap":
            new.gap()
            old.gap()
        got += [(e.t, e.track_id, e.detail["other_track"]) for e in new.step(k, t, objs)]
        want += old.step(t, objs)
        if op == "forget":
            new.forget_except({o.track_id for o in objs})
            old.forget_except({o.track_id for o in objs})
    assert got == want


# ---------------------------------------------------------------------------------------------------------------------
# The inherited cooldown


def test_a_flickering_person_id_is_not_silenced_for_good() -> None:
    """The tracker renames the person every 4 s for a minute: reminders still come about every cooldown."""
    got = _times(RuleSet(None, [_rule()]), _frames(60, lambda t: [Obj(f"p{int(t // 4)}", "person", _person(0.48)),
                                                                  Obj("f1", "forklift", FORK)]))
    assert len(got) >= 5, got
    assert all(b - a <= 10 + 0.5 + 0.41 for a, b in zip(got, got[1:])), got


def test_a_continued_situation_never_reminds_before_the_cooldown_of_the_event_it_continues() -> None:
    got = _times(RuleSet(None, [_rule()]), _frames(30, lambda t: [Obj(f"p{int(t // 3)}", "person", _person(0.48)),
                                                                  Obj("f1", "forklift", FORK)]))
    assert got[0] == 0.6 and all(b - a >= 10 - 1e-9 for a, b in zip(got, got[1:])), got


def test_ids_dropped_and_back_at_the_same_place_do_not_alarm_again() -> None:
    rs = RuleSet(None, [_rule()])
    both = [Obj("p1", "person", _person(0.48)), Obj("f1", "forklift", FORK)]
    frames = [(round(i * 0.2, 3), both if not 10 <= i < 15 else []) for i in range(40)]  # gone 2.0-3.0 s
    assert _times(rs, frames) == [0.6]


def test_cooldown_zero_alarms_every_frame_as_before() -> None:
    frames = _frames(2, lambda t: [Obj("p1", "person", _person(0.48)), Obj("f1", "forklift", FORK)])
    assert len(_times(RuleSet(None, [_rule(cooldown_s=0, confirm_s=0)]), frames)) == len(frames)


def test_one_person_between_two_vehicles_gets_one_alarm_per_cooldown() -> None:
    got = _times(RuleSet(None, [_rule()]), _frames(25, lambda t: [Obj("p1", "person", _person(0.48)),
                                                                  Obj("f1", "forklift", FORK),
                                                                  Obj("f2", "forklift", FORK2)]))
    assert len(got) == 3, got  # about 0.6, 10.6, 20.6


def test_a_second_person_at_the_same_spot_gets_one_alarm_per_cooldown() -> None:
    def objs(t: float) -> list[Obj]:
        out = [Obj("p1", "person", _person(0.48)), Obj("f1", "forklift", FORK)]
        return out + ([Obj("p2", "person", _person(0.485))] if t >= 3 else [])

    got = _times(RuleSet(None, [_rule()]), _frames(25, objs))
    assert len(got) == 3, got


def test_the_recent_list_stays_bounded_without_new_pairs() -> None:
    rs = RuleSet(None, [_rule(cooldown_s=0, confirm_s=0)])
    for k in range(2 * MAX_RECENT):
        rs.step(k, k * 0.2, [Obj("p1", "person", _person(0.48)), Obj("f1", "forklift", FORK)])
    assert len(rs.rules[0].situations) <= MAX_RECENT


# ---------------------------------------------------------------------------------------------------------------------
# other_min_speed


def _moving(speed: float, *, vid=lambda t: "f1"):
    def objs(t: float) -> list[Obj]:
        dx = speed * t
        return [Obj("p1", "person", _person(0.48 + dx)),
                Obj(vid(t), "forklift", (FORK[0] + dx, FORK[1], FORK[2] + dx, FORK[3]))]
    return objs


def test_a_vehicle_id_switch_restarts_its_speed() -> None:
    got = _times(RuleSet(None, [_rule(other_min_speed=0.02, dedupe_radius=0)]),
                 _frames(8, _moving(0.05, vid=lambda t: "f1" if t < 4 else "f2")))
    assert got[0] >= 1.0 and any(t >= 4 + 0.5 + 0.5 - 1e-9 for t in got[1:]), got
    assert not any(4 <= t < 5 - 1e-9 for t in got), got


def test_the_path_memory_holds_live_vehicles_only() -> None:
    rs = RuleSet(None, [_rule(other_min_speed=0.02)])
    _times(rs, _frames(20, _moving(0.05, vid=lambda t: f"f{int(t)}")))
    assert set(rs.rules[0].path) <= {"f19"} and all(len(v) <= 6 for v in rs.rules[0].path.values())


def test_speed_does_not_span_a_gap() -> None:
    rs = RuleSet(None, [_rule(other_min_speed=0.02, dedupe_radius=0, cooldown_s=0, confirm_s=0)])
    frames = _frames(3, _moving(0.05))
    assert _times(rs, frames[:10])  # moving and close: alarms
    rs.gap()
    after = _times(rs, frames[10:12])  # 0.2 s after the gap: speed unknown
    assert after == []


def test_moving_vehicle_is_seen_at_a_slow_sampling_rate() -> None:
    step = 30 / 29.97  # 1.001 s
    got = _times(RuleSet(None, [_rule(other_min_speed=0.02, confirm_s=0)]), _frames(12, _moving(0.05), step=step))
    assert got


# ---------------------------------------------------------------------------------------------------------------------
# event_bench.uncovered()


def _ev(rule: str, t: float, anchor: tuple[float, float] | None = (0.5, 0.5), kind: str = "proximity") -> RuleEvent:
    return RuleEvent(rule, kind, "x", "person", int(t * 5), t, anchor)


RULES = [{"id": "near", "type": "proximity", "object_class": "person", "other_class": "forklift"},  # cooldown 10
         {"id": "crowd", "type": "count", "object_class": "person", "area": "frame"},
         {"id": "enter", "type": "zone_entry", "object_class": "person", "cooldown_s": 0}]


def test_uncovered_uses_the_parsed_default_cooldown() -> None:
    m = B.Matched([], [_ev("near", 8.0, (0.55, 0.5))], [_ev("near", 0.0)])
    assert B.uncovered(m, RULES, tol_s=2, radius=0.1) == {"missed_uncovered": 0, "false_alarms_uncovered": 0}
    far = B.Matched([], [_ev("near", 10.5)], [_ev("near", 0.0)])
    assert B.uncovered(far, RULES, tol_s=2, radius=0.1) == {"missed_uncovered": 1, "false_alarms_uncovered": 1}


def test_uncovered_count_rules_have_no_place_and_short_windows() -> None:
    m = B.Matched([], [_ev("crowd", 1.5, None, "count")], [_ev("crowd", 0.0, None, "count")])
    assert B.uncovered(m, RULES, tol_s=2, radius=0.1) == {"missed_uncovered": 0, "false_alarms_uncovered": 0}
    m = B.Matched([], [_ev("enter", 2.5, kind="zone_entry")], [_ev("enter", 0.0, kind="zone_entry")])
    assert B.uncovered(m, RULES, tol_s=2, radius=0.1) == {"missed_uncovered": 1, "false_alarms_uncovered": 1}


def test_uncovered_does_not_mix_rules_and_counts_events_not_situations() -> None:
    other_rule = B.Matched([], [_ev("enter", 0.5, kind="zone_entry")], [_ev("near", 0.0)])
    assert B.uncovered(other_rule, RULES, tol_s=2, radius=0.1)["missed_uncovered"] == 1
    # one 30 s situation missed altogether: its three reminders count three times
    whole = B.Matched([], [], [_ev("near", 0.0), _ev("near", 10.0), _ev("near", 20.0)])
    assert B.uncovered(whole, RULES, tol_s=2, radius=0.1)["missed_uncovered"] == 3
    # a matched pipeline event covers a nearby miss
    pair = (_ev("near", 30.0), _ev("near", 30.0))
    assert B.uncovered(B.Matched([pair], [], [_ev("near", 25.0)]), RULES, tol_s=2, radius=0.1)["missed_uncovered"] == 0


# ---------------------------------------------------------------------------------------------------------------------
# API round trip of the editor's checkbox value

from fastapi.testclient import TestClient  # noqa: E402

from test_rules_api import pid  # noqa: E402,F401  (fixture)
from test_route import client  # noqa: E402,F401  (fixture)


def test_other_min_speed_round_trips_through_the_rules_api(client: TestClient, pid: str) -> None:  # noqa: F811
    rule = {"id": "r1", "type": "proximity", "object_class": "person", "other_class": "forklift"}
    assert client.put(f"/api/projects/{pid}/rules", json={"rules": [{**rule, "other_min_speed": 0.02}]}).status_code == 200
    saved = client.get(f"/api/projects/{pid}").json()["rules"][0]
    assert saved["other_min_speed"] == 0.02 and saved["dedupe_radius"] == 0.08
    client.put(f"/api/projects/{pid}/rules", json={"rules": [{**saved, "other_min_speed": 0}]})
    assert client.get(f"/api/projects/{pid}").json()["rules"][0]["other_min_speed"] == 0.0
    bad = client.put(f"/api/projects/{pid}/rules", json={"rules": [{**rule, "other_min_speed": -1}]})
    assert bad.status_code in (400, 422)

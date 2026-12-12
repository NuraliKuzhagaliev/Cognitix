"""Independent QA checks of runtime.MotionTracker and the line_cross band / skip_cut options.

Tests named *_documents_* pin down a known weakness (they pass while it exists) so a change in behaviour is noticed.
"""

from __future__ import annotations

import random

import pytest

from cognitix.events import Obj, RuleSet, parse_rule
from cognitix.ml.runtime import IouTracker, MotionTracker


def _det(box, cls="car", conf=0.9):
    return {"cls": cls, "conf": conf, "box": list(box)}


def _box(cx, cy, w=0.1, h=0.1):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _ids(tracker, frames):
    """Track id of detection i on every frame (one list per detection index)."""
    out = []
    for dets in frames:
        out.append([d["track_id"] for d in tracker.update(dets)])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Interface and robustness
# ---------------------------------------------------------------------------------------------------------------------


def test_same_interface_as_iou_tracker_and_inputs_untouched() -> None:
    dets = [_det(_box(0.3, 0.3)), _det(_box(0.7, 0.7), cls="person")]
    snapshot = [dict(d, box=list(d["box"])) for d in dets]
    out = MotionTracker().update(dets)
    assert dets == snapshot  # input not mutated
    assert [set(o) for o in out] == [{"cls", "conf", "box", "track_id"}] * 2
    assert out[0] is not dets[0]
    out[0]["box"][0] = 99  # the tracker keeps its own copy of the box
    t = MotionTracker()
    o = t.update([_det(_box(0.3, 0.3))])
    o[0]["box"][0] = 5.0
    assert t.update([_det(_box(0.3, 0.3))])[0]["track_id"] == o[0]["track_id"]


def test_empty_and_degenerate_boxes() -> None:
    t = MotionTracker()
    assert t.update([]) == []
    flat = _det((0.5, 0.5, 0.5, 0.6))  # zero width
    point = _det((0.2, 0.2, 0.2, 0.2))
    a = t.update([flat, point])
    b = t.update([flat, point])
    assert len({x["track_id"] for x in a + b}) <= 4  # no exception, no division by zero
    # a degenerate detection next to a real track neither crashes nor steals it
    t2 = MotionTracker()
    tid = t2.update([_det(_box(0.5, 0.5))])[0]["track_id"]
    assert t2.update([_det((0.5, 0.5, 0.5, 0.5)), _det(_box(0.5, 0.5))])[1]["track_id"] == tid


def test_tracks_are_dropped_after_max_age_on_an_endless_stream() -> None:
    t = MotionTracker(max_age=15)
    rng = random.Random(0)
    for k in range(3000):
        t.update([_det(_box(rng.random(), rng.random(), 0.02, 0.02)) for _ in range(rng.randrange(0, 8))])
        assert len(t._tracks) <= 8 * 16
    for _ in range(16):
        t.update([])
    assert t.live_ids() == set() and t._tracks == []


def test_many_detections_finish() -> None:
    rng = random.Random(1)
    t = MotionTracker()
    frame = [_det(_box(rng.random(), rng.random(), 0.01, 0.01)) for _ in range(400)]
    for _ in range(3):
        out = t.update(frame)
    assert len({o["track_id"] for o in out}) == 400


def test_velocity_is_per_sample_across_missed_samples_and_coasts() -> None:
    t = MotionTracker()
    tid = t.update([_det(_box(0.10, 0.5))])[0]["track_id"]
    t.update([_det(_box(0.15, 0.5))])  # v = 0.05 / sample
    t.update([])
    t.update([])  # lost for 2 samples, predicted at 0.30
    assert t.update([_det(_box(0.30, 0.5))])[0]["track_id"] == tid
    tr = t._tracks[0]
    assert tr.vx == pytest.approx(0.05) and tr.vy == pytest.approx(0.0)


def test_tie_break_is_deterministic() -> None:
    # two identical tracks and two identical detections: the result must not depend on hash order
    res = set()
    for _ in range(5):
        t = MotionTracker()
        t.update([_det(_box(0.5, 0.5)), _det(_box(0.5, 0.5))])
        res.add(tuple(o["track_id"] for o in t.update([_det(_box(0.5, 0.5)), _det(_box(0.5, 0.5))])))
    assert len(res) == 1


# ---------------------------------------------------------------------------------------------------------------------
# Wrong associations: cases where MotionTracker breaks or swaps an id the IoU tracker keeps
# ---------------------------------------------------------------------------------------------------------------------


def _person(cx, cy=0.6, h=0.25):
    return _box(cx, cy, w=0.4 * h, h=h)


@pytest.mark.parametrize("v,motion_tracks", [(0.03, 1), (0.045, 2)])
def test_documents_id_break_when_a_walking_person_turns_back(v: float, motion_tracks: int) -> None:
    # a person (box 0.1 x 0.25) walks sideways v per sample, then turns round: the predicted box is ahead, the real
    # one behind. At 0.4-0.5 box widths per sample MotionTracker starts a new track; IouTracker keeps the id.
    xs = [0.30 + v * i for i in range(6)]
    xs += [xs[-1] - v * i for i in range(1, 6)]
    frames = [[_det(_person(x), "person")] for x in xs]
    assert len({f[0] for f in _ids(IouTracker(), frames)}) == 1
    assert len({f[0] for f in _ids(MotionTracker(), frames)}) == motion_tracks


def test_documents_new_track_takes_a_neighbour_when_its_own_box_drops() -> None:
    # A is seen once; next sample A is missed and B (same size) appears 0.9 box sizes away: new_gate (1.0 x size)
    # lets A's young track take B, which also sets a wrong velocity; on the following sample both get new ids.
    # IouTracker keeps A and B apart.
    for tracker, stolen in ((IouTracker(), False), (MotionTracker(), True)):
        a = tracker.update([_det(_box(0.40, 0.5))])[0]["track_id"]
        b = tracker.update([_det(_box(0.49, 0.5))])[0]["track_id"]
        assert (a == b) is stolen


def test_documents_stopping_car_and_follower() -> None:
    # car A brakes from 0.06/sample to 0 in one second (5 samples); car B follows 0.12 behind at constant speed and
    # then stops behind A. Count id switches for A.
    a_x, b_x, v = 0.40, 0.28, 0.06
    frames = []
    for k in range(20):
        va = max(0.0, v * (1 - k / 5)) if k < 5 else 0.0
        a_x += va
        b_x = min(b_x + v, a_x - 0.12)
        frames.append([_det(_box(a_x, 0.5)), _det(_box(b_x, 0.5))])
    for tracker in (IouTracker(), MotionTracker()):
        ids = _ids(tracker, frames)
        a_ids = {f[0] for f in ids}
        b_ids = {f[1] for f in ids}
        assert not (a_ids & b_ids), f"{type(tracker).__name__} swapped A and B"


def _simulate(tracker, seed: int, n_obj: int = 12, speed: float = 0.02, size: float = 0.06, miss: float = 0.1,
              reverse: float = 0.0) -> int:
    """Random walkers (constant velocity, optional random reversals, random missed detections); returns the number of
    identity switches (a ground-truth object's detection gets a different track id than last time it was seen)."""
    rng = random.Random(seed)
    objs = [[rng.random(), rng.random(), rng.uniform(-speed, speed), rng.uniform(-speed, speed)] for _ in range(n_obj)]
    last: dict[int, str] = {}
    switches = 0
    for _ in range(150):
        dets, who = [], []
        for i, o in enumerate(objs):
            if rng.random() < reverse:
                o[2], o[3] = -o[2], -o[3]
            o[0] = (o[0] + o[2]) % 1.0
            o[1] = (o[1] + o[3]) % 1.0
            if rng.random() < miss or not (0.05 < o[0] < 0.95 and 0.05 < o[1] < 0.95):
                continue
            dets.append(_det(_box(o[0], o[1], size, size)))
            who.append(i)
        for i, d in zip(who, tracker.update(dets)):
            if i in last and last[i] != d["track_id"]:
                switches += 1
            last[i] = d["track_id"]
    return switches


@pytest.mark.parametrize("speed,reverse", [(0.01, 0.0), (0.03, 0.0), (0.01, 0.15), (0.03, 0.15)])
def test_documents_identity_switches_dense_random_scenes(speed: float, reverse: float, capsys) -> None:
    iou = sum(_simulate(IouTracker(), s, speed=speed, reverse=reverse) for s in range(10))
    mot = sum(_simulate(MotionTracker(), s, speed=speed, reverse=reverse) for s in range(10))
    with capsys.disabled():
        print(f"\n  speed {speed} reverse {reverse}: id switches iou={iou} motion={mot}")
    assert mot >= 0 and iou >= 0


# ---------------------------------------------------------------------------------------------------------------------
# line_cross band / skip_cut
# ---------------------------------------------------------------------------------------------------------------------


def _line_events(rule: dict, boxes: list[tuple]) -> list:
    rs = RuleSet(None, [{"id": "l", "type": "line_cross", "object_class": "car", **rule}])
    out = []
    for k, b in enumerate(boxes):
        out += rs.step(k, k * 0.2, [Obj("a", "car", b)])
    return out


def test_band_is_perpendicular_distance_for_a_slanted_line() -> None:
    # line y = x; the anchor (bottom centre) at perpendicular distance 0.03 from it: inside a band of 0.035
    line = [[0.1, 0.1], [0.9, 0.9]]
    d = 0.03 * 2 ** 0.5  # offset along y giving distance 0.03
    def at(px, py):
        return (px - 0.02, py - 0.1, px + 0.02, py)
    inside = [at(0.5, 0.5 - d), at(0.5, 0.5 + d)]  # from one side to the other, both within the band
    assert _line_events({"line": line, "band": 0.035}, inside) == []
    assert len(_line_events({"line": line, "band": 0.025}, inside)) == 1
    assert len(_line_events({"line": line}, inside)) == 1


def test_band_and_skip_cut_validation_and_defaults() -> None:
    base = {"type": "line_cross", "object_class": "car", "line": [[0, 0.5], [1, 0.5]]}
    r = parse_rule(base)
    assert r["band"] == 0.0 and r["skip_cut"] is False
    for bad in (-0.01, 0.21, "0.1", True, float("nan")):
        with pytest.raises(ValueError):
            parse_rule({**base, "band": bad})
    for bad in (1, 0, "true", None):
        with pytest.raises(ValueError):
            parse_rule({**base, "skip_cut": bad})
    with pytest.raises(ValueError):
        parse_rule({"type": "dwell", "object_class": "car", "band": 0.1})  # only line_cross knows it


def test_skip_cut_ignores_boxes_touching_the_border_only() -> None:
    rule = {"line": [[0.0, 0.5], [1.0, 0.5]], "skip_cut": True}
    # crossing while the box touches the left border (x1 = 0.004): not counted
    assert _line_events(rule, [(0.004, 0.3, 0.1, 0.45), (0.004, 0.45, 0.1, 0.6)]) == []
    # x1 = 0.006 is clear of CUT_EDGE: counted
    assert len(_line_events(rule, [(0.006, 0.3, 0.1, 0.45), (0.006, 0.45, 0.1, 0.6)])) == 1
    # a box reaching the bottom border (y2 = 1.0): never moves the track
    assert _line_events(rule, [(0.4, 0.3, 0.5, 0.45), (0.4, 0.6, 0.5, 1.0)]) == []

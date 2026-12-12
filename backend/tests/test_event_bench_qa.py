"""Independent QA checks of the event benchmark (backend/cognitix/event_bench.py).

Tests marked xfail(strict=True) document confirmed defects: they pass once the defect is fixed (and then must be
un-marked).
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from cognitix import event_bench as B
from cognitix.events import Obj, RuleEvent
from cognitix.ml.runtime import Letterbox, decode_output
from cognitix.ml.stream import RulesMonitor

ZONE = {"name": "road", "points": [[0.2, 0.45], [0.8, 0.45], [0.95, 0.95], [0.05, 0.95]]}
RULES = [
    {"id": "line", "type": "line_cross", "object_class": "vehicle", "line": [[0.0, 0.65], [1.0, 0.65]],
     "direction": "both"},
    {"id": "enter", "type": "zone_entry", "object_class": "vehicle"},
    {"id": "dwell", "type": "dwell", "object_class": "vehicle", "min_seconds": 3},
    {"id": "jam", "type": "count", "object_class": "vehicle", "min_count": 3, "area": "zone", "confirm_s": 1},
]


def _ev(rule: str, t: float, anchor=(0.5, 0.5), **detail) -> RuleEvent:
    return RuleEvent(rule, "line_cross", "t", "vehicle", int(t * 5), t, anchor, detail)


# ---------------------------------------------------------------------------------------------------------------------
# Detection cache: conf >= 0.1 cached, filtered at 0.25 == running the detector at 0.25
# ---------------------------------------------------------------------------------------------------------------------


def _random_head(rng: np.random.Generator, n: int, nc: int) -> np.ndarray:
    cx = rng.uniform(0, 640, n)
    cy = rng.uniform(80, 560, n)
    w = rng.uniform(5, 200, n)
    h = rng.uniform(5, 200, n)
    # clusters of overlapping boxes so NMS has work to do
    k = n // 2
    cx[k:] = cx[:n - k] + rng.normal(0, 8, n - k)
    cy[k:] = cy[:n - k] + rng.normal(0, 8, n - k)
    scores = rng.uniform(0, 0.6, (nc, n))
    return np.vstack([cx, cy, w, h, scores])[None].astype(np.float32)


@pytest.mark.parametrize("seed", range(30))
def test_cached_low_conf_then_filter_equals_live_threshold(seed: int) -> None:
    rng = np.random.default_rng(seed)
    nc = 3
    out = _random_head(rng, 400, nc)
    lb = Letterbox(ratio=640 / 1920, pad_x=0.0, pad_y=140.0, orig_w=1920, orig_h=1080)
    classes = ["a", "b", "c"][:nc]
    live = decode_output(out, lb, classes, 0.25, 0.45)
    cached = [d for d in decode_output(out, lb, classes, 0.1, 0.45) if d["conf"] >= 0.25]

    def key(d):
        return (d["cls"], tuple(d["box"]))

    # rounding to 4 decimals can only add a box with score in [0.24995, 0.25): none expected for random floats
    assert sorted(map(key, live)) == sorted(map(key, cached))


@pytest.mark.xfail(strict=True, reason="cache stores conf rounded to 4 decimals: 0.24996 becomes 0.25 and passes")
def test_rounded_conf_does_not_let_a_sub_threshold_box_through() -> None:
    out = np.zeros((1, 5, 1), np.float32)
    out[0, :, 0] = [320, 320, 50, 50, 0.24996]
    lb = Letterbox(ratio=1.0, pad_x=0.0, pad_y=0.0, orig_w=640, orig_h=640)
    live = decode_output(out, lb, ["v"], 0.25, 0.45)
    cached = [d for d in decode_output(out, lb, ["v"], 0.1, 0.45) if float(d["conf"]) >= 0.25]
    assert live == cached


# ---------------------------------------------------------------------------------------------------------------------
# pipeline_events mirrors stream.RulesMonitor
# ---------------------------------------------------------------------------------------------------------------------


class _ReplayDetector:
    def __init__(self, frames: list[list[dict]]) -> None:
        self.frames = frames
        self.i = 0

    def detect(self, _img) -> list[dict]:
        out = self.frames[self.i]
        self.i += 1
        return [dict(d) for d in out]


def _random_scene(seed: int, n_frames: int = 400) -> tuple[B.Clip, dict[int, list[dict]]]:
    """Vehicles driving down through zone and line, with detection dropouts and spurious boxes."""
    rng = random.Random(seed)
    frames = list(range(1, n_frames * 5, 5))
    cars = []
    for _ in range(25):
        start = rng.randrange(0, n_frames - 20)
        cars.append((start, rng.uniform(0.05, 0.85), rng.uniform(0.005, 0.03), rng.uniform(0.05, 0.12)))
    dets: dict[int, list[dict]] = {}
    for k, f in enumerate(frames):
        row = []
        for start, x, v, size in cars:
            age = k - start
            if age < 0:
                continue
            y2 = 0.3 + v * age
            if y2 > 1.05:
                continue
            if rng.random() < 0.1:  # missed detection
                continue
            row.append({"cls": "vehicle", "conf": round(rng.uniform(0.2, 0.95), 4),
                        "box": [x, max(0.0, y2 - size), x + size, min(1.0, y2)]})
        if rng.random() < 0.05:  # spurious box
            x, y = rng.random() * 0.9, rng.random() * 0.9
            row.append({"cls": "vehicle", "conf": 0.3, "box": [x, y, x + 0.05, y + 0.05]})
        if row:
            dets[f] = row
    clip = B.Clip("c", "cam", 25.0, 5, frames, {})
    return clip, dets


@pytest.mark.parametrize("seed", range(10))
def test_pipeline_events_equal_rules_monitor(seed: int) -> None:
    clip, dets = _random_scene(seed)
    from cognitix.ml.runtime import zone_from_dict

    got = B.pipeline_events(clip, dets, zone_from_dict(ZONE), RULES, min_h=0.0, conf=0.25)
    # RulesMonitor sees what a detector running at conf 0.25 returns, frame by frame (empty frames included)
    live = [[d for d in dets.get(f, []) if d["conf"] >= 0.25] for f in clip.frames]
    mon = RulesMonitor(_ReplayDetector(live), ZONE, RULES)  # type: ignore[arg-type]
    seen = []
    for n, f in enumerate(clip.frames):
        for ev in mon.update(np.zeros((4, 4, 3), np.uint8), n, clip.t(f)):
            seen.append((ev["rule_id"], ev.get("track_id"), round(clip.t(f), 6),
                         tuple(ev["anchor"]) if "anchor" in ev else None))
    mine = [(e.rule_id, e.track_id, round(e.t, 6), tuple(round(v, 4) for v in e.anchor) if e.anchor else None)
            for e in got]
    assert len(got) > 5
    assert mine == seen


# ---------------------------------------------------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------------------------------------------------


def test_matching_finds_the_largest_one_to_one_assignment() -> None:
    ref = [_ev("r", 0.0), _ev("r", 1.0)]
    got = [_ev("r", 0.6), _ev("r", 2.9)]
    # r0<->g0 (0.6 s) and r1<->g1 (1.9 s) are both within tolerance; greedy takes r1<->g0 (0.4 s) first
    m = B.match_events(ref, got, tol_s=2.0)
    assert len(m.pairs) == 2


def test_count_event_without_anchor_matches_only_its_rule_and_by_time() -> None:
    ref = [RuleEvent("jam", "count", None, "vehicle", 50, 10.0, None, {})]
    got = [RuleEvent("crowd", "count", None, "vehicle", 50, 10.0, None, {}),
           RuleEvent("jam", "count", None, "vehicle", 55, 11.0, None, {})]
    m = B.match_events(ref, got)
    assert [(r.rule_id, g.rule_id, g.t) for r, g in m.pairs] == [("jam", "jam", 11.0)]
    assert [e.rule_id for e in m.false_alarms] == ["crowd"]


def test_anchor_none_on_one_side_skips_the_distance_check() -> None:
    m = B.match_events([_ev("r", 1.0, None)], [_ev("r", 1.0, (0.0, 0.0))], radius=0.01)
    assert len(m.pairs) == 1


def test_line_direction_must_match_and_missing_direction_does_not_match_a_direction() -> None:
    m = B.match_events([_ev("l", 1.0, direction="forward")], [_ev("l", 1.0)])
    assert not m.pairs and len(m.false_alarms) == 1 and len(m.missed) == 1


def test_per_rule_counts_add_up_to_overall() -> None:
    rng = random.Random(1)
    ref = [_ev(rng.choice("abc"), rng.uniform(0, 60), (rng.random(), rng.random())) for _ in range(80)]
    got = [_ev(rng.choice("abc"), rng.uniform(0, 60), (rng.random(), rng.random())) for _ in range(80)]
    m = B.match_events(ref, got, radius=0.3)
    clip = B.Clip("c", "cam", 25.0, 5, list(range(0, 1500, 5)), {})
    total = B.clip_result(clip, m)
    parts = [B.clip_result(clip, m, r) for r in "abc"]
    for fld in ("reference", "pipeline", "matched", "false_alarms", "missed"):
        assert getattr(total, fld) == sum(getattr(p, fld) for p in parts)
    assert total.reference == len(ref) and total.pipeline == len(got)
    assert all(r.rule_id == g.rule_id for r, g in m.pairs)


# ---------------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("k,lo,hi", [(1, 0.02532, 5.5716), (5, 1.6235, 11.6683), (100, 81.364, 121.627)])
def test_garwood_reference_values(k: int, lo: float, hi: float) -> None:
    a, b = B.poisson_ci(k)
    assert a == pytest.approx(lo, rel=1e-3) and b == pytest.approx(hi, rel=1e-3)


def test_poisson_ci_large_count_does_not_underflow() -> None:
    a, b = B.poisson_ci(900)  # detrac-B-model has 807 false alarms
    assert 840 < a < 900 < b < 965


def test_wilson_reference_value() -> None:
    lo, hi = B.wilson_ci(262, 1585)
    assert lo == pytest.approx(0.1478, abs=5e-4) and hi == pytest.approx(0.1844, abs=5e-4)  # hand-computed


def test_bootstrap_resamples_whole_cameras() -> None:
    # all errors sit in one camera with two clips: the bootstrap must move both clips together
    rs = [B.ClipResult("a1", "A", 600, 10, 10, 0, 10, 10), B.ClipResult("a2", "A", 600, 10, 10, 0, 10, 10),
          B.ClipResult("b", "B", 1200, 10, 10, 10, 0, 0)]
    s = B.summarize(rs, n_boot=2000)
    lo, hi = s["fa_per_hour_ci_boot"]
    assert lo == 0.0 and hi == pytest.approx(60.0)  # only 0, 30 or 60 per hour are possible
    assert s["miss_rate_ci_boot"] == (0.0, 1.0)


def test_clip_seconds_overcounts_a_partial_last_step() -> None:
    # 101 annotated frames at 25 fps last 4.04 s; the clip claims len(frames) * step / fps
    xml = ('<sequence name="MVI_10001">' + "".join(
        f'<frame num="{n}"><target_list><target id="1"><box left="10" top="10" width="50" height="50"/></target>'
        f'</target_list></frame>' for n in range(1, 102)) + "</sequence>")
    clip, = B.detrac_clips(xml, fps=25, step=5)
    assert len(clip.frames) == 21 and clip.seconds == pytest.approx(4.2)  # 0.16 s more than the stretch


def test_dwell_forgets_an_object_filtered_out_for_long_on_both_sides() -> None:
    # A vehicle sits in the zone, is too small (min_h) for 30 s in the middle, then is seen again. Originally the
    # reference timer kept running through the gap (asymmetry found in QA); now both sides forget it after max_age.
    zone_rules = [{"id": "dwell", "type": "dwell", "object_class": "vehicle", "min_seconds": 20}]
    from cognitix.events import Zone
    zone = Zone(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    frames = list(range(0, 200 * 5, 5))  # 40 s
    gt = {}
    for k, f in enumerate(frames):
        small = 10 <= k < 160
        gt[f] = [Obj("a", "vehicle", (0.4, 0.5, 0.5, 0.505 if small else 0.6))]
    clip = B.Clip("c", "cam", 25.0, 5, frames, gt)
    ref = B.reference_events(clip, zone, zone_rules, min_h=0.02)
    got = B.pipeline_events(clip, B.oracle_detections(clip), zone, zone_rules, min_h=0.02)
    assert ref == [] and got == []


# ---------------------------------------------------------------------------------------------------------------------
# Re-check of the fixes (round 2)
# ---------------------------------------------------------------------------------------------------------------------


def _dwell_clip(small_from: int, small_to: int, n: int = 200) -> B.Clip:
    frames = list(range(0, n * 5, 5))
    gt = {f: [Obj("a", "vehicle", (0.4, 0.5, 0.5, 0.505 if small_from <= k < small_to else 0.6))]
          for k, f in enumerate(frames)}
    return B.Clip("c", "cam", 25.0, 5, frames, gt)


@pytest.mark.parametrize("gap,bridged", [(10, True), (15, True), (16, False), (40, False)])
def test_short_filtered_gap_is_bridged_and_long_one_forgotten_identically(gap: int, bridged: bool) -> None:
    # gap = samples the box is too small for the rules; the tracker still follows it on the pipeline side
    from cognitix.events import Zone
    zone = Zone(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    rules = [{"id": "dwell", "type": "dwell", "object_class": "vehicle", "min_seconds": 20}]
    clip = _dwell_clip(10, 10 + gap, n=10 + gap + 120)
    ref = B.reference_events(clip, zone, rules, min_h=0.02)
    got = B.pipeline_events(clip, B.oracle_detections(clip), zone, rules, min_h=0.02)
    assert [e.frame for e in ref] == [e.frame for e in got]
    # bridged: the timer started at sample 0 and fires 20 s (100 samples) later; forgotten: it restarts after the gap
    first = 0 if bridged else 10 + gap
    assert ref and ref[0].frame == max(first + 100, 10 + gap) * 5


def test_reference_forgets_at_the_same_sample_the_tracker_drops_a_track() -> None:
    # an object vanishes completely for `gap` samples: the reference recency and IouTracker(max_age) must agree
    from cognitix.ml.runtime import IouTracker
    for gap in (14, 15, 16, 17):
        tr = IouTracker(max_age=B.MAX_AGE)
        rec = B._Recent(B.MAX_AGE)
        box = {"cls": "v", "conf": 1.0, "box": [0.1, 0.1, 0.2, 0.2]}
        tid = tr.update([box])[0]["track_id"]
        rec.update(0, [tid])
        for k in range(1, gap + 1):
            tr.update([])
            assert (tid in tr.live_ids()) == (tid in rec.update(k, []))


def test_maximum_matching_survives_a_long_augmenting_chain() -> None:
    n = 1200
    ref = [_ev("r", float(i)) for i in range(n + 1)]
    got = [_ev("r", j + 0.6) for j in range(n)] + [_ev("r", n + 1.9)]
    assert len(B.match_events(ref, got).pairs) == n + 1


def test_maximum_matching_is_still_one_to_one_and_compatible() -> None:
    rng = random.Random(7)
    for _ in range(200):
        ref = [_ev(rng.choice("ab"), rng.uniform(0, 20), (rng.random(), rng.random())) for _ in range(12)]
        got = [_ev(rng.choice("ab"), rng.uniform(0, 20), (rng.random(), rng.random())) for _ in range(12)]
        m = B.match_events(ref, got, radius=0.4)
        assert len({id(r) for r, _ in m.pairs}) == len({id(g) for _, g in m.pairs}) == len(m.pairs)
        assert all(B._compatible(r, g, 2.0, 0.4) is not None for r, g in m.pairs)
        assert len(m.pairs) + len(m.false_alarms) == len(got) and len(m.pairs) + len(m.missed) == len(ref)


def test_same_place_sites_are_one_bootstrap_camera() -> None:
    assert {B.detrac_site(s) for s in ("MVI_39801", "MVI_39811", "MVI_39821")} == {"MVI_3980"}
    assert B.detrac_site("MVI_40751") == B.detrac_site("MVI_40732") == "MVI_4073"
    assert B.detrac_site("MVI_39511") == "MVI_3950" and B.detrac_site("MVI_40771") == "MVI_4077"


def test_detrac_left_out_frames_inside_a_sequence_are_empty_frames_of_one_clip() -> None:
    xml = ('<sequence name="MVI_10001">' + "".join(
        f'<frame num="{n}"><target_list><target id="{1 if n < 100 else 2}"><box left="10" top="10" width="50" '
        f'height="50"/></target></target_list></frame>' for n in list(range(1, 100)) + list(range(200, 300)))
        + "</sequence>")
    clip, = B.detrac_clips(xml, fps=25, step=5)
    assert clip.frames[0] == 1 and clip.frames[-1] == 296 and len(clip.frames) == 60
    assert all(f not in clip.gt for f in clip.frames if 100 <= f < 200)

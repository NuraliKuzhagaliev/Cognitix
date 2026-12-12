import pytest

from cognitix import event_bench as B
from cognitix.events import Obj, RuleEvent, Zone

DETRAC_XML = """<?xml version="1.0" encoding="utf-8"?>
<sequence name="MVI_40771">
  <ignored_region><box left="0" top="0" width="96" height="54"/></ignored_region>
  {frames}
</sequence>"""


def _frame(num: int, targets: list[tuple[int, float, float]]) -> str:
    t = "".join(f'<target id="{i}"><box left="{x}" top="{y}" width="96" height="54"/>'
                f'<attribute vehicle_type="bus"/></target>' for i, x, y in targets)
    return f'<frame density="{len(targets)}" num="{num}"><target_list>{t}</target_list></frame>'


def test_detrac_one_clip_with_left_out_frames_as_empty_road_and_every_step_sampled() -> None:
    frames = [_frame(n, [(1, 480, 270)]) for n in list(range(1, 101)) + list(range(201, 301))]
    clips = B.detrac_clips(DETRAC_XML.format(frames="".join(frames)), fps=25, step=5)
    clip, = clips
    assert clip.name == "MVI_40771" and clip.camera == "MVI_4077"
    assert clip.frames[:3] == [1, 6, 11] and clip.frames[-1] == 296
    assert 101 in clip.frames and 101 not in clip.gt  # a left-out frame is an empty frame
    assert clip.seconds == pytest.approx(60 * 5 / 25)
    obj = clip.gt[1][0]
    assert obj.object_class == "vehicle" and obj.track_id == "MVI_40771:1"
    assert obj.box == pytest.approx((0.5, 0.5, 0.6, 0.6))
    assert clip.ignore == [pytest.approx((0.0, 0.0, 0.1, 0.1))]


def test_detrac_too_short_sequence_and_places_with_two_prefixes() -> None:
    frames = [_frame(n, [(1, 480, 270)]) for n in range(1, 41)]
    assert B.detrac_clips(DETRAC_XML.format(frames="".join(frames)), fps=25, step=5, min_seconds=2.0) == []
    assert B.detrac_site("MVI_39811") == B.detrac_site("MVI_39801") == "MVI_3980"
    assert B.detrac_site("MVI_40751") == "MVI_4073" and B.detrac_site("MVI_39511") == "MVI_3950"


def test_detrac_rejects_entities() -> None:
    with pytest.raises(ValueError):
        B.detrac_clips('<!DOCTYPE x [<!ENTITY a "b">]><sequence name="x"/>')


def test_nvidia_boxes_of_one_camera() -> None:
    gt = {"0": [{"object type": "Person", "object id": 7,
                 "2d bounding box visible": {"Camera_0001": [192, 108, 384, 540], "Camera_0002": [0, 0, 10, 10]}},
                {"object type": "Robot", "object id": 1, "2d bounding box visible": {"Camera_0001": [0, 0, 5, 5]}},
                {"object type": "Forklift", "object id": 2, "2d bounding box visible": {"Camera_0002": [1, 1, 9, 9]}}],
          "3": [{"object type": "Forklift", "object id": 2,
                 "2d bounding box visible": {"Camera_0001": [960, 540, 960, 600]}}]}  # zero width: skipped
    boxes = B.nvidia_camera_boxes(gt, "Camera_0001")
    assert list(boxes) == [0]
    (tid, cls, box), = boxes[0]
    assert (tid, cls) == ("person:7", "person") and box == pytest.approx((0.1, 0.1, 0.2, 0.5))
    clip = B.nvidia_clip("W/Camera_0001", boxes, 12, fps=30, step=6)
    assert clip.frames == [0, 6] and list(clip.gt) == [0]


def test_keep_box_size_and_ignored_areas() -> None:
    assert B.keep_box((0.5, 0.5, 0.6, 0.6), [], 0.05)
    assert not B.keep_box((0.5, 0.5, 0.6, 0.53), [], 0.05)
    assert not B.keep_box((0.0, 0.0, 0.1, 0.1), [(0.0, 0.0, 0.2, 0.2)], 0.0)
    assert B.keep_box((0.15, 0.15, 0.4, 0.4), [(0.0, 0.0, 0.2, 0.2)], 0.0)  # centre outside the ignored area


LINE = [{"id": "line", "type": "line_cross", "object_class": "vehicle", "line": [[0.0, 0.5], [1.0, 0.5]]}]


def _moving_clip(ys: list[float], *, tid: str = "a", gaps: set[int] = frozenset()) -> B.Clip:
    frames = list(range(0, len(ys) * 5, 5))
    gt = {f: [Obj(tid, "vehicle", (0.4, y - 0.1, 0.5, y))] for f, y in zip(frames, ys) if f // 5 not in gaps}
    return B.Clip("c", "cam", 25.0, 5, frames, gt)


def test_reference_and_perfect_pipeline_agree() -> None:
    clip = _moving_clip([0.2 + 0.05 * i for i in range(15)])
    ref = B.reference_events(clip, None, LINE, min_h=0.0)
    got = B.pipeline_events(clip, B.oracle_detections(clip), None, LINE, min_h=0.0)
    assert len(ref) == 1 and len(got) == 1
    m = B.match_events(ref, got)
    assert len(m.pairs) == 1 and not m.false_alarms and not m.missed


def test_an_object_unseen_longer_than_the_tracker_keeps_it_is_new_on_both_sides() -> None:
    # Unseen for 20 samples (more than max_age 15), then past the line: the dataset still has the same id, but no
    # camera could know it is the same object, so neither side reports a crossing.
    ys = [0.3, 0.32, 0.34, 0.36] + [0.0] * 20 + [0.7, 0.72, 0.74]
    clip = _moving_clip(ys, gaps=set(range(4, 24)))
    assert B.reference_events(clip, None, LINE, min_h=0.0) == []
    assert B.pipeline_events(clip, B.oracle_detections(clip), None, LINE, min_h=0.0) == []


def test_a_short_gap_keeps_the_object_on_both_sides() -> None:
    ys = [0.3, 0.32, 0.34, 0.36] + [0.0] * 5 + [0.38, 0.4, 0.42, 0.44, 0.46, 0.48, 0.5, 0.52, 0.54]
    clip = _moving_clip(ys, gaps=set(range(4, 9)))
    assert len(B.reference_events(clip, None, LINE, min_h=0.0)) == 1
    assert len(B.pipeline_events(clip, B.oracle_detections(clip), None, LINE, min_h=0.0)) == 1


def _ev(rule: str, t: float, anchor=(0.5, 0.5), **detail) -> RuleEvent:
    return RuleEvent(rule, "line_cross", "t", "vehicle", int(t * 5), t, anchor, detail)


def test_matching_rules() -> None:
    ref = [_ev("r1", 10.0, direction="forward"), _ev("r1", 20.0), _ev("r2", 30.0, None)]
    got = [_ev("r1", 11.5, direction="forward"),  # match (1.5 s)
           _ev("r1", 20.5, (0.9, 0.9)),  # too far away
           _ev("r1", 20.5, direction="backward"),  # wrong direction
           _ev("r2", 32.5, None),  # too late
           _ev("r3", 10.0)]  # another rule
    m = B.match_events(ref, got, tol_s=2.0, radius=0.1)
    assert [(r.t, g.t) for r, g in m.pairs] == [(10.0, 11.5)]
    assert len(m.false_alarms) == 4 and [e.t for e in m.missed] == [20.0, 30.0]


def test_matching_is_one_to_one_and_closest_first() -> None:
    ref = [_ev("r", 10.0), _ev("r", 11.0)]
    got = [_ev("r", 10.9)]
    m = B.match_events(ref, got)
    assert [(r.t, g.t) for r, g in m.pairs] == [(11.0, 10.9)] and [e.t for e in m.missed] == [10.0]


def test_poisson_and_wilson_intervals() -> None:
    lo, hi = B.poisson_ci(0)
    assert lo == 0.0 and hi == pytest.approx(3.689, abs=1e-3)
    lo, hi = B.poisson_ci(10)
    assert lo == pytest.approx(4.795, abs=1e-3) and hi == pytest.approx(18.390, abs=1e-3)
    lo, hi = B.wilson_ci(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    assert B.wilson_ci(5, 10)[0] == pytest.approx(0.2366, abs=1e-3)


def test_summary_per_hour_and_bootstrap() -> None:
    rs = [B.ClipResult("a", "cam1", 1800, 10, 12, 8, 4, 2), B.ClipResult("b", "cam2", 1800, 10, 9, 9, 0, 1)]
    s = B.summarize(rs, n_boot=500)
    assert s["hours"] == 1.0 and s["false_alarms"] == 4 and s["fa_per_hour"] == 4.0
    assert s["miss_rate"] == pytest.approx(3 / 20) and s["precision"] == pytest.approx(17 / 21)
    lo, hi = s["fa_per_hour_ci_boot"]
    assert 0.0 <= lo <= 4.0 <= hi <= 8.0
    assert B.summarize(rs, n_boot=500) == s  # seeded


def test_zone_rules_run_on_reference_tracks() -> None:
    zone = Zone(((0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)))
    rules = [{"id": "in", "type": "zone_entry", "object_class": "vehicle"},
             {"id": "stay", "type": "dwell", "object_class": "vehicle", "min_seconds": 1}]
    clip = _moving_clip([0.2, 0.3, 0.4, 0.45, 0.6, 0.65, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7])
    kinds = sorted(e.rule_id for e in B.reference_events(clip, zone, rules, min_h=0.0))
    assert kinds == ["in", "stay"]

"""The cause matrix of the event benchmark: every false alarm and miss gets one likely cause, and the levels are
judged on the same reference events."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from cognitix import event_bench as B
from cognitix.events import Obj, RuleEvent

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_events  # noqa: E402

TOL, RADIUS, MIN_H = 2.0, 0.1, 0.02
BOX = (0.40, 0.40, 0.50, 0.60)


def _clip(gt: dict[int, list[Obj]], n: int = 60, step: int = 6, fps: float = 30.0) -> B.Clip:
    return B.Clip("c", "cam", fps, step, list(range(0, n * step, step)), gt)


def _ev(track: str | None, frame: int, rule: str = "enter", box: Any = BOX, fps: float = 30.0) -> RuleEvent:
    detail = {"box": list(box)} if box is not None else {}
    anchor = None if track is None else ((box[0] + box[2]) / 2, box[3])
    return RuleEvent(rule, "zone_entry", track, "person", frame, frame / fps, anchor, detail)


def _fa(e: RuleEvent, clip: B.Clip, trace: dict, reference: list[RuleEvent] | None = None,
        pairs: list | None = None) -> str:
    m = B.Matched(pairs or [], [e], [])
    return B.cause_of_false_alarm(e, clip, m, reference or [], trace, tol_s=TOL, radius=RADIUS, min_h=MIN_H)


def test_a_box_on_nothing_is_the_detector() -> None:
    clip = _clip({})
    e = _ev("p1", 30)
    assert _fa(e, clip, {30: [Obj("p1", "person", BOX)]}) == "detector"


def test_a_tiny_box_is_unjudged_not_the_detector() -> None:
    tiny = (0.40, 0.40, 0.45, 0.41)  # 1% of the frame high: the reference leaves such objects out
    assert _fa(_ev("p1", 30, box=tiny), _clip({}), {}) == "unjudged"


def test_a_second_report_of_a_matched_event_is_a_duplicate() -> None:
    clip = _clip({30: [Obj("g1", "person", BOX)], 36: [Obj("g1", "person", BOX)]})
    ref, first, second = _ev("g1", 30), _ev("p1", 30), _ev("p2", 36)
    two_boxes = {30: [Obj("p1", "person", BOX), Obj("p2", "person", BOX)]}  # one object, two tracks at once
    assert _fa(second, clip, two_boxes, [ref], pairs=[(ref, first)]) == "duplicate"
    one_box = {30: [Obj("p1", "person", BOX)], 36: [Obj("p2", "person", BOX)]}  # p2 took over later
    assert _fa(second, clip, one_box, [ref], pairs=[(ref, first)]) == "id_switch"


def test_a_pair_event_again_after_the_other_object_got_a_new_id_is_an_id_switch() -> None:
    fork = (0.55, 0.40, 0.75, 0.70)
    clip = _clip({30: [Obj("g1", "person", BOX), Obj("f1", "forklift", fork)],
                  360: [Obj("g1", "person", BOX), Obj("f1", "forklift", fork)]})
    ref = RuleEvent("near", "proximity", "g1", "person", 30, 1.0, (0.45, 0.6), {"box": list(BOX),
                    "other_track": "f1", "other_box": list(fork), "other_class": "forklift"})
    e = RuleEvent("near", "proximity", "p1", "person", 360, 12.0, (0.45, 0.6), {"box": list(BOX),
                  "other_track": "q2", "other_box": list(fork), "other_class": "forklift"})
    trace = {30: [Obj("p1", "person", BOX), Obj("q1", "forklift", fork)],
             360: [Obj("p1", "person", BOX), Obj("q2", "forklift", fork)]}
    assert _fa(e, clip, trace, [ref]) == "id_switch"
    trace_same = {30: [Obj("p1", "person", BOX), Obj("q2", "forklift", fork)],
                  360: [Obj("p1", "person", BOX), Obj("q2", "forklift", fork)]}
    assert _fa(e, clip, trace_same, [ref]) == "rule"
    no_fork = {**e.detail, "other_box": [0.0, 0.0, 0.05, 0.05]}
    assert _fa(RuleEvent("near", "proximity", "p1", "person", 360, 12.0, (0.45, 0.6), no_fork), clip, trace,
               [ref]) == "detector", "a pair with a box on nothing"


def test_a_new_id_on_an_object_that_already_fired_is_an_id_switch() -> None:
    clip = _clip({30: [Obj("g1", "person", BOX)], 180: [Obj("g1", "person", BOX)]})
    ref = _ev("g1", 30)
    trace = {30: [Obj("p1", "person", BOX)], 180: [Obj("p2", "person", BOX)]}
    assert _fa(_ev("p2", 180), clip, trace, [ref]) == "id_switch"
    # the same pipeline id as when the object fired before: not a switch, the rule fired twice
    trace_same = {30: [Obj("p2", "person", BOX)], 180: [Obj("p2", "person", BOX)]}
    assert _fa(_ev("p2", 180), clip, trace_same, [ref]) == "rule"


def test_a_found_object_without_a_reference_event_is_the_rule() -> None:
    clip = _clip({30: [Obj("g1", "person", BOX)]})
    assert _fa(_ev("p1", 30), clip, {30: [Obj("p1", "person", BOX)]}) == "rule"


def test_a_count_event_blames_the_detector_only_when_the_number_of_boxes_differs() -> None:
    gt = {30: [Obj("g1", "person", BOX), Obj("g2", "person", (0.1, 0.1, 0.2, 0.3))]}
    clip = _clip(gt)
    e = RuleEvent("crowd", "count", None, "person", 30, 1.0, None, {"count": 3})
    three = {30: [Obj("a", "person", BOX), Obj("b", "person", BOX), Obj("c", "person", BOX)]}
    assert _fa(e, clip, three) == "detector"
    two = {30: [Obj("a", "person", BOX), Obj("b", "person", BOX)]}
    assert _fa(e, clip, two) == "rule"


def _miss(m: RuleEvent, clip: B.Clip, trace: dict, pipeline: list[RuleEvent] | None = None) -> str:
    rules = {"enter": {"id": "enter", "type": "zone_entry"}, "dwell": {"id": "dwell", "min_seconds": 4}}
    return B.cause_of_miss(m, clip, pipeline or [], trace, rules, tol_s=TOL, min_h=MIN_H)


def _walk(frames: range, track: str = "g1") -> dict[int, list[Obj]]:
    return {f: [Obj(track, "person", BOX)] for f in frames}


def test_a_miss_of_an_object_never_found_is_the_detector() -> None:
    clip = _clip(_walk(range(0, 120, 6)))
    assert _miss(_ev("g1", 90), clip, {}) == "detector"


def test_a_miss_of_an_object_found_too_rarely_is_the_detector() -> None:
    clip = _clip(_walk(range(0, 120, 6)))
    trace = {f: [Obj("p1", "person", BOX)] for f in (66, 90)}  # 2 of 11 frames in the last 2 s
    assert _miss(_ev("g1", 90), clip, trace) == "detector"


def test_a_miss_of_an_object_under_two_ids_is_an_id_switch() -> None:
    clip = _clip(_walk(range(0, 240, 6)))
    trace = {f: [Obj("p1" if f < 150 else "p2", "person", BOX)] for f in range(0, 240, 6)}
    assert _miss(_ev("g1", 210, "dwell"), clip, trace) == "id_switch"


def test_a_miss_of_an_object_under_one_id_is_the_rule() -> None:
    clip = _clip(_walk(range(0, 240, 6)))
    trace = {f: [Obj("p1", "person", BOX)] for f in range(0, 240, 6)}
    assert _miss(_ev("g1", 210, "dwell"), clip, trace) == "rule"
    # two ids, but the tracked object did fire this rule (too late to match): the rule's timing, not the switch
    trace2 = {f: [Obj("p1" if f < 150 else "p2", "person", BOX)] for f in range(0, 240, 6)}
    late = _ev("p2", 234, "dwell")
    assert _miss(_ev("g1", 210, "dwell"), clip, trace2, [late]) == "rule"


def test_counts_cover_every_cause_with_zeros() -> None:
    counts = B.cause_counts([{"kind": "missed", "cause": "detector", "event": None}])
    assert counts["missed"]["detector"] == 1
    assert set(counts["false_alarm"]) == set(B.CAUSES) and sum(counts["false_alarm"].values()) == 0
    assert set(counts["missed"]) == set(B.MISS_CAUSES)


# ------------------------------------------------------------------------------------------------------------------
# The causes command end to end on a synthetic clip set
# ------------------------------------------------------------------------------------------------------------------

CFG = {"classes": ["person"], "fps": 30, "step": 6, "min_h": 0.02, "conf": 0.25, "tol_s": 2.0, "radius": 0.1,
       "zone": {"name": "floor", "points": [[0.0, 0.5], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]]},
       "rules": [{"id": "enter", "type": "zone_entry", "name": "enters", "object_class": "person"},
                 {"id": "dwell", "type": "dwell", "name": "stays", "object_class": "person", "min_seconds": 2}]}


def _walker_clip(name: str) -> B.Clip:
    """Two people walk down into the zone; their paths cross, which can make a tracker swap ids."""
    gt: dict[int, list[Obj]] = {}
    for k in range(80):
        f = k * 6
        y = 0.2 + 0.008 * k
        gt[f] = [Obj("a", "person", (0.30 + 0.004 * k, y, 0.38 + 0.004 * k, y + 0.2)),
                 Obj("b", "person", (0.62 - 0.004 * k, y, 0.70 - 0.004 * k, y + 0.2))]
    return B.Clip(name, name, 30.0, 6, [k * 6 for k in range(80)], gt)


@pytest.fixture()
def synthetic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    clips = [(_walker_clip("w1"), None), (_walker_clip("w2"), None)]
    monkeypatch.setattr(bench_events, "load_config", lambda kind: CFG)
    monkeypatch.setattr(bench_events, "test_clips", lambda set_name, step=None: clips)
    dets = tmp_path / "dets"
    dets.mkdir()
    (dets / "meta.json").write_text(json.dumps({"set": "warehouse"}), encoding="utf-8")
    for clip, _ in clips:
        with open(dets / bench_events._cache_name(clip), "w", encoding="utf-8") as fh:
            for f in clip.frames:
                boxes = [["person", 0.9, *o.box] for o in clip.gt[f]]
                if f % 60 == 0:  # a box on nothing every 2 s
                    boxes.append(["person", 0.9, 0.05, 0.75, 0.10, 0.95])
                fh.write(json.dumps({"f": f, "d": boxes}) + "\n")
    return dets


def test_the_levels_share_one_reference_and_split_the_errors(synthetic: Path) -> None:
    rep = bench_events.causes("warehouse", synthetic)
    assert rep["reference_kind"] == "rule_on_gt" and len(rep["config_key"]) == 16
    lv = rep["levels"]
    assert lv["1_reference"]["overall"]["false_alarms"] == 0 and lv["1_reference"]["overall"]["missed"] == 0
    refs = {k: v["overall"]["reference"] for k, v in lv.items() if v["run"]}
    assert len(set(refs.values())) == 1, refs
    assert lv["4_package"]["run"] is False
    l3 = lv["3_model_tracker"]
    assert l3["causes"]["false_alarm"]["detector"] >= 1, "boxes on nothing are the detector's"
    assert sum(l3["causes"]["false_alarm"].values()) == l3["overall"]["false_alarms"]
    assert sum(l3["causes"]["missed"].values()) == l3["overall"]["missed"]
    for rid, r in l3["rules"].items():
        assert sum(r["causes"]["false_alarm"].values()) == r["summary"]["false_alarms"], rid
    assert all(e["cause"] in B.CAUSES for e in rep["errors"])
    table = bench_events.causes_table(rep)
    assert "3_model_tracker" in table and "4_package" not in table


def test_two_runs_give_the_same_counts(synthetic: Path) -> None:
    a = bench_events.causes("warehouse", synthetic)
    b = bench_events.causes("warehouse", synthetic)
    assert json.dumps(a, default=list, sort_keys=True) == json.dumps(b, default=list, sort_keys=True)


def test_the_package_level_needs_videos_and_a_model(synthetic: Path) -> None:
    with pytest.raises(SystemExit, match="image sequences"):
        bench_events.causes("detrac-A", None, package=True)
    with pytest.raises(SystemExit, match="needs --dets"):
        bench_events.causes("warehouse", None, package=True)


def test_the_config_key_changes_with_what_decides_a_match() -> None:
    k = bench_events.config_key(CFG)
    assert bench_events.config_key({**CFG, "tol_s": 3.0}) != k
    assert bench_events.config_key({**CFG, "about": "text"}) == k


def test_the_warehouse_test_set_is_pinned() -> None:
    cams = bench_events.WAREHOUSE_TEST
    assert sum(len(v) for v in cams.values()) == 38
    assert cams["train/Warehouse_000"] == ["Camera_0000", "Camera_0001", "Camera_0002", "Camera_0003"]

"""QA of the cause matrix (event_bench attribution, bench_events causes/_package_runner, runtime trace).

The mislabels found in review are fixed; their tests stay as regression tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from cognitix import event_bench as B
from cognitix.events import Obj, RuleEvent, Zone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_events  # noqa: E402

TOL, RADIUS, MIN_H = 2.0, 0.1, 0.02
BOX = (0.40, 0.40, 0.50, 0.60)
FORK = (0.55, 0.40, 0.75, 0.70)
FORK2 = (0.10, 0.40, 0.30, 0.70)


def _clip(gt: dict[int, list[Obj]], n: int = 400, step: int = 6, fps: float = 30.0,
          ignore: list | None = None) -> B.Clip:
    return B.Clip("c", "cam", fps, step, list(range(0, n * step, step)), gt, ignore or [])


def _ev(track: str | None, frame: int, rule: str = "enter", box: Any = BOX, kind: str = "zone_entry",
        cls: str = "person", **detail: Any) -> RuleEvent:
    d = {"box": list(box), **detail} if box is not None else dict(detail)
    anchor = None if track is None else ((box[0] + box[2]) / 2, box[3])
    return RuleEvent(rule, kind, track, cls, frame, frame / 30.0, anchor, d)


def _near(person: str, frame: int, other: str, fork: Any = FORK) -> RuleEvent:
    return _ev(person, frame, "near", BOX, "proximity", other_track=other, other_box=list(fork),
               other_class="forklift")


def _fa(e: RuleEvent, clip: B.Clip, trace: dict, reference: list[RuleEvent] | None = None,
        pairs: list | None = None) -> str:
    m = B.Matched(pairs or [], [e], [])
    return B.cause_of_false_alarm(e, clip, m, reference or [], trace, tol_s=TOL, radius=RADIUS, min_h=MIN_H)


RULES = {"enter": {"id": "enter", "type": "zone_entry"}, "dwell": {"id": "dwell", "min_seconds": 4},
         "near": {"id": "near", "type": "proximity", "confirm_s": 0.5}}


def _miss(m: RuleEvent, clip: B.Clip, trace: dict, pipeline: list[RuleEvent] | None = None) -> str:
    return B.cause_of_miss(m, clip, pipeline or [], trace, RULES, tol_s=TOL, min_h=MIN_H)


# ------------------------------------------------------------------------------------------------------------------
# Edge cases that are labelled right
# ------------------------------------------------------------------------------------------------------------------


def test_a_box_of_the_wrong_class_is_the_detector() -> None:
    clip = _clip({30: [Obj("g1", "forklift", BOX)]})
    assert _fa(_ev("p1", 30), clip, {30: [Obj("p1", "person", BOX)]}) == "detector"


def test_a_box_centred_in_an_ignored_area_is_unjudged() -> None:
    clip = _clip({}, ignore=[(0.3, 0.3, 0.6, 0.7)])
    assert _fa(_ev("p1", 30), clip, {}) == "unjudged"


def test_a_miss_skips_samples_where_the_object_is_in_an_ignored_area() -> None:
    """Only the samples the reference judges count towards 'found in fewer than half'."""
    gt = {f: [Obj("g1", "person", BOX if f >= 84 else (0.0, 0.0, 0.1, 0.3))] for f in range(0, 120, 6)}
    clip = _clip(gt, ignore=[(0.0, 0.0, 0.2, 0.4)])
    trace = {f: [Obj("p1", "person", BOX)] for f in range(84, 120, 6)}
    assert _miss(_ev("g1", 90), clip, trace) == "rule"


def test_an_event_without_a_box_is_the_rule() -> None:
    e = RuleEvent("x", "zone_entry", "p1", "person", 30, 1.0, (0.5, 0.5), {})
    assert _fa(e, _clip({}), {}) == "rule"


def test_a_line_crossing_again_after_the_cooldown_under_a_new_id_is_an_id_switch() -> None:
    clip = _clip({f: [Obj("g1", "vehicle", BOX)] for f in (30, 120)})
    ref = _ev("g1", 30, "line", kind="line_cross", cls="vehicle", direction="forward")
    e = _ev("p2", 120, "line", kind="line_cross", cls="vehicle", direction="forward")
    trace = {30: [Obj("p1", "vehicle", BOX)], 120: [Obj("p2", "vehicle", BOX)]}
    assert _fa(e, clip, trace, [ref], pairs=[(ref, _ev("p1", 30, "line", kind="line_cross", cls="vehicle"))]) \
        == "id_switch"


def test_attribute_gives_one_entry_per_error_and_counts_add_up() -> None:
    gt = {f: [Obj("g1", "person", BOX)] for f in range(0, 240, 6)}
    clip = _clip(gt)
    ref = [_ev("g1", 60), _ev("g1", 200, "dwell", kind="dwell")]
    got = [_ev("p9", 150), _ev("p1", 60)]
    trace = {f: [Obj("p1", "person", BOX)] for f in range(0, 240, 6)}
    m = B.match_events(ref, got, tol_s=TOL, radius=RADIUS)
    entries = B.attribute(clip, m, ref, got, trace, [{"id": "enter"}, {"id": "dwell", "min_seconds": 4}],
                          tol_s=TOL, radius=RADIUS, min_h=MIN_H)
    c = B.cause_counts(entries)
    assert sum(c["false_alarm"].values()) == len(m.false_alarms) == 1
    assert sum(c["missed"].values()) == len(m.missed) == 1


def _walkers() -> B.Clip:
    gt: dict[int, list[Obj]] = {}
    for k in range(120):
        y = 0.2 + 0.006 * k
        gt[k * 6] = [Obj("a", "person", (0.30 + 0.004 * k, y, 0.38 + 0.004 * k, y + 0.2)),
                     Obj("b", "person", (0.62 - 0.004 * k, y, 0.70 - 0.004 * k, y + 0.2)),
                     Obj("f", "forklift", (0.45, 0.30 + 0.002 * k, 0.60, 0.55 + 0.002 * k))]
    return B.Clip("w", "w", 30.0, 6, [k * 6 for k in range(120)], gt)


WH_RULES = [{"id": "enter", "type": "zone_entry", "object_class": "person"},
            {"id": "dwell", "type": "dwell", "object_class": "person", "min_seconds": 4},
            {"id": "near", "type": "proximity", "object_class": "person", "other_class": "forklift",
             "max_distance": 0.05, "confirm_s": 0.5, "cooldown_s": 3},
            {"id": "crowd", "type": "count", "object_class": "person", "min_count": 2, "area": "frame",
             "confirm_s": 1}]
ZONE = Zone(((0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)), "floor")


def test_perfect_boxes_never_blame_the_detector_and_trace_changes_nothing() -> None:
    clip = _walkers()
    ref = B.reference_events(clip, ZONE, WH_RULES, min_h=MIN_H)
    plain = B.pipeline_events(clip, B.oracle_detections(clip), ZONE, WH_RULES, min_h=MIN_H)
    trace: dict[int, list[Obj]] = {}
    got = B.pipeline_events(clip, B.oracle_detections(clip), ZONE, WH_RULES, min_h=MIN_H, trace=trace)
    assert [e.to_dict() for e in got] == [e.to_dict() for e in plain]
    assert set(trace) == set(clip.frames)
    m = B.match_events(ref, got, tol_s=TOL, radius=RADIUS)
    entries = B.attribute(clip, m, ref, got, trace, WH_RULES, tol_s=TOL, radius=RADIUS, min_h=MIN_H)
    assert all(x["cause"] != "detector" for x in entries), entries


def test_the_config_key_ignores_key_order_and_covers_the_rules() -> None:
    cfg = bench_events.load_config("warehouse")
    k = bench_events.config_key(cfg)
    assert bench_events.config_key(dict(reversed(list(cfg.items())))) == k
    changed = json.loads(json.dumps(cfg))
    changed["rules"][3]["cooldown_s"] = 11
    assert bench_events.config_key(changed) != k
    changed = json.loads(json.dumps(cfg))
    changed["zone"]["points"][0][0] = 0.21
    assert bench_events.config_key(changed) != k


def test_the_pinned_cameras_match_the_cached_detections() -> None:
    dets = ROOT / "data" / "bench" / "dets" / "warehouse"
    if not dets.is_dir():
        pytest.skip("no cached warehouse detections")
    cached = {p.stem for p in dets.glob("*.jsonl")}
    pinned = {f"{s.split('/')[1]}_{c}" for s, cams in bench_events.WAREHOUSE_TEST.items() for c in cams}
    assert cached == pinned


# ------------------------------------------------------------------------------------------------------------------
# Level 4: the package's own runtime, and trace=None changes nothing
# ------------------------------------------------------------------------------------------------------------------

PKG = ROOT / "data" / "bench" / "packages" / "warehouse" / "unpacked"
VIDEO = bench_events.PAISS / "train" / "Warehouse_000" / "videos" / "Camera_0000.mp4"


def test_the_package_runner_imports_the_package_copy_and_restores_sys_path() -> None:
    if not (PKG / "cognitix_runtime" / "runtime.py").is_file():
        pytest.skip("no unpacked bench package")
    before = list(sys.path)
    saved = {k: v for k, v in sys.modules.items() if k.startswith("cognitix_runtime")}
    try:
        run = bench_events._package_runner(PKG)
        assert Path(run.__code__.co_filename).resolve().parent == (PKG / "cognitix_runtime").resolve()
        rule_set = run.__globals__["run_video"].__globals__["RuleSet"]  # the package's events module, via runtime
        assert Path(rule_set.step.__code__.co_filename).resolve().parent == (PKG / "cognitix_runtime").resolve()
        assert sys.path == before
    finally:
        for k in [k for k in sys.modules if k.startswith("cognitix_runtime")]:
            del sys.modules[k]
        sys.modules.update(saved)


def test_the_package_runner_does_not_leak_its_modules() -> None:
    if not (PKG / "cognitix_runtime" / "runtime.py").is_file():
        pytest.skip("no unpacked bench package")
    saved = {k: v for k, v in sys.modules.items() if k.startswith("cognitix_runtime")}
    try:
        bench_events._package_runner(PKG)
        assert {k for k in sys.modules if k.startswith("cognitix_runtime")} == set(saved)
    finally:
        for k in [k for k in sys.modules if k.startswith("cognitix_runtime")]:
            del sys.modules[k]
        sys.modules.update(saved)


def test_run_package_dir_with_and_without_trace_gives_the_same_result() -> None:
    if not (PKG / "model.onnx").is_file() or not VIDEO.is_file():
        pytest.skip("no bench package or warehouse video")
    from cognitix.ml.runtime import run_package_dir

    a = run_package_dir(PKG, VIDEO, max_frames=600)
    trace: dict[int, list[dict[str, Any]]] = {}
    b = run_package_dir(PKG, VIDEO, max_frames=600, trace=trace)
    assert a["events"] == b["events"] and a["tracks"] == b["tracks"] and a["samples"] == b["samples"]
    assert len(trace) == b["samples"] and all(isinstance(d["track_id"], str) for ds in trace.values() for d in ds)


# ------------------------------------------------------------------------------------------------------------------
# Mislabels found in review, fixed
# ------------------------------------------------------------------------------------------------------------------


def test_a_pair_miss_after_the_forklift_got_a_new_id_is_an_id_switch() -> None:
    gt = {f: [Obj("g1", "person", BOX), Obj("f2", "forklift", FORK)] for f in range(1500, 1800, 6)}
    clip = _clip(gt)
    trace = {f: [Obj("p1", "person", BOX), Obj("q1" if f < 1740 else "q2", "forklift", FORK)]
             for f in range(1500, 1800, 6)}
    miss = _near("g1", 1770, "f2")
    earlier = _near("p1", 30, "q0", FORK2)  # 58 s earlier, another forklift: matched elsewhere
    assert _miss(miss, clip, trace, [earlier]) == "id_switch"


def test_a_miss_under_two_ids_is_not_the_rule_because_of_an_event_a_minute_away() -> None:
    gt = {f: [Obj("g1", "person", BOX)] for f in range(0, 2400, 6)}
    clip = _clip(gt)
    trace = {f: [Obj("p1" if f < 2100 else "p2", "person", BOX)] for f in range(0, 2400, 6)}
    old = _ev("p1", 300, "dwell", kind="dwell")  # p1's own visit, a minute earlier
    assert _miss(_ev("g1", 2220, "dwell", kind="dwell"), clip, trace, [old]) == "id_switch"


def test_an_old_unrelated_id_switch_does_not_make_a_re_entry_an_id_switch() -> None:
    gt = {f: [Obj("g1", "person", BOX)] for f in range(0, 2400, 6)}
    clip = _clip(gt)
    trace = {f: [Obj("p1" if f < 300 else "p2", "person", BOX)] for f in range(0, 2400, 6)}
    ref = _ev("g1", 30)  # entered at 1 s, under p1, matched
    e = _ev("p2", 2100)  # p2 (since 10 s) "re-enters" 70 s later: jitter at the zone edge, same id for 60 s
    assert _fa(e, clip, trace, [ref], pairs=[(ref, _ev("p1", 30))]) == "rule"


def test_the_same_track_firing_twice_is_the_rule_not_a_duplicate() -> None:
    clip = _clip({f: [Obj("g1", "vehicle", BOX)] for f in (30, 60)})
    ref = _ev("g1", 30, "line", kind="line_cross", cls="vehicle", direction="forward")
    first = _ev("p1", 30, "line", kind="line_cross", cls="vehicle", direction="forward")
    again = _ev("p1", 60, "line", kind="line_cross", cls="vehicle", direction="forward")
    trace = {30: [Obj("p1", "vehicle", BOX)], 60: [Obj("p1", "vehicle", BOX)]}
    assert _fa(again, clip, trace, [ref], pairs=[(ref, first)]) == "rule"


def test_a_zone_count_ignores_boxes_outside_the_zone() -> None:
    inside = [Obj(f"g{i}", "vehicle", (0.1 * i, 0.6, 0.1 * i + 0.08, 0.7)) for i in range(3)]
    clip = _clip({30: inside})
    trace = {30: [Obj(f"p{i}", "vehicle", o.box) for i, o in enumerate(inside)]
             + [Obj("px", "vehicle", (0.1, 0.05, 0.2, 0.15))]}  # a false box in the sky, outside the zone
    e = RuleEvent("jam", "count", None, "vehicle", 30, 1.0, None, {"count": 3, "area": "zone"})
    zone = Zone(((0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)), "road")
    m = B.Matched([], [e], [])
    assert B.cause_of_false_alarm(e, clip, m, [], trace, tol_s=TOL, radius=RADIUS, min_h=MIN_H,
                                  zone=zone) == "rule", "the zone held 3 boxes on both sides"
    frame_area = RuleEvent("jam", "count", None, "vehicle", 30, 1.0, None, {"count": 3, "area": "frame"})
    assert B.cause_of_false_alarm(frame_area, clip, B.Matched([], [frame_area], []), [], trace, tol_s=TOL,
                                  radius=RADIUS, min_h=MIN_H, zone=zone) == "detector", "4 boxes against 3 in frame"


def test_two_objects_under_one_box_is_the_detector() -> None:
    twin = (0.41, 0.40, 0.51, 0.60)
    gt = {f: [Obj("g1", "person", BOX), Obj("g2", "person", twin)] for f in range(0, 120, 6)}
    clip = _clip(gt)
    trace = {f: [Obj("p1", "person", BOX)] for f in range(0, 120, 6)}
    assert _miss(_ev("g2", 90, box=twin), clip, trace, [_ev("p1", 90)]) == "detector"


def test_a_pinned_camera_without_its_video_is_an_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bench_events, "PAISS", tmp_path)
    monkeypatch.setattr(bench_events, "WAREHOUSE_TEST", {"train/Warehouse_000": ["Camera_0000"]})
    monkeypatch.setattr(bench_events, "scene_split", lambda scene: "test")
    monkeypatch.setattr(bench_events, "warehouse_gt",
                        lambda scene, cams=None: {"Camera_0000": {0: [("person:1", "person", BOX)]}})
    with pytest.raises((FileNotFoundError, SystemExit)):
        bench_events.warehouse_clips()


REPORTS = ROOT / "data" / "bench" / "reports"


@pytest.mark.parametrize("name", ["warehouse-causes.json", "detrac-A-causes.json", "detrac-B-causes.json"])
def test_the_stored_reports_add_up_and_perfect_boxes_never_blame_the_detector(name: str) -> None:
    path = REPORTS / name
    if not path.is_file():
        pytest.skip(f"no {name}")
    rep = json.loads(path.read_text(encoding="utf-8"))
    for level, lv in rep["levels"].items():
        if not lv["run"]:
            continue
        for scope in [lv] + [{"overall": r["summary"], "causes": r["causes"]} for r in lv["rules"].values()]:
            assert sum(scope["causes"]["false_alarm"].values()) == scope["overall"]["false_alarms"], level
            assert sum(scope["causes"]["missed"].values()) == scope["overall"]["missed"], level
        errs = [e for e in rep["errors"] if e["level"] == level]
        assert len(errs) == lv["overall"]["false_alarms"] + lv["overall"]["missed"]
    l2 = rep["levels"]["2_reference_boxes_tracker"]["causes"]
    assert l2["false_alarm"]["detector"] == 0 and l2["missed"]["detector"] == 0
    final = REPORTS / "final" / name.replace("-causes", "-oracle-motion")
    if final.is_file():
        ref = json.loads(final.read_text(encoding="utf-8"))["overall"]
        got = rep["levels"]["2_reference_boxes_tracker"]["overall"]
        assert (got["false_alarms"], got["missed"], got["reference"]) == (
            ref["false_alarms"], ref["missed"], ref["reference"])

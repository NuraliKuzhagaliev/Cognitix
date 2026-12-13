"""QA tests for the MEVA baseline (scripts/bench_events.py MEVA loader, scripts/bench_meva.py statistics).

Written by QA; the findings they pinned (negative box corners, dwell finds without a time bound, mistyped verdicts,
false-alarm intervals without the rate's uncertainty) are fixed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import bench_events as E  # noqa: E402
import bench_meva as M  # noqa: E402
from cognitix import event_bench as B  # noqa: E402
from cognitix.events import Obj, RuleEvent  # noqa: E402
from cognitix.ml.runtime import zone_from_dict  # noqa: E402

STEM = "2018-03-11.16-15-00.16-20-00.school.G999"
CFG = E.load_config("meva")
ZONE = zone_from_dict(CFG["zone"])
RULES = {r["id"]: r for r in CFG["rules"]}
INSIDE = (0.45, 0.6, 0.5, 0.8)  # bottom anchor (0.475, 0.8) is inside the zone


def _write_ann(root: Path, types: str, geom: str, acts: str) -> None:
    ann = root / "annotations"
    ann.mkdir(exist_ok=True)
    (ann / f"{STEM}.types.yml").write_text(types, encoding="utf-8")
    (ann / f"{STEM}.geom.yml").write_text(geom, encoding="utf-8")
    (ann / f"{STEM}.activities.yml").write_text(acts, encoding="utf-8")


def _clip(gt: dict[int, list[Obj]], n: int = 9000) -> B.Clip:
    return B.Clip(STEM, "school/G999", 30.0, 6, list(range(0, n, 6)), gt)


# ---------------------------------------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------------------------------------

def test_real_kpf_line_layout_with_64_bit_ids_is_parsed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The layout of the downloaded Kitware files: 19-digit ids, extra fields, boxes slightly past the frame edge."""
    _write_ann(
        tmp_path,
        '- { meta: "x" }\n- { meta: { team: "Kitware" } }\n'
        "- { types: { id1: 5274487641045247143, cset3: { person: 1.0 } } }\n"
        "- { types: { id1: 904541599592326887, cset3: { bag: 1.0 } } }\n",
        '- { meta: "x" }\n'
        "- { geom: {id1: 5274487641045247143, id0: 1, ts0: 3714, ts1: 123.8, g0: 1655 1056 1674 1075, keyframe: true } }\n"
        "- { geom: {id1: 904541599592326887, id0: 2, ts0: 3714, ts1: 123.8, g0: 1 1 5 5, keyframe: true } }\n",
        '- { meta: "x" }\n- { meta: "person_talks_to_person 1 instances" }\n'
        "- { act: { act2: {person_talks_to_person: 1.0}, id2: 6501753103422858062, timespan: [{tsr0: [3714, 3770]}], "
        "src_status: janitor, actors: [{id1: 5274487641045247143, timespan: [{tsr0: [3714, 3770]}]}, "
        "{id1: 904541599592326887, timespan: [{tsr0: [3714, 3770]}]}] } }\n",
    )
    monkeypatch.setattr(E, "MEVA", tmp_path)
    boxes = E.meva_boxes(STEM, (1920, 1072))
    assert list(boxes) == [3714]
    (tid, cls, box), = boxes[3714]  # the bag is not a person or vehicle
    assert (tid, cls) == ("5274487641045247143", "person")
    assert box[3] == 1.0  # 1075 > 1072 is clamped to the frame
    assert box[0] == pytest.approx(1655 / 1920)
    acts = E.meva_activities(STEM)
    assert acts == [{"name": "person_talks_to_person", "start": 3714, "end": 3770,
                     "actors": ["5274487641045247143", "904541599592326887"]}]


def test_an_activities_file_with_only_meta_lines_gives_no_activities(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    _write_ann(tmp_path, '- { meta: "x" }\n', '- { meta: "x" }\n', '- { meta: "x" }\n- { meta: { team: "K" } }\n')
    monkeypatch.setattr(E, "MEVA", tmp_path)
    assert E.meva_boxes(STEM, (1920, 1080)) == {}
    assert E.meva_activities(STEM) == []
    assert M.long_stays(_clip({}), ZONE, CFG) == []


def test_a_box_partly_outside_the_frame_on_the_left_is_clamped_not_dropped(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    _write_ann(tmp_path, "- { types: { id1: 11, cset3: { person: 1.0 } } }\n",
               "- { geom: {id1: 11, id0: 1, ts0: 6, ts1: 0.2, g0: -4 500 60 700, keyframe: true } }\n",
               '- { meta: "x" }\n')
    monkeypatch.setattr(E, "MEVA", tmp_path)
    assert 6 in E.meva_boxes(STEM, (1920, 1080))


def test_coco_vehicle_kinds_are_renamed_and_other_classes_kept(tmp_path: Path) -> None:
    model = tmp_path / "m.onnx"
    model.with_suffix(".classes.json").write_text(json.dumps(["person", "bicycle", "car", "motorcycle", "bus", "truck",
                                                              "dog"]), encoding="utf-8")
    assert E.meva_detector_classes(model) == ["person", "bicycle", "vehicle", "vehicle", "vehicle", "vehicle", "dog"]


# ---------------------------------------------------------------------------------------------------------------------
# on_actor, long stays
# ---------------------------------------------------------------------------------------------------------------------

def test_on_actor_edge_cases() -> None:
    clip = _clip({60: [Obj("a", "person", INSIDE), Obj("b", "person", INSIDE), Obj("c", "person", INSIDE)]})
    crowd = RuleEvent("crowd", "count", None, "person", 60, 2.0, None, {"count": 3})
    assert M.on_actor(crowd, clip, RULES) is True  # exactly min_count annotated people
    no_box = RuleEvent("enter", "zone_entry", "t1", "person", 60, 2.0, (0.4, 0.8), {})
    assert M.on_actor(no_box, clip, RULES) is False
    other_frame = RuleEvent("enter", "zone_entry", "t1", "person", 66, 2.2, (0.4, 0.8), {"box": list(INSIDE)})
    assert M.on_actor(other_frame, clip, RULES) is False  # the annotation of another frame does not count


def _stay_clip(start: int, end: int) -> B.Clip:
    return _clip({f: [Obj("11", "person", INSIDE)] for f in range(start, end + 1, 6)})


def test_a_stay_broken_by_a_missing_box_is_measured_by_its_longest_unbroken_run(tmp_path: Path,
                                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    _write_ann(tmp_path, "", "", "- { act: { act2: { person_talks_to_person: 1.0 }, id2: 5, timespan: [{tsr0: "
               "[0, 3000]}], actors: [{id1: 11, timespan: [{tsr0: [0, 3000]}]}] } }\n")
    monkeypatch.setattr(E, "MEVA", tmp_path)
    gt = {f: [Obj("11", "person", INSIDE)] for f in range(0, 3001, 6) if f != 600}  # a gap at 20 s
    stays = M.long_stays(_clip(gt), ZONE, CFG)
    assert [(s["start"], s["end"]) for s in stays] == [(606, 3000)]


def test_a_dwell_before_the_stay_does_not_count_as_finding_it() -> None:
    clip = _stay_clip(3000, 6000)
    stay = {"activity": "person_talks_to_person", "actor": "11", "start": 3000, "end": 6000, "seconds": 100.0}
    trace = {f: [Obj("p7", "person", INSIDE)] for f in clip.frames}
    early = RuleEvent("dwell", "dwell", "p7", "person", 1200, 40.0, (0.475, 0.8), {"box": list(INSIDE)})
    assert M.stay_found(stay, clip, [early], trace, 2.0) is False


def test_a_dwell_long_after_the_stay_began_is_not_a_timely_find() -> None:
    clip = _stay_clip(876, 6288)
    stay = {"activity": "person_talks_to_person", "actor": "11", "start": 876, "end": 6288, "seconds": 180.4}
    trace = {f: [Obj("p7", "person", INSIDE)] for f in clip.frames}
    late = RuleEvent("dwell", "dwell", "p7", "person", 6156, clip.t(6156), (0.475, 0.8), {"box": list(INSIDE)})
    budget = CFG["long_stay"]["min_inside_s"] + CFG["tol_s"]
    assert M.stay_found(stay, clip, [late], trace, 2.0) is (clip.t(6156) - clip.t(876) <= budget)


def test_one_dwell_event_is_credited_to_both_actors_of_a_conversation() -> None:
    """Documents current behaviour: one event on one track finds two stays when the track touched both actors once."""
    a, b = (0.40, 0.6, 0.46, 0.8), (0.46, 0.6, 0.52, 0.8)
    gt = {f: [Obj("11", "person", a), Obj("22", "person", b)] for f in range(0, 1800, 6)}
    clip = _clip(gt)
    trace = {f: [Obj("p7", "person", a)] for f in clip.frames}
    trace[900] = [Obj("p7", "person", b)]  # one frame on the other person
    dwell = RuleEvent("dwell", "dwell", "p7", "person", 600, 20.0, (0.43, 0.8), {"box": list(a)})
    stays = [{"actor": x, "start": 0, "end": 1794} for x in ("11", "22")]
    assert [M.stay_found(s, clip, [dwell], trace, 2.0) for s in stays] == [True, True]


# ---------------------------------------------------------------------------------------------------------------------
# Statistics of the report
# ---------------------------------------------------------------------------------------------------------------------

def test_share_leaves_unclear_out_of_the_denominator() -> None:
    sh = M.share(["true", "false", "unclear", "true"])
    assert (sh["reviewed"], sh["judged"], sh["false"], sh["unclear"], sh["false_share"]) == (4, 3, 1, 1, 0.333)
    lo, hi = B.wilson_ci(1, 3)
    assert sh["false_share_ci95"] == [round(lo, 3), round(hi, 3)]
    assert M.share(["unclear"])["false_share"] is None


def test_a_mistyped_verdict_is_rejected() -> None:
    with pytest.raises((ValueError, SystemExit)):
        M.share(["False"])


def _report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, per_rule: dict[str, int], listing: list[dict],
            verdicts: dict[str, str]) -> dict:
    hours = 4.0
    rules = {rid: {"events": n, "per_hour": round(n / hours, 1)} for rid, n in per_rule.items()}
    counts = {"hours": hours, "trackers": {"motion": {"rules": rules}}, "only_one_tracker": {"motion": 3, "iou": 1}}
    (tmp_path / "counts.json").write_text(json.dumps(counts), encoding="utf-8")
    (tmp_path / "sample.json").write_text(json.dumps(listing), encoding="utf-8")
    review = tmp_path / "review.json"
    review.write_text(json.dumps({"reviewer": "qa", "verdicts": {k: {"verdict": v} for k, v in verdicts.items()}}),
                      encoding="utf-8")
    monkeypatch.setattr(M, "OUT", tmp_path)
    monkeypatch.setattr(M, "REVIEW", review)
    M.cmd_report(tmp_path)
    return json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))


def test_report_is_a_stratified_sum_and_one_id_in_two_sets_has_one_verdict(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    listing = [{"id": "e1", "set": "baseline", "rule": "enter"}, {"id": "e2", "set": "baseline", "rule": "enter"},
               {"id": "d1", "set": "baseline", "rule": "dwell"}, {"id": "d2", "set": "baseline", "rule": "dwell"},
               {"id": "d1", "set": "only_motion", "rule": "dwell"}, {"id": "i1", "set": "only_iou", "rule": "dwell"}]
    rep = _report(tmp_path, monkeypatch, {"enter": 40, "dwell": 8, "crowd": 0, "car": 0}, listing,
                  {"e1": "false", "e2": "true", "d1": "false", "d2": "true", "i1": "true"})
    base = rep["baseline_motion"]
    assert base["enter"]["false_alarms_per_hour"] == 5.0  # 10/h x 1/2
    assert base["dwell"]["false_alarms_per_hour"] == 1.0  # 2/h x 1/2: strata sampled at different rates
    assert base["crowd"]["false_alarms_per_hour"] is None  # no events, no sample: left out of the total
    assert rep["false_alarms_per_hour_motion"] == 6.0
    assert rep["only_one_tracker"]["motion"]["false"] == 1  # d1 keeps its one verdict in both sets
    assert rep["only_one_tracker"]["motion"]["false_estimate"] == 3


def test_report_refuses_a_sample_without_verdicts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="no verdict"):
        _report(tmp_path, monkeypatch, {"enter": 4, "dwell": 0, "crowd": 0, "car": 0},
                [{"id": "e1", "set": "baseline", "rule": "enter"}], {})


def test_the_false_alarm_interval_includes_the_uncertainty_of_the_event_rate(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    listing = [{"id": f"e{k}", "set": "baseline", "rule": "enter"} for k in range(4)]
    rep = _report(tmp_path, monkeypatch, {"enter": 4, "dwell": 0, "crowd": 0, "car": 0}, listing,
                  {f"e{k}": "false" for k in range(4)})
    ci = rep["baseline_motion"]["enter"]["false_alarms_per_hour_ci95"]
    # all 4 events are false: the interval must carry the uncertainty of the 4 events themselves, not only of the
    # share (rate x Wilson bounds gave [0.5, 1.0]). Jeffreys Poisson for 4 events is about 0.36-2.4 per hour; the
    # share (at most 1) only narrows it a little.
    assert ci[0] <= 0.4 and ci[1] >= 2.0


def test_the_review_sample_takes_every_event_of_a_small_pool_and_no_event_twice_within_a_set() -> None:
    clip = _clip({})
    evs = [RuleEvent("dwell", "dwell", f"t{k}", "person", 600 + 6 * k, 20.0 + k, (0.5, 0.8), {"box": list(INSIDE)})
           for k in range(4)]
    row = {"clip": clip, "events": {"motion": evs, "iou": []}, "trace": {"motion": {}, "iou": {}}}
    picked = M.sample({"cfg": CFG, "clips": [row]})
    base = [p["id"] for p in picked if p["set"] == "baseline"]
    only = [p["id"] for p in picked if p["set"] == "only_motion"]
    assert sorted(base) == sorted(M.event_id("motion", STEM, e) for e in evs)
    assert sorted(only) == sorted(base)  # the same events can sit in both sets: report keys verdicts by id

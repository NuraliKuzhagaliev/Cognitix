"""MEVA baseline helpers (scripts/bench_events.py, scripts/bench_meva.py): annotation parsing, events on annotated
actors, and misses counted only for long stays of annotated actors."""

from __future__ import annotations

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


@pytest.fixture()
def meva(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    ann = tmp_path / "annotations"
    ann.mkdir()
    (ann / f"{STEM}.types.yml").write_text(
        '- { meta: "x" }\n'
        "- { types: { id1: 11, cset3: { person: 1.0 } } }\n"
        "- { types: { id1: 22, cset3: { vehicle: 1.0 } } }\n"
        "- { types: { id1: 33, cset3: { other: 1.0 } } }\n", encoding="utf-8")
    (ann / f"{STEM}.geom.yml").write_text(
        '- { meta: "x" }\n'
        "- { geom: {id1: 11, id0: 1, ts0: 6, ts1: 0.2, g0: 960 540 1000 640, keyframe: true } }\n"
        "- { geom: {id1: 22, id0: 2, ts0: 6, ts1: 0.2, g0: 0 0 2000 1100, keyframe: false } }\n"
        "- { geom: {id1: 33, id0: 3, ts0: 6, ts1: 0.2, g0: 1 1 5 5, keyframe: true } }\n", encoding="utf-8")
    (ann / f"{STEM}.activities.yml").write_text(
        '- { meta: "x" }\n'
        "- { act: { act2: { person_talks_to_person: 1.0 }, id2: 5, timespan: [{tsr0: [0, 1800]}], "
        "actors: [{id1: 11, timespan: [{tsr0: [0, 1800]}]}] } }\n", encoding="utf-8")
    monkeypatch.setattr(E, "MEVA", tmp_path)
    return tmp_path


def test_meva_annotations_are_read_as_normalised_person_and_vehicle_boxes(meva: Path) -> None:
    boxes = E.meva_boxes(STEM, (1920, 1080))
    assert boxes == {6: [("11", "person", (0.5, 0.5, 1000 / 1920, 640 / 1080)), ("22", "vehicle", (0.0, 0.0, 1.0, 1.0))]}
    assert E.meva_activities(STEM) == [{"name": "person_talks_to_person", "start": 0, "end": 1800, "actors": ["11"]}]


def _clip(gt: dict[int, list[Obj]], n: int = 1800) -> B.Clip:
    return B.Clip(STEM, "school/G999", 30.0, 6, list(range(0, n, 6)), gt)


PERSON = (0.45, 0.6, 0.5, 0.8)  # anchor (0.475, 0.8) inside the zone


def test_an_event_counts_as_on_an_annotated_actor_only_if_its_box_overlaps_one_of_its_class() -> None:
    clip = _clip({60: [Obj("11", "person", PERSON), Obj("22", "vehicle", (0.1, 0.5, 0.3, 0.9))]})
    hit = RuleEvent("enter", "zone_entry", "t1", "person", 60, 2.0, (0.475, 0.8), {"box": list(PERSON)})
    other = RuleEvent("enter", "zone_entry", "t2", "person", 60, 2.0, (0.2, 0.9), {"box": [0.1, 0.5, 0.3, 0.9]})
    assert M.on_actor(hit, clip, RULES) is True
    assert M.on_actor(other, clip, RULES) is False  # a vehicle is there, not a person
    crowd = RuleEvent("crowd", "count", None, "person", 60, 2.0, None, {"count": 3})
    assert M.on_actor(crowd, clip, RULES) is False  # the annotation has 1 person in that frame, not 3


def test_a_long_stay_in_the_zone_needs_a_dwell_event_on_a_track_covering_the_actor(meva: Path) -> None:
    gt = {f: [Obj("11", "person", PERSON)] for f in range(0, 1800, 6)}  # 60 s in the zone
    clip = _clip(gt)
    stays = M.long_stays(clip, ZONE, CFG)
    assert [(s["actor"], s["seconds"]) for s in stays] == [("11", 59.8)]
    trace = {f: [Obj("p7", "person", (0.451, 0.6, 0.5, 0.8))] for f in clip.frames}
    dwell = RuleEvent("dwell", "dwell", "p7", "person", 600, 20.0, (0.475, 0.8), {"box": list(PERSON)})
    assert M.stay_found(stays[0], clip, [dwell], trace, 2.0) is True
    elsewhere = RuleEvent("dwell", "dwell", "p9", "person", 600, 20.0, (0.2, 0.9), {"box": [0.1, 0.6, 0.2, 0.9]})
    assert M.stay_found(stays[0], clip, [elsewhere], trace, 2.0) is False
    late = RuleEvent("dwell", "dwell", "p7", "person", 1795, 70.0, (0.475, 0.8), {"box": list(PERSON)})
    assert M.stay_found(stays[0], clip, [late], trace, 2.0) is False


def test_a_short_or_outside_stay_is_not_expected_to_raise_a_dwell(meva: Path) -> None:
    outside = (0.45, 0.1, 0.5, 0.3)  # anchor above the zone
    clip = _clip({f: [Obj("11", "person", PERSON if f < 600 else outside)] for f in range(0, 1800, 6)})
    assert M.long_stays(clip, ZONE, CFG) == []  # 20 s inside, below min_inside_s


def test_the_review_sample_is_the_same_every_run() -> None:
    clip = _clip({})
    evs = [RuleEvent("enter", "zone_entry", f"t{k}", "person", 6 * k, k * 0.2, (0.5, 0.8), {"box": list(PERSON)})
           for k in range(40)]
    row = {"clip": clip, "events": {"motion": evs, "iou": evs[:30]}, "trace": {"motion": {}, "iou": {}}}
    data = {"cfg": CFG, "clips": [row]}
    first = [p["id"] for p in M.sample(data)]
    assert first == [p["id"] for p in M.sample(data)]
    assert sum(1 for i in first if "|enter|" in i) == len(first)
    assert len([i for i in first if i.startswith("motion|")]) <= M.PER_RULE + M.PER_SIDE

"""QA edge cases for the box-level report (event_bench.box_report) and the `boxes` command of bench_events.

The cache-check and class-superset defects found in review are fixed; their tests now pass as plain tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from cognitix import event_bench as B
from cognitix.events import Obj

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_events  # noqa: E402

CLASSES = ["person", "forklift", "pallet_truck"]


def det(cls: str, conf: float, box: tuple[float, float, float, float]) -> dict:
    return {"cls": cls, "conf": conf, "box": list(box)}


# ---------------------------------------------------------------------------------------------------------------
# box_report / size_bin
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("h", "want"), [(0.0, "small"), (0.0499, "small"), (0.05, "medium"), (0.1499, "medium"),
                                         (0.15, "large"), (1.0, "large")])
def test_size_bin_edges(h: float, want: str) -> None:
    assert B.size_bin((0.0, 0.0, 0.1, h)) == want


def test_no_frames_gives_empty_report() -> None:
    r = B.box_report([], CLASSES, conf=0.25)
    for c in CLASSES:
        assert r[c]["objects"] == 0 and r[c]["recall"] is None
        assert r[c]["boxes"] == 0 and r[c]["precision"] is None
        assert all(v == {"objects": 0, "recall": None} for v in r[c]["by_size"].values())


def test_frames_with_only_boxes_or_only_objects() -> None:
    p = Obj("p", "person", (0.1, 0.1, 0.2, 0.4))
    frames = [([], [det("person", 0.9, (0.5, 0.5, 0.6, 0.8))]),  # a box, no object: on nothing
              ([p], []),  # an object, no box: missed
              ([], [])]  # an empty frame changes nothing
    r = B.box_report(frames, CLASSES, conf=0.25)["person"]
    assert r["objects"] == 1 and r["recall"] == 0.0
    assert r["boxes"] == 1 and r["precision"] == 0.0 and r["boxes_on_nothing"] == 1


def test_surest_box_matches_first_whatever_the_input_order() -> None:
    p = Obj("p", "person", (0.1, 0.1, 0.2, 0.4))
    weak = det("person", 0.3, (0.1, 0.1, 0.2, 0.4))  # the exact box, but less sure
    sure = det("person", 0.9, (0.1, 0.11, 0.2, 0.41))  # IoU ~0.94
    r = B.box_report([([p], [weak, sure])], CLASSES, conf=0.25)["person"]
    assert r["recall"] == 1.0 and r["precision"] == 0.5 and r["duplicate_boxes"] == 1


def test_a_box_takes_the_object_it_overlaps_most_leaving_the_other_for_the_next_box() -> None:
    a = Obj("a", "person", (0.10, 0.1, 0.20, 0.5))
    b = Obj("b", "person", (0.13, 0.1, 0.23, 0.5))  # side by side, IoU(a, b) ~0.54
    frames = [([a, b], [det("person", 0.9, (0.12, 0.1, 0.22, 0.5)),  # IoU a 0.67, b 0.82: takes b
                        det("person", 0.8, (0.10, 0.1, 0.20, 0.5))])]  # exactly a
    r = B.box_report(frames, CLASSES, conf=0.25)["person"]
    assert r["recall"] == 1.0 and r["precision"] == 1.0 and r["duplicate_boxes"] == 0


def test_a_box_on_a_found_object_counts_as_duplicate_before_other_class() -> None:
    p = Obj("p", "person", (0.1, 0.1, 0.2, 0.4))
    f = Obj("f", "forklift", (0.1, 0.1, 0.2, 0.4))  # same place (a driver in a forklift)
    frames = [([p, f], [det("person", 0.9, (0.1, 0.1, 0.2, 0.4)), det("person", 0.8, (0.1, 0.1, 0.2, 0.4))])]
    r = B.box_report(frames, CLASSES, conf=0.25)
    assert r["person"]["duplicate_boxes"] == 1 and r["person"]["boxes_on_other_class"] == 0
    assert r["forklift"]["recall"] == 0.0  # a person box never finds a forklift


def test_conf_and_iou_thresholds_are_inclusive() -> None:
    p = Obj("p", "person", (0.0, 0.0, 0.25, 0.5))
    half = det("person", 0.25, (0.0, 0.0, 0.25, 0.25))  # conf == threshold, IoU exactly 0.5 (binary fractions)
    r = B.box_report([([p], [half])], CLASSES, conf=0.25)["person"]
    assert r["boxes"] == 1 and r["recall"] == 1.0


def test_min_h_is_inclusive_on_both_sides() -> None:
    p = Obj("p", "person", (0.1, 0.1, 0.11, 0.12))  # exactly 2 % high
    r = B.box_report([([p], [det("person", 0.9, (0.1, 0.1, 0.11, 0.12))])], CLASSES, conf=0.25, min_h=0.02)
    # 0.12 - 0.1 is 0.01999... in floating point: the box is dropped on both sides, consistently
    assert r["person"]["objects"] == r["person"]["boxes"]


def test_min_h_boundary_splits_one_detection_into_a_miss_and_a_false_box() -> None:
    """The filter is applied to each side on its own: an object just above min_h found by a box just below it is
    a miss, and an object just below it found by a box just above it leaves a box "on nothing". This is the
    documented behaviour (as in the event reference); on warehouse-val it touches 24-57 of ~150k boxes."""
    above = Obj("a", "person", (0.10, 0.100, 0.12, 0.125))  # 2.5 %
    below = Obj("b", "person", (0.50, 0.100, 0.52, 0.118))  # 1.8 %
    dets = [det("person", 0.9, (0.10, 0.101, 0.12, 0.119)),  # 1.8 %: dropped
            det("person", 0.9, (0.50, 0.099, 0.52, 0.121))]  # 2.2 %: kept
    r = B.box_report([([above, below], dets)], CLASSES, conf=0.25, min_h=0.02)["person"]
    assert r["objects"] == 1 and r["recall"] == 0.0 and r["boxes_on_nothing"] == 1


def test_classes_the_set_does_not_score_never_count() -> None:
    p = Obj("p", "person", (0.1, 0.1, 0.2, 0.4))
    r = B.box_report([([p], [det("humanoid_robot", 0.99, (0.1, 0.1, 0.2, 0.4))])], CLASSES, conf=0.25)
    assert r["person"]["recall"] == 0.0 and sum(r[c]["boxes"] for c in CLASSES) == 0


def test_an_inverted_reference_box_is_dropped_not_binned() -> None:
    bad = Obj("p", "person", (0.1, 0.5, 0.2, 0.4))  # y2 < y1: negative height fails the min_h filter even at 0
    assert B.box_report([([bad], [])], CLASSES, conf=0.25)["person"]["objects"] == 0


# ---------------------------------------------------------------------------------------------------------------
# bench_events.boxes(): the cache must hold the frames the set is scored on
# ---------------------------------------------------------------------------------------------------------------


def _clip(step: int = 6) -> B.Clip:
    frames = [0, step, 2 * step]
    gt = {f: [Obj("p", "person", (0.1, 0.1, 0.2, 0.4))] for f in frames}
    return B.Clip("Warehouse_010/Camera_0000", "Warehouse_010/Camera_0000", 30.0, step, frames, gt)


def _cache(tmp: Path, frames: list[int], step: int = 6, set_name: str = "warehouse-val") -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "meta.json").write_text(json.dumps({"set": set_name, "key": "x", "step": step, "classes": CLASSES,
                                               "model": "m.onnx", "imgsz": 640}), encoding="utf-8")
    with open(tmp / "Warehouse_010_Camera_0000.jsonl", "w") as fh:
        for f in frames:
            fh.write(json.dumps({"f": f, "d": [["person", 0.9, 0.1, 0.1, 0.2, 0.4]]}) + "\n")
    return tmp


@pytest.fixture
def one_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = {"classes": CLASSES, "conf": 0.25, "min_h": 0.02, "step": 6}
    monkeypatch.setattr(bench_events, "load_config", lambda kind: cfg)
    monkeypatch.setattr(bench_events, "test_clips", lambda set_name, step=None: [(_clip(), None)])


def test_boxes_on_a_complete_cache(tmp_path: Path, one_clip: None) -> None:
    rep = bench_events.boxes("warehouse-val", _cache(tmp_path, [0, 6, 12]))
    assert rep["frames"] == 3 and rep["conf"] == 0.25 and rep["min_h"] == 0.02
    assert rep["classes"]["person"]["recall"] == 1.0 and rep["classes"]["person"]["precision"] == 1.0
    assert rep["size_bins"]["large"] == [0.15, 1.0]


def test_boxes_refuses_boxes_of_another_set(tmp_path: Path, one_clip: None) -> None:
    with pytest.raises(SystemExit, match="warehouse"):
        bench_events.boxes("warehouse-val", _cache(tmp_path, [0, 6, 12], set_name="warehouse"))


def test_boxes_refuses_a_missing_clip(tmp_path: Path, one_clip: None) -> None:
    d = _cache(tmp_path, [0, 6, 12])
    (d / "Warehouse_010_Camera_0000.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        bench_events.boxes("warehouse-val", d)


def test_boxes_refuses_a_cache_of_another_step(tmp_path: Path, one_clip: None) -> None:
    with pytest.raises(SystemExit):
        bench_events.boxes("warehouse-val", _cache(tmp_path, [0, 4, 8], step=4))


def test_boxes_refuses_a_cache_missing_frames(tmp_path: Path, one_clip: None) -> None:
    with pytest.raises((SystemExit, ValueError, RuntimeError)):
        bench_events.boxes("warehouse-val", _cache(tmp_path, [0, 6]))


# ---------------------------------------------------------------------------------------------------------------
# causes() vs evaluate(): a model that knows more classes than the set
# ---------------------------------------------------------------------------------------------------------------


class _PastTheCheck(Exception):
    pass


def test_causes_accepts_a_cache_whose_model_knows_more_classes(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    def stop(*a: object, **k: object) -> None:
        raise _PastTheCheck

    monkeypatch.setattr(bench_events, "test_clips", stop)
    d = tmp_path / "dets"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"set": "warehouse-val", "key": "x", "step": 6,
                                             "classes": CLASSES + ["humanoid_robot", "mobile_robot"]}))
    with pytest.raises(_PastTheCheck):
        bench_events.causes("warehouse-val", d)

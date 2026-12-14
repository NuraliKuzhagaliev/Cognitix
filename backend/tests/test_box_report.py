"""Box-level recall report of the event benchmark."""

from __future__ import annotations

from cognitix import event_bench as B
from cognitix.events import Obj

CLASSES = ["person", "forklift", "pallet_truck"]


def det(cls: str, conf: float, box: tuple[float, float, float, float]) -> dict:
    return {"cls": cls, "conf": conf, "box": list(box)}


def test_recall_by_size_and_what_boxes_hit() -> None:
    small = Obj("p1", "person", (0.10, 0.10, 0.12, 0.14))  # 4 % high
    large = Obj("p2", "person", (0.40, 0.20, 0.50, 0.60))  # 40 %
    truck = Obj("t1", "pallet_truck", (0.70, 0.70, 0.80, 0.80))  # 10 %
    dets = [det("person", 0.9, (0.40, 0.21, 0.50, 0.60)),  # finds the large person
            det("person", 0.8, (0.40, 0.20, 0.50, 0.61)),  # a second box on the same, already found person
            det("forklift", 0.7, (0.70, 0.70, 0.80, 0.80)),  # the pallet truck taken for a forklift
            det("person", 0.6, (0.0, 0.8, 0.05, 0.95)),  # nothing there
            det("person", 0.1, (0.10, 0.10, 0.12, 0.14)),  # below conf: ignored
            det("humanoid_robot", 0.9, (0.2, 0.2, 0.3, 0.5))]  # a class the set does not score: ignored
    r = B.box_report([([small, large, truck], dets)], CLASSES, conf=0.25)
    p = r["person"]
    assert p["objects"] == 2 and p["recall"] == 0.5
    assert p["by_size"]["small"] == {"objects": 1, "recall": 0.0} and p["by_size"]["large"] == {"objects": 1, "recall": 1.0}
    assert p["boxes"] == 3 and p["precision"] == round(1 / 3, 3)
    assert p["duplicate_boxes"] == 1 and p["boxes_on_other_class"] == 0 and p["boxes_on_nothing"] == 1
    f = r["forklift"]
    assert f["objects"] == 0 and f["recall"] is None and f["boxes"] == 1 and f["boxes_on_other_class"] == 1
    assert r["pallet_truck"]["recall"] == 0.0 and r["pallet_truck"]["by_size"]["medium"]["objects"] == 1


def test_min_height_applies_to_both_sides() -> None:
    tiny = Obj("p", "person", (0.1, 0.1, 0.11, 0.11))  # 1 % high
    r = B.box_report([([tiny], [det("person", 0.9, (0.5, 0.5, 0.51, 0.51))])], CLASSES, conf=0.25, min_h=0.02)
    assert r["person"]["objects"] == 0 and r["person"]["boxes"] == 0


def test_one_box_finds_one_object() -> None:
    a = Obj("a", "person", (0.1, 0.1, 0.3, 0.5))
    b = Obj("b", "person", (0.11, 0.1, 0.31, 0.5))
    r = B.box_report([([a, b], [det("person", 0.9, (0.1, 0.1, 0.3, 0.5))])], CLASSES, conf=0.25)
    assert r["person"]["recall"] == 0.5 and r["person"]["precision"] == 1.0

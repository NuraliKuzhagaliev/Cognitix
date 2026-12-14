"""Merging datasets with different labeled classes: label states, resolving unknown classes, teacher calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cognitix import dataset_merge as D

ROOT = Path(__file__).resolve().parents[2]
RAW = {
    "classes": ["person", "forklift", "robot"],
    "sources": {
        "warehouse": {"map": {"Person": "person", "Forklift": "forklift", "Robot": "robot"},
                      "labeled": ["person", "forklift", "robot"]},
        "loco": {"map": {"forklift": "forklift"}, "labeled": ["forklift"], "absent": ["robot"],
                 "unknown": ["person"]},
    },
    "teacher": {"prompts": {"person": ["person"]}},
}
TH = {"person": D.Thresholds(0.2, 0.6)}


def test_the_project_taxonomy_is_valid() -> None:
    tax = D.load_taxonomy(ROOT / "benchmarks" / "taxonomy.json")
    assert tax.classes[0] == "person"
    for s in tax.sources.values():
        assert set(s.states) == set(tax.classes)


def test_every_class_needs_exactly_one_state() -> None:
    tax = D.parse_taxonomy(RAW)
    assert tax.unknown("loco") == ["person"] and tax.unknown("warehouse") == []
    bad = json.loads(json.dumps(RAW))
    bad["sources"]["loco"]["absent"].append("person")
    with pytest.raises(ValueError, match="two states"):
        D.parse_taxonomy(bad)
    bad = json.loads(json.dumps(RAW))
    bad["sources"]["loco"]["absent"] = []
    with pytest.raises(ValueError, match="no state"):
        D.parse_taxonomy(bad)


def test_a_source_cannot_map_to_a_class_it_does_not_label_fully() -> None:
    bad = json.loads(json.dumps(RAW))
    bad["sources"]["loco"]["map"]["worker"] = "person"
    with pytest.raises(ValueError, match="unknown in this source"):
        D.parse_taxonomy(bad)


def test_an_unknown_class_needs_a_teacher_prompt() -> None:
    bad = json.loads(json.dumps(RAW))
    bad["teacher"]["prompts"] = {}
    with pytest.raises(ValueError, match="no prompt"):
        D.parse_taxonomy(bad)


def test_sure_boxes_become_pseudo_labels_unsure_ones_are_painted_and_weak_ones_left() -> None:
    labels = [D.Label("forklift", (0.5, 0.5, 0.9, 0.9), "source")]
    teacher = [("person", 0.9, (0.0, 0.0, 0.1, 0.3)),  # sure: pseudo label
               ("person", 0.4, (0.2, 0.0, 0.3, 0.3)),  # unsure: grey
               ("person", 0.1, (0.4, 0.0, 0.45, 0.2)),  # weak: nothing
               ("forklift", 0.99, (0.0, 0.6, 0.2, 0.9))]  # a labeled class: the teacher never touches it
    r = D.resolve(labels, teacher, ["person"], TH, "yoloe")
    assert [(lab.cls, lab.provenance) for lab in r.labels] == [("forklift", "source"), ("person", "pseudo:yoloe")]
    assert r.grey == [(0.2, 0.0, 0.3, 0.3)] and r.partial == []


def test_the_same_object_is_not_labeled_twice() -> None:
    teacher = [("person", 0.9, (0.0, 0.0, 0.1, 0.3)), ("person", 0.7, (0.0, 0.01, 0.1, 0.31)),
               ("person", 0.4, (0.005, 0.0, 0.1, 0.3))]
    r = D.resolve([], teacher, ["person"], TH, "t")
    assert len(r.labels) == 1 and r.grey == []


def test_an_unsure_driver_is_painted_but_not_the_forklift_under_him() -> None:
    labels = [D.Label("forklift", (0.4, 0.4, 0.6, 0.8), "source")]
    r = D.resolve(labels, [("person", 0.4, (0.42, 0.3, 0.5, 0.6))], ["person"], TH, "t")
    assert r.grey == r.partial == [(0.42, 0.3, 0.5, 0.6)]
    out = D.paint(np.zeros((100, 100, 3), np.uint8), r.grey, protect=[labels[0].box])
    assert (out[30:40, 42:50] == D.GREY).all() and (out[40:80, 40:60] == 0).all()


def test_paint_fills_the_box_with_training_grey_and_leaves_the_rest() -> None:
    img = np.zeros((100, 200, 3), np.uint8)
    out = D.paint(img, [(0.5, 0.5, 1.0, 1.0)])
    assert (out[50:, 100:] == D.GREY).all() and (out[:50] == 0).all() and (out[:, :100] == 0).all()
    assert (img == 0).all()  # the input is not changed


def test_yolo_lines_use_taxonomy_indices() -> None:
    tax = D.parse_taxonomy(RAW)
    lines = D.yolo_lines([D.Label("forklift", (0.0, 0.0, 0.5, 0.5), "source"),
                          D.Label("person", (0.2, 0.2, 0.2, 0.4), "source")], tax)  # empty box dropped
    assert lines == ["1 0.250000 0.250000 0.500000 0.500000"]


def test_thresholds_must_be_ordered() -> None:
    with pytest.raises(ValueError):
        D.Thresholds(0.7, 0.3)


def test_calibration_picks_high_for_precision_and_low_for_recall() -> None:
    gt = [(0.1 * k, 0.0, 0.1 * k + 0.05, 0.2) for k in range(10)]
    # 10 real objects: 8 found at 0.9, 1 at 0.3, 1 never; 2 false boxes at 0.5
    dets = [(0.9, b) for b in gt[:8]] + [(0.3, gt[8])] + [(0.5, (0.0, 0.5, 0.05, 0.7)), (0.5, (0.1, 0.5, 0.15, 0.7))]
    cal = D.calibrate([(dets, gt)], precision=0.95, recall=0.9)
    assert cal.thresholds.high == 0.55  # above the false boxes: 8 of 8 right
    assert cal.thresholds.low == 0.3  # finds 9 of 10
    assert cal.precision_at_high == 1.0 and cal.recall_at_low == 0.9 and cal.objects == 10


def test_calibration_says_when_the_recall_is_never_reached() -> None:
    gt = [(0.0, 0.0, 0.1, 0.1), (0.5, 0.5, 0.6, 0.6)]
    cal = D.calibrate([([(0.8, gt[0])], gt)], recall=0.95)
    assert cal.thresholds.low == 0.05 and cal.recall_at_low == 0.5


def test_a_source_can_override_a_calibrated_threshold_with_a_reason() -> None:
    raw = json.loads(json.dumps(RAW))
    raw["teacher"]["overrides"] = {"loco": {"person": {"high": 0.65, "why": "posters"}}}
    tax = D.parse_taxonomy(raw)
    th = tax.thresholds("loco", {"person": D.Thresholds(0.2, 0.25)})
    assert th == {"person": D.Thresholds(0.2, 0.65)}
    assert tax.thresholds("warehouse", {"person": D.Thresholds(0.2, 0.25)}) == {}
    for bad, msg in (({"loco": {"person": {"high": 0.65}}}, "why"),
                     ({"warehouse": {"person": {"high": 0.65, "why": "x"}}}, "not unknown"),
                     ({"nope": {"person": {"high": 0.65, "why": "x"}}}, "unknown source")):
        raw["teacher"]["overrides"] = bad
        with pytest.raises(ValueError, match=msg):
            D.parse_taxonomy(raw)

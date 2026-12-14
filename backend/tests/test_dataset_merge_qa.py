"""QA edge cases for dataset merging and the warehouse training-set builder (independent review, plan stage G)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from cognitix import dataset_merge as D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import build_warehouse_data as W  # noqa: E402

TAX = D.load_taxonomy(W.TAXONOMY)
TH = {"person": D.Thresholds(0.2, 0.65)}


# ---------------------------------------------------------------- resolve


def test_an_operator_next_to_a_pallet_truck_is_painted_outside_the_truck() -> None:
    """Fixed (QA finding 1): an unsure person that overlaps a labeled pallet truck is painted where it is not the
    truck, so the person is no longer taught as background and the truck keeps its pixels."""
    truck = D.Label("pallet_truck", (0.40, 0.50, 0.60, 0.90), "source")
    operator = ("person", 0.5, (0.55, 0.30, 0.65, 0.85))  # standing at the tiller
    r = D.resolve([truck], [operator], ["person"], TH, "t")
    assert r.labels == [truck] and r.grey == [operator[2]] and r.partial == [operator[2]]
    img = np.zeros((100, 100, 3), np.uint8)
    out = D.paint(img, r.grey, protect=[truck.box])
    assert (out[30:50, 55:65] == D.GREY).all()  # above the truck: painted
    assert (out[50:90, 55:60] == 0).all()  # inside the truck: untouched
    assert (out[50:85, 61:65] == D.GREY).all()  # beside the truck, still the operator: painted


def test_painting_never_covers_a_labeled_object() -> None:
    truck = D.Label("forklift", (0.0, 0.0, 0.5, 0.5), "source")
    unsure = ("person", 0.3, (0.46, 0.0, 0.7, 0.5))
    r = D.resolve([truck], [unsure], ["person"], TH, "t")
    out = D.paint(np.zeros((100, 100, 3), np.uint8), r.grey, protect=[lab.box for lab in r.labels])
    assert (out[0:50, 0:50] == 0).all() and (out[0:50, 51:70] == D.GREY).all()


def test_low_equal_high_never_paints() -> None:
    th = {"person": D.Thresholds(0.4, 0.4)}
    r = D.resolve([], [("person", 0.4, (0, 0, 0.1, 0.1)), ("person", 0.39, (0.5, 0.5, 0.6, 0.6))], ["person"], th, "t")
    assert len(r.labels) == 1 and r.grey == [] and r.partial == []


def test_grey_never_covers_a_pseudo_label_of_a_surer_detection() -> None:
    sure = ("person", 0.9, (0.1, 0.1, 0.3, 0.6))
    unsure = ("person", 0.3, (0.25, 0.1, 0.45, 0.6))  # IoU < 0.5, covers 25 % of the pseudo person
    r = D.resolve([], [unsure, sure], ["person"], TH, "t")
    assert [lab.provenance for lab in r.labels] == ["pseudo:t"] and r.grey == [unsure[2]] and r.partial == [unsure[2]]
    out = D.paint(np.zeros((100, 100, 3), np.uint8), r.grey, protect=[lab.box for lab in r.labels])
    assert (out[10:60, 10:30] == 0).all()  # the pseudo person keeps its pixels


# ---------------------------------------------------------------- paint


@pytest.mark.parametrize("box", [(0.0, 0.0, 1.0, 1.0), (0.999, 0.999, 1.0, 1.0), (-0.1, -0.1, 0.0001, 0.0001),
                                 (0.5, 0.5, 0.5, 0.5), (0.9, 0.2, 1.2, 0.4)])
def test_paint_handles_edges_and_degenerate_boxes(box: D.Box) -> None:
    img = np.zeros((7, 13, 3), np.uint8)
    out = D.paint(img, [box])
    assert out.shape == img.shape and set(np.unique(out)) <= {0, D.GREY}


def test_paint_covers_the_whole_box_rounding_outward() -> None:
    img = np.zeros((10, 10, 3), np.uint8)
    out = D.paint(img, [(0.15, 0.15, 0.35, 0.35)])
    assert (out[1:4, 1:4] == D.GREY).all() and out[4:].max() == 0 and out[:, 4:].max() == 0


# ---------------------------------------------------------------- calibrate


def test_calibration_says_when_no_box_reaches_the_top_of_the_grid() -> None:
    """Fixed (QA finding 6): no grid value reaches the precision -> high falls back to 0.95, and with no teacher box
    at or above it the precision is None and precision_reached False, not a vacuous 1.0."""
    gt = [(0.0, 0.0, 0.1, 0.1)]
    dets = [(0.5, (0.5, 0.5, 0.6, 0.6))]  # one false box, never right
    cal = D.calibrate([(dets, gt)])
    assert cal.thresholds.high == 0.95
    assert cal.precision_at_high is None and cal.precision_reached is False


def test_calibration_with_no_teacher_boxes() -> None:
    cal = D.calibrate([([], [(0.0, 0.0, 0.1, 0.1)])])
    assert cal.thresholds == D.Thresholds(0.05, 0.95) and cal.recall_at_low == 0.0


def test_calibration_needs_objects() -> None:
    with pytest.raises(ValueError, match="no labeled objects"):
        D.calibrate([([(0.9, (0, 0, 1, 1))], [])])


def test_one_box_cannot_match_two_objects() -> None:
    gt = [(0.0, 0.0, 0.2, 0.2), (0.01, 0.0, 0.21, 0.2)]
    assert D.matched([(0.9, (0.0, 0.0, 0.2, 0.2))], gt, 0.5) == (1, 1)


# ---------------------------------------------------------------- taxonomy


def test_override_that_contradicts_calibration_is_refused() -> None:
    """An override with both bounds out of order is refused when the taxonomy is read; a low above the calibrated
    high is refused with both numbers in the message once the calibration is known."""
    raw = json.loads(W.TAXONOMY.read_text(encoding="utf-8"))
    raw["teacher"]["overrides"]["loco"]["person"] = {"low": 0.7, "high": 0.5, "why": "x"}
    with pytest.raises(ValueError, match="low <= high"):
        D.parse_taxonomy(raw)
    raw["teacher"]["overrides"]["loco"]["person"] = {"low": 0.5, "why": "x"}
    tax = D.parse_taxonomy(raw)
    with pytest.raises(ValueError, match="above high"):
        tax.thresholds("loco", {"person": D.Thresholds(0.2, 0.25)})


def test_a_source_state_key_typo_is_caught() -> None:
    raw = json.loads(W.TAXONOMY.read_text(encoding="utf-8"))
    raw["sources"]["loco"]["unknwon"] = raw["sources"]["loco"].pop("unknown")
    with pytest.raises(ValueError, match="no state"):
        D.parse_taxonomy(raw)


# ---------------------------------------------------------------- build --only


def _item(stem: str, split: str) -> W.Item:
    return stem, split, "x", np.full((20, 40, 3), 80, np.uint8), [D.Label("person", (0.1, 0.1, 0.5, 0.9), "source")]


def test_build_only_replaces_that_source_and_keeps_the_others(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "wh"
    for sub in ("images", "labels"):
        for split in ("train", "val"):
            (out / sub / split).mkdir(parents=True)
    (out / "teacher.json").write_text(json.dumps({"teacher": "t.pt", "classes": {"person": {"low": 0.2, "high": 0.25}}}))
    (out / "images" / "train" / "loco_keep.jpg").write_bytes(b"x")
    (out / "labels" / "train" / "loco_keep.txt").write_text("")
    (out / "images" / "val" / "ppe_stale.jpg").write_bytes(b"x")
    (out / "labels" / "val" / "ppe_stale.txt").write_text("")
    (out / "manifest-loco.jsonl").write_text('{"stem": "loco_keep"}\n')
    (out / "counts-loco.json").write_text(json.dumps({"counts": {"train images": 1}}))
    monkeypatch.setattr(W, "OUT", out)
    monkeypatch.setattr(W, "ppe_items", lambda tax: iter([_item("ppe_a", "train"), _item("ppe_b", "val")]))
    W.cmd_build(TAX, 150, ["construction-ppe"])
    names = sorted(p.name for p in out.rglob("*") if p.is_file())
    assert "ppe_stale.jpg" not in names and "ppe_stale.txt" not in names
    assert {"loco_keep.jpg", "loco_keep.txt", "ppe_a.jpg", "ppe_b.txt"} <= set(names)
    assert (out / "manifest-loco.jsonl").read_text() == '{"stem": "loco_keep"}\n'
    man = [json.loads(line) for line in (out / "manifest-construction-ppe.jsonl").read_text().splitlines()]
    assert [m["stem"] for m in man] == ["ppe_a", "ppe_b"]
    rep = json.loads((out / "report.json").read_text())
    assert set(rep["sources"]) == {"construction-ppe", "loco"}
    assert cv2.imread(str(out / "images" / "train" / "ppe_a.jpg")) is not None


def test_only_without_names_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixed (QA finding 8): `build --only` with no source names no longer means 'rebuild every source'."""
    monkeypatch.setattr(W, "cmd_build", lambda tax, every, only: pytest.fail("must not build"))
    monkeypatch.setattr(sys, "argv", ["x", "build", "--only"])
    with pytest.raises(SystemExit):
        W.main()

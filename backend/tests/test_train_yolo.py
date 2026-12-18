"""Repeat-factor sampling of the YOLO training script (scripts/train_yolo.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
yaml = pytest.importorskip("yaml")
import train_yolo as T  # noqa: E402


def test_rare_class_images_are_repeated_and_common_ones_are_not(tmp_path: Path) -> None:
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "labels" / "train").mkdir(parents=True)
    (tmp_path / "data.yaml").write_text("path: x\ntrain: images/train\nval: images/val\nnames:\n  0: person\n  1: forklift\n")
    for i in range(100):  # every image has a person, 1 in 25 also a forklift
        (tmp_path / "images" / "train" / f"{i}.jpg").write_bytes(b"x")
        rows = ["0 0.5 0.5 0.1 0.1"] + (["1 0.2 0.2 0.1 0.1"] if i % 25 == 0 else [])
        (tmp_path / "labels" / "train" / f"{i}.txt").write_text("\n".join(rows))
    path, s = T.repeat_factors(tmp_path, 0.3)
    listed = (tmp_path / "train_rfs.txt").read_text().split()
    assert s["repeat_by_class"] == {"person": 1.0, "forklift": pytest.approx(2.74, abs=0.01)}
    forklift_images = {str((tmp_path / "images" / "train" / f"{i}.jpg").resolve()) for i in range(0, 100, 25)}
    assert all(2 <= listed.count(p) <= 3 for p in forklift_images)
    assert all(listed.count(p) == 1 for p in set(listed) - forklift_images) and s["images"] == 100
    cfg = yaml.safe_load(path.read_text())
    assert cfg["train"].endswith("train_rfs.txt") and cfg["val"] == "images/val" and cfg["names"][1] == "forklift"

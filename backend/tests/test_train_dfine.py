"""Augmentation and label reading of the D-FINE fine-tuning script (scripts/train_dfine.py)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
pytest.importorskip("yaml")
import train_dfine as T  # noqa: E402


def test_crop_drops_boxes_with_their_classes() -> None:
    img = np.zeros((100, 200, 3), np.uint8)
    boxes = np.array([[0, 0, 10, 10], [150, 50, 190, 90], [90, 40, 110, 60]], np.float32)
    cls = np.array([0, 1, 2])
    for seed in range(200):
        out, b, c = T.augment(img, boxes, cls, random.Random(seed))
        assert len(b) == len(c) and out.shape[2] == 3
        h, w = out.shape[:2]
        assert (b[:, [0, 2]] <= w).all() and (b[:, [1, 3]] <= h).all() and (b >= 0).all()
        for bb, k in zip(b, c):  # a kept box keeps its own class: its size never exceeds that class's original
            assert bb[2] - bb[0] <= {0: 10, 1: 40, 2: 20}[int(k)] + 1e-3


def test_flip_mirrors_boxes() -> None:
    img = np.zeros((100, 200, 3), np.uint8)
    boxes = np.array([[10, 10, 30, 50]], np.float32)
    calls = iter([0.0, 0.9, 0.9])  # flip, no crop, no colour jitter
    rng2 = random.Random(0)
    rng2.random = lambda: next(calls)  # type: ignore[method-assign]
    _, b, c = T.augment(img, boxes, np.array([4]), rng2)
    assert b.tolist() == [[170, 10, 190, 50]] and c.tolist() == [4]


def test_read_split(tmp_path: Path) -> None:
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    (tmp_path / "images" / "val" / "a.jpg").write_bytes(b"x")
    (tmp_path / "images" / "val" / "b.jpg").write_bytes(b"x")
    (tmp_path / "labels" / "val" / "a.txt").write_text("1 0.5 0.5 0.2 0.4\n\n3 0.1 0.1 0.1 0.1\n")
    items = T.read_split(tmp_path, "val")
    assert [p.name for p, _ in items] == ["a.jpg", "b.jpg"]
    assert items[0][1] == [(1, 0.5, 0.5, 0.2, 0.4), (3, 0.1, 0.1, 0.1, 0.1)] and items[1][1] == []


def test_each_worker_draws_its_own_augmentations(monkeypatch: pytest.MonkeyPatch) -> None:
    import pickle

    torch = pytest.importorskip("torch")
    ds = T.YoloDetection([], processor=None, train=True)
    copies = [pickle.loads(pickle.dumps(ds)) for _ in range(3)]  # how DataLoader workers get the dataset
    seeds = iter([11, 12, 13])
    firsts = []
    for c in copies:
        monkeypatch.setattr(torch, "initial_seed", lambda s=next(seeds): s)  # each worker's own torch seed
        firsts.append(c.rng.random())
    assert len(set(firsts)) == 3

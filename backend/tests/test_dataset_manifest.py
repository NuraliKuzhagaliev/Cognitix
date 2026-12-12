"""The benchmark split by place (scripts/dataset_manifest.py): one place in one split, re-renders of test scenes
never trained on, and the event benchmark refusing the closed test building for training."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_events  # noqa: E402
import dataset_manifest as M  # noqa: E402


def _cal(scale: float, x: float, y: float, cams: int = 2) -> dict:
    return {"sensors": [{"type": "camera", "id": f"Camera_{i:04d}", "scaleFactor": scale,
                         "translationToGlobalCoordinates": {"x": x, "y": y}, "attributes": []} for i in range(cams)]}


def test_scenes_of_one_building_share_a_key() -> None:
    a = M.building_key(_cal(9.556443402356491, 143.48441758413102, 106.54608918805569))
    assert a == "map-9.556-143.48-106.55"
    assert M.building_key(_cal(9.5564434, 143.484417, 106.546089)) == a, "float noise does not split a building"
    assert M.building_key(_cal(49.51, 19.29, 21.0)) != a
    bad = _cal(9.556, 143.48, 106.55)
    bad["sensors"][1]["scaleFactor"] = 10.0
    with pytest.raises(ValueError, match="disagree"):
        M.building_key(bad)


def _splits(**rule: object) -> dict:
    return {"datasets": {"nvidia-2026": {"test": ["A"], "val": ["B"], "train": ["C"], **rule}}}


def _entry(scene: str, place: str) -> dict:
    return {"id": f"nvidia/train/{scene}", "dataset": "nvidia-2026", "place": place}


def test_every_scene_lands_in_the_split_of_its_building() -> None:
    entries = [_entry("Warehouse_000", "A"), _entry("Warehouse_010", "B"), _entry("Warehouse_017", "C")]
    assert M.assign(entries, _splits()) == []
    assert [e["split"] for e in entries] == ["test", "val", "train"]


def test_a_building_in_two_splits_or_in_none_is_refused() -> None:
    twice = M.assign([_entry("Warehouse_000", "A")], _splits(train=["A", "C"]))
    assert any("place A is in both train and test" in p for p in twice)
    nowhere = M.assign([_entry("Warehouse_099", "Z")], _splits())
    assert nowhere == ["nvidia/train/Warehouse_099: place Z is in no split"]


def test_a_rerender_of_a_test_scene_must_be_excluded() -> None:
    rule = {"rerenders": {"nvidia/train/Warehouse_001": "nvidia/train/Warehouse_000"}}
    problems = M.assign([_entry("Warehouse_001", "C")], _splits(**rule))  # its own building happens to be "train"
    assert problems == ["nvidia/train/Warehouse_001 re-renders nvidia/train/Warehouse_000 and must be excluded"]
    ok = _splits(**rule, excluded={"nvidia/train/Warehouse_001": "re-render of the test scene 000"})
    entries = [_entry("Warehouse_001", "C")]
    assert M.assign(entries, ok) == [] and entries[0]["split"] == "excluded"
    no_reason = _splits(**rule, excluded={"nvidia/train/Warehouse_001": ""})
    assert "excluded without a reason" in " ".join(M.assign([_entry("Warehouse_001", "C")], no_reason))


def test_the_committed_split_is_clean_and_keeps_meva_out_of_training() -> None:
    splits = json.loads(M.SPLITS.read_text(encoding="utf-8"))
    nvidia, meva = splits["datasets"]["nvidia-2026"], splits["datasets"]["meva"]
    places = [p for s in M.SPLIT_NAMES for p in nvidia.get(s, [])]
    assert len(places) == len(set(places))
    assert not meva.get("train") and not meva.get("val"), "MEVA is an independent measurement only"


def test_the_benchmark_refuses_the_test_building_for_training(monkeypatch: pytest.MonkeyPatch,
                                                              tmp_path: Path) -> None:
    paiss = tmp_path / "paiss"
    for scene, cal in (("train/Warehouse_000", _cal(9.556443, 143.484417, 106.546089)),
                       ("train/Warehouse_017", _cal(49.51, 19.29, 21.0))):
        (paiss / scene).mkdir(parents=True)
        (paiss / scene / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
    monkeypatch.setattr(bench_events, "PAISS", paiss)
    assert bench_events.scene_split("train/Warehouse_000") == "test"
    assert bench_events.scene_split("train/Warehouse_017") == "train"
    monkeypatch.setattr(bench_events, "WAREHOUSE_TRAIN", {"train/Warehouse_000": ["Camera_0000"]})
    with pytest.raises(SystemExit, match="not a training building"):
        bench_events.prepare_warehouse(10)
    monkeypatch.setattr(bench_events, "WAREHOUSE_TEST", ["train/Warehouse_017"])
    with pytest.raises(SystemExit, match="not in the closed test building"):
        bench_events.warehouse_clips()

"""Independent QA of scripts/dataset_manifest.py and the split guards in scripts/bench_events.py.

Edge cases (missing ground truth, no cameras, empty MEVA folder, a dataset missing from splits.json), determinism of
the --write output, and known gaps of the guards (marked xfail strict, so a fix turns them into failures to update).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_events  # noqa: E402
import dataset_manifest as M  # noqa: E402


def _cal(scale: float, x: float, y: float, cams: int = 2, fps: str = "30") -> dict:
    return {"sensors": [{"type": "camera", "id": f"Camera_{i:04d}", "scaleFactor": scale,
                         "translationToGlobalCoordinates": {"x": x, "y": y},
                         "attributes": [{"name": "fps", "value": fps}]} for i in range(cams)]}


def _scene(root: Path, name: str, cal: dict, gt: dict | None = None, videos: int = 2) -> Path:
    d = root / name
    (d / "videos").mkdir(parents=True)
    (d / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
    for i in range(videos):
        (d / "videos" / f"Camera_{i:04d}.mp4").write_bytes(b"")
    if gt is not None:
        (d / "ground_truth.json").write_text(json.dumps(gt), encoding="utf-8")
    return d


def test_scene_without_ground_truth_has_no_objects_and_summary_survives(tmp_path: Path) -> None:
    d = _scene(tmp_path, "train/Warehouse_900", _cal(1.0, 2.0, 3.0))
    e = M.nvidia_scene(d)
    assert "objects" not in e and "seconds" not in e
    e["split"] = "train"
    rows = M.summary([e])
    assert len(rows) == 1 and "0.0 min" in rows[0]


def test_object_count_is_distinct_ids_per_type_not_boxes(tmp_path: Path) -> None:
    gt = {"0": [{"object type": "Person", "object id": 1}, {"object type": "Person", "object id": 1},
                {"object type": "Forklift", "object id": 1}],
          "1": [{"object type": "Person", "object id": 2}]}
    e = M.nvidia_scene(_scene(tmp_path, "train/Warehouse_901", _cal(1.0, 2.0, 3.0), gt))
    assert e["objects"] == {"Forklift": 1, "Person": 2}
    assert e["frames"] == 2 and e["seconds"] == round(2 / 30, 1)


def test_scene_with_no_cameras_is_refused_with_a_clear_error() -> None:
    with pytest.raises(ValueError):
        M.building_key({"sensors": [{"type": "lidar"}]})


def test_no_camera_error_message_says_no_cameras() -> None:
    with pytest.raises(ValueError, match="no camera"):
        M.building_key({"sensors": []})


def test_cameras_with_different_fps_give_no_fps_and_a_30_fps_guess(tmp_path: Path) -> None:
    cal = _cal(1.0, 2.0, 3.0)
    cal["sensors"][1]["attributes"] = [{"name": "fps", "value": "25"}]
    gt = {str(i): [] for i in range(60)}
    e = M.nvidia_scene(_scene(tmp_path, "train/Warehouse_902", cal, gt))
    assert e["fps"] is None and e["seconds"] == 2.0  # silent 30 fps fallback: documented here, not flagged


def test_empty_or_missing_meva_folder_gives_no_clips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(M, "MEVA", tmp_path / "nope")
    assert M.meva_clips() == []
    (tmp_path / "meva" / "videos").mkdir(parents=True)
    monkeypatch.setattr(M, "MEVA", tmp_path / "meva")
    assert M.meva_clips() == []


def test_meva_clip_without_annotations_is_marked_unannotated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "videos").mkdir()
    (tmp_path / "annotations").mkdir()
    (tmp_path / "videos" / "2018-03-11.16-15-00.16-20-00.school.G421.r13.avi").write_bytes(b"")
    (tmp_path / "videos" / "garbage.r13.avi").write_bytes(b"")  # silently skipped
    monkeypatch.setattr(M, "MEVA", tmp_path)
    clips = M.meva_clips()
    assert [c["id"] for c in clips] == ["meva/2018-03-11.16-15-00.16-20-00.school.G421"]
    assert clips[0]["annotated"] is False and clips[0]["activities"] is None and clips[0]["seconds"] == 300.0


def test_splits_file_missing_a_dataset_is_a_problem() -> None:
    e = {"id": "meva/x", "dataset": "meva", "place": "school/G421"}
    problems = M.assign([e], {"datasets": {"nvidia-2026": {"test": ["A"]}}})
    assert problems == ["meva/x: no split rule for dataset meva"]


def test_place_in_two_splits_is_reported_once_per_extra_split() -> None:
    splits = {"datasets": {"d": {"train": ["A"], "val": ["A"], "test": ["A"]}}}
    problems = M.assign([], splits)
    assert len(problems) == 2


def _entries() -> list[dict]:
    entries = [M.nvidia_scene(d) for split in ("train", "val", "test")
               for d in sorted((M.PAISS / split).glob("Warehouse_*")) if (d / "calibration.json").is_file()]
    entries += M.meva_clips()
    assert M.assign(entries, json.loads(M.SPLITS.read_text(encoding="utf-8"))) == []
    return entries


needs_data = pytest.mark.skipif(not (M.PAISS / "train").is_dir() or not (M.MEVA / "videos").is_dir(),
                                reason="benchmark data not downloaded")


@needs_data
def test_write_output_is_deterministic_and_matches_the_committed_manifest(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    outs = []
    for i in range(2):
        out = tmp_path / f"m{i}.json"
        monkeypatch.setattr(M, "OUT", out)
        monkeypatch.setattr(M, "ROOT", tmp_path)  # relative_to in the final print
        monkeypatch.setattr(sys, "argv", ["dataset_manifest.py", "--write"])
        M.main()
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]
    assert outs[0] == (ROOT / "benchmarks" / "manifest.json").read_bytes(), "manifest.json is stale"


@needs_data
def test_real_split_matches_the_documented_buildings() -> None:
    by_split: dict[str, set[str]] = {}
    for e in _entries():
        if e["dataset"] == "nvidia-2026":
            by_split.setdefault(e["split"], set()).add(e["id"].rsplit("_", 1)[1])
    assert by_split["test"] == {"000", "002", "004", "006", "020"}
    assert by_split["excluded"] == {"003", "005"}, "re-renders of 002 and 004 are not independent test scenes"
    assert by_split["val"] == {"010", "011"}
    assert by_split["train"] == {"008", "009", "012", "013", "014", "015", "016", "017", "018", "019", "022"}


@needs_data
def test_benchmark_scene_lists_agree_with_the_split() -> None:
    assert all(bench_events.scene_split(s) == "train" for s in bench_events.WAREHOUSE_TRAIN)
    assert all(bench_events.scene_split(s) == "test" for s in bench_events.WAREHOUSE_TEST)
    assert {s for s, _ in bench_events.WAREHOUSE_VAL} <= set(bench_events.WAREHOUSE_TRAIN)


@needs_data
def test_cached_prepared_warehouse_holds_only_training_buildings() -> None:
    images = bench_events.WORK / "warehouse" / "images"
    if not images.is_dir():
        pytest.skip("no prepared warehouse dataset")
    scenes = {p.name.split("_Camera")[0] for p in images.rglob("*.jpg")}
    for s in scenes:
        found = list(M.PAISS.glob(f"*/{s}"))
        assert len(found) == 1, s
        assert bench_events.scene_split(f"{found[0].parent.name}/{s}") == "train", s


@needs_data
def test_same_ground_truth_reappears_only_inside_one_split() -> None:
    """Scene pairs with byte-identical object tracks (appearance re-renders) must share a split."""
    import hashlib

    digest: dict[str, list[tuple[str, str]]] = {}
    for e in _entries():
        if e["dataset"] != "nvidia-2026":
            continue
        gt = M.PAISS / e["id"].split("/", 1)[1] / "ground_truth.json"
        h = hashlib.sha1()
        with open(gt, "rb") as fh:
            h.update(fh.read(4_000_000))
        digest.setdefault(h.hexdigest(), []).append((e["id"], e["split"]))
    for group in digest.values():
        assert len({s for _, s in group if s != "excluded"}) <= 1, group  # a re-render is excluded or in the same split


def _two_buildings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, splits: dict) -> None:
    paiss = tmp_path / "paiss"
    for scene, key in (("train/Warehouse_010", (14.421, 74.67, 41.47)), ("train/Warehouse_017", (49.51, 19.29, 21.0)),
                       ("train/Warehouse_001", (9.556, 143.48, 106.55))):
        (paiss / scene).mkdir(parents=True)
        (paiss / scene / "calibration.json").write_text(json.dumps(_cal(*key)), encoding="utf-8")
    sp = tmp_path / "splits.json"
    sp.write_text(json.dumps(splits), encoding="utf-8")
    monkeypatch.setattr(bench_events, "PAISS", paiss)
    monkeypatch.setattr(M, "SPLITS", sp)


def test_validation_building_is_refused_for_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _two_buildings(tmp_path, monkeypatch, {"datasets": {"nvidia-2026": {
        "val": ["map-14.421-74.67-41.47"], "train": ["map-49.51-19.29-21"]}}})
    monkeypatch.setattr(bench_events, "WAREHOUSE_TRAIN", {"train/Warehouse_010": ["Camera_0000"]})
    monkeypatch.setattr(bench_events, "warehouse_gt", lambda s: (_ for _ in ()).throw(AssertionError("reached")))
    with pytest.raises(SystemExit):
        bench_events.prepare_warehouse(10)


def test_excluded_scene_is_not_a_training_scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _two_buildings(tmp_path, monkeypatch, {"datasets": {"nvidia-2026": {
        "train": ["map-49.51-19.29-21"],
        "excluded": {"nvidia/train/Warehouse_017": "re-render of a test scene"}}}})
    assert bench_events.scene_split("train/Warehouse_017") != "train"


def test_rerender_of_a_test_scene_is_refused_for_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """001 is not downloaded; if it is, its map frame puts it in the test building and training refuses it."""
    _two_buildings(tmp_path, monkeypatch, {"datasets": {"nvidia-2026": {
        "test": ["map-9.556-143.48-106.55"], "train": ["map-49.51-19.29-21"]}}})
    assert bench_events.scene_split("train/Warehouse_001") == "test"
    monkeypatch.setattr(bench_events, "WAREHOUSE_TRAIN", {"train/Warehouse_001": ["Camera_0000"]})
    with pytest.raises(SystemExit, match="not a training building"):
        bench_events.prepare_warehouse(10)

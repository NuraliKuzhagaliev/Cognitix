"""Boxes of detectors run in their own framework (scripts/detect_native.py) land in the same cache as ONNX ones."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cognitix import event_bench as B
from cognitix.events import Obj

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_events as E  # noqa: E402
import detect_native as N  # noqa: E402

CFG = {"classes": ["person", "forklift"], "step": 6, "min_h": 0.0, "conf": 0.25}


class FakeRunner:
    classes = ["person", "forklift", "humanoid_robot"]
    extra = {"runtime": "fake", "prompts": None}

    def __call__(self, img: np.ndarray) -> list[N.Det]:
        return [("person", 0.9, (0.1, 0.1, 0.3, 0.6)), ("humanoid_robot", 0.8, (0.5, 0.1, 0.7, 0.6))]


@pytest.fixture
def one_clip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> B.Clip:
    clip = B.Clip("W/Cam", "W/Cam", 30.0, 6, [0, 6, 12], {0: [Obj("p", "person", (0.1, 0.1, 0.3, 0.6))]})
    monkeypatch.setattr(E, "load_config", lambda kind: CFG)
    monkeypatch.setattr(E, "test_clips", lambda name, step=None: [(clip, None)])
    monkeypatch.setattr(E, "clip_frames", lambda c, s: ((f, np.zeros((8, 8, 3), np.uint8)) for f in c.frames))
    model = tmp_path / "m.pt"
    model.write_bytes(b"weights")
    return clip


def test_native_boxes_are_cached_and_scored_like_onnx_ones(tmp_path: Path, one_clip: B.Clip) -> None:
    out = tmp_path / "dets"
    N.run("warehouse-val", FakeRunner(), tmp_path / "m.pt", 640, out, "cuda")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["runtime"] == "fake" and meta["classes"] == FakeRunner.classes and meta["device"] == "cuda"
    rows = [json.loads(line) for line in (out / E._cache_name(one_clip)).open()]
    assert [r["f"] for r in rows] == one_clip.frames and rows[0]["d"][0] == ["person", 0.9, 0.1, 0.1, 0.3, 0.6]
    rep = E.boxes("warehouse-val", out)  # the cache passes the shared check and is read by the box report
    assert rep["classes"]["person"]["recall"] == 1.0 and rep["classes"]["person"]["boxes"] == 3


def test_the_runtime_is_part_of_the_cache_key(tmp_path: Path, one_clip: B.Clip) -> None:
    model = tmp_path / "m.pt"
    onnx_like = E.cache_meta("warehouse-val", model, ["person", "forklift"], 640, "cuda")
    native = E.cache_meta("warehouse-val", model, ["person", "forklift"], 640, "cuda", extra={"runtime": "x"})
    assert onnx_like["key"] != native["key"] and "runtime" not in onnx_like
    E.claim_cache(tmp_path / "c", native)
    with pytest.raises(SystemExit, match="runtime"):
        E.claim_cache(tmp_path / "c", E.cache_meta("warehouse-val", model, ["person", "forklift"], 640, "cuda",
                                                   extra={"runtime": "y"}))


def test_a_detector_without_a_scored_class_is_refused(tmp_path: Path, one_clip: B.Clip) -> None:
    runner: Any = FakeRunner()
    runner.classes = ["person"]
    with pytest.raises(SystemExit, match="forklift"):
        N.run("warehouse-val", runner, tmp_path / "m.pt", 640, tmp_path / "d", "cuda")


def test_two_prompts_on_one_object_keep_the_surest_box() -> None:
    dets = [("pallet_truck", 0.4, (0.1, 0.1, 0.3, 0.3)), ("pallet_truck", 0.7, (0.11, 0.1, 0.3, 0.3)),
            ("forklift", 0.5, (0.1, 0.1, 0.3, 0.3)), ("pallet_truck", 0.3, (0.6, 0.6, 0.8, 0.8))]
    assert N.merge_synonyms(dets) == [dets[1], dets[2], dets[3]]


def test_a_model_folder_is_identified_by_all_its_files(tmp_path: Path) -> None:
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "config.json").write_text("{}")
    (tmp_path / "m" / "model.safetensors").write_bytes(b"w1")
    one = E.file_sha256(tmp_path / "m")
    (tmp_path / "m" / "model.safetensors").write_bytes(b"w2")
    assert E.file_sha256(tmp_path / "m") != one
    (tmp_path / "e").mkdir()
    with pytest.raises(FileNotFoundError):
        E.file_sha256(tmp_path / "e")


def test_deimv2_onnx_boxes_come_back_normalised_with_our_class_names() -> None:
    r = N.DEIMv2OnnxRunner.__new__(N.DEIMv2OnnxRunner)
    r.imgsz, r.classes = 640, ["person", "forklift"]
    seen = {}

    class Session:
        def run(self, _outputs, feed):
            seen.update(feed)
            return (np.array([[1, 0, 0]]),  # onnxruntime hands back float32: the cache writes plain floats
                    np.array([[[64.0, 32.0, 320.0, 640.0], [0, 0, 10, 10], [0, 0, 5, 5]]], np.float32),
                    np.array([[0.9, 0.5, 0.05]], np.float32))

    r.session = Session()
    img = np.full((360, 480, 3), 255, np.uint8)
    dets = r(img)
    assert seen["images"].shape == (1, 3, 640, 640) and seen["orig_target_sizes"].tolist() == [[640, 640]]
    assert np.allclose(seen["images"][0, 0, 0, 0], (1.0 - 0.485) / 0.229)  # white, ImageNet-normalised
    assert dets[0][0] == "forklift" and np.allclose(dets[0][1], 0.9) and np.allclose(dets[0][2], (0.1, 0.05, 0.5, 1.0))
    json.dumps(dets)  # plain Python numbers, as the cache stores them
    assert len(dets) == 2  # the 0.05 box is under the cache's floor


def test_postprocess_clips_to_the_frame_and_suppresses_duplicates_within_a_class_only() -> None:
    dets = [("person", 0.9, (0.10, 0.10, 0.30, 0.60)), ("person", 0.6, (0.11, 0.10, 0.31, 0.61)),  # duplicate
            ("forklift", 0.5, (0.10, 0.10, 0.30, 0.60)),  # same place, other class: kept
            ("person", 0.4, (0.95, 0.5, 1.08, 0.9)),  # crosses the edge: clipped
            ("person", 0.3, (1.01, 0.5, 1.2, 0.9))]  # entirely outside: dropped
    out = N.postprocess(dets)
    assert [(c, p) for c, p, _ in out] == [("person", 0.9), ("person", 0.4), ("forklift", 0.5)]
    assert out[1][2] == (0.95, 0.5, 1.0, 0.9)


def test_refining_an_old_detr_cache_gives_the_key_a_fresh_run_would(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(N.E, "load_config", lambda kind: {"classes": ["person"], "step": 6})
    model = tmp_path / "m.onnx"
    model.write_bytes(b"w")
    fresh = N.E.cache_meta("warehouse-val", model, ["person"], 640, "cuda",
                           extra={"runtime": "deimv2-onnx", "prompts": None, **N.POSTPROCESS})
    old = N.E.cache_meta("warehouse-val", model, ["person"], 640, "cuda",
                         extra={"runtime": "deimv2-onnx", "prompts": None})
    src, out = tmp_path / "old", tmp_path / "new"
    src.mkdir()
    (src / "meta.json").write_text(json.dumps(old))
    row = {"f": 6, "d": [["person", 0.9, 0.1, 0.1, 0.3, 0.6], ["person", 0.6, 0.11, 0.1, 0.31, 0.61]]}
    (src / "clip.jsonl").write_text(json.dumps(row) + "\n")
    N.refine(src, out)
    assert json.loads((out / "meta.json").read_text())["key"] == fresh["key"] != old["key"]
    assert json.loads((out / "clip.jsonl").read_text())["d"] == [["person", 0.9, 0.1, 0.1, 0.3, 0.6]]
    with pytest.raises(SystemExit, match="post-processed already"):
        N.refine(out, tmp_path / "again")


def test_tiled_boxes_get_their_own_cache_key_and_untiled_keys_do_not_move(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(E, "load_config", lambda kind: {"classes": ["person"], "step": 6})
    model = tmp_path / "m.onnx"
    model.write_bytes(b"w")
    plain = E.cache_meta("warehouse-val", model, ["person"], 640, "cuda")
    tiled = E.cache_meta("warehouse-val", model, ["person"], 640, "cuda", tiling={"tile": 640, "overlap": 0.2})
    assert plain["tiling"] is None and tiled["tiling"] == {"tile": 640, "overlap": 0.2}
    assert plain["key"] != tiled["key"]
    assert plain["key"] == "dac0f46e4dace3f9"  # the key the code before tiling gave these inputs (commit 65ce317)
    with pytest.raises(ValueError):
        E.detect("warehouse-val", model, ["person"], 640, tmp_path / "c", tiling={"tile": -5, "overlap": 0.2})

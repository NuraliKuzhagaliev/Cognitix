"""Measurement fixes (plan v4, stage 0): benchmark boxes tied to the model that made them, tiling decided from the
training images only, and one time base for events in files, cameras and the offline run."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from cognitix import tiling
from cognitix.events import Obj, RuleSet
from cognitix.ml.package import build_package
from cognitix.ml.runtime import run_video
from cognitix.ml.stream import FrameSource, RulesMonitor, SourceSpec, run_streams
from test_ml_runtime import make_constant_onnx, write_video

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_events  # noqa: E402

WHOLE = {"name": "all", "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}
DWELL = {"id": "stay", "type": "dwell", "object_class": "forklift", "anchor": "bottom_center", "min_seconds": 1.0}


# --------------------------------------------------------------------------- benchmark cache


def _model(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


def test_a_cache_folder_belongs_to_one_model(tmp_path: Path) -> None:
    out = tmp_path / "dets"
    model = _model(tmp_path / "m.onnx", b"model one")
    meta = bench_events.cache_meta("detrac-A", model, ["car"], 640)
    bench_events.claim_cache(out, meta)
    assert json.loads((out / "meta.json").read_text(encoding="utf-8"))["key"] == meta["key"]
    bench_events.claim_cache(out, bench_events.cache_meta("detrac-A", model, ["car"], 640))  # same model: reused

    _model(model, b"model two, written over the first")  # a new ONNX at the same path
    with pytest.raises(SystemExit, match="model_sha256"):
        bench_events.claim_cache(out, bench_events.cache_meta("detrac-A", model, ["car"], 640))
    with pytest.raises(SystemExit, match="imgsz"):
        bench_events.claim_cache(out, bench_events.cache_meta("detrac-A", _model(tmp_path / "m.onnx", b"model one"),
                                                              ["car"], 960))


def test_boxes_of_two_devices_are_never_mixed_and_cpu_keys_did_not_change(tmp_path: Path) -> None:
    model = _model(tmp_path / "m.onnx", b"model one")
    cpu = bench_events.cache_meta("detrac-A", model, ["car"], 640)
    assert "device" not in cpu  # folders made before the device was recorded keep their key and stay usable
    assert bench_events.cache_meta("detrac-A", model, ["car"], 640, "cpu")["key"] == cpu["key"]
    out = tmp_path / "dets"
    bench_events.claim_cache(out, cpu)
    with pytest.raises(SystemExit, match="device"):
        bench_events.claim_cache(out, bench_events.cache_meta("detrac-A", model, ["car"], 640, "cuda"))
    gpu = tmp_path / "dets-cuda"
    bench_events.claim_cache(gpu, bench_events.cache_meta("detrac-A", model, ["car"], 640, "cuda"))
    with pytest.raises(SystemExit, match="device"):
        bench_events.claim_cache(gpu, cpu)


def test_boxes_of_an_unknown_model_are_not_reused(tmp_path: Path) -> None:
    out = tmp_path / "old"
    out.mkdir()
    (out / "MVI_1.jsonl").write_text('{"f": 0, "d": []}\n', encoding="utf-8")
    meta = bench_events.cache_meta("detrac-A", _model(tmp_path / "m.onnx", b"x"), ["car"], 640)
    with pytest.raises(SystemExit, match="without a meta.json"):
        bench_events.claim_cache(out, meta)
    (out / "meta.json").write_text(json.dumps({"model": "m.onnx", "imgsz": 640}), encoding="utf-8")  # before the key
    with pytest.raises(SystemExit, match="another model"):
        bench_events.claim_cache(out, meta)


# --------------------------------------------------------------------------- tiling


def _split_dataset(root: Path, obj_train: int, obj_val: int) -> Path:
    """4K frames: three training images with objects of obj_train px, one validation image with obj_val px."""
    w, h = 3840, 2160
    coco = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "bolt"}]}
    aid = 1
    for i, (split, obj) in enumerate((("train", obj_train), ("train", obj_train), ("train", obj_train),
                                      ("val", obj_val))):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        name = f"f{i:06d}.jpg"
        cv2.imwrite(str(root / "images" / split / name), np.full((64, 64, 3), 90, np.uint8))
        coco["images"].append({"id": i + 1, "file_name": f"images/{split}/{name}", "width": w, "height": h})
        for k in range(6 if split == "train" else 30):
            coco["annotations"].append({"id": aid, "image_id": i + 1, "category_id": 0,
                                        "bbox": [10 + 60 * k, 10, obj, obj]})
            aid += 1
    (root / "annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    return root


def test_tiling_is_decided_from_training_images_only(tmp_path: Path) -> None:
    # Validation alone is full of tiny objects (30 of 48 boxes): counted with it, the share would call for tiles.
    assert tiling.plan(_split_dataset(tmp_path / "a", obj_train=400, obj_val=24), 640) is None
    small = tiling.plan(_split_dataset(tmp_path / "b", obj_train=24, obj_val=400), 640)
    assert small and small["tiny_share"] == 1.0 and small["boxes"] == 18  # the 30 large validation boxes left out


# --------------------------------------------------------------------------- time base


def test_a_file_is_timed_by_its_frames_and_a_loop_is_a_gap(tmp_path: Path) -> None:
    video = write_video(tmp_path / "in.mp4", frames=12, size=(64, 64), fps=10.0)
    src = FrameSource(SourceSpec("f", str(video)), loop=True)
    seen = []
    for _ in range(14):
        assert src.read() is not None
        seen.append((round(src.last_t, 3), src.gap))
    src.stop()
    assert seen[:12] == [(round(i / 10, 3), False) for i in range(12)]
    assert seen[12] == (1.2, True) and seen[13] == (1.3, False), "the count goes on; only the restart is a gap"


class _Still:
    """A detector that always sees one forklift in the middle of the frame."""

    def detect(self, frame: np.ndarray) -> list[dict]:
        return [{"cls": "forklift", "conf": 0.9, "box": [0.4, 0.4, 0.6, 0.6]}]


def _monitor() -> RulesMonitor:
    return RulesMonitor(_Still(), WHOLE, [{**DWELL, "min_seconds": 60.0}])  # type: ignore[arg-type]


def test_an_outage_is_not_time_spent_in_the_zone() -> None:
    frame = np.zeros((8, 8, 3), np.uint8)
    control, broken = _monitor(), _monitor()
    for n, t in enumerate((0.0, 1.0, 2.0)):
        assert control.update(frame, n, t) == [] and broken.update(frame, n, t) == []
    broken.gap()  # the stream came back ten minutes later
    assert [e["type"] for e in control.update(frame, 3, 600.0)] == ["dwell"], "without the gap the outage counts"
    assert broken.update(frame, 3, 600.0) == [] and broken.update(frame, 4, 601.0) == []
    assert [e["type"] for e in broken.update(frame, 5, 661.0)] == ["dwell"], "a full minute after it does"


def test_a_count_is_not_confirmed_across_a_gap() -> None:
    rules = RuleSet(None, [{"id": "crowd", "type": "count", "object_class": "person", "min_count": 2,
                            "confirm_s": 30.0, "area": "frame"}])
    pair = [Obj("a", "person", (0.1, 0.1, 0.2, 0.3)), Obj("b", "person", (0.5, 0.1, 0.6, 0.3))]
    assert rules.step(0, 0.0, pair) == []
    rules.gap()
    assert rules.step(1, 300.0, pair) == [] and [e.type for e in rules.step(2, 330.0, pair)] == ["count"]


def test_a_file_on_a_camera_gives_the_events_of_the_offline_run(tmp_path: Path) -> None:
    """Paced at 5 samples a second, a 10-FPS file used to be timed by the wall clock (twice as fast as the video):
    a 1 s dwell fired 0.5 s into the video. Now the camera and run_video agree."""
    model = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    zipped = build_package(tmp_path / "pkg.zip", version="v1", onnx_path=model, classes=["forklift"], imgsz=64,
                           zone=WHOLE, rule=None, rules=[DWELL], dataset_version="ds-1", train_meta={})
    with zipfile.ZipFile(zipped["path"]) as zf:
        zf.extractall(tmp_path / "pkg")
    video = write_video(tmp_path / "in.mp4", frames=20, size=(64, 64), fps=10.0)
    got: list[dict] = []
    run_streams(tmp_path / "pkg", [SourceSpec("cam", str(video))], max_fps=5, on_event=got.append,
                stats_every_s=60, duration_s=30)
    offline = run_video(model, ["forklift"], video, zone=WHOLE, rules=[DWELL], imgsz=64)["events"]
    assert [e["t"] for e in offline] == [1.0]
    assert [(e["type"], e["t"]) for e in got] == [("dwell", 1.0)]


def test_ids_keep_counting_across_a_gap() -> None:
    """Consumers of events.jsonl join events by track id: an object after a break must not reuse an earlier id."""
    mon = _monitor()
    frame = np.zeros((8, 8, 3), np.uint8)
    mon.update(frame, 0, 0.0)
    before = {d["track_id"] for d in mon.tracker.update(_Still().detect(frame))}
    mon.gap()
    after = {d["track_id"] for d in mon.tracker.update(_Still().detect(frame))}
    assert before and after and not before & after


def test_shards_started_together_share_one_cache_folder(tmp_path: Path) -> None:
    """Eight processes claim the same new folder at once (Windows locks a file while it is written)."""
    import subprocess

    model = _model(tmp_path / "m.onnx", b"model")
    code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import bench_events as b; "
            "b.claim_cache(Path(sys.argv[2]), b.cache_meta('detrac-A', Path(sys.argv[3]), ['car'], 640))")
    procs = [subprocess.Popen([sys.executable, "-c", code, str(ROOT / "scripts"), str(tmp_path / "dets"), str(model)],
                              cwd=str(ROOT / "backend"), stderr=subprocess.PIPE, text=True) for _ in range(8)]
    errors = [p.communicate(timeout=120)[1] for p in procs]
    assert all(p.returncode == 0 for p in procs), errors


# --------------------------------------------------------------------------- one sampling rate


def _pkg(tmp_path: Path, **kw: object) -> Path:
    model = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    zipped = build_package(tmp_path / "pkg.zip", version="v1", onnx_path=model, classes=["forklift"], imgsz=64,
                           zone=WHOLE, rule=None, rules=[DWELL], dataset_version="ds-1", train_meta={}, **kw)
    with zipfile.ZipFile(zipped["path"]) as zf:
        zf.extractall(tmp_path / "pkg")
    return tmp_path / "pkg"


def test_a_detection_package_carries_its_sampling_rate(tmp_path: Path) -> None:
    from cognitix.ml.package import DETECTION_PER_SECOND
    from cognitix.ml.stream import load_package

    pkg = _pkg(tmp_path)
    assert json.loads((pkg / "rules.json").read_text(encoding="utf-8"))["inference"]["per_second"] == 5.0
    assert load_package(pkg).per_second == DETECTION_PER_SECOND == 5.0
    rules = json.loads((pkg / "rules.json").read_text(encoding="utf-8"))
    del rules["inference"]["per_second"]  # a package built before the rate was stored runs as fast as it can
    (pkg / "rules.json").write_text(json.dumps(rules), encoding="utf-8")
    assert load_package(pkg).per_second is None
    with pytest.raises(ValueError, match="per_second"):
        (tmp_path / "bad").mkdir()
        _pkg(tmp_path / "bad", per_second=0)


def test_the_offline_run_and_a_camera_take_the_same_frames(tmp_path: Path) -> None:
    video = write_video(tmp_path / "in.mp4", frames=12, size=(64, 64), fps=10.0)
    model = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    run = run_video(model, ["forklift"], video, zone=WHOLE, rules=[DWELL], imgsz=64, per_second=5.0)
    assert run["frames"] == 12 and run["samples"] == 6 and run["per_second"] == 5.0
    src = FrameSource(SourceSpec("f", str(video)), loop=True, per_second=5.0)
    seen = []
    for _ in range(8):
        assert src.read() is not None
        seen.append((round(src.last_t, 3), src.gap))
    src.stop()
    assert seen == [(0.0, False), (0.2, False), (0.4, False), (0.6, False), (0.8, False), (1.0, False),
                    (1.2, True), (1.4, False)]
    assert src.frames_in == 15, "every frame is decoded (event clips need them), every second one is processed"


def test_a_package_on_a_file_camera_matches_its_offline_run(tmp_path: Path) -> None:
    from cognitix.ml.runtime import run_package_dir

    pkg = _pkg(tmp_path)
    video = write_video(tmp_path / "in.mp4", frames=30, size=(64, 64), fps=10.0)
    got: list[dict] = []
    run_streams(pkg, [SourceSpec("cam", str(video))], on_event=got.append, stats_every_s=60, duration_s=30)
    offline = run_package_dir(pkg, video)
    assert offline["samples"] == 15
    assert [(e["type"], e["t"]) for e in got] == [(e["type"], e["t"]) for e in offline["events"]] == [("dwell", 1.0)]


def test_a_camera_below_its_rate_is_reported_slow(tmp_path: Path) -> None:
    import time as _time

    from cognitix.ml import stream

    pkg = stream.Package("detection", ["forklift"], 5.0, lambda: None, None)  # type: ignore[arg-type,return-value]
    cam = stream._Camera(SourceSpec("c", "rtsp://127.0.0.1:9/x"), pkg, max_fps=None, loop=False, emit=lambda e: None,
                         started=_time.monotonic(), source_options={})  # a live camera, never started
    cam.source.status = "live"
    cam._window_samples = 2  # 2 samples in a second against a target of 5
    snap = cam.snapshot(1.0)
    assert snap["target_fps"] == 5.0 and snap["slow"] is True and snap["slow_s"] == 1.0
    cam._window_samples = 5
    assert cam.snapshot(1.0)["slow"] is False and cam.slow_s == 1.0
    cam.source.reconnects += 1  # an interval with a reconnect is down time, not slowness
    cam._window_samples = 1
    assert cam.snapshot(1.0)["slow"] is False and cam.slow_s == 1.0

    video = write_video(tmp_path / "in.mp4", frames=4, size=(64, 64), fps=10.0)
    on_file = stream._Camera(SourceSpec("f", str(video)), pkg, max_fps=None, loop=False, emit=lambda e: None,
                             started=_time.monotonic(), source_options={})
    on_file.source.status = "live"
    assert on_file.snapshot(1.0)["slow"] is False, "a file is timed by its frames: its pace changes no event"


def _with_names(path: Path, names: dict[int, str] | None) -> Path:
    onnx = pytest.importorskip("onnx")
    make_constant_onnx(path, 64, 5, (32, 32, 10, 10))
    if names is not None:
        model = onnx.load(str(path))
        entry = model.metadata_props.add()
        entry.key, entry.value = "names", str(names)  # how Ultralytics writes it
        onnx.save(model, str(path))
    return path


def test_boxes_are_named_with_the_model_s_own_classes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A model trained on the merged taxonomy (5 classes) is benchmarked on the warehouse set (3 classes): class
    index 3 is a humanoid robot, never a pallet truck, and the set's classes must all be in the model."""
    monkeypatch.setattr(bench_events, "load_config", lambda kind: {"classes": ["person", "forklift", "pallet_truck"]})
    five = {0: "person", 1: "forklift", 2: "pallet_truck", 3: "humanoid_robot", 4: "mobile_robot"}
    model = _with_names(tmp_path / "m5.onnx", five)
    assert bench_events.detector_classes("warehouse", model) == list(five.values())
    model = _with_names(tmp_path / "m2.onnx", {0: "person", 1: "forklift"})
    with pytest.raises(SystemExit, match="pallet_truck"):
        bench_events.detector_classes("warehouse", model)
    model = _with_names(tmp_path / "plain.onnx", None)  # a model that does not say: the set's list, as before
    assert bench_events.detector_classes("warehouse", model) == ["person", "forklift", "pallet_truck"]
    side = tmp_path / "plain.classes.json"
    side.write_text(json.dumps(["forklift", "person", "pallet_truck"]))
    assert bench_events.detector_classes("warehouse", model) == ["forklift", "person", "pallet_truck"]

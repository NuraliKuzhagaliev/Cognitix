"""Tests for the Train/Deploy ML module.

Fast tests need only numpy/cv2/onnxruntime (+ onnx to build a tiny constant model).
The end-to-end training smoke test is slow and runs only with COGNITIX_SLOW=1.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))

from cognitix.ml.package import build_package  # noqa: E402
from cognitix.ml.runtime import (  # noqa: E402
    Detector,
    IouTracker,
    Letterbox,
    benchmark,
    boxes_to_normalised,
    decode_output,
    letterbox,
)

ZONE = {"name": "dock", "points": [[0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]]}
RULE = {"object_class": "forklift", "min_outside_frames": 2, "min_inside_frames": 2, "cooldown_s": 5.0}


# --------------------------------------------------------------------------- helpers


def write_video(path: Path, frames: int = 40, size: tuple[int, int] = (640, 360), fps: float = 10.0) -> Path:
    """Grey floor with a yellow box driving left -> right across the frame."""
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), "cv2.VideoWriter could not open mp4v writer"
    for i in range(frames):
        writer.write(draw_scene(w, h, x=int(20 + (w - 140) * i / max(1, frames - 1)), y=h // 2 - 40, seed=i))
    writer.release()
    return path


def draw_scene(w: int, h: int, x: int, y: int, seed: int, box_w: int = 100, box_h: int = 80) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 120, np.uint8)
    img = cv2.add(img, rng.integers(0, 20, (h, w, 3), dtype=np.uint8))
    cv2.rectangle(img, (x, y), (x + box_w, y + box_h), (0, 210, 240), -1)  # yellow body (BGR)
    cv2.rectangle(img, (x + 10, y + box_h - 12), (x + 30, y + box_h), (30, 30, 30), -1)  # wheels
    cv2.rectangle(img, (x + box_w - 30, y + box_h - 12), (x + box_w - 10, y + box_h), (30, 30, 30), -1)
    return img


def make_constant_onnx(path: Path, imgsz: int, n_classes: int, box_px: tuple[float, float, float, float]) -> Path:
    """Tiny valid ONNX model that always outputs one detection (class 0) at box_px (cx, cy, w, h)."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    n = 4
    const = np.zeros((1, 4 + n_classes, n), np.float32)
    const[0, :4, 0] = box_px
    const[0, 4, 0] = 0.9
    graph = helper.make_graph(
        [
            helper.make_node("ReduceSum", ["images"], ["s"], keepdims=0),
            helper.make_node("Mul", ["s", "zero"], ["z"]),
            helper.make_node("Add", ["z", "const"], ["output0"]),
        ],
        "constant_detector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, imgsz, imgsz])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + n_classes, n])],
        [numpy_helper.from_array(np.zeros((), np.float32), "zero"), numpy_helper.from_array(const, "const")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


# --------------------------------------------------------------------------- tracker


def det(box: list[float], cls: str = "forklift") -> dict:
    return {"cls": cls, "conf": 0.9, "box": box}


def test_tracker_keeps_ids_for_moving_objects() -> None:
    tracker = IouTracker(iou_threshold=0.3, max_age=2)
    for i in range(10):
        dx = i * 0.01
        out = tracker.update([det([0.6 - dx, 0.1, 0.8 - dx, 0.3]), det([0.1 + dx, 0.5, 0.3 + dx, 0.7])])
        assert [d["track_id"] for d in out] == ["t1", "t2"]


def test_tracker_survives_short_gap_and_drops_old_tracks() -> None:
    tracker = IouTracker(iou_threshold=0.3, max_age=2)
    box = [0.1, 0.1, 0.3, 0.3]
    assert tracker.update([det(box)])[0]["track_id"] == "t1"
    tracker.update([])
    tracker.update([])
    assert tracker.update([det(box)])[0]["track_id"] == "t1"  # missed 2 <= max_age
    for _ in range(3):
        tracker.update([])
    assert tracker.update([det(box)])[0]["track_id"] == "t2"  # t1 was dropped


def test_tracker_does_not_match_across_classes() -> None:
    tracker = IouTracker()
    tracker.update([det([0.1, 0.1, 0.3, 0.3], "forklift")])
    out = tracker.update([det([0.1, 0.1, 0.3, 0.3], "person")])
    assert out[0]["track_id"] == "t2"


# --------------------------------------------------------------------------- geometry / decode


@pytest.mark.parametrize("size,imgsz", [((640, 360), 640), ((1280, 720), 320), ((300, 500), 256)])
def test_letterbox_box_round_trip(size: tuple[int, int], imgsz: int) -> None:
    w, h = size
    padded, lb = letterbox(np.zeros((h, w, 3), np.uint8), imgsz)
    assert padded.shape == (imgsz, imgsz, 3)
    norm = np.array([[0.1, 0.2, 0.55, 0.9]])
    in_px = norm * [w, h, w, h] * lb.ratio + [lb.pad_x, lb.pad_y, lb.pad_x, lb.pad_y]
    np.testing.assert_allclose(boxes_to_normalised(in_px, lb), norm, atol=1e-9)


def test_letterbox_pads_short_side_symmetrically() -> None:
    _, lb = letterbox(np.zeros((360, 640, 3), np.uint8), 640)
    assert (lb.ratio, lb.pad_x, lb.pad_y) == (1.0, 0.0, 140.0)


def test_decode_applies_conf_threshold_and_per_class_nms() -> None:
    lb = Letterbox(ratio=1.0, pad_x=0.0, pad_y=140.0, orig_w=640, orig_h=360)
    # columns: candidates; rows: cx, cy, w, h, score_forklift, score_person
    cand = np.array(
        [
            [320, 320, 100, 80, 0.90, 0.00],  # forklift, best
            [322, 321, 100, 80, 0.80, 0.00],  # duplicate of the first -> suppressed
            [321, 320, 100, 80, 0.00, 0.70],  # same place but person -> kept (other class)
            [100, 200, 50, 50, 0.10, 0.05],  # below conf -> dropped
        ],
        np.float32,
    ).T[None]
    out = decode_output(cand, lb, ["forklift", "person"], conf=0.25, iou=0.45)
    assert sorted((d["cls"], d["conf"]) for d in out) == [("forklift", 0.9), ("person", 0.7)]
    fork = next(d for d in out if d["cls"] == "forklift")
    np.testing.assert_allclose(fork["box"], [270 / 640, 140 / 360, 370 / 640, 220 / 360], atol=1e-4)


def test_decode_rejects_wrong_output_shape() -> None:
    lb = Letterbox(1.0, 0.0, 0.0, 10, 10)
    with pytest.raises(ValueError, match="Unexpected model output shape"):
        decode_output(np.zeros((1, 7, 3), np.float32), lb, ["forklift"], 0.25, 0.45)


# --------------------------------------------------------------------------- detector + package


def test_detector_and_benchmark_on_constant_model(tmp_path: Path) -> None:
    model = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    video = write_video(tmp_path / "in.mp4", frames=8, size=(64, 64))
    dets = Detector(model, ["forklift"], imgsz=64).detect(np.zeros((64, 64, 3), np.uint8))
    assert len(dets) == 1 and dets[0]["cls"] == "forklift"
    np.testing.assert_allclose(dets[0]["box"], [0.375, 0.375, 0.625, 0.625], atol=1e-4)
    with pytest.raises(ValueError, match="Model expects input"):
        Detector(model, ["forklift"], imgsz=640)
    bench = benchmark(model, ["forklift"], video, imgsz=64, max_frames=5)
    assert bench["frames"] == 5 and bench["provider"] == "CPUExecutionProvider"
    assert bench["mean_ms"] > 0 and bench["p95_ms"] >= 0 and bench["cpu_name"]


def test_build_package_contents_and_packaged_runner(tmp_path: Path) -> None:
    model = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    result = build_package(
        tmp_path / "pkg" / "cognitix-v1.zip",
        version="v1",
        onnx_path=model,
        classes=["forklift"],
        imgsz=64,
        zone=ZONE,
        rule=RULE,
        dataset_version="ds-1",
        train_meta={"metrics": {"map50": 0.5}},
    )
    expected = {
        "model.onnx",
        "manifest.json",
        "rules.json",
        "run.py",
        "README.txt",
        "requirements.txt",
        "cognitix_runtime/__init__.py",
        "cognitix_runtime/runtime.py",
        "cognitix_runtime/events.py",
        "cognitix_runtime/stream.py",
        "cognitix_runtime/alerts.py",
        "cognitix_runtime/feedback.py", "cognitix_runtime/health.py",
        "device.py",
        "alerts.example.json",
    }
    with zipfile.ZipFile(result["path"]) as zf:
        assert set(zf.namelist()) == expected == set(result["files"])
        manifest = json.loads(zf.read("manifest.json"))
        zf.extractall(tmp_path / "unzipped")
    assert result["size_bytes"] > 0 and len(result["sha256"]) == 64
    assert manifest["version"] == "v1" and manifest["classes"] == ["forklift"] and manifest["imgsz"] == 64
    assert len(manifest["model_sha256"]) == 64 and manifest["dataset_version"] == "ds-1"

    video = write_video(tmp_path / "in.mp4", frames=6, size=(64, 64))
    out_json = tmp_path / "events.json"
    proc = subprocess.run(
        [sys.executable, "run.py", "--video", str(video), "--out", str(out_json)],
        cwd=tmp_path / "unzipped",
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["frames"] == 6 and data["tracks"] == 1 and data["events"] == []  # constant box never moves


def test_build_package_rejects_invalid_zone(tmp_path: Path) -> None:
    model = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    with pytest.raises(ValueError, match="at least 3 points"):
        build_package(
            tmp_path / "x.zip",
            version="v1",
            onnx_path=model,
            classes=["forklift"],
            imgsz=64,
            zone={"points": [[0, 0], [1, 1]]},
            rule=RULE,
            dataset_version="ds",
            train_meta={},
        )


def test_train_raises_training_unavailable_without_ultralytics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cognitix.ml import train

    monkeypatch.setattr(train, "ultralytics_available", lambda: False)
    with pytest.raises(train.TrainingUnavailable, match="ultralytics"):
        train.train_yolo(tmp_path, tmp_path / "runs", epochs=1)


# --------------------------------------------------------------------------- slow end-to-end


def make_smoke_dataset(root: Path, n_train: int = 18, n_val: int = 6, size: tuple[int, int] = (640, 360)) -> Path:
    w, h = size
    rng = np.random.default_rng(0)
    for i in range(n_train + n_val):
        split = "train" if i < n_train else "val"
        bw, bh = int(rng.integers(70, 140)), int(rng.integers(60, 110))
        x, y = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / "images" / split / f"f{i:03d}.jpg"), draw_scene(w, h, x, y, seed=100 + i, box_w=bw, box_h=bh))
        cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
        (root / "labels" / split / f"f{i:03d}.txt").write_text(f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}\n")
    (root / "data.yaml").write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: forklift\n", encoding="utf-8"
    )
    return root


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("COGNITIX_SLOW") != "1", reason="set COGNITIX_SLOW=1 to run training")
def test_train_export_benchmark_package_end_to_end() -> None:
    from cognitix.ml.train import train_yolo, ultralytics_available

    if not ultralytics_available():
        pytest.skip("ultralytics not installed")
    work = REPO / "data" / "ml-smoke"
    shutil.rmtree(work, ignore_errors=True)
    dataset = make_smoke_dataset(work / "dataset")

    progress: list[dict] = []
    epochs = int(os.environ.get("COGNITIX_SMOKE_EPOCHS", "3"))
    train = train_yolo(dataset, work / "runs", epochs=epochs, imgsz=640, progress=progress.append)
    assert [p["epoch"] for p in progress] == list(range(1, epochs + 1))
    assert Path(train["onnx"]).is_file() and train["epochs"] == epochs
    assert all(0.0 <= v <= 1.0 for v in train["metrics"].values())

    # A job resumed after training had finished only validates and exports: no second training anywhere.
    log = work / "runs" / "train" / "results.csv"
    before = log.read_text()
    again = train_yolo(dataset, work / "runs", epochs=epochs, imgsz=640, progress=progress.append)
    assert again["resumed"] and again["epochs"] is None and len(progress) == epochs
    assert log.read_text() == before and not (REPO / "runs").exists() and not (REPO / "backend" / "runs").exists()
    assert again["metrics"]["map50"] == pytest.approx(train["metrics"]["map50"], abs=1e-6)

    video = write_video(work / "smoke.mp4", frames=60)
    bench = benchmark(train["onnx"], ["forklift"], video, imgsz=640, max_frames=60)
    pkg = build_package(
        work / "cognitix-smoke-v1.zip",
        version="v1",
        onnx_path=Path(train["onnx"]),
        classes=["forklift"],
        imgsz=640,
        zone=ZONE,
        rule=RULE,
        dataset_version="smoke-1",
        train_meta=train,
    )
    unzipped = work / "package"
    with zipfile.ZipFile(pkg["path"]) as zf:
        zf.extractall(unzipped)
    proc = subprocess.run(
        [sys.executable, "run.py", "--video", str(video), "--out", str(work / "events.json")],
        cwd=unzipped,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    summary = {
        "train": train,
        "onnx_size_bytes": Path(train["onnx"]).stat().st_size,
        "benchmark": bench,
        "package": pkg,
        "run_py_stdout": proc.stdout,
    }
    (work / "smoke_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def test_training_safety_limit_stops_after_the_current_epoch() -> None:
    """The hour limit is a safety net, not the stopping rule: it only flips the trainer's stop flag between epochs."""
    import time
    from types import SimpleNamespace

    from cognitix.ml import train

    state: dict = {"stop_reason": None}
    trainer = SimpleNamespace(stop=False)
    train._cap_callback(1.0, time.perf_counter(), state)(trainer)
    assert trainer.stop is False and state["stop_reason"] is None
    train._cap_callback(1.0, time.perf_counter() - 3601, state)(trainer)
    assert trainer.stop is True and state["stop_reason"] == "time_cap"
    assert train.default_device() in ("cpu", "0")


def test_loader_workers_only_on_gpu_and_within_free_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    from cognitix.ml import train

    assert train.loader_workers("cpu") == 0
    monkeypatch.setattr(train, "free_commit_gb", lambda: None)  # Linux: workers fork cheaply
    assert 2 <= train.loader_workers("0") <= 6
    # Windows: 3 processes per worker (train + 2x validation) must fit into the free committed memory.
    monkeypatch.setattr(train, "free_commit_gb", lambda: 7.7)
    assert train.loader_workers("0") == 0, "a nearly full machine trains single-process instead of hanging"
    monkeypatch.setattr(train, "free_commit_gb", lambda: 14.0)
    assert train.loader_workers("0") == 2
    monkeypatch.setattr(train, "free_commit_gb", lambda: 64.0)
    assert 2 <= train.loader_workers("0") <= 6

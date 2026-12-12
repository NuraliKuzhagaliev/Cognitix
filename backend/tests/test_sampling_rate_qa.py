"""QA of the detection package sampling rate (`inference.per_second`): a camera fed a file and the offline run
(`run_package_dir`) must take the same frames and give the same events for every rule kind; older packages keep
every frame; edge cases of `sample_step` and of `FrameSource` on files."""

from __future__ import annotations

import json
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from cognitix.ml import runtime, stream
from cognitix.ml.package import build_package
from cognitix.ml.runtime import run_package_dir, sample_step
from cognitix.ml.stream import FrameSource, SourceSpec, run_streams
from test_ml_runtime import make_constant_onnx, write_video

W, H = 160, 120
CLASSES = ["forklift", "person", "helmet"]
COLORS = {"forklift": (0, 0, 255), "person": (0, 255, 0), "helmet": (255, 0, 0)}  # BGR, pure channels
RIGHT_HALF = {"name": "dock", "points": [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]}
RULES = [
    {"id": "enter", "type": "zone_entry", "object_class": "forklift"},
    {"id": "gate", "type": "line_cross", "object_class": "forklift", "line": [[0.5, 0.0], [0.5, 1.0]]},
    {"id": "stay", "type": "dwell", "object_class": "forklift", "min_seconds": 1},
    {"id": "many", "type": "count", "object_class": "person", "min_count": 1, "area": "frame", "confirm_s": 0.4},
    {"id": "ppe", "type": "missing", "object_class": "person", "required_class": "helmet", "part": "whole",
     "confirm_s": 0.4},
    {"id": "near", "type": "proximity", "object_class": "person", "other_class": "forklift", "max_distance": 0.15,
     "confirm_s": 0.4},
]


class ColorDetector:
    """Stands in for the ONNX detector: one object per pure colour (red forklift, green person, blue helmet)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        out = []
        b, g, r = (frame[..., i].astype(int) for i in range(3))
        masks = {"forklift": (r > 150) & (g < 100) & (b < 100), "person": (g > 150) & (r < 100) & (b < 100),
                 "helmet": (b > 150) & (r < 100) & (g < 100)}
        h, w = frame.shape[:2]
        for cls, m in masks.items():
            ys, xs = np.nonzero(m)
            if len(xs) < 20:
                continue
            out.append({"cls": cls, "conf": 0.9,
                        "box": [xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h]})
        return out


@pytest.fixture()
def color_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "Detector", ColorDetector)
    monkeypatch.setattr(stream, "Detector", ColorDetector)


def scene_video(path: Path, fps: float, seconds: float = 5.0) -> Path:
    """A forklift drives left -> right across the line into the right half and parks; a person without a helmet
    stands in the right half from 1 s on (near the parked forklift), wearing a helmet only between 1.0 and 1.6 s."""
    n = int(round(fps * seconds))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    assert writer.isOpened()
    for i in range(n):
        t = i / fps
        img = np.zeros((H, W, 3), np.uint8)
        x = int(5 + min(1.0, t / 2.5) * 95)  # 5 -> 100 px in 2.5 s, then parked
        cv2.rectangle(img, (x, 60), (x + 40, 90), COLORS["forklift"], -1)
        if t >= 1.0:
            cv2.rectangle(img, (130, 50), (146, 90), COLORS["person"], -1)
            if t < 1.6:
                cv2.rectangle(img, (130, 40), (146, 48), COLORS["helmet"], -1)
        writer.write(img)
    writer.release()
    return path


def make_pkg(tmp_path: Path, *, drop_rate: bool = False, **kw: Any) -> Path:
    model = make_constant_onnx(tmp_path / "m.onnx", 64, len(CLASSES), (32, 32, 16, 16))
    res = build_package(tmp_path / "pkg.zip", version="1.0.0", onnx_path=model, classes=CLASSES, imgsz=64,
                        zone=RIGHT_HALF, rule=None, rules=RULES, dataset_version="1", train_meta={}, **kw)
    out = tmp_path / "pkg"
    with zipfile.ZipFile(res["path"]) as zf:
        zf.extractall(out)
    if drop_rate:  # a package built before the rate was stored
        rules = json.loads((out / "rules.json").read_text(encoding="utf-8"))
        del rules["inference"]["per_second"]
        (out / "rules.json").write_text(json.dumps(rules), encoding="utf-8")
    return out


def camera_events(pkg: Path, video: Path, **kw: Any) -> list[dict[str, Any]]:
    got: list[dict[str, Any]] = []
    run_streams(pkg, [SourceSpec("cam", str(video))], on_event=got.append, stats_every_s=60, duration_s=60, **kw)
    return got


def key(e: dict[str, Any]) -> tuple:
    return (e["rule_id"], e["type"], e.get("track_id"), round(float(e["t"]), 3))


# --------------------------------------------------------------------------- equivalence, every rule kind


@pytest.mark.parametrize("fps", [10.0, 25.0, 30.0])
def test_camera_on_a_file_matches_offline_for_every_rule_kind(tmp_path: Path, color_detector: None,
                                                              fps: float) -> None:
    pkg = make_pkg(tmp_path)
    video = scene_video(tmp_path / "scene.mp4", fps)
    offline = run_package_dir(pkg, video)
    cam = camera_events(pkg, video)
    assert offline["per_second"] == 5.0 and offline["samples"] == len(range(0, offline["frames"], sample_step(fps, 5)))
    kinds = {e["type"] for e in offline["events"]}
    assert {"zone_entry", "line_cross", "dwell", "count", "missing", "proximity"} <= kinds, offline["events"]
    assert sorted(map(key, cam)) == sorted(map(key, offline["events"]))


def test_event_frame_numbers_differ_between_camera_and_offline(tmp_path: Path, color_detector: None) -> None:
    """Offline events carry `frame` = index of the video frame; camera events carry `sample` = index of the processed
    sample and no `frame`. With 5/s on a 25 FPS file they differ by the step (5)."""
    pkg = make_pkg(tmp_path)
    video = scene_video(tmp_path / "scene.mp4", 25.0)
    offline = {key(e): e for e in run_package_dir(pkg, video)["events"]}
    cam = camera_events(pkg, video)
    assert cam and all("frame" not in e for e in cam)
    assert all(offline[key(e)]["frame"] == e["sample"] * 5 for e in cam)


def test_older_package_on_a_file_camera_still_takes_every_frame(tmp_path: Path, color_detector: None) -> None:
    pkg = make_pkg(tmp_path, drop_rate=True)
    video = scene_video(tmp_path / "scene.mp4", 10.0, seconds=4.0)
    offline = run_package_dir(pkg, video)
    assert offline["per_second"] is None and offline["samples"] == offline["frames"] == 40
    got: list[dict[str, Any]] = []
    res = run_streams(pkg, [SourceSpec("cam", str(video))], on_event=got.append, stats_every_s=60, duration_s=60)
    assert res["cameras"][0]["samples"] == 40
    assert sorted(map(key, got)) == sorted(map(key, offline["events"]))


def test_older_package_with_max_fps_on_a_file_is_now_subsampled(tmp_path: Path, color_detector: None) -> None:
    """Behaviour change: before, a file camera with --max-fps processed every frame of the file (slowly); now the
    file is sampled at --max-fps, so an *older* package with --max-fps no longer matches its offline run."""
    pkg = make_pkg(tmp_path, drop_rate=True)
    video = scene_video(tmp_path / "scene.mp4", 10.0, seconds=4.0)
    res = run_streams(pkg, [SourceSpec("cam", str(video))], stats_every_s=60, duration_s=60, max_fps=5)
    assert res["cameras"][0]["samples"] == 20 and res["cameras"][0]["frames_in"] == 40


def test_max_fps_below_the_package_rate_breaks_equivalence(tmp_path: Path, color_detector: None) -> None:
    pkg = make_pkg(tmp_path)
    video = scene_video(tmp_path / "scene.mp4", 10.0)
    offline = run_package_dir(pkg, video)
    cam = camera_events(pkg, video, max_fps=2.5)
    assert sorted(map(key, cam)) != sorted(map(key, offline["events"]))


def test_zone_entry_debounce_is_counted_in_samples(tmp_path: Path, color_detector: None) -> None:
    """min_inside_frames counts processed samples: on a 25 FPS file 2 'frames' were 0.08 s before (every frame),
    with 5/s they are 0.4 s. The entry is confirmed later by the new package than by an older one."""
    video = scene_video(tmp_path / "scene.mp4", 25.0)
    (tmp_path / "new").mkdir()
    (tmp_path / "old").mkdir()
    new = run_package_dir(make_pkg(tmp_path / "new"), video)["events"]
    old = run_package_dir(make_pkg(tmp_path / "old", drop_rate=True), video)["events"]
    t_new = [e["t"] for e in new if e["type"] == "zone_entry"]
    t_old = [e["t"] for e in old if e["type"] == "zone_entry"]
    assert t_new and t_old and t_new[0] > t_old[0], (t_new, t_old)


# --------------------------------------------------------------------------- sample_step / FrameSource edges


def test_sample_step_edges() -> None:
    assert sample_step(0, 5) == 5 and sample_step(None, 5) == 5  # type: ignore[arg-type]  # unknown FPS: 25
    assert sample_step(25, None) == 1 and sample_step(25, 0) == 1
    assert sample_step(4, 5) == 1  # a camera slower than the rate: every frame
    assert sample_step(8, 5) == 2  # 4 samples a second, below the 5 the rules were measured at


def test_camera_and_offline_take_the_same_step_for_any_rate(tmp_path: Path) -> None:
    """Fixed: the camera passes the rate itself, not 1 / interval (7.2/s on 90 FPS: 12 on both sides)."""
    video = write_video(tmp_path / "in.mp4", frames=2, size=(64, 64), fps=90.0)
    src = FrameSource(SourceSpec("f", str(video)), per_second=7.2)
    assert src.read() is not None and src._step == sample_step(90, 7.2) == 12
    src.stop()


def test_file_source_steps_through_a_file_with_unknown_fps(tmp_path: Path) -> None:
    video = write_video(tmp_path / "in.mp4", frames=12, size=(64, 64), fps=10.0)
    src = FrameSource(SourceSpec("f", str(video)), per_second=5.0)
    ts = []
    while src.read() is not None:
        ts.append(round(src.last_t, 3))
    assert ts == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] and src.frames_in == 12 and src.status == "ended"


def test_a_looped_file_that_gives_nothing_on_reopening_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixed: a looped file whose capture opens but yields no frame after the first pass (truncated / replaced)
    ends the camera with a reason instead of reopening it forever; a stop also ends the read."""
    opens = {"n": 0}

    class Cap:
        def __init__(self, frames: int) -> None:
            self.left = frames

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self.left > 0:
                self.left -= 1
                return True, np.zeros((8, 8, 3), np.uint8)
            return False, None

        def release(self) -> None:
            pass

    def fake_open(self: FrameSource) -> Cap:
        opens["n"] += 1
        self.fps = 10.0
        return Cap(2 if opens["n"] == 1 else 0)

    monkeypatch.setattr(FrameSource, "_open", fake_open)
    src = FrameSource(SourceSpec("f", "x.mp4"), live=False, loop=True)
    assert src.read() is not None and src.read() is not None
    assert src.read() is None and src.status == "ended" and "no frames when read again" in src.last_error
    assert opens["n"] == 2
    stopped = FrameSource(SourceSpec("g", "y.mp4"), live=False, loop=True)
    stopped.request_stop()
    assert stopped.read() is None and stopped.status == "ended"


# --------------------------------------------------------------------------- slow flag


def test_file_camera_at_its_rate_is_not_flagged_slow(tmp_path: Path, color_detector: None) -> None:
    pkg = make_pkg(tmp_path)
    video = scene_video(tmp_path / "scene.mp4", 25.0, seconds=4.0)
    stats: list[dict[str, Any]] = []
    run_streams(pkg, [SourceSpec("cam", str(video))], stats_every_s=0.5, on_stats=stats.append, duration_s=60)
    cams = [s["cameras"][0] for s in stats]
    assert cams and all(c["target_fps"] == 5.0 for c in cams)
    flagged = [(c["fps"], c["status"]) for c in cams if c["slow"]]
    assert not flagged, flagged

"""QA of the measurement fixes (benchmark cache, tiling split, stream time base and gaps).

The defects found in review (a slow steady camera taken for a stall, proximity time across a gap, evaluate on boxes
cached at another step) were fixed; their tests now guard the fixes."""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from cognitix import tiling
from cognitix.events import Obj, RuleSet
from cognitix.ml import stream
from cognitix.ml.stream import FrameSource, RulesMonitor, SourceSpec

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_events  # noqa: E402

WHOLE = {"name": "all", "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}
FRAME = np.zeros((8, 8, 3), np.uint8)


# --------------------------------------------------------------------------- live FrameSource with a scripted camera


class _ScriptedCap:
    """A capture whose read() returns what the test pushes: a frame, or None for a dropped stream."""

    def __init__(self) -> None:
        self.q: queue.Queue[np.ndarray | None] = queue.Queue()

    def read(self) -> tuple[bool, np.ndarray | None]:
        try:
            item = self.q.get(timeout=5.0)
        except queue.Empty:
            return False, None
        return (item is not None), item

    def release(self) -> None:
        pass


def _live(monkeypatch: pytest.MonkeyPatch, caps: list[_ScriptedCap]) -> FrameSource:
    src = FrameSource(SourceSpec("cam", "rtsp://test/stream"), live=True)
    it = iter(caps)
    monkeypatch.setattr(src, "_open", lambda: next(it, None))
    return src.start()


def _wait(cond, timeout: float = 5.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        time.sleep(0.01)


def _frame(v: int) -> np.ndarray:
    return np.full((4, 4, 3), v, np.uint8)


def test_reconnect_gap_reaches_the_worker_once_even_if_it_skips_that_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    one, two = _ScriptedCap(), _ScriptedCap()
    src = _live(monkeypatch, [one, two])
    try:
        one.q.put(_frame(1))
        assert src.read(2.0) is not None and src.gap is False  # the very first frame is not a gap
        one.q.put(_frame(2))
        assert src.read(2.0) is not None and src.gap is False
        one.q.put(None)  # stream drops -> reconnect after the 1 s back-off
        _wait(lambda: src.reconnects == 1)
        for v in (3, 4, 5):  # the worker is busy: three frames arrive, it will only take the newest
            two.q.put(_frame(v))
        _wait(lambda: src.frames_in == 5)
        got = src.read(2.0)
        assert got is not None and int(got[0, 0, 0]) == 5
        assert src.gap is True, "the gap started on frame 3, which was dropped; it must stay with the next taken"
        two.q.put(_frame(6))
        assert src.read(2.0) is not None and src.gap is False, "reported once"
        assert src.last_t >= 0.0
    finally:
        src.request_stop()
        two.q.put(None)
        src.join(3.0)


def test_a_stall_is_a_gap_and_steady_frames_are_not(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stream, "STALL_S", 0.3)
    cap = _ScriptedCap()
    src = _live(monkeypatch, [cap])
    try:
        cap.q.put(_frame(1))
        assert src.read(2.0) is not None and not src.gap
        cap.q.put(_frame(2))
        assert src.read(2.0) is not None and not src.gap
        time.sleep(0.45)
        cap.q.put(_frame(3))
        assert src.read(2.0) is not None and src.gap
        t_before = src.last_t
        cap.q.put(_frame(4))
        assert src.read(2.0) is not None and not src.gap and src.last_t >= t_before
    finally:
        src.request_stop()
        cap.q.put(None)
        src.join(3.0)


def test_a_steady_slow_camera_is_not_a_gap_on_every_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """A camera that sends one frame every 2.5 s (snapshot/MJPEG feeds, low-FPS profiles) never broke off, but every
    frame comes STALL_S or more after the previous one. Scaled down here: STALL_S 0.2 s, one frame every 0.3 s."""
    monkeypatch.setattr(stream, "STALL_S", 0.2)
    cap = _ScriptedCap()
    src = _live(monkeypatch, [cap])
    gaps = []
    try:
        for v in range(5):
            cap.q.put(_frame(v))
            assert src.read(2.0) is not None
            gaps.append(src.gap)
            time.sleep(0.3)
    finally:
        src.request_stop()
        cap.q.put(None)
        src.join(3.0)
    assert gaps.count(True) == 0, f"gaps per frame: {gaps}"


# --------------------------------------------------------------------------- rules across a gap


class _Pair:
    """A detector that always sees a person standing next to a forklift."""

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        return [{"cls": "person", "conf": 0.9, "box": [0.30, 0.30, 0.40, 0.60]},
                {"cls": "forklift", "conf": 0.9, "box": [0.41, 0.30, 0.70, 0.60]}]


NEAR = {"id": "near", "type": "proximity", "object_class": "person", "other_class": "forklift", "area": "frame",
        "max_distance": 0.1, "confirm_s": 60.0, "cooldown_s": 600.0}


def test_proximity_control_fires_without_a_gap() -> None:
    mon = RulesMonitor(_Pair(), WHOLE, [NEAR])  # type: ignore[arg-type]
    for n, t in enumerate((0.0, 1.0, 2.0)):
        assert mon.update(FRAME, n, t) == []
    assert [e["type"] for e in mon.update(FRAME, 3, 600.0)] == ["proximity"]


def test_an_outage_is_not_time_spent_near_a_forklift() -> None:
    mon = RulesMonitor(_Pair(), WHOLE, [NEAR])  # type: ignore[arg-type]
    for n, t in enumerate((0.0, 1.0, 2.0)):
        assert mon.update(FRAME, n, t) == []
    mon.gap()  # ten minutes of outage
    assert mon.update(FRAME, 3, 600.0) == [], "the pair was seen together for 0 s after the gap, not 600 s"


def test_ruleset_gap_resets_proximity_timer() -> None:
    rules = RuleSet(None, [NEAR])
    pair = [Obj("t1", "person", (0.30, 0.30, 0.40, 0.60)), Obj("t2", "forklift", (0.41, 0.30, 0.70, 0.60))]
    assert rules.step(0, 0.0, pair) == []
    rules.gap()
    assert rules.step(1, 300.0, pair) == []


def test_line_cross_does_not_join_positions_across_a_gap() -> None:
    line = {"id": "l", "type": "line_cross", "object_class": "car", "line": [[0.0, 0.5], [1.0, 0.5]],
            "direction": "both"}
    rules = RuleSet(None, [line])
    assert rules.step(0, 0.0, [Obj("t1", "car", (0.4, 0.1, 0.5, 0.3))]) == []
    rules.gap()  # a different car gets the restarted id t1 on the other side of the line
    assert rules.step(1, 60.0, [Obj("t1", "car", (0.4, 0.7, 0.5, 0.9))]) == []


def test_gap_on_the_first_sample_is_harmless() -> None:
    mon = RulesMonitor(_Pair(), WHOLE, [NEAR])  # type: ignore[arg-type]
    mon.gap()
    mon.gap()
    assert mon.update(FRAME, 0, 0.0) == []


# --------------------------------------------------------------------------- benchmark cache


def _cfg() -> dict[str, Any]:
    return {"classes": ["vehicle"], "fps": 25, "step": 5, "min_h": 0.0, "conf": 0.25, "tol_s": 2.0, "radius": 0.1,
            "zone": WHOLE, "rules": []}


def test_cache_key_changes_with_config_step(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model = tmp_path / "m.onnx"
    model.write_bytes(b"m")
    monkeypatch.setattr(bench_events, "load_config", lambda kind: _cfg())
    a = bench_events.cache_meta("detrac-A", model, ["vehicle"], 640)
    monkeypatch.setattr(bench_events, "load_config", lambda kind: {**_cfg(), "step": 10})
    b = bench_events.cache_meta("detrac-A", model, ["vehicle"], 640)
    assert a["key"] != b["key"]
    # the path is not part of the key: the same bytes elsewhere reuse the boxes
    other = tmp_path / "copy.onnx"
    other.write_bytes(b"m")
    assert bench_events.cache_meta("detrac-A", other, ["vehicle"], 640)["key"] == b["key"]


def test_evaluate_refuses_boxes_of_another_set(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bench_events, "load_config", lambda kind: _cfg())
    monkeypatch.setattr(bench_events, "test_clips", lambda s, step=None: [])
    (tmp_path / "meta.json").write_text(json.dumps({"set": "warehouse", "key": "k"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="warehouse"):
        bench_events.evaluate("detrac-A", tmp_path)


def test_evaluate_records_the_cache_and_oracle_has_none(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bench_events, "load_config", lambda kind: _cfg())
    monkeypatch.setattr(bench_events, "test_clips", lambda s, step=None: [])
    assert bench_events.evaluate("detrac-A", None)["detections"] is None
    legacy = bench_events.evaluate("detrac-A", tmp_path)  # a folder from before meta.json: allowed, all null
    assert legacy["detections"] == {k: None for k in ("key", "model", "model_sha256", "imgsz", "conf", "iou",
                                                       "version")}


def test_evaluate_refuses_boxes_cached_at_another_step(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """detect cached every 5th frame; the config now says 10: evaluate would look up frames that were never cached
    and pipeline_events reads them as empty (detections.get(f, [])) - a silently wrong report."""
    monkeypatch.setattr(bench_events, "load_config", lambda kind: {**_cfg(), "step": 10})
    monkeypatch.setattr(bench_events, "test_clips", lambda s, step=None: [])
    (tmp_path / "meta.json").write_text(json.dumps({"set": "detrac-A", "key": "k", "step": 5,
                                                    "classes": ["vehicle"]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        bench_events.evaluate("detrac-A", tmp_path)


# --------------------------------------------------------------------------- tiling split


def _coco(root: Path, files: list[str], obj: int) -> Path:
    coco = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "bolt"}]}
    for i, name in enumerate(files):
        coco["images"].append({"id": i + 1, "file_name": name, "width": 3840, "height": 2160})
        coco["annotations"].append({"id": i + 1, "image_id": i + 1, "category_id": 0, "bbox": [10, 10, obj, obj]})
    root.mkdir(parents=True, exist_ok=True)
    (root / "annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    return root


def test_split_of_file_names() -> None:
    assert tiling._split_of("images/train/a.jpg") == "train"
    assert tiling._split_of("images/val/a.jpg") == "val"
    assert tiling._split_of("images\\val\\a.jpg") in ("val", "train")  # backslashes: only on Windows a split
    assert tiling._split_of("a.jpg") == "train"
    assert tiling._split_of("images/a.jpg") == "train"
    assert tiling._split_of("images/valid/a.jpg") == "valid"  # Roboflow naming is left out of the decision


def test_dataset_without_split_folders_still_decides(tmp_path: Path) -> None:
    plan = tiling.plan(_coco(tmp_path / "flat", ["a.jpg", "b.jpg"], 20), 640)
    assert plan and plan["boxes"] == 2


def test_on_mode_with_only_validation_images_gives_no_plan(tmp_path: Path) -> None:
    """Documents a behaviour change: an explicit "on" is silently ignored when no image is in images/train."""
    ds = _coco(tmp_path / "v", ["images/val/a.jpg", "images/val/b.jpg"], 20)
    assert tiling.plan(ds, 640, "on") is None


def test_threads_do_not_leak_from_live_tests() -> None:
    assert not [t for t in threading.enumerate() if t.name.startswith("read-cam") and t.is_alive()]

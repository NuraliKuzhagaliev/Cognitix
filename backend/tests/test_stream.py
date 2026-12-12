"""Live cameras in the edge package: source parsing, the newest-frame reader with reconnects, bounded per-camera
state, and the packaged runner's --stream mode (a file stands in for a camera)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

from cognitix.events import ZoneEventMachine
from cognitix.ml.package import build_package
from cognitix.ml.runtime import AreaHysteresis, StateSmoother, rule_from_dict, zone_from_dict
from cognitix.ml.stream import FrameSource, RulesMonitor, SourceSpec, parse_source, redact, rss_mb, run_streams
from test_ml_runtime import RULE, ZONE, make_constant_onnx, write_video


def test_sources_are_parsed_and_passwords_never_shown() -> None:
    assert parse_source("0") == SourceSpec("usb0", 0)
    assert parse_source("gate=1", 3) == SourceSpec("gate", 1)
    url = "rtsp://admin:s3cr=t@192.168.1.10:554/Streaming/Channels/101"
    assert parse_source(url, 1) == SourceSpec("cam2", url)  # '=' in the password is not a name
    assert parse_source(f"dock={url}").name == "dock"
    assert redact(url) == "rtsp://admin:***@192.168.1.10:554/Streaming/Channels/101"
    assert parse_source(f"dock={url}").shown == redact(url)
    assert redact("rtsp://192.168.1.10/live") == "rtsp://192.168.1.10/live"
    assert parse_source("C:/clips/a=b.mp4").source == "C:/clips/a=b.mp4"
    with pytest.raises(ValueError):
        parse_source("dock=")
    # FFmpeg splits user info at the last '@': all of the password goes, wherever its '@', '/' or ':' are.
    assert redact("rtsp://admin:p@ss@10.0.0.5/live") == "rtsp://admin:***@10.0.0.5/live"
    assert redact("rtsp://admin:a/b1@h/x") == "rtsp://admin:***@h/x"
    assert redact("rtsp://admin:a:b@h/x") == "rtsp://admin:***@h/x"
    assert redact("http://h/video.cgi?user=admin&pwd=s3cret&res=1") == "http://h/video.cgi?user=admin&pwd=***&res=1"
    assert redact("http://h/snap?PASSWORD=x;token=y") == "http://h/snap?PASSWORD=***;token=***"
    assert redact("rtsp://h/cam@2") == "rtsp://h/cam@2"  # an '@' in the path is not a password


def test_a_file_name_with_an_equals_sign_is_a_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "clip=1.mp4").write_bytes(b"")
    assert parse_source("clip=1.mp4") == SourceSpec("cam1", "clip=1.mp4")
    assert parse_source("clip=2.mp4") == SourceSpec("clip", "2.mp4")  # no such file: a name and a source


def test_state_smoother_needs_confirm_samples_in_a_row() -> None:
    s = StateSmoother(confirm=3)
    seq = ["free", "busy", "free", "busy", "busy", "busy", "busy", "free"]
    changes = [(i, c) for i, cls in enumerate(seq) if (c := s.update(cls, i)) is not None]
    assert changes == [(0, (None, "free", 0)), (5, ("free", "busy", 3))]  # the lone "busy" at 1 never counts
    with pytest.raises(ValueError):
        StateSmoother(0)


def test_area_hysteresis_appears_and_clears_once() -> None:
    h = AreaHysteresis(["spill"], min_area=0.05, confirm=2)
    areas = [0.0, 0.1, 0.0, 0.1, 0.2, 0.3, 0.01, 0.2, 0.01, 0.0]
    out = [ev for i, a in enumerate(areas) for ev in h.update({"spill": a}, i)]
    assert out == [("spill", "appeared", 3, 0.1), ("spill", "cleared", 8, 0.01)]


class _ScriptedDetector:
    """Each object drives left -> right into the zone (x >= 0.6) over 20 frames; a new one starts every 25 frames."""

    def __init__(self) -> None:
        self.n = 0

    def detect(self, frame: object) -> list[dict]:
        k, i = divmod(self.n, 25)
        self.n += 1
        if i >= 20:
            return []
        x = 0.05 + 0.04 * i
        return [{"cls": "forklift", "conf": 0.9, "box": [x, 0.4, x + 0.1, 0.6]}]


def test_zone_monitor_state_stays_bounded_on_an_endless_stream() -> None:
    mon = RulesMonitor(_ScriptedDetector(), ZONE, [{"type": "zone_entry", **RULE}])  # type: ignore[arg-type]
    # One frame a second: objects 25 s apart, beyond the rule's 5 s cooldown at the same spot.
    events = [ev for n in range(5000) for ev in mon.update(None, n, float(n))]  # type: ignore[arg-type]
    assert len(events) == 200 and {e["type"] for e in events} == {"zone_entry"}  # every object, once
    assert len(mon.rules.rules[0].machine._states) <= 1 and len(mon.tracker._tracks) <= 1
    assert events[0]["rule_id"] == "r1" and events[0]["conf"] == 0.9 and len(events[0]["box"]) == 4
    # Without forgetting, the machine would keep one state per object that ever passed.
    machine = ZoneEventMachine(zone_from_dict(ZONE), rule_from_dict(RULE))
    for k in range(50):
        machine.update(f"t{k}", "forklift", k, float(k), (0.1, 0.4, 0.2, 0.6))
    machine.forget_except({"t49"})
    assert list(machine._states) == ["t49"]


def test_a_file_is_read_to_its_end_without_drops(tmp_path: Path) -> None:
    video = write_video(tmp_path / "in.mp4", frames=12, size=(64, 64))
    src = FrameSource(SourceSpec("f", str(video))).start()
    frames = []
    while (f := src.read()) is not None:
        frames.append(f)
    assert len(frames) == 12 and src.status == "ended" and src.dropped == 0
    src.stop()
    missing = FrameSource(SourceSpec("m", str(tmp_path / "nope.mp4")))
    assert missing.read() is None and missing.status == "ended" and "cannot open" in missing.last_error


def test_a_live_source_keeps_the_newest_frame_and_reconnects(tmp_path: Path) -> None:
    """A file read as a live stream ends after 12 frames like a dropped camera: the reader reconnects and goes on;
    frames the consumer did not take are counted as dropped, not queued."""
    video = write_video(tmp_path / "in.mp4", frames=12, size=(64, 64))
    src = FrameSource(SourceSpec("live", str(video)), live=True).start()
    try:
        deadline = time.monotonic() + 20
        while src.reconnects < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert src.reconnects >= 2 and src.frames_in >= 24
        assert src.dropped >= src.frames_in - 2  # nobody read: every frame but the newest was replaced
        assert src.read(timeout=5) is not None
    finally:
        src.stop()
    assert src.status == "ended"


def _package(tmp_path: Path) -> Path:
    model = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    zipped = build_package(tmp_path / "pkg.zip", version="v1", onnx_path=model, classes=["forklift"], imgsz=64,
                           zone=ZONE, rule=RULE, dataset_version="ds-1", train_meta={})
    with zipfile.ZipFile(zipped["path"]) as zf:
        assert "cognitix_runtime/stream.py" in zf.namelist()
        zf.extractall(tmp_path / "pkg")
    return tmp_path / "pkg"


def test_run_streams_on_two_cameras_reports_stats_and_stops(tmp_path: Path) -> None:
    pkg = _package(tmp_path)
    video = write_video(tmp_path / "in.mp4", frames=12, size=(64, 64))
    stats: list[dict] = []
    stop = threading.Event()
    result = run_streams(pkg, [SourceSpec("a", str(video)), SourceSpec("b", str(video))], loop_files=True,
                         max_fps=20, stats_every_s=0.5, on_stats=stats.append, duration_s=2.5, stop=stop)
    assert [c["camera"] for c in result["cameras"]] == ["a", "b"]
    assert all(8 <= c["samples"] <= 15 and c["errors"] == 0 for c in result["cameras"]), result  # the package: 5/s
    assert len(stats) >= 3 and all(len(s["cameras"]) == 2 for s in stats)
    assert stats[-1]["cameras"][0]["fps"] >= 2 and stats[-1]["cameras"][0]["target_fps"] == 5.0 and (stats[-1]["rss_mb"] is None or stats[-1]["rss_mb"] > 10)
    with pytest.raises(ValueError, match="unique"):
        run_streams(pkg, [SourceSpec("a", str(video)), SourceSpec("a", str(video))])


def test_packaged_runner_stream_mode(tmp_path: Path) -> None:
    pkg = _package(tmp_path)
    video = write_video(tmp_path / "in.mp4", frames=8, size=(64, 64))
    events, stats = tmp_path / "events.jsonl", tmp_path / "stats.jsonl"
    proc = subprocess.run(
        [sys.executable, "run.py", "--stream", f"dock={video}", "--events", str(events), "--stats", str(stats),
         "--stats-every", "0.2"],
        cwd=pkg, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "dock: 4 frames processed, 0 event(s)" in proc.stdout  # 8 frames at 10 FPS, sampled 5/s; the box never moves
    assert events.read_text(encoding="utf-8") == ""
    bad = subprocess.run([sys.executable, "run.py", "--stream", "dock="], cwd=pkg, capture_output=True, text=True,
                         timeout=60)
    assert bad.returncode == 2 and "empty camera source" in bad.stderr


def test_dead_cameras_do_not_hold_up_the_stop(tmp_path: Path) -> None:
    """Two cameras that never answer (nothing listens on the port) and one working file: the run ends on time and
    the dead ones say why, with the password hidden."""
    pkg = _package(tmp_path)
    video = write_video(tmp_path / "in.mp4", frames=12, size=(64, 64))
    specs = [SourceSpec("ok", str(video)), SourceSpec("dead1", "rtsp://admin:Hidden1@127.0.0.1:9/x"),
             SourceSpec("dead2", "http://127.0.0.1:9/video?pwd=Hidden2")]
    t0 = time.monotonic()
    result = run_streams(pkg, specs, loop_files=True, max_fps=10, duration_s=3, stats_every_s=60)
    assert time.monotonic() - t0 < 3 + 3 + 6, "stop waits one shared grace period, not one per camera"
    cams = {c["camera"]: c for c in result["cameras"]}
    assert cams["ok"]["samples"] > 5 and cams["dead1"]["samples"] == cams["dead2"]["samples"] == 0
    assert "cannot open" in cams["dead1"]["last_error"] and "Hidden" not in json.dumps(result)


def test_runner_fails_when_no_camera_delivers(tmp_path: Path) -> None:
    pkg = _package(tmp_path)
    proc = subprocess.run([sys.executable, "run.py", "--stream", f"a={tmp_path / 'missing.mp4'}"], cwd=pkg,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 1 and "no camera delivered a frame" in proc.stderr
    assert "last error: cannot open" in proc.stdout


def test_rss_is_measured_here() -> None:
    if sys.platform == "win32" or sys.platform.startswith("linux"):
        assert (rss_mb() or 0) > 10
    else:
        assert rss_mb() is None

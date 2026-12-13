"""Camera health (ml/health.py) and lost alerts: a frozen picture, a dropout, a moved or covered camera and a rate
below the minimum each give one alert when they start and one when they end; a healthy busy scene gives none."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
import pytest

from cognitix.ml import alerts as alerts_mod
from cognitix.ml import stream
from cognitix.ml.alerts import Alert, event_text, parse_config
from cognitix.ml.health import CameraHealth, HealthConfig
from cognitix.ml.stream import SourceSpec

W, H = 640, 360


def scene(seed: int = 1) -> np.ndarray:
    """A detailed still view: shelves, boxes and texture (ORB finds hundreds of points on it)."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 90, np.uint8)
    for _ in range(60):
        x, y = int(rng.integers(0, W - 60)), int(rng.integers(0, H - 40))
        w, h = int(rng.integers(15, 80)), int(rng.integers(10, 60))
        cv2.rectangle(img, (x, y), (x + w, y + h), tuple(int(c) for c in rng.integers(20, 235, 3)), -1)
    for _ in range(40):
        p1 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        p2 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        cv2.line(img, p1, p2, tuple(int(c) for c in rng.integers(0, 255, 3)), 2)
    return img


BASE = scene()
NOISE = np.random.default_rng(7)


def live_frame(t: float, base: np.ndarray = BASE, *, people: bool = True) -> np.ndarray:
    """The base view with sensor noise and two people walking through it."""
    img = base.astype(np.int16) + NOISE.integers(-4, 5, base.shape, dtype=np.int16)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if people:
        for k, speed in enumerate((37.0, 23.0)):
            x = int((t * speed + 200 * k) % (W - 40))
            cv2.rectangle(img, (x, 120 + 80 * k), (x + 30, 200 + 80 * k), (30, 30, 200), -1)
    return img


def moved(img: np.ndarray, dx: float, dy: float = 0.0) -> np.ndarray:
    m = np.float32([[1, 0, dx * W], [0, 1, dy * H]])
    return cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REFLECT)


def run(health: CameraHealth, t0: float, t1: float, make: Any, step: float = 1.0) -> list[dict]:
    out = []
    t = t0
    while t < t1 + 1e-9:
        img = make(t)
        changes = health.frame(img, t) if img is not None else health.tick(t)
        out += [{**c, "t": t} for c in changes]
        t = round(t + step, 6)
    return out


def starts(changes: list[dict]) -> list[tuple[str, float]]:
    return [(c["issue"], c["t"]) for c in changes if c["state"] == "started"]


def test_a_healthy_busy_view_reports_nothing_for_ten_minutes() -> None:
    h = CameraHealth(HealthConfig(), live=True, started=0.0)
    changes = run(h, 0.0, 600.0, lambda t: live_frame(t))
    assert changes == [] and h.summary(600.0)["issues"] == []
    assert h.last_shift is not None and h.last_shift < 0.005  # the view check could read the background


def test_a_frozen_picture_is_reported_after_a_minute_and_its_end_too() -> None:
    h = CameraHealth(HealthConfig(), live=True, started=0.0)
    stuck = live_frame(20.0)
    changes = run(h, 0.0, 200.0, lambda t: live_frame(t) if t < 20 or t >= 150 else stuck)
    assert starts(changes) == [("frozen", 80.0)]
    started = next(c for c in changes if c["state"] == "started")
    assert started["seconds"] == 60.0
    ended = [c for c in changes if c["state"] == "ended"]
    assert [(c["issue"], c["t"], c["seconds"]) for c in ended] == [("frozen", 150.0, 130.0)]
    assert h.summary(200.0)["issue_s"]["frozen"] == 130.0


def test_a_dropout_is_reported_once_and_frames_coming_back_end_it() -> None:
    h = CameraHealth(HealthConfig(), live=True, started=0.0)
    changes = run(h, 0.0, 120.0, lambda t: live_frame(t) if t < 10 or t >= 100 else None)
    assert starts(changes) == [("no_frames", 39.0)]
    first = next(c for c in changes if c["state"] == "started")
    assert first["seconds"] == 30.0
    assert [(c["issue"], c["t"]) for c in changes if c["state"] == "ended"] == [("no_frames", 100.0)]


def test_a_camera_that_never_sends_a_frame_is_reported() -> None:
    h = CameraHealth(HealthConfig(), live=True, started=5.0)
    assert starts(run(h, 5.0, 60.0, lambda t: None)) == [("no_frames", 35.0)]


def test_a_file_never_counts_as_without_frames() -> None:
    h = CameraHealth(HealthConfig(), live=False, started=0.0)
    assert run(h, 0.0, 100.0, lambda t: None) == []


@pytest.mark.parametrize("dx,dy", [(0.03, 0.0), (0.05, 0.02), (-0.1, 0.0)])
def test_a_moved_camera_is_reported_and_moving_it_back_ends_it(dx: float, dy: float) -> None:
    h = CameraHealth(HealthConfig(), live=True, started=0.0)
    changes = run(h, 0.0, 240.0, lambda t: moved(live_frame(t), dx, dy) if 60 <= t < 160 else live_frame(t))
    got = starts(changes)
    assert len(got) == 1 and got[0][0] == "shifted" and 60 < got[0][1] <= 60 + 30 + 9, got
    start = next(c for c in changes if c["state"] == "started")
    assert start["move"] == pytest.approx(abs(complex(dx * W, dy * H)) / W, abs=0.004)
    ends = [c for c in changes if c["state"] == "ended"]
    assert len(ends) == 1 and 160 < ends[0]["t"] <= 160 + 30 + 9


def test_a_tilted_or_zoomed_camera_is_reported() -> None:
    for m in (cv2.getRotationMatrix2D((W / 2, H / 2), 5, 1.0), cv2.getRotationMatrix2D((W / 2, H / 2), 0, 1.25)):
        h = CameraHealth(HealthConfig(), live=True, started=0.0)
        warp = (lambda img, m=m: cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REFLECT))
        changes = run(h, 0.0, 150.0, lambda t: warp(live_frame(t)) if t >= 60 else live_frame(t))
        assert [i for i, _ in starts(changes)] == ["shifted"]


def test_a_person_standing_in_front_of_the_camera_for_a_while_is_not_a_moved_camera() -> None:
    def near(t: float) -> np.ndarray:
        img = live_frame(t)
        if 60 <= t < 100:  # a person close to the lens covers a fifth of the picture for 40 s
            cv2.rectangle(img, (250, 0), (380, H), (40, 60, 80), -1)
        return img

    h = CameraHealth(HealthConfig(), live=True, started=0.0)
    assert starts(run(h, 0.0, 200.0, near)) == []


def test_a_covered_or_defocused_camera_is_blind() -> None:
    rng = np.random.default_rng(0)

    def dark(img: np.ndarray) -> np.ndarray:  # a covered lens: dark, nearly even, with fresh sensor noise
        return np.clip(rng.normal(14, 2, img.shape), 0, 255).astype(np.uint8)

    for fault in (dark, lambda img: cv2.GaussianBlur(img, (0, 0), 0.03 * W)):
        h = CameraHealth(HealthConfig(), live=True, started=0.0)
        changes = run(h, 0.0, 200.0, lambda t: fault(live_frame(t)) if 60 <= t < 150 else live_frame(t))
        got = starts(changes)
        assert [i for i, _ in got] == ["blind"] and 60 < got[0][1] <= 60 + 30 + 9, got
        assert [c["issue"] for c in changes if c["state"] == "ended"] == ["blind"]


def test_a_rate_below_the_minimum_is_reported_after_a_minute_and_a_dropout_is_not_slowness() -> None:
    h = CameraHealth(HealthConfig(min_fps=4.0), live=True, started=0.0)
    changes = run(h, 0.0, 30.0, lambda t: live_frame(t), step=0.2)  # 5 frames/s
    changes += run(h, 30.0, 120.0, lambda t: live_frame(t), step=0.5)  # 2 frames/s from 30 s
    changes += run(h, 120.0, 150.0, lambda t: live_frame(t), step=0.2)
    got = starts(changes)  # the 10 s window falls below 4/s about 4 s after the drop, then a minute must pass
    assert len(got) == 1 and got[0][0] == "slow" and 90 < got[0][1] <= 100, got
    start = next(c for c in changes if c["state"] == "started")
    assert start["fps"] == 2.0 and start["min_fps"] == 4.0
    ends = [c for c in changes if c["state"] == "ended"]
    assert len(ends) == 1 and ends[0]["issue"] == "slow" and 120 < ends[0]["t"] <= 131

    h = CameraHealth(HealthConfig(min_fps=4.0), live=True, started=0.0)
    down = run(h, 0.0, 200.0, lambda t: live_frame(t) if t < 20 or t > 150 else None, step=0.2)
    assert [i for i, _ in starts(down)] == ["no_frames"]


def test_health_settings_are_checked() -> None:
    assert HealthConfig.parse(None, min_fps=4.0).min_fps == 4.0
    assert HealthConfig.parse({"frozen_s": 120, "min_fps": None}, min_fps=4.0) == HealthConfig(frozen_s=120.0)
    for bad in ({"frozen": 1}, {"frozen_s": -1}, {"frozen_s": True}, {"shift_share": 1.5},
                {"background_looks": 2.5}, "x"):
        with pytest.raises(ValueError):
            HealthConfig.parse(bad)


# ---------------------------------------------------------------------------------------------------------------------
# the camera: health changes become events and alerts; events during an issue are marked


class _Alerter:
    def __init__(self) -> None:
        self.config = parse_config({"language": "ru", "channels": [{"type": "webhook", "url": "http://127.0.0.1:9/h"}]})
        self.sent: list[Alert] = []

    def submit(self, alert: Alert) -> None:
        self.sent.append(alert)


def test_a_camera_turns_health_changes_into_events_and_alerts(monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = stream.Package("detection", ["person"], 5.0, lambda: None, None)  # type: ignore[arg-type,return-value]
    got: list[dict] = []
    alerter = _Alerter()
    cam = stream._Camera(SourceSpec("dock", "rtsp://127.0.0.1:9/x"), pkg, max_fps=None, loop=False, emit=got.append,
                         started=time.monotonic(), source_options={}, alerter=alerter)  # type: ignore[arg-type]
    assert cam.health.cfg.min_fps == pytest.approx(4.0)  # 80% of the package's 5 frames a second
    clock = [1000.0]
    monkeypatch.setattr(stream.time, "monotonic", lambda: clock[0])
    cam.health.started = clock[0]
    cam.health.last_frame = clock[0]
    clock[0] += 31
    cam._check_health(None)
    assert [(e["type"], e["issue"], e["state"]) for e in got] == [("camera_health", "no_frames", "started")]
    assert alerter.sent[0].kind == "health" and "нет кадров 31 с" in alerter.sent[0].text
    clock[0] += 5
    cam._check_health(live_frame(0.0))
    assert [(e["issue"], e["state"]) for e in got[1:]] == [("no_frames", "ended")]
    assert "снова в норме (нет кадров: 36 с)" in alerter.sent[1].text
    snap = cam.snapshot(1.0)["health"]
    assert snap["issues"] == [] and snap["issue_s"]["no_frames"] == 36.0


def test_health_alerts_go_to_every_channel_unless_it_opts_out() -> None:
    cfg = parse_config({"channels": [{"type": "webhook", "url": "http://127.0.0.1:9/a", "events": ["zone_entry"]},
                                     {"type": "webhook", "url": "http://127.0.0.1:9/b", "health": False},
                                     {"type": "webhook", "url": "http://127.0.0.1:9/c", "cameras": ["gate"]}]})
    a = Alert("health", "dock", {"type": "camera_health", "issue": "frozen", "state": "started"}, "x")
    assert [c.wants(a) for c in cfg.channels] == [True, False, False]
    assert event_text({"type": "camera_health", "issue": "shifted", "state": "started", "move": 0.05}) == (
        "the camera view moved (5.0% of the frame): zone and lines no longer fit")


def test_lost_alerts_are_counted_by_reason() -> None:
    class Never(alerts_mod.WebhookChannel):
        def send(self, alert: Alert) -> None:
            raise alerts_mod.DeliveryError("HTTP 503")

    ch = Never({"type": "webhook", "url": "http://127.0.0.1:9/h"}, 1)
    results: list[dict] = []
    sender = alerts_mod._Sender(ch, max_queue=2, max_age_s=1.0, on_result=results.append)
    for i in range(4):  # the first goes to the thread, then the queue (2) overflows once
        sender.put(Alert("event", "dock", {"id": f"e{i}", "type": "zone_entry"}, "x"))
    deadline = time.monotonic() + 15
    while len(results) < 4 and time.monotonic() < deadline:
        time.sleep(0.05)
    sender.close(time.monotonic() + 3)
    st = sender.stats()
    assert st["sent"] == 0 and st["lost"] == 4 == st["dropped"] + st["failed"]
    assert st["dropped"] >= 1 and st["expired"] >= 1 and st["expired"] + st["stopped"] <= st["failed"]

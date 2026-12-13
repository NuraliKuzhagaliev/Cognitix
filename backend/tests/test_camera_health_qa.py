"""QA for camera health (ml/health.py), its wiring in the stream (ml/stream.py), lost-alert counting (ml/alerts.py)
and the device status fields (devices.py). Bugs are pinned as strict xfails: they fail once fixed."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import pytest

from cognitix import devices
from cognitix.ml import alerts as alerts_mod
from cognitix.ml import device as device_mod
from cognitix.ml import stream
from cognitix.ml.alerts import Alert, Alerter, event_text, parse_config
from cognitix.ml.health import ISSUES, CameraHealth, HealthConfig
from cognitix.ml.stream import SourceSpec
from test_camera_health import BASE, H, W, live_frame, run, starts
from test_devices import server  # noqa: F401 - the fixture

# ---------------------------------------------------------------------------------------------------------------------
# bounded state


@pytest.mark.parametrize("live,min_fps", [(False, 4.0), (True, None)])
def test_the_rate_window_stays_bounded_when_the_rate_check_is_off(live: bool, min_fps: float | None) -> None:
    h = CameraHealth(HealthConfig(min_fps=min_fps), live=live, started=0.0)
    small = np.full((48, 64, 3), 90, np.uint8)
    for i in range(20000):  # 20000 frames at 25 frames/s = 800 s; at most a 10 s window (250) is needed
        h.frame(small, i * 0.04)
    assert len(h._times) <= 1000, len(h._times)


def test_the_other_buffers_stay_bounded_over_a_long_run() -> None:
    h = CameraHealth(HealthConfig(min_fps=4.0), live=True, started=0.0)
    run(h, 0.0, 400.0, lambda t: live_frame(t, people=False), step=0.2)
    assert len(h._smalls) <= h.cfg.background_looks
    assert len(h._shifts) <= h.cfg.view_s / h.cfg.every_s + 2
    assert len(h._times) <= h.cfg.rate_window_s * 5 + 2


# ---------------------------------------------------------------------------------------------------------------------
# issues start once, end once, and are not mislabelled


def test_a_dropout_is_never_called_slow_whatever_the_settings() -> None:
    with pytest.raises(ValueError, match="slow_s must be at least no_frames_s"):
        HealthConfig.parse({"slow_s": 10}, min_fps=4.0)  # settings where an outage would look slow are refused
    h = CameraHealth(HealthConfig.parse({"slow_s": 30}, min_fps=4.0), live=True, started=0.0)
    changes = run(h, 0.0, 120.0, lambda t: live_frame(t) if t < 40 else None, step=0.2)
    assert [i for i, _ in starts(changes)] == ["no_frames"], starts(changes)


def test_a_move_right_at_the_threshold_does_not_flap() -> None:
    h = CameraHealth(HealthConfig(), live=True, started=0.0)
    rng = np.random.default_rng(3)
    changes = []
    for t in range(600):  # 10 minutes of looks whose move is 1.5% +- 0.2% (a camera knocked by about the threshold)
        changes += h._shifted(float(rng.normal(0.015, 0.002)), float(t))
    n_starts = sum(c["state"] == "started" for c in changes)
    assert n_starts <= 1, f"{n_starts} starts and {len(changes) - n_starts} ends in 10 minutes"


def test_repeated_ticks_while_down_start_no_frames_once() -> None:
    h = CameraHealth(HealthConfig(min_fps=4.0), live=True, started=0.0)
    changes = run(h, 0.0, 300.0, lambda t: None, step=1.0)
    assert [(c["issue"], c["state"]) for c in changes] == [("no_frames", "started")]
    assert h.summary(300.0)["active_s"]["no_frames"] == 300.0 and h.summary(300.0)["issue_s"]["no_frames"] == 300.0


def test_totals_add_up_over_two_dropouts() -> None:
    h = CameraHealth(HealthConfig(), live=True, started=0.0)
    run(h, 0.0, 200.0, lambda t: live_frame(t) if not (20 <= t < 70 or 120 <= t < 160) else None, step=1.0)
    s = h.summary(200.0)
    assert s["issues"] == [] and s["issue_s"]["no_frames"] == pytest.approx(50 + 40, abs=2.1)


def test_a_reconnect_restarts_the_frozen_comparison() -> None:
    h = CameraHealth(HealthConfig(), live=True, started=0.0)
    still = live_frame(0.0)
    changes = run(h, 0.0, 50.0, lambda t: still)
    h.gap(50.5)  # a reconnect: the same picture may come back, but the 60 s count starts over
    changes += run(h, 51.0, 100.0, lambda t: still)
    assert starts(changes) == []
    changes += run(h, 101.0, 125.0, lambda t: still)
    assert [i for i, _ in starts(changes)] == ["frozen"]


def test_a_resolution_change_mid_run_is_no_issue() -> None:
    h = CameraHealth(HealthConfig(), live=True, started=0.0)
    big = cv2.resize(BASE, (W * 2, H * 2), interpolation=cv2.INTER_LINEAR)
    changes = run(h, 0.0, 120.0, lambda t: live_frame(t))
    changes += run(h, 121.0, 300.0, lambda t: live_frame(t, big))
    assert changes == [] and h._ref is not None


# ---------------------------------------------------------------------------------------------------------------------
# the camera wiring


def _camera(monkeypatch: pytest.MonkeyPatch, alerter: object | None = None) -> tuple[stream._Camera, list, list]:
    pkg = stream.Package("detection", ["person"], 5.0, lambda: None, None)  # type: ignore[arg-type,return-value]
    got: list[dict] = []
    cam = stream._Camera(SourceSpec("dock", "rtsp://127.0.0.1:9/x"), pkg, max_fps=None, loop=False, emit=got.append,
                         started=time.monotonic(), source_options={}, alerter=alerter)  # type: ignore[arg-type]
    clock = [1000.0]
    monkeypatch.setattr(stream.time, "monotonic", lambda: clock[0])
    cam.health.started = clock[0]
    cam.health.last_frame = clock[0]
    return cam, got, clock


def test_health_events_without_an_alerter_are_still_emitted(monkeypatch: pytest.MonkeyPatch) -> None:
    cam, got, clock = _camera(monkeypatch)
    clock[0] += 40
    cam._check_health(None)
    clock[0] += 1
    cam._check_health(live_frame(0.0))
    assert [(e["issue"], e["state"]) for e in got] == [("no_frames", "started"), ("no_frames", "ended")]
    assert cam.health_changes == 2 and cam.source.last_error in ("", None)


def test_a_failing_picture_check_does_not_swallow_the_end_of_a_dropout(monkeypatch: pytest.MonkeyPatch) -> None:
    cam, got, clock = _camera(monkeypatch)
    clock[0] += 40
    cam._check_health(None)
    clock[0] += 1
    mono = cv2.cvtColor(live_frame(0.0), cv2.COLOR_BGR2GRAY)[:, :, None]  # (h, w, 1): any frame look() cannot read
    cam._check_health(mono)
    assert "no_frames" not in cam.health.active  # closed inside the health check ...
    assert [(e["issue"], e["state"]) for e in got][-1] == ("no_frames", "ended")  # ... so it must be reported


# ---------------------------------------------------------------------------------------------------------------------
# lost alerts


class _Ok(alerts_mod.WebhookChannel):
    def send(self, alert: Alert) -> None:
        return None


class _Down(alerts_mod.WebhookChannel):
    def send(self, alert: Alert) -> None:
        raise alerts_mod.DeliveryError("HTTP 400", permanent=True)


def _wait(results: list, n: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while len(results) < n and time.monotonic() < deadline:
        time.sleep(0.02)


def test_lost_alerts_are_failed_deliveries_per_channel_and_say_so(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = parse_config({"channels": [{"type": "webhook", "url": "http://127.0.0.1:9/a"},
                                     {"type": "webhook", "url": "http://127.0.0.1:9/b"}]})
    cfg.channels[0].__class__, cfg.channels[1].__class__ = _Ok, _Down
    results: list[dict] = []
    alerter = Alerter(cfg, results.append)
    alerter.submit(Alert("event", "dock", {"id": "e1", "type": "zone_entry"}, "x"))
    _wait(results, 2)
    alerter.close(2.0)
    chans = alerter.stats()
    assert [c["sent"] for c in chans] == [1, 0]  # it did reach someone
    st = {"cameras": [], "alerts": {"channels": chans, "lost": sum(int(c.get("lost", 0)) for c in chans)}}  # stream.py
    assert device_mod.summary(st)["lost_alerts"] == 1  # the delivery to channel b failed
    from pathlib import Path as _P
    texts = (_P(__file__).resolve().parents[2] / "web" / "src" / "i18n.parts.ts").read_text(encoding="utf-8")
    assert "counted per channel" in texts and "по каждому каналу отдельно" in texts


def test_an_alert_sent_just_before_the_stop_is_not_also_lost() -> None:
    release = threading.Event()
    seen: list[dict] = []

    def on_result(rec: dict) -> None:
        seen.append(rec)
        if rec["ok"]:
            release.wait(5.0)  # a slow alerts log / console while the stop comes
        else:
            release.set()

    ch = _Ok({"type": "webhook", "url": "http://127.0.0.1:9/h"}, 1)
    sender = alerts_mod._Sender(ch, max_queue=5, max_age_s=60.0, on_result=on_result)
    sender.put(Alert("event", "dock", {"id": "e1", "type": "zone_entry"}, "x"))
    _wait(seen, 1)
    sender.close(time.monotonic() + 0.2)
    st = sender.stats()
    assert st["sent"] == 1 and st["lost"] == 0, st


def test_lost_counts_queue_drops_and_failures_once_each() -> None:
    ch = _Down({"type": "webhook", "url": "http://127.0.0.1:9/h"}, 1)
    results: list[dict] = []
    sender = alerts_mod._Sender(ch, max_queue=1, max_age_s=60.0, on_result=results.append)
    for i in range(3):
        sender.put(Alert("event", "dock", {"id": f"e{i}", "type": "zone_entry"}, "x"))
    _wait(results, 3)
    sender.close(time.monotonic() + 2)
    st = sender.stats()
    assert len(results) == 3 and st["lost"] == 3 == st["dropped"] + st["failed"]
    assert st["expired"] == 0 and st["stopped"] == 0  # permanent failures are neither


def test_alerts_after_the_stop_count_as_stopped_once() -> None:
    ch = _Ok({"type": "webhook", "url": "http://127.0.0.1:9/h"}, 1)
    results: list[dict] = []
    sender = alerts_mod._Sender(ch, max_queue=5, max_age_s=60.0, on_result=results.append)
    sender.close(time.monotonic() + 1)
    sender.put(Alert("event", "dock", {"id": "late", "type": "zone_entry"}, "x"))
    st = sender.stats()
    assert st["failed"] == st["stopped"] == st["lost"] == 1 and len(results) == 1


# ---------------------------------------------------------------------------------------------------------------------
# texts


def test_every_issue_has_a_start_and_an_end_text_in_both_languages() -> None:
    for lang in ("en", "ru"):
        for issue in ISSUES:
            for state in ("started", "ended"):
                text = event_text({"type": "camera_health", "issue": issue, "state": state, "seconds": 61.4,
                                   "move": 0.031, "fps": 2.0, "min_fps": 4.0}, lang)
                assert "{" not in text and "camera health:" not in text and text, (lang, issue, state)


def test_the_russian_end_text_agrees_in_gender() -> None:
    text = event_text({"type": "camera_health", "issue": "frozen", "state": "ended", "seconds": 90}, "ru")
    assert "картинка длилось" not in text, text


# ---------------------------------------------------------------------------------------------------------------------
# the device summary and the platform's check of it


def test_the_device_summary_without_health_or_alerts_is_zero() -> None:
    s = device_mod.summary({"cameras": [{"samples": 3}], "uptime_s": 5})
    assert s["lost_alerts"] == 0 and s["camera_issues"] == 0 and s["issues"] == []
    s = device_mod.summary({"cameras": [{"health": {"issues": ["frozen", "slow"]}}, {"health": {"issues": ["slow"]}},
                                        {"health": {"issues": []}}], "alerts": {"lost": 4}})
    assert s["lost_alerts"] == 4 and s["camera_issues"] == 2 and s["issues"] == ["frozen", "slow"]


def test_status_health_fields_are_checked(server: dict) -> None:  # noqa: F811
    gw, pid = server["gw"], server["pid"]
    token = devices.add_device(pid, "box1")["token"]
    auth = {"Authorization": f"Bearer {token}"}
    body = {"state": "running", "version": "1.0.0",
            "stats": {"lost_alerts": 3, "camera_issues": 1, "issues": ["frozen", "frozen", "<img onerror=x>", "slow"]}}
    assert gw.post("/device/v1/status", json=body, headers=auth).status_code == 200
    st = devices.list_devices(pid)["devices"][0]["status"]["stats"]
    assert st == {"lost_alerts": 3, "camera_issues": 1, "issues": ["frozen", "slow"]}
    for bad in ({"lost_alerts": -1, "camera_issues": True, "issues": "frozen"},
                {"lost_alerts": 10**13, "camera_issues": "2", "issues": ["frozen", 5]},
                {"issues": [{"x": 1}], "camera_issues": None}):
        body = {"state": "running", "version": "1.0.0", "stats": bad}
        assert gw.post("/device/v1/status", json=body, headers=auth).status_code == 200
        st = devices.list_devices(pid)["devices"][0]["status"]["stats"]
        assert not ({"lost_alerts", "camera_issues", "issues"} & set(st)), (bad, st)

"""Alerts from the edge package: config checks, texts and pictures, webhook / Telegram / e-mail against local fake
servers (retries, permanent errors, secrets kept out of messages), event clips, and the runner's flags."""

from __future__ import annotations

import base64
import email
import email.policy
import hashlib
import hmac
import json
import socketserver
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import cognitix.ml.alerts as alerts_mod
import cognitix.ml.stream as stream_mod
from cognitix.ml.alerts import (Alert, Alerter, ClipConfig, ClipRecorder, ClipWriter, DeliveryError, caption,
                                event_text, parse_config, render_snapshot, send_test)
from cognitix.ml.stream import Package, SourceSpec, run_streams
from test_ml_runtime import write_video
from test_stream import _package

TOKEN = "123456:SECRET-bot-token"


# ---------- fake servers ----------

class FakeHttp:
    """Records every POST; answers from a per-path script of (status, json body), then 200 {"ok": true}."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.script: dict[str, list[tuple[int, dict]]] = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.requests.append({"path": self.path, "headers": dict(self.headers), "body": body,
                                       "at": time.monotonic()})
                key = next((k for k in outer.script if k in self.path and outer.script[k]), None)
                status, answer = outer.script[key].pop(0) if key else (200, {"ok": True})
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class FakeSmtp:
    def __init__(self) -> None:
        self.messages: list[bytes] = []
        outer = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                self.wfile.write(b"220 fake ESMTP\r\n")
                data_mode, buf = False, []
                while True:
                    line = self.rfile.readline()
                    if not line:
                        return
                    if data_mode:
                        if line in (b".\r\n", b".\n"):
                            outer.messages.append(b"".join(buf))
                            data_mode, buf = False, []
                            self.wfile.write(b"250 queued\r\n")
                        else:
                            buf.append(line[1:] if line.startswith(b"..") else line)
                        continue
                    cmd = line[:4].upper()
                    if cmd == b"EHLO":
                        self.wfile.write(b"250-fake\r\n250 8BITMIME\r\n")
                    elif cmd == b"DATA":
                        data_mode = True
                        self.wfile.write(b"354 go on\r\n")
                    elif cmd == b"QUIT":
                        self.wfile.write(b"221 bye\r\n")
                        return
                    else:
                        self.wfile.write(b"250 ok\r\n")

        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def http() -> Any:
    srv = FakeHttp()
    yield srv
    srv.close()


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(alerts_mod, "RETRY_DELAYS_S", (0.05, 0.1, 0.2))


def _form(req: dict[str, Any]) -> dict[str, Any]:
    msg = email.message_from_bytes(b"Content-Type: " + req["headers"]["Content-Type"].encode() + b"\r\n\r\n"
                                   + req["body"], policy=email.policy.default)
    out: dict[str, Any] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        out[name] = part.get_payload(decode=True) if part.get_filename() else part.get_content().strip()
    return out


def _wait(cond: Any, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert cond()


def _frame() -> np.ndarray:
    img = np.full((360, 640, 3), 90, np.uint8)
    cv2.rectangle(img, (300, 150), (420, 260), (0, 200, 255), -1)
    return img


EV = {"id": "abc123", "type": "zone_entry", "cls": "forklift", "conf": 0.87, "box": [0.45, 0.4, 0.66, 0.72],
      "camera": "dock"}


# ---------- config, texts, pictures ----------

def test_config_keeps_secrets_out_of_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="environment variable"):
        parse_config({"channels": [{"type": "telegram", "chat_id": 1, "token": TOKEN}]})
    with pytest.raises(ValueError, match="environment variable"):
        parse_config({"channels": [{"type": "email", "host": "h", "from": "a@b", "to": "c@d", "user": "u",
                                    "password": "x"}]})
    monkeypatch.delenv("COGNITIX_TELEGRAM_TOKEN", raising=False)
    with pytest.raises(ValueError, match=r"COGNITIX_TELEGRAM_TOKEN\) is not set"):
        parse_config({"channels": [{"type": "telegram", "chat_id": 1}]})
    with pytest.raises(ValueError, match="http"):
        parse_config({"channels": [{"type": "webhook", "url": "file:///etc/passwd"}]})
    with pytest.raises(ValueError, match="unknown event"):
        parse_config({"channels": [{"type": "webhook", "url": "https://x.test/h", "events": ["boom"]}]})
    with pytest.raises(ValueError, match="at least one channel"):
        parse_config({"channels": []})
    with pytest.raises(ValueError, match="clip"):
        parse_config({"channels": [{"type": "webhook", "url": "https://x.test"}], "clip": {"after_s": 0}})
    monkeypatch.setenv("COGNITIX_TELEGRAM_TOKEN", TOKEN)
    cfg = parse_config({"language": "ru", "clip": {"before_s": 3}, "channels": [
        {"type": "telegram", "chat_id": -100, "events": ["zone_entry"], "cameras": ["dock"]},
        {"type": "webhook", "url": "https://x.test/h"}]})
    assert cfg.language == "ru" and cfg.clip is not None and cfg.clip.before_s == 3.0 and cfg.clip.after_s == 5.0
    tg = cfg.channels[0]
    assert tg.wants(Alert("event", "dock", EV, "")) and not tg.wants(Alert("event", "gate", EV, ""))
    assert not tg.wants(Alert("event", "dock", {"type": "state"}, ""))
    assert not tg.wants(Alert("clip", "dock", EV, ""))  # clips only where send_clip is on


def test_texts_in_both_languages() -> None:
    assert event_text(EV) == "forklift entered the zone"
    assert event_text(EV, "ru") == "forklift: вход в зону"
    assert event_text({"type": "state", "from": "free", "to": "busy"}) == "state: free → busy"
    assert event_text({"type": "state", "from": None, "to": "free"}, "ru") == "состояние: free"
    assert event_text({"type": "appeared", "cls": "spill", "area": 0.0423, "measure": "zone"}, "ru") == \
        "spill: появился, 4.2% зоны"
    assert event_text({"type": "cleared", "cls": "spill"}) == "spill cleared"
    text = caption("Warehouse", "dock", EV, event_text(EV))
    assert text.startswith("Warehouse · dock\nforklift entered the zone\n") and "conf 0.87" in text


def test_snapshot_is_scaled_and_marked() -> None:
    big = cv2.resize(_frame(), (1920, 1080))
    jpeg = render_snapshot(big, zone=[[0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]], box=EV["box"],
                           label="forklift 0.87", max_width=1280)
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (720, 1280, 3) and jpeg[:2] == b"\xff\xd8"
    b, g, r = img[int(0.72 * 720), int(0.55 * 1280)].astype(int)  # bottom edge of the box: red
    assert r > 150 and b < 120 and g < 120
    b, g, r = img[360, int(0.6 * 1280)].astype(int)  # zone edge: yellow
    assert r > 180 and g > 150 and b < 100


# ---------- channels ----------

def _results() -> tuple[list[dict], Any]:
    out: list[dict] = []
    return out, out.append


def test_webhook_is_signed_retried_and_carries_the_frame(http: FakeHttp, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOOK_KEY", "k3y")
    http.script["/hook"] = [(500, {"error": "busy"}), (503, {})]
    cfg = parse_config({"channels": [{"type": "webhook", "url": f"{http.url}/hook", "secret_env": "HOOK_KEY"}]})
    results, on_result = _results()
    alerter = Alerter(cfg, on_result)
    jpeg = render_snapshot(_frame())
    alerter.submit(Alert("event", "dock", EV, "forklift entered the zone", jpeg=jpeg))
    _wait(lambda: results)
    alerter.close(5)
    assert results[0]["ok"] and results[0]["attempts"] == 3 and results[0]["latency_s"] < 5
    req = http.requests[-1]
    body = json.loads(req["body"])
    assert body["event"]["id"] == "abc123" and base64.b64decode(body["image_jpeg_base64"]) == jpeg
    ts = req["headers"]["X-Cognitix-Timestamp"]
    want = hmac.new(b"k3y", ts.encode() + b"." + req["body"], hashlib.sha256).hexdigest()
    assert req["headers"]["X-Cognitix-Signature"] == f"sha256={want}"
    assert alerter.stats()[0]["sent"] == 1 and alerter.stats()[0]["latency_p95_s"] is not None


def test_webhook_rejection_is_not_retried(http: FakeHttp) -> None:
    http.script["/hook"] = [(400, {"error": "bad payload"})]
    cfg = parse_config({"channels": [{"type": "webhook", "url": f"{http.url}/hook"}]})
    results, on_result = _results()
    alerter = Alerter(cfg, on_result)
    alerter.submit(Alert("event", "dock", EV, "x"))
    _wait(lambda: results)
    alerter.close(5)
    assert not results[0]["ok"] and results[0]["attempts"] == 1 and "HTTP 400" in results[0]["error"]
    assert len(http.requests) == 1


def test_telegram_photo_waits_out_429_and_hides_the_token(http: FakeHttp, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COGNITIX_TELEGRAM_TOKEN", TOKEN)
    http.script["sendPhoto"] = [(429, {"ok": False, "error_code": 429, "description": "Too Many Requests",
                                       "parameters": {"retry_after": 0.3}})]
    cfg = parse_config({"channels": [{"type": "telegram", "chat_id": "-1001", "api_base": http.url,
                                      "min_interval_s": 0}]})
    results, on_result = _results()
    alerter = Alerter(cfg, on_result)
    jpeg = render_snapshot(_frame())
    alerter.submit(Alert("event", "dock", EV, "dock\nforklift entered the zone", jpeg=jpeg))
    _wait(lambda: results)
    alerter.close(5)
    assert results[0]["ok"] and results[0]["attempts"] == 2
    first, second = http.requests
    assert second["at"] - first["at"] >= 0.29  # retry_after honoured
    assert second["path"] == f"/bot{TOKEN}/sendPhoto"
    form = _form(second)
    assert form["chat_id"] == "-1001" and form["caption"].endswith("entered the zone") and form["photo"] == jpeg

    http.script["sendPhoto"] = [(401, {"ok": False, "error_code": 401, "description": f"Unauthorized {TOKEN}"})]
    with pytest.raises(DeliveryError) as err:
        cfg.channels[0].send(Alert("event", "dock", EV, "x", jpeg=jpeg))
    assert err.value.permanent and TOKEN not in str(err.value) and "401" in str(err.value)
    cfg.channels[0].api_base = "http://127.0.0.1:9"  # nothing listens: a network error, retryable, token hidden
    with pytest.raises(DeliveryError) as err:
        cfg.channels[0].send(Alert("event", "dock", EV, "x"))
    assert not err.value.permanent and TOKEN not in str(err.value)


def test_telegram_sends_a_burst_at_once_then_paces(http: FakeHttp, monkeypatch: pytest.MonkeyPatch) -> None:
    """Events from three cameras at the same moment go out together; the next ones one per interval."""
    monkeypatch.setenv("COGNITIX_TELEGRAM_TOKEN", TOKEN)
    cfg = parse_config({"channels": [{"type": "telegram", "chat_id": 5, "api_base": http.url,
                                      "min_interval_s": 0.4}]})
    results, on_result = _results()
    alerter = Alerter(cfg, on_result)
    t0 = time.monotonic()
    for i in range(5):
        alerter.submit(Alert("event", f"cam{i}", {**EV, "id": f"e{i}"}, "x"))
    _wait(lambda: len(results) == 5)
    alerter.close(5)
    at = [r["at"] - t0 for r in http.requests]
    assert at[2] < 0.3, at  # the first three without waiting
    assert at[3] >= 0.35 and at[4] - at[3] >= 0.35, at  # then one per 0.4 s


def test_telegram_clip_goes_as_video(http: FakeHttp, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("COGNITIX_TELEGRAM_TOKEN", TOKEN)
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
    cfg = parse_config({"channels": [{"type": "telegram", "chat_id": 5, "api_base": http.url, "send_clip": True}]})
    cfg.channels[0].send(Alert("clip", "dock", EV, "Clip of the event", clip_path=str(clip)))
    req = http.requests[-1]
    assert req["path"].endswith("/sendVideo") and _form(req)["video"] == clip.read_bytes()


def test_email_carries_the_frame() -> None:
    smtp = FakeSmtp()
    try:
        cfg = parse_config({"channels": [{"type": "email", "host": "127.0.0.1", "port": smtp.port,
                                          "security": "none", "from": "cam@site.test", "to": ["guard@site.test"]}]})
        jpeg = render_snapshot(_frame())
        cfg.channels[0].send(Alert("event", "dock", EV, "Site · dock\nforklift entered the zone\n2026", jpeg=jpeg))
    finally:
        smtp.close()
    msg = email.message_from_bytes(smtp.messages[0], policy=email.policy.default)
    assert msg["Subject"] == "[Cognitix] dock: forklift entered the zone" and msg["To"] == "guard@site.test"
    att = next(msg.iter_attachments())
    assert att.get_content_type() == "image/jpeg" and att.get_payload(decode=True) == jpeg


def test_a_dead_channel_gives_up_and_a_full_queue_drops_the_oldest(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = parse_config({"max_age_s": 1, "max_queue": 3,
                        "channels": [{"type": "webhook", "url": "http://127.0.0.1:9/never"}]})
    results, on_result = _results()
    alerter = Alerter(cfg, on_result)
    for i in range(6):
        alerter.submit(Alert("event", "dock", {**EV, "id": f"e{i}"}, "x"))
    _wait(lambda: len(results) >= 6, timeout=20)
    alerter.close(5)
    st = alerter.stats()[0]
    assert st["sent"] == 0 and st["dropped"] >= 2 and st["failed"] + st["dropped"] == 6
    assert any("gave up" in r["error"] for r in results) and any("queue full" in r["error"] for r in results)


def test_send_test_reports_each_channel(http: FakeHttp) -> None:
    cfg = parse_config({"channels": [{"type": "webhook", "url": f"{http.url}/ok", "name": "good"},
                                     {"type": "webhook", "url": "http://127.0.0.1:9/x", "name": "bad"}]})
    res = {r["channel"]: r for r in send_test(cfg, render_snapshot(_frame()))}
    assert res["good"]["ok"] and not res["bad"]["ok"] and res["bad"]["error"].startswith("network")
    assert json.loads(http.requests[0]["body"])["kind"] == "test"


# ---------- clips ----------

def test_clip_has_the_seconds_around_the_event(tmp_path: Path) -> None:
    written: list[tuple[Any, str]] = []
    cfg = ClipConfig(dir=str(tmp_path / "clips"), before_s=2, after_s=2, fps=10, max_width=320, keep=2)
    writer = ClipWriter(cfg, lambda clip, path: written.append((clip, path)))
    rec = ClipRecorder("dock", cfg, writer)
    t0 = 1000.0
    for i in range(100):  # 25 FPS for 4 s, the event at 2 s
        now = t0 + i / 25
        frame = np.full((240, 640, 3), i * 2, np.uint8)
        rec.offer(frame, now)
        if i == 50:
            rec.start({"id": "e1"}, "text", now)
        if i == 60:
            rec.start({"id": "e2"}, "text", now)  # inside the running clip: it is extended, not a second one
    rec.poll(t0 + 20, flush=True)
    writer.close(10)
    assert len(written) == 1 and written[0][0].event_ids == ["e1", "e2"]
    cap = cv2.VideoCapture(written[0][1])
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    ok, first = cap.read()
    cap.release()
    # 2 s before e1 .. the end of the stream (e2 + 2 s is past it): ~4 s of every 3rd frame, scaled down
    assert 30 <= n <= 36 and first.shape[1] == 320
    assert abs(n / fps - 3.96) < 0.3, (n, fps)  # written at the rate the frames came in: real speed
    writer2 = ClipWriter(cfg, lambda clip, path: written.append((clip, path)))
    rec2 = ClipRecorder("gate", cfg, writer2)
    for k in range(4):  # only the newest `keep` clips stay in the folder
        now = t0 + 100 + 10 * k
        rec2.offer(np.zeros((240, 640, 3), np.uint8), now)
        rec2.start({"id": f"x{k}"}, "t", now)
        rec2.poll(now + 5, flush=True)
        time.sleep(0.05)  # distinct file times
    writer2.close(10)
    assert writer2.written == 4 and len(list((tmp_path / "clips").glob("*.mp4"))) == 2


class _EveryFew:
    """A monitor that reports a zone entry every 5th sample."""

    def update(self, frame: np.ndarray, n: int, t: float) -> list[dict]:
        if n % 5 == 4:
            return [{"type": "zone_entry", "cls": "forklift", "track_id": f"t{n}", "conf": 0.9,
                     "box": [0.4, 0.3, 0.7, 0.8], "anchor": [0.55, 0.8]}]
        return []


def test_run_streams_sends_events_with_frames_and_clips(tmp_path: Path, http: FakeHttp,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = _package(tmp_path)
    fake = Package("detection", ["forklift"], None, _EveryFew, [[0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]])
    monkeypatch.setattr(stream_mod, "load_package", lambda _: fake)
    video = write_video(tmp_path / "in.mp4", frames=40, size=(320, 180))
    cfg = parse_config({"title": "Test site", "clip": {"dir": str(tmp_path / "clips"), "before_s": 1, "after_s": 1,
                                                       "fps": 5},
                        "channels": [{"type": "webhook", "url": f"{http.url}/hook"}]})
    results: list[dict] = []
    events: list[dict] = []
    result = run_streams(pkg, [SourceSpec("dock", str(video))], max_fps=10, on_event=events.append, alerts=cfg,
                         on_alert_result=results.append, stats_every_s=60)
    assert result["cameras"][0]["events"] == len(events) == 8
    sent = [json.loads(r["body"]) for r in http.requests]
    ev_alerts = [s for s in sent if s["kind"] == "event"]
    clip_alerts = [s for s in sent if s["kind"] == "clip"]
    assert [a["event"]["id"] for a in ev_alerts] == [e["id"] for e in events]
    assert all(a["text"].startswith("Test site · dock\n") and a["image_jpeg_base64"] for a in ev_alerts)
    assert clip_alerts and all(Path(a["clip_file"]).is_file() for a in clip_alerts)
    assert result["alerts"]["clips"]["written"] == len(clip_alerts)
    assert result["alerts"]["channels"][0]["sent"] == len(sent) and all(r["ok"] for r in results)



class _Broken(_EveryFew):
    """A monitor whose detections cannot be read: the camera worker dies outside the model call."""

    @property
    def last_detections(self) -> list[dict]:
        raise RuntimeError("broken monitor")


def test_a_camera_whose_worker_dies_ends_the_run_with_its_error(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Package("detection", ["forklift"], None, _Broken, [[0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]])
    monkeypatch.setattr(stream_mod, "load_package", lambda _: fake)
    video = write_video(tmp_path / "in.mp4", frames=200, size=(320, 180))
    started = time.monotonic()
    result = run_streams(_package(tmp_path), [SourceSpec("dock", str(video))], max_fps=50, stats_every_s=60)
    assert time.monotonic() - started < 20  # it used to wait forever for a camera that had died
    cam = result["cameras"][0]
    assert cam["errors"] == 1 and "camera stopped: RuntimeError" in cam["last_error"]

# ---------- the packaged runner ----------

def test_packaged_runner_alert_flags(tmp_path: Path, http: FakeHttp) -> None:
    pkg = _package(tmp_path)
    assert json.loads((pkg / "alerts.example.json").read_text())["channels"][0]["type"] == "telegram"
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"channels": [{"type": "webhook", "url": f"{http.url}/t"}]}))
    proc = subprocess.run([sys.executable, "run.py", "--test-alerts", str(good)], cwd=pkg, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0 and "webhook1 (webhook): sent in" in proc.stdout, proc.stderr
    assert json.loads(http.requests[-1]["body"])["kind"] == "test"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"channels": [{"type": "telegram", "chat_id": 1, "token": TOKEN}]}))
    video = write_video(tmp_path / "in.mp4", frames=6, size=(64, 64))
    proc = subprocess.run([sys.executable, "run.py", "--stream", str(video), "--alerts", str(bad)], cwd=pkg,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2 and "environment variable" in proc.stderr and TOKEN not in proc.stderr
    log = tmp_path / "alerts.jsonl"
    proc = subprocess.run([sys.executable, "run.py", "--stream", str(video), "--alerts", str(good), "--alerts-log",
                           str(log)], cwd=pkg, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and "alerts webhook1: 0 sent, 0 failed" in proc.stdout, proc.stderr
    proc = subprocess.run([sys.executable, "run.py", "--video", str(video), "--alerts", str(good)], cwd=pkg,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2 and "--alerts works with --stream" in proc.stderr


# ---------- regressions from the QA review ----------

def test_secret_with_spaces_never_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COGNITIX_TELEGRAM_TOKEN", f"  {TOKEN} \r\n")  # a CRLF env file, a stray space: trimmed
    ch = parse_config({"channels": [{"type": "telegram", "chat_id": 1, "api_base": "http://127.0.0.1:9"}]}).channels[0]
    assert ch.token == TOKEN
    monkeypatch.setenv("COGNITIX_TELEGRAM_TOKEN", "123:abc def")
    with pytest.raises(ValueError, match="spaces") as err:
        parse_config({"channels": [{"type": "telegram", "chat_id": 1}]})
    assert "abc def" not in str(err.value)
    with pytest.raises(ValueError, match="it looks like the secret itself") as err:
        parse_config({"channels": [{"type": "telegram", "chat_id": 1, "token_env": TOKEN}]})
    assert TOKEN not in str(err.value)
    with pytest.raises(ValueError) as err:
        parse_config({"channels": [{"type": "email", "host": "h", "from": "a@b.test", "to": "c@d.test", "user": "u",
                                    "password_env": "Hunter2Password"}]})
    assert "Hunter2Password" not in str(err.value)  # a name that is not A_NAME may be a pasted password


def test_a_broken_channel_or_callback_never_stops_sending(monkeypatch: pytest.MonkeyPatch, http: FakeHttp) -> None:
    class Boom(alerts_mod.WebhookChannel):
        def send(self, alert: Alert) -> None:
            if alert.event_id == "e0":
                raise RuntimeError(f"bug with {TOKEN}")
            super().send(alert)

    ch = Boom({"type": "webhook", "url": f"{http.url}/h"}, 1)
    ch.secrets = [TOKEN]
    calls: list[dict] = []

    def flaky(rec: dict) -> None:
        calls.append(rec)
        if len(calls) == 1:
            raise OSError("closed log file")

    sender = alerts_mod._Sender(ch, max_queue=10, max_age_s=60, on_result=flaky)
    for i in range(3):
        sender.put(Alert("event", "dock", {**EV, "id": f"e{i}"}, "x"))
    _wait(lambda: len(calls) == 3)
    sender.close(time.monotonic() + 2)
    st = sender.stats()
    assert st["sent"] == 2 and st["failed"] == 1 and sender.thread.is_alive() is False
    assert all(TOKEN not in json.dumps(c) for c in calls) and "***" in calls[0]["error"]


def test_stale_alerts_are_not_sent_and_late_ones_are_reported(http: FakeHttp) -> None:
    cfg = parse_config({"max_age_s": 5, "channels": [{"type": "webhook", "url": f"{http.url}/h"}]})
    results, on_result = _results()
    alerter = Alerter(cfg, on_result)
    old = Alert("event", "dock", EV, "x")
    old.created -= 100
    alerter.submit(old)
    _wait(lambda: results)
    alerter.close(5)
    assert not results[0]["ok"] and results[0]["error"].startswith("expired") and not http.requests
    alerter.submit(Alert("event", "dock", {**EV, "id": "late"}, "x"))  # after close: reported, not lost
    assert results[-1]["event_id"] == "late" and results[-1]["error"] == "not sent: stopped"


def test_config_type_mistakes_get_clear_errors() -> None:
    hook = {"type": "webhook", "url": "https://x.test/h"}
    for bad, msg in [({**hook, "cameras": "gate"}, "list of names"), ({**hook, "min_interval_s": None}, "number"),
                     ({**hook, "burst": 0}, "burst"), ({**hook, "events": 5}, "list of names"),
                     ({**hook, "urll": "x"}, "unknown setting"), ({"type": "email", "host": "h", "from": "a@b.test",
                                                                  "to": ["c@d.test"], "port": [1]}, "port")]:
        with pytest.raises(ValueError, match=msg):
            parse_config({"channels": [bad]})
    for top, msg in [({"max_queue": 0}, "max_queue"), ({"snapshot_width": 0}, "snapshot_width"),
                     ({"clip": {"keep": None}}, "clip keep"), ({"clip": {"dir": ""}}, "clip dir"),
                     ({"clip": {"__class__": 1}}, "unknown"), ({"language": "de"}, "language")]:
        with pytest.raises(ValueError, match=msg):
            parse_config({"channels": [hook], **top})
    names = [c.name for c in parse_config({"channels": [hook, {"type": "email", "host": "h", "from": "a@b.test",
                                                               "to": ["c@d.test"]}, hook]}).channels]
    assert names == ["webhook1", "email1", "webhook2"]


def test_clip_retention_touches_only_its_own_files(tmp_path: Path) -> None:
    folder = tmp_path / "shared"
    folder.mkdir()
    (folder / "holiday.mp4").write_bytes(b"not ours")
    (folder / "cam_20240101-120000_x.mp4").write_bytes(b"not ours either")
    cfg = ClipConfig(dir=str(folder), before_s=0, after_s=1, fps=5, max_width=160, keep=1)
    writer = ClipWriter(cfg, lambda clip, path: None)
    rec = ClipRecorder("dock", cfg, writer)
    for k in range(3):
        now = 50.0 + 10 * k
        rec.offer(np.zeros((90, 160, 3), np.uint8), now)
        rec.start({"id": f"e{k}"}, "t", now)
        rec.poll(now + 5, flush=True)
        time.sleep(0.05)
    writer.close(10)
    names = sorted(p.name for p in folder.iterdir())
    assert "holiday.mp4" in names and "cam_20240101-120000_x.mp4" in names
    assert len([n for n in names if n.startswith("cognitix_dock_")]) == 1 and writer.written == 3

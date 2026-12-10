"""The retraining loop when things go wrong: failed clips, restarts mid-update, damaged state, cut replies, full
disks, resent frames, deleted projects. Each test is a scenario an independent review found broken."""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cognitix import config, db, devices, service
from cognitix.ml import device as agent_mod
from cognitix.ml import feedback as fb

ML = Path(__file__).resolve().parents[1] / "cognitix" / "ml"
SPEC = {"title": "Dock", "objects": [{"name": "forklift", "label_ru": "x", "description": "", "prompts": []}],
        "event": None, "expected_output": "", "question": None, "assumptions": [], "task": "detection"}
WIN = sys.platform == "win32"
GOOD = "import time\nwhile True: time.sleep(1)\n"
BAD = "import sys\nsys.exit(3)\n"


def _jpeg(w: int = 320, h: int = 240, seed: int = 0) -> str:
    img = np.full((h, w, 3), 90 + seed, np.uint8)
    cv2.rectangle(img, (40, 40), (120, 160), (0, 200, 255), -1)
    return base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()


def _frame(seed: int = 0, **over: object) -> dict:
    body = {"camera": "dock", "time": "2026-12-11T10:00:00.000+00:00", "package_version": "1.0.0",
            "reason": {"kind": "uncertain", "cls": "forklift", "conf": 0.31},
            "detections": [{"cls": "forklift", "conf": 0.31, "box": [0.1, 0.1, 0.3, 0.4]}],
            "image_b64": _jpeg(seed=seed)}
    body.update(over)
    return body


def _project(name: str = "Dock") -> str:
    pid = db.new_id("prj")
    db.execute("INSERT INTO projects(id, name, prompt, stage, spec_json, spec_version, created_at, updated_at) "
               "VALUES(?,?,?,?,?,?,?,?)", pid, name, "", "deploy", db.dumps(SPEC), 1, db.now(), db.now())
    return pid


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.sqlite3")
    db.init(tmp_path / "t.sqlite3")
    devices._recent.clear()
    devices._requests.clear()
    from cognitix.device_api import app as gw_app

    return {"gw": TestClient(gw_app), "dir": tmp_path}


# ---------------------------------------------------------------- server


def test_a_failed_clip_append_keeps_device_frames(env: dict) -> None:
    pid = _project()
    tok = devices.add_device(pid, "box")["token"]
    r = env["gw"].post("/device/v1/frames", json=_frame(), headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200, r.text
    fid = r.json()["frame_id"]
    db.execute("UPDATE frames SET status='validated' WHERE id=?", fid)
    path = Path(db.one("SELECT path FROM frames WHERE id=?", fid)["path"])
    db.execute("UPDATE projects SET video_json=? WHERE id=?",
               db.dumps({"status": "ready", "info": {"frame_count": 300}, "clips": []}), pid)
    service._discard_failed_clips(pid, {"append": True, "upload_dir": str(env["dir"] / "up")}, "join failed")
    assert db.one("SELECT id FROM frames WHERE id=?", fid) is not None and path.is_file()


def test_only_stored_frames_count_against_the_hourly_limit(env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(devices, "FRAMES_PER_HOUR", 2)
    tok = devices.add_device(_project(), "box")["token"]
    h = {"Authorization": f"Bearer {tok}"}
    post = lambda body: env["gw"].post("/device/v1/frames", json=body, headers=h).status_code  # noqa: E731
    assert [post(_frame()), post(_frame()), post(_frame(seed=5, camera="bad name!"))] == [200, 200, 422]
    assert [post(_frame(seed=6)), post(_frame(seed=7))] == [200, 429]  # the 2nd stored frame fills the hour


def test_a_jpeg_declaring_a_huge_image_is_refused_before_decoding(env: dict) -> None:
    tok = devices.add_device(_project(), "box")["token"]
    raw = bytearray(base64.b64decode(_jpeg()))
    sof = next(i for i in range(2, len(raw) - 1) if raw[i] == 0xFF and raw[i + 1] in (0xC0, 0xC2))
    raw[sof + 5:sof + 9] = (30000).to_bytes(2, "big") + (30000).to_bytes(2, "big")  # height, width
    assert devices._jpeg_size(bytes(raw)) == (30000, 30000)
    assert devices._jpeg_size(base64.b64decode(_jpeg(64, 48))) == (64, 48)
    r = env["gw"].post("/device/v1/frames", json=_frame(image_b64=base64.b64encode(bytes(raw)).decode()),
                       headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 422 and "px" in r.json()["detail"]


def test_deleting_a_project_removes_its_device_tokens(env: dict) -> None:
    pid = _project()
    tok = devices.add_device(pid, "box")["token"]
    service.delete_project(pid)
    assert db.one("SELECT id FROM devices WHERE project_id=?", pid) is None
    assert env["gw"].get("/device/v1/package", headers={"Authorization": f"Bearer {tok}"}).status_code == 401


def test_photo_duplicate_groups_never_move_a_device_frame_into_validation() -> None:
    from cognitix.export import keep_groups_together, split_project_and_device_frames

    frames = [{"id": "A", "t": 5.0}, {"id": "B", "t": 10.0}, {"id": "C", "t": 15.0},
              {"id": "D", "t": 0.0, "origin_json": "{}"}]
    split = split_project_and_device_frames(frames)
    out, _ = keep_groups_together(split, frames, {"A": "g", "B": "g", "C": "g", "D": "g"})
    assert out["D"] == "train"


# ---------------------------------------------------------------- device agent


def _args(root: Path, **kw: object) -> argparse.Namespace:
    base: dict = dict(root=str(root), server="http://127.0.0.1:1", check_every=0.1, health_window=4.0,
                      check_timeout=30.0)
    base.update(kw)
    return argparse.Namespace(**base)


def _fake_version(root: Path, version: str, code: str) -> None:
    d = root / "versions" / version
    d.mkdir(parents=True)
    (d / "run.py").write_text(code, encoding="utf-8")


def _agent_proc(root: Path, *extra: str, env: dict | None = None) -> subprocess.Popen:
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0
    return subprocess.Popen([sys.executable, str(ML / "device.py"), "--root", str(root), *extra, "--", "--stream",
                             "dock=x.mp4"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            creationflags=flags, env=env)


def _stop(p: subprocess.Popen) -> str:
    if p.poll() is None:
        p.send_signal(signal.CTRL_BREAK_EVENT if WIN else signal.SIGTERM)
    return p.communicate(timeout=60)[0]


def test_a_damaged_state_file_is_set_aside_and_the_agent_starts(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    _fake_version(root, "1.0.0", GOOD)
    (root / "state.json").write_text("", encoding="utf-8")  # power loss before the data reached the disk
    st = agent_mod.State(root)
    assert st.current is None and (root / "state.json.bad").is_file()


def test_an_agent_restarted_while_a_version_was_on_trial_rolls_back(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    _fake_version(root, "1.0.0", GOOD)
    _fake_version(root, "2.0.0", BAD)
    (root / "state.json").write_text(json.dumps({"current": "2.0.0", "previous": "1.0.0", "trial": True,
                                                 "failed": {}}))
    p = _agent_proc(root, "--health-window", "4")
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline and json.loads((root / "state.json").read_text())["current"] != "1.0.0":
        time.sleep(0.5)
    out = _stop(p)
    state = json.loads((root / "state.json").read_text())
    assert "rolled back to 1.0.0" in out, out
    assert state["current"] == "1.0.0" and not state["trial"] and "2.0.0" in state["failed"]


def test_a_stop_during_the_health_window_leaves_the_version_on_trial(tmp_path: Path) -> None:
    agent = agent_mod.Agent(_args(tmp_path / "dev", health_window=60), [], None)

    class R:
        started = time.monotonic()

        def alive(self) -> bool:
            return True

        def processed(self) -> int:
            return 0

    agent.stop.set()
    assert agent.healthy(R()) == agent_mod.INTERRUPTED  # type: ignore[arg-type]


class _FakeGw:
    def __init__(self, target: dict, payload: bytes = b"not a zip") -> None:
        self._target, self.payload = target, payload
        self.statuses: list[dict] = []
        self.downloads = 0

    def target(self) -> dict:
        return self._target

    def status(self, body: dict) -> dict:
        self.statuses.append(body)
        return {"ok": True}

    def download(self, version: str, dst: Path) -> None:
        self.downloads += 1
        dst.write_bytes(self.payload)


def test_a_damaged_package_is_not_downloaded_again_and_the_failure_stays_visible(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    _fake_version(root, "1.0.0", GOOD)
    (root / "state.json").write_text(json.dumps({"current": "1.0.0"}))
    gw = _FakeGw({"version": "2.0.0", "sha256": "0" * 64, "pinned": False})
    agent = agent_mod.Agent(_args(root), ["--stream", "dock=x"], gw)  # type: ignore[arg-type]
    th = threading.Thread(target=agent.run, daemon=True)
    th.start()
    time.sleep(6)
    agent.stop.set()
    th.join(30)
    assert gw.downloads == 1
    later = [s for s in gw.statuses if s["state"] not in ("starting", "stopped")]
    assert later and all(s["state"] == "update_failed" and s["failed_version"] == "2.0.0" for s in later)
    gw._target = {"version": "2.0.0", "sha256": "1" * 64, "pinned": False}  # a new file: tried again
    assert not agent.state.blocked("2.0.0", "1" * 64)


def test_the_agent_refuses_a_version_that_is_not_a_version_and_a_package_without_sha(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    gw = _FakeGw({"version": "../../escaped", "sha256": "0" * 64})
    agent = agent_mod.Agent(_args(root), [], gw)  # type: ignore[arg-type]
    agent.check()
    gw._target = {"version": "2.0.0", "sha256": None}
    agent.check()
    assert gw.downloads == 0 and not (tmp_path / "escaped").exists()
    assert gw.statuses[-1]["state"] == "update_failed" and "SHA-256" in gw.statuses[-1]["reason"]


def test_feedback_flags_go_to_detection_packages_only(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    _fake_version(root, "1.0.0", GOOD)
    (root / "versions" / "1.0.0" / "manifest.json").write_text(json.dumps({"task": "classification"}))
    r = agent_mod.Runner(root, "1.0.0", ["--stream", "x"], "http://127.0.0.1:1")
    try:
        assert "--outbox" not in r.proc.args and "--feedback-server" not in r.proc.args
    finally:
        r.stop(5)


def test_only_https_or_a_local_network_counts_as_a_safe_link() -> None:
    assert agent_mod._safe_transport("https://cognitix.example.com")
    assert agent_mod._safe_transport("http://192.168.1.10:8010") and agent_mod._safe_transport("http://localhost:8010")
    assert not agent_mod._safe_transport("http://cognitix.example.com:8010")
    assert not agent_mod._safe_transport("http://8.8.8.8:8010")


# ---------------------------------------------------------------- cut and garbled replies


class _BadServer:
    """Answers every request with `reply`, then closes."""

    def __init__(self, reply: bytes) -> None:
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.reply = reply
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            try:
                c.settimeout(2)
                try:
                    c.recv(65536)
                except OSError:
                    pass
                c.sendall(self.reply)
            finally:
                c.close()


TRUNCATED = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"vers"
GARBAGE = b"garbage\r\n\r\n"


@pytest.mark.parametrize("reply", [TRUNCATED, GARBAGE])
def test_cut_or_garbled_replies_are_gateway_errors(reply: bytes) -> None:
    gw = agent_mod.Gateway(f"http://127.0.0.1:{_BadServer(reply).port}", "cgx_test")
    with pytest.raises(agent_mod.GatewayError):
        gw.target()


def test_the_agent_keeps_running_on_cut_replies(tmp_path: Path) -> None:
    srv = _BadServer(TRUNCATED)
    root = tmp_path / "dev"
    _fake_version(root, "1.0.0", GOOD)
    (root / "state.json").write_text(json.dumps({"current": "1.0.0"}))
    p = _agent_proc(root, "--server", f"http://127.0.0.1:{srv.port}", "--check-every", "1",
                    env={**os.environ, "COGNITIX_DEVICE_TOKEN": "cgx_t"})
    time.sleep(8)
    assert p.poll() is None, "the agent died on a cut reply"
    out = _stop(p)
    assert "IncompleteRead" in out and "Traceback" not in out


def test_the_uploader_survives_a_garbled_reply(tmp_path: Path) -> None:
    srv = _BadServer(GARBAGE)
    cfg = fb.FeedbackConfig(outbox=tmp_path / "out", server=f"http://127.0.0.1:{srv.port}", token="cgx_t")
    box = fb.Outbox(cfg.outbox, 10)
    box.put(np.zeros((64, 64, 3), np.uint8), {"camera": "dock"})
    up = fb.Uploader(cfg, box)
    up.start()
    up.poke()
    time.sleep(3)
    try:
        assert up._thread.is_alive()
        assert up.stats()["last_error"] and up.stats()["queued"] == 1  # BadStatusLine, or a reset on Windows
    finally:
        up.close(5)


def test_a_full_disk_leaves_no_orphan_files_in_the_outbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = fb.Outbox(tmp_path / "out", 2)
    real = Path.write_text

    def boom(self: Path, *a: object, **k: object) -> int:
        if self.name.endswith(".json.tmp"):
            raise OSError(28, "No space left on device")
        return real(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "write_text", boom)
    for _ in range(3):
        with pytest.raises(OSError):
            box.put(np.zeros((64, 64, 3), np.uint8), {})
    monkeypatch.undo()
    assert list((tmp_path / "out").glob("*.jpg")) == []
    (tmp_path / "out" / "x.jpg").write_bytes(b"left by a power loss")
    fb.Outbox(tmp_path / "out", 2)  # swept at start
    assert not (tmp_path / "out" / "x.jpg").exists()


def test_a_download_cut_short_is_a_network_error_not_a_damaged_package(tmp_path: Path) -> None:
    cut = b"HTTP/1.1 200 OK\r\nContent-Type: application/zip\r\nContent-Length: 5000\r\n\r\n" + b"PK" * 100
    gw = agent_mod.Gateway(f"http://127.0.0.1:{_BadServer(cut).port}", "cgx_test")
    with pytest.raises(agent_mod.GatewayError, match="cut short"):
        gw.download("2.0.0", tmp_path / "p.zip")
    root = tmp_path / "dev"
    agent = agent_mod.Agent(_args(root, server=gw.server), [], gw)
    agent.gw = type("G", (), {"target": lambda s: {"version": "2.0.0", "sha256": "0" * 64}, "download": gw.download,
                              "status": lambda s, b: None})()
    agent.check()
    assert not agent.state.blocked("2.0.0", "0" * 64) and "2.0.0" in agent.install_retry


def test_a_lost_state_file_falls_back_to_the_newest_checked_version(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    for v in ("1.0.0", "2.0.0", "10.0.0"):
        _fake_version(root, v, GOOD)
    for v in ("1.0.0", "2.0.0"):
        (root / "versions" / v / ".checked").write_text("ok")
    (root / "state.json").write_text("{", encoding="utf-8")
    assert agent_mod.State(root).current == "2.0.0"  # 10.0.0 never passed its self-check


def test_a_version_on_trial_through_two_agent_restarts_is_rolled_back(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    _fake_version(root, "1.0.0", GOOD)
    _fake_version(root, "2.0.0", GOOD)  # runs, but the device keeps dying while it is on trial
    (root / "state.json").write_text(json.dumps({"current": "2.0.0", "previous": "1.0.0", "trial": True,
                                                 "trial_attempts": 2, "failed": {}}))
    agent = agent_mod.Agent(_args(root, server=None), ["--stream", "x"], None)
    agent.start("2.0.0")
    try:
        agent.finish_trial()
        state = json.loads((root / "state.json").read_text())
        assert state["current"] == "1.0.0" and "2.0.0" in state["failed"]
        assert "stopped 2 times" in state["failed"]["2.0.0"]["reason"]
    finally:
        agent.runner.stop(5)  # type: ignore[union-attr]


def test_an_old_agent_state_without_trial_is_checked_again(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    _fake_version(root, "1.0.0", GOOD)
    _fake_version(root, "2.0.0", GOOD)
    (root / "state.json").write_text(json.dumps({"current": "2.0.0", "previous": "1.0.0", "failed": {}}))
    st = agent_mod.State(root)
    assert st.trial
    agent = agent_mod.Agent(_args(root), [], None)
    assert agent.checked("1.0.0") and agent.checked("2.0.0")  # the old agent's versions are not reinstalled

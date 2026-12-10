"""The retraining loop's device side and server side: which frames count as uncertain, the outbox, the device gateway
(tokens, frames into the review queue, the package to run, status), and the device agent updating, rolling back on
its own when a new version fails, and following a version pinned by hand."""

from __future__ import annotations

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
from cognitix.ml import feedback as fb
from cognitix.ml.package import build_package
from test_ml_runtime import RULE, ZONE, write_video

ML = Path(__file__).resolve().parents[1] / "cognitix" / "ml"
SPEC = {"title": "Dock", "objects": [{"name": "forklift", "label_ru": "Погрузчик", "description": "", "prompts": []}],
        "event": None, "expected_output": "", "question": None, "assumptions": [], "task": "detection"}


def det(conf: float, cls: str = "forklift") -> dict:
    return {"cls": cls, "conf": conf, "box": [0.1, 0.1, 0.3, 0.4]}


# --------------------------------------------------------------------------- device side: picker and outbox


def test_only_unsure_detections_count_and_the_limits_hold() -> None:
    cfg = fb.FeedbackConfig(outbox=Path("."), low=0.25, high=0.5, min_gap_s=30, max_per_hour=3)
    p = fb.UncertainPicker(cfg)
    assert p.consider("a", [det(0.9), det(0.6)], 0.0) is None  # sure of everything
    assert p.consider("a", [], 0.0) is None
    why = p.consider("a", [det(0.9), det(0.31), det(0.45)], 0.0)
    assert why == {"kind": "uncertain", "cls": "forklift", "conf": 0.31, "band": [0.25, 0.5], "unsure": 2}
    assert p.consider("a", [det(0.3)], 10.0) is None  # within 30 s of the last pick
    assert p.consider("b", [det(0.3)], 10.0) is not None  # another camera has its own limits
    assert p.consider("a", [det(0.5)], 40.0) is None  # high end is exclusive
    assert p.consider("a", [det(0.25)], 40.0) is not None  # low end inclusive
    assert p.consider("a", [det(0.3)], 80.0) is not None
    assert p.consider("a", [det(0.3)], 120.0) is None  # 3 in this hour already
    assert p.consider("a", [det(0.3)], 3700.0) is not None  # the first pick is over an hour old


@pytest.mark.parametrize("kwargs, match", [
    ({"low": 0.5, "high": 0.5}, "band"), ({"low": -0.1}, "band"), ({"high": 1.2}, "band"),
    ({"max_per_hour": 0}, "positive"), ({"server": "ftp://x"}, "http"), ({"server": "http://x:8010"}, "TOKEN"),
])
def test_bad_feedback_settings_are_refused(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        fb.FeedbackConfig(outbox=Path("."), **kwargs)
    with pytest.raises(ValueError, match="0.25:0.5"):
        fb.parse_band("0.3")


def test_outbox_keeps_whole_frames_and_drops_the_oldest(tmp_path: Path) -> None:
    box = fb.Outbox(tmp_path / "out", max_frames=3)
    big = np.zeros((2160, 3840, 3), np.uint8)
    ids = [box.put(big if i == 0 else np.zeros((100, 120, 3), np.uint8), {"camera": "a", "n": i}) for i in range(5)]
    left = box.pending()
    assert [p.stem for p in left] == ids[2:] and box.dropped == 2
    assert not list((tmp_path / "out").glob("*.tmp"))
    assert all(p.with_suffix(".jpg").is_file() for p in left)
    first = cv2.imread(str(tmp_path / "out" / f"{ids[2]}.jpg"))
    assert first.shape == (100, 120, 3)
    box2 = fb.Outbox(tmp_path / "o2", 10)
    fid = box2.put(big, {})
    img = cv2.imread(str(tmp_path / "o2" / f"{fid}.jpg"))
    assert max(img.shape[:2]) == fb.MAX_SIDE  # 4K frames are sent at 1920


# --------------------------------------------------------------------------- server side


@pytest.fixture()
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.sqlite3")
    db.init(tmp_path / "test.sqlite3")
    devices._recent.clear()
    devices._requests.clear()
    pid = db.new_id("prj")
    db.execute("INSERT INTO projects(id, name, prompt, stage, spec_json, spec_version, created_at, updated_at) "
               "VALUES(?,?,?,?,?,?,?,?)", pid, "Dock", "", "deploy", db.dumps(SPEC), 1, db.now(), db.now())
    from cognitix.api import app
    from cognitix.device_api import app as gw_app
    return {"pid": pid, "ui": TestClient(app), "gw": TestClient(gw_app), "dir": tmp_path}


def _jpeg(w: int = 320, h: int = 240) -> str:
    img = np.full((h, w, 3), 90, np.uint8)
    cv2.rectangle(img, (40, 40), (120, 160), (0, 200, 255), -1)
    return base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()


def _frame(**over: object) -> dict:
    body = {"camera": "dock", "time": "2026-12-11T10:00:00.000+00:00", "package_version": "1.0.0",
            "reason": {"kind": "uncertain", "cls": "forklift", "conf": 0.31},
            "detections": [det(0.31), det(0.31, "ghost")], "image_b64": _jpeg()}
    body.update(over)
    return body


def _package_row(pid: str, version: str, path: Path) -> None:
    import hashlib

    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               db.new_id("run"), pid, "package",
               db.dumps({"version": version, "path": str(path), "package": {"sha256": sha,
                                                                         "size_bytes": path.stat().st_size}}),
               db.now())


def test_tokens_are_shown_once_stored_hashed_and_revocable(server: dict) -> None:
    ui, gw, pid = server["ui"], server["gw"], server["pid"]
    r = ui.post(f"/api/projects/{pid}/devices", json={"name": "Dock camera box"})
    assert r.status_code == 200
    token, dev = r.json()["token"], r.json()["device"]
    assert token.startswith("cgx_") and "token" not in json.dumps(ui.get(f"/api/projects/{pid}/devices").json())
    row = db.one("SELECT token_hash FROM devices WHERE id=?", dev["id"])
    assert token not in row["token_hash"] and len(row["token_hash"]) == 64
    assert ui.post(f"/api/projects/{pid}/devices", json={"name": "dock camera box"}).status_code == 400  # same name
    assert ui.post(f"/api/projects/{pid}/devices", json={"name": "<script>"}).status_code == 400
    auth = {"Authorization": f"Bearer {token}"}
    assert gw.get("/device/v1/package", headers=auth).json() == {"version": None}
    for bad in ({}, {"Authorization": "Bearer nope"}, {"Authorization": f"Bearer {token}x"}, {"Authorization": token}):
        assert gw.get("/device/v1/package", headers=bad).status_code == 401
    ui.delete(f"/api/projects/{pid}/devices/{dev['id']}")
    r = gw.get("/device/v1/package", headers=auth)
    assert r.status_code == 401 and "removed" in r.json()["detail"]
    assert gw.get("/api/projects").status_code == 404  # the gateway has nothing but device routes


def test_a_device_frame_waits_for_review_with_the_models_boxes(server: dict) -> None:
    ui, gw, pid = server["ui"], server["gw"], server["pid"]
    token = devices.add_device(pid, "box1")["token"]
    auth = {"Authorization": f"Bearer {token}"}
    r = gw.post("/device/v1/frames", json=_frame(), headers=auth)
    assert r.status_code == 200 and r.json()["boxes"] == 1  # "ghost" is not a class of the project
    fid = r.json()["frame_id"]
    frames = ui.get(f"/api/projects/{pid}/frames").json()["frames"]
    f = next(x for x in frames if x["id"] == fid)
    assert f["status"] == "proposed" and f["t"] == 0.0 and f["frame_no"] >= devices.DEVICE_FRAME_BASE
    assert f["origin"]["device"] == "box1" and f["origin"]["camera"] == "dock"
    assert f["origin"]["reason"] == {"cls": "forklift", "conf": 0.31}
    objs = db.all_rows("SELECT * FROM objects WHERE frame_id=?", fid)
    assert [(o["cls"], o["state"], o["source"], o["confidence"]) for o in objs] == [
        ("forklift", "proposed", "device", 0.31)]
    assert ui.get(f"/api/projects/{pid}/frames/{fid}/image").status_code == 200
    again = gw.post("/device/v1/frames", json=_frame(), headers=auth).json()  # a resend after a lost reply
    assert again == {"frame_id": fid, "duplicate": True}
    listed = ui.get(f"/api/projects/{pid}/devices").json()
    assert listed["frames_waiting"] == 1 and listed["devices"][0]["frames_received"] == 1
    empty = gw.post("/device/v1/frames", json=_frame(detections=[], image_b64=_jpeg(330)), headers=auth).json()
    assert db.one("SELECT status FROM frames WHERE id=?", empty["frame_id"])["status"] == "pending"


@pytest.mark.parametrize("over, status", [
    ({"image_b64": "not base64!"}, 422),
    ({"image_b64": base64.b64encode(b"\x89PNG....").decode()}, 422),
    ({"image_b64": base64.b64encode(b"\xff\xd8 broken").decode()}, 422),
    ({"camera": "../../etc"}, 422),
    ({"detections": [{"cls": "forklift", "conf": 0.3, "box": [0.5, 0.5, 0.2, 0.9]}]}, 422),
    ({"detections": [{"cls": "forklift", "conf": float("nan"), "box": [0.1, 0.1, 0.2, 0.2]}]}, 422),
    ({"detections": [det(0.3)] * 101}, 422),
    ({"reason": {"conf": 5}}, 422),
])
def test_bad_frames_are_refused(server: dict, over: dict, status: int) -> None:
    token = devices.add_device(server["pid"], "box1")["token"]
    r = server["gw"].post("/device/v1/frames", content=json.dumps(_frame(**over)).replace("NaN", "NaN"),
                          headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    assert r.status_code == status, r.text
    assert db.one("SELECT COUNT(*) n FROM frames")["n"] == 0


def test_oversized_and_too_many_frames(server: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    token = devices.add_device(server["pid"], "box1")["token"]
    auth = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    huge = json.dumps(_frame(image_b64="A" * (devices.MAX_FRAME_BYTES * 2)))
    assert server["gw"].post("/device/v1/frames", content=huge, headers=auth).status_code == 413
    monkeypatch.setattr(devices, "FRAMES_PER_HOUR", 2)
    codes = [server["gw"].post("/device/v1/frames", json=_frame(image_b64=_jpeg(300 + i)), headers=auth).status_code
             for i in range(3)]
    assert codes == [200, 200, 429]


def test_the_package_to_run_follows_the_newest_or_the_pinned_version(server: dict) -> None:
    ui, gw, pid, d = server["ui"], server["gw"], server["pid"], server["dir"]
    token = devices.add_device(pid, "box1")["token"]
    auth = {"Authorization": f"Bearer {token}"}
    for v in ("1.0.0", "2.0.0"):
        (d / f"p{v}.zip").write_bytes(v.encode())
        _package_row(pid, v, d / f"p{v}.zip")
    t = gw.get("/device/v1/package", headers=auth).json()
    assert t["version"] == "2.0.0" and not t["pinned"] and t["download"] == "/device/v1/package/2.0.0/download"
    assert gw.get(t["download"], headers=auth).content == b"2.0.0"
    assert ui.put(f"/api/projects/{pid}/devices/target", json={"version": "9.0.0"}).status_code == 400
    assert ui.put(f"/api/projects/{pid}/devices/target", json={"version": "1.0.0"}).json()["target"] == "1.0.0"
    t = gw.get("/device/v1/package", headers=auth).json()
    assert t["version"] == "1.0.0" and t["pinned"]
    for bad in ("../../x", "3.0.0", "1.0.0.zip"):
        assert gw.get(f"/device/v1/package/{bad}/download", headers=auth).status_code == 404
    other = db.new_id("prj")  # a package of another project is not this device's
    db.execute("INSERT INTO projects(id, name, prompt, stage, created_at, updated_at) VALUES(?,?,?,?,?,?)", other, "x",
               "", "describe", db.now(), db.now())
    (d / "other.zip").write_bytes(b"secret")
    _package_row(other, "7.0.0", d / "other.zip")
    assert gw.get("/device/v1/package/7.0.0/download", headers=auth).status_code == 404
    ui.put(f"/api/projects/{pid}/devices/target", json={"version": None})
    assert gw.get("/device/v1/package", headers=auth).json()["version"] == "2.0.0"


def test_status_reports_are_checked_and_changes_kept(server: dict) -> None:
    gw, pid = server["gw"], server["pid"]
    token = devices.add_device(pid, "box1")["token"]
    auth = {"Authorization": f"Bearer {token}"}
    assert gw.post("/device/v1/status", json={"state": "exploded"}, headers=auth).status_code == 422
    assert gw.post("/device/v1/status", json={"state": "running", "version": "../x"}, headers=auth).status_code == 422
    for body in ({"state": "running", "version": "1.0.0", "stats": {"samples": 10, "bad": "x"}},
                 {"state": "running", "version": "1.0.0", "stats": {"samples": 20}},
                 {"state": "rolled_back", "version": "1.0.0", "failed_version": "2.0.0", "reason": "exit 1"}):
        assert gw.post("/device/v1/status", json=body, headers=auth).status_code == 200
    dev = devices.list_devices(pid)["devices"][0]
    assert dev["state"] == "rolled_back" and dev["status"]["failed_version"] == "2.0.0"
    assert [h["state"] for h in dev["history"]] == ["running", "rolled_back"]  # the repeat is not a change
    assert dev["status"].get("stats") is None


# --------------------------------------------------------------------------- the agent, end to end


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _model(path: Path, conf: float) -> Path:
    """A constant detector: one forklift at the centre with this confidence."""
    from onnx import TensorProto, helper, numpy_helper
    import onnx

    const = np.zeros((1, 5, 4), np.float32)
    const[0, :4, 0] = (32, 32, 16, 16)
    const[0, 4, 0] = conf
    graph = helper.make_graph(
        [helper.make_node("ReduceSum", ["images"], ["s"], keepdims=0),
         helper.make_node("Mul", ["s", "zero"], ["z"]), helper.make_node("Add", ["z", "const"], ["output0"])],
        "c", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 4])],
        [numpy_helper.from_array(np.zeros((), np.float32), "zero"), numpy_helper.from_array(const, "const")])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, str(path))
    return path


def _build(d: Path, pid: str, version: str, *, crash_after_check: bool = False) -> None:
    res = build_package(d / f"pkg-{version}.zip", version=version, onnx_path=_model(d / f"m{version}.onnx", 0.4),
                        classes=["forklift"], imgsz=64, zone=ZONE, rule=RULE, dataset_version="1", train_meta={})
    path = Path(res["path"])
    if crash_after_check:  # passes the self-check, then dies on the cameras: what a bad release looks like
        with zipfile.ZipFile(path) as zf:
            files = {n: zf.read(n) for n in zf.namelist()}
        run = files["run.py"].decode()
        files["run.py"] = run.replace("    if args.self_check:\n        return self_check()",
                                      "    if args.self_check:\n        return self_check()\n"
                                      "    if args.stream:\n        print('boom', file=sys.stderr)\n        return 3").encode()
        assert files["run.py"] != run.encode()
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for n, b in files.items():
                zf.writestr(n, b)
    _package_row(pid, version, path)


def _wait(cond, timeout: float, what: str):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        got = cond()
        if got:
            return got
        time.sleep(0.5)
    raise AssertionError(f"timed out waiting for {what}")


def test_agent_updates_rolls_back_a_bad_version_and_follows_a_pin(server: dict) -> None:
    import uvicorn

    from cognitix.device_api import app as gw_app

    pid, d = server["pid"], server["dir"]
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    _wait(lambda: srv.started, 15, "the gateway")
    token = devices.add_device(pid, "box1")["token"]
    video = write_video(d / "cam.mp4", frames=30, size=(320, 240))
    _build(d, pid, "1.0.0")
    root = d / "device"
    env = {**os.environ, fb.TOKEN_ENV: token}
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    log = (d / "agent.log").open("w")
    agent = subprocess.Popen(
        [sys.executable, str(ML / "device.py"), "--root", str(root), "--server", f"http://127.0.0.1:{port}",
         "--check-every", "2", "--health-window", "12", "--", "--stream", f"dock={video}", "--loop",
         "--max-fps", "10", "--stats-every", "1", "--feedback-every", "0.5"],
        env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)

    def dev() -> dict:
        return devices.list_devices(pid)["devices"][0]

    try:
        _wait(lambda: dev()["state"] == "running" and dev()["version"] == "1.0.0", 90, "1.0.0 running")
        _wait(lambda: dev()["frames_received"] >= 2, 60, "uncertain frames from the camera")
        f = db.one("SELECT origin_json, status FROM frames WHERE project_id=? AND origin_json IS NOT NULL", pid)
        assert json.loads(f["origin_json"])["package_version"] == "1.0.0" and f["status"] == "proposed"

        _build(d, pid, "2.0.0", crash_after_check=True)  # a bad release
        _wait(lambda: dev()["state"] == "rolled_back", 120, "the roll back from 2.0.0")
        st = dev()
        assert st["version"] == "1.0.0" and st["status"]["failed_version"] == "2.0.0"
        assert "exited with code 3" in st["status"]["reason"]
        state = json.loads((root / "state.json").read_text())
        assert state["current"] == "1.0.0" and "2.0.0" in state["failed"]
        time.sleep(5)  # later reports keep saying it rolled back, and why
        assert dev()["state"] == "rolled_back" and dev()["status"]["failed_version"] == "2.0.0"

        _build(d, pid, "3.0.0")  # a good release after the bad one
        _wait(lambda: dev()["state"] == "running" and dev()["version"] == "3.0.0", 120, "3.0.0 running")

        devices.set_target(pid, "1.0.0")  # roll back by hand
        _wait(lambda: dev()["state"] == "running" and dev()["version"] == "1.0.0", 120, "the pin to 1.0.0")
        hist = [(h["state"], h["version"]) for h in dev()["history"]]
        assert ("rolled_back", "1.0.0") in hist and ("running", "3.0.0") in hist
    finally:
        if agent.poll() is None:
            agent.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGTERM)
            try:
                agent.wait(60)
            except subprocess.TimeoutExpired:
                agent.kill()
        log.close()
        srv.should_exit = True
        th.join(10)
    assert dev()["state"] == "stopped", (d / "agent.log").read_text()[-3000:]
    assert sorted(p.name for p in (root / "versions").iterdir()) == ["1.0.0", "3.0.0"]  # the bad one is gone


def test_device_frames_go_to_training_and_leave_validation_as_it_was() -> None:
    from cognitix.export import split_by_time, split_project_and_device_frames

    own = [{"id": f"v{i}", "t": float(i)} for i in range(20)]
    dev = [{"id": f"d{i}", "t": 0.0, "origin_json": "{}"} for i in range(30)]
    cuts = [8.0, 15.0]
    before = split_by_time(own, cuts=cuts)
    after = split_project_and_device_frames(own + dev, cuts)
    assert {k: v for k, v in after.items() if k.startswith("v")} == before  # same validation block
    assert all(after[f"d{i}"] == "train" for i in range(30))
    assert split_by_time(own + dev, cuts=cuts) != after  # what it was before the fix: the cut moved

"""QA round 2 for drift monitoring and the model registry: the fixes of round 1 checked by test, plus edge cases."""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import cognitix.ml.stream as stream_mod
from cognitix import config, db, devices, ml_service
from cognitix.ml import device as agent_mod
from cognitix.ml.package import build_package
from cognitix.ml.stream import Package, SourceSpec, parse_source, run_streams
from test_devices import SPEC, _model
from test_ml_runtime import RULE, ZONE, write_video
from test_stream import _package as _stream_package


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.sqlite3")
    db.init(tmp_path / "t.sqlite3")
    devices._recent.clear()
    devices._requests.clear()
    pid = db.new_id("prj")
    db.execute("INSERT INTO projects(id, name, prompt, stage, spec_json, spec_version, created_at, updated_at) "
               "VALUES(?,?,?,?,?,?,?,?)", pid, "Dock", "", "deploy", db.dumps(SPEC), 1, db.now(), db.now())
    from cognitix.api import app
    from cognitix.device_api import app as gw_app

    return {"pid": pid, "ui": TestClient(app), "gw": TestClient(gw_app, raise_server_exceptions=False),
            "dir": tmp_path}


def _versions(env: dict, *versions: str) -> None:
    for v in versions:
        db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
                   db.new_id("run"), env["pid"], "package", db.dumps({"version": v}), db.now())


def _stats(run: str, version: str, samples: int, detected: int, unsure: int, **extra: object) -> dict:
    return {"samples": samples, "detected": detected, "unsure": unsure, "run_id": run, "run_version": version,
            "uptime_s": 3600, "cameras": 1, **extra}


def _post(env: dict, token: str, body: dict) -> int:
    r = env["gw"].post("/device/v1/status", json=body, headers={"Authorization": f"Bearer {token}"})
    return r.status_code


def _report(env: dict, token: str, run: str, version: str, samples: int, detected: int, unsure: int,
            state: str = "running", stats_extra: dict | None = None, **extra: object) -> int:
    return _post(env, token, {"state": state, "version": version, **extra,
                              "stats": _stats(run, version, samples, detected, unsure, **(stats_extra or {}))})


def _total(pid: str, version: str) -> int:
    return devices.drift_totals(pid).get(version, {}).get("samples", 0)


# ---------------------------------------------------------------- 1, 2, 4: baselines per run


def test_1_a_report_without_stats_or_with_another_run_keeps_each_baseline(env: dict) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    assert _report(env, tok, "aaaaaaaa", "1.0.0", 100, 50, 5) == 200
    assert _post(env, tok, {"state": "running", "version": "1.0.0"}) == 200  # no stats at all
    assert _post(env, tok, {"state": "starting", "version": "1.0.0", "stats": {}}) == 200
    assert _report(env, tok, "bbbbbbbb", "1.0.0", 7, 3, 1) == 200
    assert _report(env, tok, "aaaaaaaa", "1.0.0", 130, 60, 6) == 200
    assert _total(env["pid"], "1.0.0") == 137


def test_2_a_lower_counter_in_the_same_run_adds_nothing_and_keeps_the_higher_baseline(env: dict) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    for n in (100, 50, 120, 119, 120):
        _report(env, tok, "aaaaaaaa", "1.0.0", n, n // 2, n // 10)
    assert _total(env["pid"], "1.0.0") == 120
    run = db.one("SELECT samples FROM device_runs WHERE run_id='aaaaaaaa'")
    assert run["samples"] == 120


# ---------------------------------------------------------------- 3: reports in flight, real threads


def test_3_many_reports_in_flight_on_threads_count_each_frame_once(env: dict) -> None:
    _versions(env, "1.0.0")
    devices.add_device(env["pid"], "box")
    row = db.one("SELECT * FROM devices WHERE project_id=?", env["pid"])  # the same stale row for every request
    counts = list(range(1, 301)) * 2
    random.Random(7).shuffle(counts)

    def send(n: int) -> None:
        body = {"state": "running", "version": "1.0.0",
                "stats": _stats("cccccccc", "1.0.0", n, n, n // 3)}
        devices.record_status(row, body)

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(send, counts))
    t = devices.drift_totals(env["pid"])["1.0.0"]
    assert t == {"samples": 300, "unsure": 100}


def test_3b_concurrent_reports_through_the_gateway(env: dict) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    counts = list(range(10, 210, 10))
    random.Random(3).shuffle(counts)
    with ThreadPoolExecutor(8) as ex:
        codes = list(ex.map(lambda n: _report(env, tok, "dddddddd", "1.0.0", n, n, 0), counts))
    assert set(codes) == {200}
    assert _total(env["pid"], "1.0.0") == 200


# ---------------------------------------------------------------- 5: untrusted counters


def test_5_a_long_running_real_run_is_believed(env: dict) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    uptime = 45 * 86400  # 45 days, 4 cameras at 25 FPS
    samples = uptime * 4 * 25
    assert _report(env, tok, "aaaaaaaa", "1.0.0", samples, samples // 2, samples // 20,
                   stats_extra={"uptime_s": uptime, "cameras": 4}) == 200
    assert _total(env["pid"], "1.0.0") == samples


def test_5_unknown_version_and_run_limit_per_day(env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    assert _report(env, tok, "aaaaaaaa", "9.9.9", 10, 5, 1) == 200
    assert devices.drift_totals(env["pid"]) == {}
    for i in range(devices.NEW_RUNS_PER_DAY + 5):
        assert _report(env, tok, f"{i:08x}", "1.0.0", 10, 5, 1) == 200
    assert _total(env["pid"], "1.0.0") == 10 * devices.NEW_RUNS_PER_DAY
    real_now = db.now()
    monkeypatch.setattr(db, "now", lambda: real_now + 86400 + 60)  # a day later: new runs count again
    devices._requests.clear()
    assert _report(env, tok, "ffffffff", "1.0.0", 10, 5, 1) == 200
    assert _total(env["pid"], "1.0.0") == 10 * devices.NEW_RUNS_PER_DAY + 10


def test_5_status_rate_limit_is_separate_from_frames(env: dict) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    did = db.one("SELECT id FROM devices WHERE project_id=?", env["pid"])["id"]
    codes = [_post(env, tok, {"state": "running", "version": "1.0.0"}) for _ in range(devices.STATUS_PER_HOUR)]
    assert set(codes) == {200}
    assert _post(env, tok, {"state": "running", "version": "1.0.0"}) == 429
    devices.count_request(did)  # frames are counted on their own
    # an hour later the agent is let back in
    t0 = time.monotonic() + 3601
    devices.count_request(did, now=t0, kind="status")


def test_5_status_limit_for_the_agent_default_cadence() -> None:
    """The agent reports at every check (--check-every, default 300 s), plus starts, failures and restarts."""
    per_hour_at_default = 3600 / 300
    assert per_hour_at_default * 4 < devices.STATUS_PER_HOUR
    # below 15 s the agent warns: 10 s gives 360 reports an hour and some are refused (counts come with the next)
    assert 3600 / 10 > devices.STATUS_PER_HOUR


# ---------------------------------------------------------------- 6: the band


@pytest.fixture(scope="module")
def runpy_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("runpy")
    res = build_package(d / "p.zip", version="1.0.0", onnx_path=_model(d / "m.onnx", 0.4), classes=["forklift"],
                        imgsz=64, zone=ZONE, rule=RULE, dataset_version="1", train_meta={})
    with zipfile.ZipFile(res["path"]) as zf:
        zf.extractall(d / "pkg")
    write_video(d / "in.mp4", frames=6)
    return d


@pytest.mark.parametrize("text, ok", [("0.3:0.6", True), ("0.6:0.3", False), ("abc", False), ("0.3", False),
                                      ("0.1:0.2:0.3", False), ("nan:0.5", False), ("0.2:inf", False),
                                      ("-0.1:0.5", False), ("0.5:0.5", False)])
def test_6_run_py_uncertain_band_without_outbox(runpy_dir: Path, text: str, ok: bool) -> None:
    import subprocess

    stats = runpy_dir / f"stats-{abs(hash(text))}.jsonl"
    p = subprocess.run([sys.executable, str(runpy_dir / "pkg" / "run.py"), "--stream", f"dock={runpy_dir / 'in.mp4'}",
                        "--uncertain", text, "--stats", str(stats), "--duration", "20"],
                       capture_output=True, text=True, timeout=120, cwd=runpy_dir / "pkg")
    if ok:
        assert p.returncode == 0, p.stderr
        last = json.loads(stats.read_text(encoding="utf-8").strip().splitlines()[-1])
        assert last["band"] == [0.3, 0.6] and last["cameras"][0]["unsure"] == last["cameras"][0]["samples"] > 0
    else:
        assert p.returncode == 2 and "Traceback" not in p.stderr and "error:" in p.stderr, (p.returncode, p.stderr)


@pytest.mark.parametrize("band, unsure", [((0.3, 0.5), True), ((0.45, 0.6), False)])
def test_6_the_band_counts_without_outbox_and_is_in_every_stats_line(tmp_path: Path, band: tuple, unsure: bool) -> None:
    res = build_package(tmp_path / "p.zip", version="1.0.0", onnx_path=_model(tmp_path / "m.onnx", 0.4),
                        classes=["forklift"], imgsz=64, zone=ZONE, rule=RULE, dataset_version="1", train_meta={})
    with zipfile.ZipFile(res["path"]) as zf:
        zf.extractall(tmp_path / "pkg")
    video = write_video(tmp_path / "in.mp4", frames=12)
    lines: list[dict] = []
    out = run_streams(tmp_path / "pkg", [parse_source(f"dock={video}", 0)], duration_s=30, unsure_band=band,
                      on_stats=lines.append, stats_every_s=600)
    cam = out["cameras"][0]
    assert cam["detected"] == cam["samples"] > 0
    assert cam["unsure"] == (cam["samples"] if unsure else 0)
    # 10: the last stats line is written at stop with the final numbers, even though stats_every_s never came
    assert lines and lines[-1]["cameras"][0]["samples"] == cam["samples"]
    assert lines[-1]["cameras"][0]["unsure"] == cam["unsure"] and lines[-1]["band"] == list(band)


def test_10_a_failing_stats_writer_at_stop_does_not_lose_the_result(tmp_path: Path) -> None:
    pkg = _stream_package(tmp_path)
    video = write_video(tmp_path / "in.mp4", frames=8, size=(64, 64))

    def boom(_: dict) -> None:
        raise OSError("disk full")

    out = run_streams(pkg, [SourceSpec("dock", str(video))], duration_s=30, on_stats=boom, stats_every_s=600)
    assert out["cameras"][0]["samples"] > 0


# ---------------------------------------------------------------- 7, 8: the registry


def _pkg(env: dict, version: str, keep_file: bool = True) -> None:
    d = env["dir"]
    res = build_package(d / f"pkg-{version}.zip", version=version, onnx_path=_model(d / f"m{version}.onnx", 0.4),
                        classes=["forklift"], imgsz=64, zone=ZONE, rule=RULE, dataset_version="1", train_meta={})
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)", db.new_id("run"),
               env["pid"], "package", db.dumps({"version": version, "path": res["path"], "package": res}), db.now())
    if not keep_file:
        Path(res["path"]).unlink()
    time.sleep(0.01)


def test_7_a_pinned_version_whose_file_is_gone_points_at_the_newest(env: dict) -> None:
    _pkg(env, "1.0.0")
    _pkg(env, "2.0.0", keep_file=False)
    _pkg(env, "3.0.0")
    db.execute("UPDATE projects SET device_target='2.0.0' WHERE id=?", env["pid"])
    assert ml_service.registry(env["pid"])["target"] == "3.0.0"
    db.execute("UPDATE projects SET device_target='1.0.0' WHERE id=?", env["pid"])
    assert ml_service.registry(env["pid"])["target"] == "1.0.0"


def test_8_a_version_that_failed_once_and_then_ran_fine_is_not_failed_after_the_next_update(env: dict) -> None:
    _pkg(env, "1.0.0")
    _pkg(env, "2.0.0")
    _pkg(env, "3.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    _report(env, tok, "aaaaaaaa", "1.0.0", 10, 5, 1)
    _post(env, tok, {"state": "rolled_back", "version": "1.0.0", "failed_version": "2.0.0",
                     "reason": f"{agent_mod.NO_FRAMES} was processed in 120 s"})  # e.g. the camera was off
    _report(env, tok, "bbbbbbbb", "2.0.0", 10, 5, 1, previous_version="1.0.0")  # next try: it works
    v2 = next(v for v in ml_service.registry(env["pid"])["versions"] if v["version"] == "2.0.0")
    assert v2["failed_on"] == []
    _report(env, tok, "cccccccc", "3.0.0", 10, 5, 1, previous_version="2.0.0")  # moves on to 3.0.0
    v2 = next(v for v in ml_service.registry(env["pid"])["versions"] if v["version"] == "2.0.0")
    assert v2["failed_on"] == [], "2.0.0 ran fine on box after its failure, yet is listed as failed again"


def test_8_a_hard_failure_stays_listed(env: dict) -> None:
    _pkg(env, "1.0.0")
    _pkg(env, "2.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    _post(env, tok, {"state": "rolled_back", "version": "1.0.0", "failed_version": "2.0.0",
                     "reason": "run.py exited with code 3"})
    _post(env, tok, {"state": "running", "version": "1.0.0"})
    v2 = next(v for v in ml_service.registry(env["pid"])["versions"] if v["version"] == "2.0.0")
    assert v2["failed_on"] == ["box"]


# ---------------------------------------------------------------- 11: the day of the counts


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def test_11_counts_go_to_the_day_of_the_stats_line_if_recent(env: dict) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    now = datetime.now(timezone.utc)
    yesterday = now - timedelta(days=1)
    _report(env, tok, "aaaaaaaa", "1.0.0", 10, 5, 1, stats_extra={"at": _iso(yesterday)})
    _report(env, tok, "bbbbbbbb", "1.0.0", 20, 5, 1, stats_extra={"at": _iso(now - timedelta(days=5))})
    _report(env, tok, "cccccccc", "1.0.0", 30, 5, 1, stats_extra={"at": _iso(now + timedelta(hours=3))})
    _report(env, tok, "dddddddd", "1.0.0", 40, 5, 1, stats_extra={"at": "not a time"})
    days = {p["day"]: p["samples"] for p in devices.drift(env["pid"], 7)["points"]}
    y = time.strftime("%Y-%m-%d", time.localtime(yesterday.timestamp()))
    assert days == {y: 10, time.strftime("%Y-%m-%d"): 90}


@pytest.mark.parametrize("at", ["0001-01-01T00:00:00", "1960-01-01", "2026-13-45T00:00:00"])
def test_11_an_odd_time_in_stats_is_ignored_without_a_server_error(env: dict, at: str) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    code = _report(env, tok, "aaaaaaaa", "1.0.0", 10, 5, 1, stats_extra={"at": at})
    assert code == 200, f"status report with stats.at={at!r} answered {code}"
    assert db.one("SELECT last_seen FROM devices WHERE project_id=?", env["pid"])["last_seen"] is not None


# ---------------------------------------------------------------- pruning


def test_pruning_keeps_the_newest_runs_of_a_device(env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    monkeypatch.setattr(devices, "RUNS_KEPT", 2)
    real_now = db.now()
    for i, run in enumerate(("aaaaaaaa", "bbbbbbbb", "cccccccc")):
        monkeypatch.setattr(db, "now", lambda i=i: real_now + i)
        _report(env, tok, run, "1.0.0", 10, 5, 1)
    assert {r["run_id"] for r in db.all_rows("SELECT run_id FROM device_runs")} == {"bbbbbbbb", "cccccccc"}


def test_a_run_back_after_30_days_offline_is_not_counted_twice(env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """A device that lost its link for a month comes back with the same run.py still running."""
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    _report(env, tok, "aaaaaaaa", "1.0.0", 1000, 500, 50)
    real_now = db.now()
    monkeypatch.setattr(db, "now", lambda: real_now + 31 * 86400)
    _report(env, tok, "bbbbbbbb", "1.0.0", 10, 5, 1)  # another run prunes aaaaaaaa
    _report(env, tok, "aaaaaaaa", "1.0.0", 1100, 550, 55, stats_extra={"uptime_s": 32 * 86400})
    assert _total(env["pid"], "1.0.0") == 1110, "the old run's 1000 frames were counted twice"


# ---------------------------------------------------------------- the camera worker and `ended`


def test_a_camera_not_started_is_not_ended(tmp_path: Path) -> None:
    pkg = stream_mod.load_package(_stream_package(tmp_path))
    video = write_video(tmp_path / "in.mp4", frames=4, size=(64, 64))
    cam = stream_mod._Camera(SourceSpec("dock", str(video)), pkg, max_fps=None, loop=False, emit=lambda e: None,
                             started=time.monotonic(), source_options={})
    assert not cam.ended


def test_a_file_that_ends_normally_ends_the_run_without_an_error(tmp_path: Path) -> None:
    pkg = _stream_package(tmp_path)
    video = write_video(tmp_path / "in.mp4", frames=20, size=(64, 64))
    t0 = time.monotonic()
    out = run_streams(pkg, [SourceSpec("dock", str(video))], stats_every_s=600)
    assert time.monotonic() - t0 < 30
    cam = out["cameras"][0]
    assert cam["samples"] > 0 and cam["errors"] == 0 and not cam["last_error"]


class _BrokenAfter:
    """Works for a few frames, then its detections cannot be read (dies outside the model call)."""

    def __init__(self) -> None:
        self.n = 0

    def update(self, frame: np.ndarray, n: int, t: float) -> list[dict]:
        self.n += 1
        return []

    @property
    def last_detections(self) -> list[dict]:
        if self.n > 3:
            raise RuntimeError("boom")
        return [{"cls": "forklift", "conf": 0.4}]


def test_one_dead_camera_and_one_live_file_camera_both_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Package("detection", ["forklift"], None, _BrokenAfter, [[0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]])
    monkeypatch.setattr(stream_mod, "load_package", lambda _: fake)
    pkg = _stream_package(tmp_path)
    a = write_video(tmp_path / "a.mp4", frames=60, size=(64, 64))
    t0 = time.monotonic()
    out = run_streams(pkg, [SourceSpec("a", str(a)), SourceSpec("b", str(a))], max_fps=50, stats_every_s=600)
    assert time.monotonic() - t0 < 30
    for cam in out["cameras"]:
        assert cam["errors"] == 1 and "camera stopped: RuntimeError: boom" in cam["last_error"]
        assert cam["detected"] == 3 and cam["unsure"] == 3  # counted before it died


# ---------------------------------------------------------------- 10: the agent reports before restart / rollback


STATS_RUN = """import json, sys, time
p = sys.argv[sys.argv.index('--stats') + 1]
with open(p, 'a') as f:
    f.write(json.dumps({"time": "2026-12-11T10:00:00+00:00", "uptime_s": 5, "band": [0.25, 0.5],
                        "cameras": [{"samples": %d, "detected": 10, "unsure": 3}]}) + "\\n")
time.sleep(1)
sys.exit(3)
"""


class _Gw:
    def __init__(self, version: str) -> None:
        self.version = version
        self.statuses: list[dict] = []

    def target(self) -> dict:
        return {"version": self.version, "sha256": "0" * 64, "pinned": False}

    def status(self, body: dict) -> dict:
        self.statuses.append(json.loads(json.dumps(body)))
        return {"ok": True}


def _fake(root: Path, version: str, code: str) -> None:
    d = root / "versions" / version
    d.mkdir(parents=True)
    (d / "run.py").write_text(code, encoding="utf-8")
    (d / ".checked").write_text("ok", encoding="utf-8")


def _agent_args(root: Path) -> argparse.Namespace:
    return argparse.Namespace(root=str(root), server="http://127.0.0.1:1", check_every=60.0, health_window=4.0,
                              check_timeout=30.0)


def test_10_the_agent_reports_a_crashed_runs_last_counters_before_restarting(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    _fake(root, "1.0.0", STATS_RUN % 42)
    (root / "state.json").write_text(json.dumps({"current": "1.0.0"}))
    gw = _Gw("1.0.0")
    agent = agent_mod.Agent(_agent_args(root), ["--stream", "dock=x"], gw)  # type: ignore[arg-type]
    th = threading.Thread(target=agent.run, daemon=True)
    th.start()
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline and agent.restarts < 1:
        time.sleep(0.2)
    time.sleep(0.5)
    agent.stop.set()
    th.join(40)
    assert agent.restarts >= 1
    with_counts = [s for s in gw.statuses if (s.get("stats") or {}).get("samples") == 42]
    run_ids = {s["stats"]["run_id"] for s in with_counts}
    assert len(run_ids) >= 2, f"the first run's last counters were not reported: {gw.statuses}"
    assert all(s["stats"]["run_version"] == "1.0.0" and s["stats"]["band"] == [0.25, 0.5] for s in with_counts)


def test_10_a_rollback_reports_the_failed_runs_counters_for_its_own_version(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    _fake(root, "1.0.0", "import time\nwhile True: time.sleep(1)\n")
    _fake(root, "2.0.0", STATS_RUN % 77)
    (root / "state.json").write_text(json.dumps({"current": "2.0.0", "previous": "1.0.0", "trial": True,
                                                 "failed": {}}))
    gw = _Gw("1.0.0")
    agent = agent_mod.Agent(_agent_args(root), ["--stream", "dock=x"], gw)  # type: ignore[arg-type]
    th = threading.Thread(target=agent.run, daemon=True)
    th.start()
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline and not any(s["state"] == "rolled_back" for s in gw.statuses):
        time.sleep(0.2)
    agent.stop.set()
    th.join(40)
    rb = next(s for s in gw.statuses if s["state"] == "rolled_back")
    assert rb["failed_version"] == "2.0.0"
    assert rb["stats"]["run_version"] == "2.0.0" and rb["stats"]["samples"] == 77

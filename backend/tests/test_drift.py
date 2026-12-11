"""Drift monitoring and the model registry: devices count frames the model was unsure of, Cognitix adds them up per day
and model version, and lists every package version with where it runs and where it failed."""

from __future__ import annotations

import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cognitix import config, db, devices, ml_service
from cognitix.ml.package import build_package
from cognitix.ml.stream import parse_source, run_streams
from test_devices import SPEC, _model
from test_ml_runtime import RULE, ZONE, write_video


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

    return {"pid": pid, "ui": TestClient(app), "gw": TestClient(gw_app), "dir": tmp_path}


def _report(env: dict, token: str, run: str, version: str, samples: int, detected: int, unsure: int,
            state: str = "running", **extra: object) -> None:
    body = {"state": state, "version": version, **extra,
            "stats": {"samples": samples, "detected": detected, "unsure": unsure, "run_id": run,
                      "run_version": version, "uptime_s": 3600, "cameras": 1}}
    _post(env, token, body)


def _post(env: dict, token: str, body: dict) -> None:
    r = env["gw"].post("/device/v1/status", json=body, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200, r.text


def _versions(env: dict, *versions: str) -> None:
    """Package rows (no files): the versions a device's counts may belong to."""
    for v in versions:
        db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
                   db.new_id("run"), env["pid"], "package", db.dumps({"version": v}), db.now())


def _totals(env: dict, version: str) -> dict:
    return env["ui"].get(f"/api/projects/{env['pid']}/drift").json()["totals"].get(version, {})


def test_running_totals_become_daily_counts_per_version(env: dict) -> None:
    _versions(env, "1.0.0", "2.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    _report(env, tok, "aaaaaaaa", "1.0.0", 100, 60, 10)
    _report(env, tok, "aaaaaaaa", "1.0.0", 250, 150, 25)  # +150 / +90 / +15
    _report(env, tok, "aaaaaaaa", "1.0.0", 250, 150, 25)  # nothing new
    _report(env, tok, "bbbbbbbb", "2.0.0", 80, 50, 4)  # a new run.py: counts from zero
    _report(env, tok, "cccccccc", "2.0.0", 20, 10, 1)  # restarted again
    d = env["ui"].get(f"/api/projects/{env['pid']}/drift?days=7").json()
    by = {p["version"]: p for p in d["points"]}
    assert (by["1.0.0"]["samples"], by["1.0.0"]["detected"], by["1.0.0"]["unsure"]) == (250, 150, 25)
    assert (by["2.0.0"]["samples"], by["2.0.0"]["unsure"]) == (100, 5)
    assert by["1.0.0"]["share"] == pytest.approx(0.1) and by["2.0.0"]["share"] == pytest.approx(0.05)
    assert by["1.0.0"]["day"] == time.strftime("%Y-%m-%d") and d["totals"]["2.0.0"] == {"samples": 100, "unsure": 5}


def test_stale_repeated_and_empty_reports_add_nothing(env: dict) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    _report(env, tok, "aaaaaaaa", "1.0.0", 100, 60, 10)
    _post(env, tok, {"state": "running", "version": "1.0.0", "stats": {}})  # an unreadable stats line
    _report(env, tok, "aaaaaaaa", "1.0.0", 200, 100, 20)
    _report(env, tok, "aaaaaaaa", "1.0.0", 150, 75, 15)  # delivered late
    _report(env, tok, "aaaaaaaa", "1.0.0", 200, 100, 20)  # repeated
    _report(env, tok, "aaaaaaaa", "1.0.0", 210, 999, 999)  # more unsure than frames: clamped
    t = env["ui"].get(f"/api/projects/{env['pid']}/drift").json()["points"][0]
    assert t["samples"] == 210 and t["unsure"] <= t["detected"] <= 210
    # an older agent (no run id) and junk values add nothing and are not stored
    env["gw"].post("/device/v1/status", json={"state": "running", "version": "1.0.0", "stats": {"samples": 10**15}},
                   headers={"Authorization": f"Bearer {tok}"})
    for bad in ({"samples": -5, "run_id": "dddddddd", "run_version": "1.0.0"},
                {"samples": True, "run_id": "dddddddd", "run_version": "1.0.0"},
                {"samples": 5, "run_id": "../x", "run_version": "1.0.0"},
                {"samples": 5, "run_id": "dddddddd", "run_version": "../1"}):
        env["gw"].post("/device/v1/status", json={"state": "running", "version": "1.0.0", "stats": bad},
                       headers={"Authorization": f"Bearer {tok}"})
    assert env["ui"].get(f"/api/projects/{env['pid']}/drift").json()["totals"]["1.0.0"]["samples"] == 210


def test_two_agents_on_one_token_and_two_reports_in_flight_count_once(env: dict) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    for n in (100, 200, 300):  # two boxes given the same token: each run counts on its own
        _report(env, tok, "aaaaaaaa", "1.0.0", n, n // 2, n // 10)
        _report(env, tok, "bbbbbbbb", "1.0.0", n, n // 2, n // 10)
    assert _totals(env, "1.0.0")["samples"] == 600
    row = db.one("SELECT * FROM devices WHERE project_id=?", env["pid"])  # read before either report was stored

    def body(n: int) -> dict:
        return {"state": "running", "version": "1.0.0", "stats": {"samples": n, "detected": n, "unsure": 0,
                                                                  "run_id": "cccccccc", "run_version": "1.0.0",
                                                                  "uptime_s": 60}}

    devices.record_status(row, body(100))
    devices.record_status(row, body(150))
    assert _totals(env, "1.0.0")["samples"] == 750


def test_counts_for_unknown_versions_implausible_totals_and_other_tasks_are_dropped(env: dict) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    big = {"samples": 10**12, "detected": 10**12, "unsure": 10**12}
    _post(env, tok, {"state": "running", "version": "1.0.0",
                     "stats": {**big, "run_id": "abcdef12", "run_version": "999999.0.0", "uptime_s": 10**9}})
    for i in range(5):  # more frames than the run's uptime allows
        _post(env, tok, {"state": "running", "version": "1.0.0",
                         "stats": {**big, "uptime_s": 1, "run_id": f"{i:08x}", "run_version": "1.0.0"}})
    assert devices.drift(env["pid"])["points"] == []
    db.execute("UPDATE projects SET spec_json=? WHERE id=?", db.dumps({**SPEC, "task": "classification"}), env["pid"])
    _report(env, tok, "dddddddd", "1.0.0", 5000, 0, 0)  # a classification run.py has no detections
    assert devices.drift(env["pid"])["points"] == []


def test_the_band_each_device_counts_with_is_kept_and_shown(env: dict) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    _report(env, tok, "aaaaaaaa", "1.0.0", 100, 50, 10)
    assert devices.drift(env["pid"])["bands"] == ["0.25:0.5"]  # an agent that sends no band counts with the default
    _post(env, tok, {"state": "running", "version": "1.0.0",
                     "stats": {"samples": 10, "detected": 10, "unsure": 5, "run_id": "bbbbbbbb",
                               "run_version": "1.0.0", "band": [0.3, 0.6], "uptime_s": 60}})
    assert devices.drift(env["pid"])["bands"] == ["0.25:0.5", "0.3:0.6"]
    _post(env, tok, {"state": "running", "version": "1.0.0",
                     "stats": {"samples": 10, "detected": 10, "unsure": 5, "run_id": "cccccccc",
                               "run_version": "1.0.0", "band": [0.9, 0.1], "uptime_s": 60}})  # bad band: default
    assert _totals(env, "1.0.0")["samples"] == 120


def test_a_version_switch_counts_each_run_for_its_own_version(env: dict) -> None:
    """The agent's real sequence: the old run's report, 'updating' with the old runner, then the new run."""
    _versions(env, "1.0.0", "2.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    _report(env, tok, "aaaaaaaa", "1.0.0", 100, 50, 10)
    _post(env, tok, {"state": "updating", "version": "2.0.0", "previous_version": "1.0.0",
                     "stats": {"samples": 120, "detected": 60, "unsure": 12, "run_id": "aaaaaaaa",
                               "run_version": "1.0.0", "uptime_s": 3600}})
    _report(env, tok, "bbbbbbbb", "2.0.0", 30, 10, 1)
    _report(env, tok, "bbbbbbbb", "2.0.0", 60, 20, 2)
    assert _totals(env, "1.0.0") == {"samples": 120, "unsure": 12}
    assert _totals(env, "2.0.0") == {"samples": 60, "unsure": 2}


def test_strange_values_are_refused_without_a_server_error(env: dict) -> None:
    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    raw = ('{"state": "running", "version": "1.0.0", "stats": {"samples": 10.9, "detected": "5", "unsure": NaN, '
           '"run_id": "aaaaaaaa", "run_version": "1.0.0", "uptime_s": 60}}')
    r = env["gw"].post("/device/v1/status", content=raw,
                       headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"})
    assert r.status_code in (200, 400, 422), r.text
    assert _totals(env, "1.0.0") in ({}, {"samples": 10, "unsure": 0})
    assert env["ui"].get("/api/projects/prj_nope/registry").status_code == 404
    assert env["ui"].get("/api/projects/prj_nope/drift").status_code == 404
    assert env["ui"].get(f"/api/projects/{env['pid']}/drift?days=366").status_code == 422


def test_drift_is_kept_per_project_and_goes_with_it(env: dict) -> None:
    from cognitix import service

    _versions(env, "1.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    _report(env, tok, "aaaaaaaa", "1.0.0", 100, 60, 10)
    other = db.new_id("prj")
    db.execute("INSERT INTO projects(id, name, prompt, stage, spec_json, spec_version, created_at, updated_at) "
               "VALUES(?,?,?,?,?,?,?,?)", other, "B", "", "deploy", db.dumps(SPEC), 1, db.now(), db.now())
    assert devices.drift(other)["points"] == []
    assert env["ui"].get(f"/api/projects/{env['pid']}/drift?days=0").status_code == 422
    service.delete_project(env["pid"])
    assert db.one("SELECT COUNT(*) n FROM drift_days")["n"] == 0
    assert db.one("SELECT COUNT(*) n FROM device_runs")["n"] == 0


def _package(env: dict, version: str, conf: float = 0.4, keep_file: bool = True) -> None:
    d = env["dir"]
    res = build_package(d / f"pkg-{version}.zip", version=version, onnx_path=_model(d / f"m{version}.onnx", conf),
                        classes=["forklift"], imgsz=64, zone=ZONE, rule=RULE, dataset_version="1", train_meta={})
    run = db.new_id("run")
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)", run, env["pid"],
               "train", db.dumps({"arch": "yolo11n", "imgsz": 640, "dataset_version": 1,
                                  "metrics": {"map50": 0.9, "map50_95": 0.61}}), db.now())
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)", db.new_id("run"),
               env["pid"], "package",
               db.dumps({"version": version, "path": res["path"], "train_run": run, "package": res,
                         "benchmark": {"mean_ms": 21.5}, "models": {"default": "int8", "int8": {"map50": 0.88}}}),
               db.now())
    if not keep_file:
        Path(res["path"]).unlink()


def test_the_registry_lists_versions_where_they_run_and_where_they_failed(env: dict) -> None:
    _package(env, "1.0.0")
    _package(env, "2.0.0", keep_file=False)
    _package(env, "3.0.0")
    a = devices.add_device(env["pid"], "dock-a")["token"]
    b = devices.add_device(env["pid"], "dock-b")["token"]
    _report(env, a, "aaaaaaaa", "1.0.0", 200, 100, 20, state="rolled_back", failed_version="3.0.0", reason="exit 1")
    _report(env, b, "bbbbbbbb", "3.0.0", 100, 50, 5)
    reg = env["ui"].get(f"/api/projects/{env['pid']}/registry").json()
    assert [v["version"] for v in reg["versions"]] == ["3.0.0", "2.0.0", "1.0.0"]
    v3, v2, v1 = reg["versions"]
    assert v3["running_on"] == ["dock-b"] and v3["failed_on"] == ["dock-a"]
    assert v1["running_on"] == ["dock-a"] and v1["field"] == {"samples": 200, "unsure": 20, "share": 0.1}
    assert not v2["downloadable"] and v2["field"] is None
    assert (v1["arch"], v1["imgsz"], v1["score"], v1["model"], v1["map50"], v1["mean_ms"]) == \
        ("yolo11n", 640, 0.61, "int8", 0.88, 21.5)
    assert reg["target"] == "3.0.0"
    db.execute("UPDATE devices SET last_seen=? WHERE name='dock-b'", time.time() - 2 * ml_service.DEVICE_SILENT_S)
    assert ml_service.registry(env["pid"])["versions"][0]["running_on"] == []  # silent for 2 hours: not counted


def test_the_registry_names_the_version_devices_really_follow_and_forgets_passing_failures(env: dict) -> None:
    _package(env, "1.0.0")
    time.sleep(0.01)
    _package(env, "2.0.0", keep_file=False)  # the newest file is gone: devices follow 1.0.0
    assert ml_service.registry(env["pid"])["target"] == "1.0.0"
    _package(env, "3.0.0")
    tok = devices.add_device(env["pid"], "box")["token"]
    _report(env, tok, "aaaaaaaa", "1.0.0", 10, 5, 1)
    _post(env, tok, {"state": "update_failed", "version": "1.0.0", "failed_version": "3.0.0",
                     "reason": "connection reset (next try in 60 s)"})
    v3 = next(v for v in ml_service.registry(env["pid"])["versions"] if v["version"] == "3.0.0")
    assert v3["failed_on"] == []  # a network error says nothing about the version
    _report(env, tok, "bbbbbbbb", "3.0.0", 10, 5, 1, previous_version="1.0.0")
    v3 = next(v for v in ml_service.registry(env["pid"])["versions"] if v["version"] == "3.0.0")
    assert v3["running_on"] == ["box"] and v3["failed_on"] == []


@pytest.mark.parametrize("conf, unsure", [(0.4, True), (0.8, False)])
def test_cameras_count_frames_with_detections_and_unsure_ones(tmp_path: Path, conf: float, unsure: bool) -> None:
    res = build_package(tmp_path / "p.zip", version="1.0.0", onnx_path=_model(tmp_path / "m.onnx", conf),
                        classes=["forklift"], imgsz=64, zone=ZONE, rule=RULE, dataset_version="1", train_meta={})
    pkg = tmp_path / "pkg"
    with zipfile.ZipFile(res["path"]) as zf:
        zf.extractall(pkg)
    video = write_video(tmp_path / "in.mp4", frames=12)
    out = run_streams(pkg, [parse_source(f"dock={video}", 0)], duration_s=30)
    cam = out["cameras"][0]
    assert cam["samples"] > 0 and cam["detected"] == cam["samples"]
    assert cam["unsure"] == (cam["samples"] if unsure else 0)

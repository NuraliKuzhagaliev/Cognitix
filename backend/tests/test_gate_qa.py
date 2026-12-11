"""QA for the quality gate (commit e9fadac): the package job integration, gate failures, tiling, pins, deleted
packages, tolerance boundaries and the release endpoint. Some tests are expected to FAIL: they document bugs."""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import pytest

from cognitix import db, devices, gate, ml_service, service
from cognitix.ml import accel, runtime
from cognitix.ml.package import build_package
from test_devices import _model
from test_drift import env  # noqa: F401  (fixture)
from test_gate import _build, _dataset, _following


class _Ctx:
    def __init__(self) -> None:
        self.steps: list[str] = []

    def progress(self, i: int, n: int, msg: str) -> None:
        self.steps.append(msg)


def _job_env(env: dict, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Run the real _job_package with the heavy steps (INT8, benchmark, video run) stubbed out; the model is a real
    constant ONNX whose confidence the test sets through `state["conf"]`."""
    state: dict = {"conf": 0.9, "ds": 1}
    service.set_zone(env["pid"], [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])

    def fake_run(pid: str, train_run: str) -> tuple[str, dict]:
        onnx = _model(env["dir"] / f"train-{time.time_ns()}.onnx", state["conf"])
        rid = db.new_id("run")
        meta = {"onnx": str(onnx), "classes": ["forklift"], "imgsz": 64, "dataset_version": state["ds"],
                "task": "detection", "metrics": {"map50_95": 0.5}}
        db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)", rid, pid,
                   "train", db.dumps(meta), db.now())
        return rid, meta

    monkeypatch.setattr(ml_service, "_package_run", fake_run)
    monkeypatch.setattr(ml_service, "_int8_copy", lambda *a, **k: (None, {"reason": "stub", "code": "no_dataset"}))
    monkeypatch.setattr(runtime, "benchmark", lambda *a, **k: {"mean_ms": 1.0})
    monkeypatch.setattr(service, "_video_info", lambda pid: (env["dir"] / "v.mp4", {}))
    monkeypatch.setattr(runtime, "run_video", lambda *a, **k: {"events": [], "frames": 0, "latency": {}})
    return state


def _package_rows(pid: str) -> list[dict]:
    return [db.loads(r["meta_json"]) for r in
            db.all_rows("SELECT meta_json FROM runs WHERE project_id=? AND kind='package' ORDER BY created_at", pid)]


# ---------------------------------------------------------------------------------------------- integration

def test_package_job_runs_the_gate_and_stores_the_verdict(env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _job_env(env, monkeypatch)
    _dataset(env, 1)
    r1 = ml_service._job_package(env["pid"], {"train_run": "x"}, _Ctx())
    assert r1["gate"]["status"] == "first"
    time.sleep(0.01)
    state["conf"] = 0.1
    ctx = _Ctx()
    r2 = ml_service._job_package(env["pid"], {"train_run": "x"}, ctx)
    assert r2["gate"]["status"] == "held" and r2["gate"]["code"] == "worse"
    assert any("Quality gate" in s for s in ctx.steps)
    assert [m["gate"]["status"] for m in _package_rows(env["pid"])] == ["first", "held"]
    assert _following(env) == "1.0.0"


def test_a_gate_error_must_not_fail_the_package_job(env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Expected: a gate that cannot evaluate holds the package (status held, a code like gate_error) and the package
    is still registered. Actual (bug): the exception escapes, the job fails, the zip is left unregistered."""
    state = _job_env(env, monkeypatch)
    _dataset(env, 1)
    ml_service._job_package(env["pid"], {"train_run": "x"}, _Ctx())
    time.sleep(0.01)

    def boom(*a: object, **k: object) -> dict:
        raise RuntimeError("onnxruntime: bad model")

    monkeypatch.setattr(accel, "evaluate_detector", boom)
    state["conf"] = 0.95
    try:
        res = ml_service._job_package(env["pid"], {"train_run": "x"}, _Ctx())
    except Exception as e:  # noqa: BLE001
        orphan = service.project_dir(env["pid"]) / "packages" / f"cognitix-{env['pid']}-2.0.0.zip"
        pytest.fail(f"gate error crashed the package job: {type(e).__name__}: {e}; zip left on disk "
                    f"unregistered: {orphan.is_file()}; package rows: {len(_package_rows(env['pid']))}")
    assert res["gate"]["status"] == "held"


def test_a_corrupt_current_package_must_not_block_every_future_build(env: dict,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    state = _job_env(env, monkeypatch)
    _dataset(env, 1)
    ml_service._job_package(env["pid"], {"train_run": "x"}, _Ctx())
    cur = Path(_package_rows(env["pid"])[0]["path"])
    cur.write_bytes(b"not a zip")  # truncated copy / disk error / partially synced file
    time.sleep(0.01)
    state["conf"] = 0.95
    errors = []
    for _ in range(2):
        try:
            ml_service._job_package(env["pid"], {"train_run": "x"}, _Ctx())
        except Exception as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")
    assert not errors, f"every build fails while the current package is unreadable: {errors}"


@pytest.mark.parametrize("break_how", ["model_missing", "manifest_missing", "no_imgsz"])
def test_gate_check_on_odd_current_packages_does_not_raise(env: dict, break_how: str) -> None:
    _dataset(env, 1)
    _build(env, "1.0.0", 0.9)
    cur = Path(next(p for p in devices._packages(env["pid"]) if p["version"] == "1.0.0")["path"])
    with zipfile.ZipFile(cur) as zf:
        files = {n: zf.read(n) for n in zf.namelist()}
    man = json.loads(files["manifest.json"])
    if break_how == "model_missing":
        files.pop(man["model_file"])
    elif break_how == "manifest_missing":
        files.pop("manifest.json")
    else:
        man.pop("imgsz")
        files["manifest.json"] = json.dumps(man).encode()
    with zipfile.ZipFile(cur, "w") as zf:
        for n, b in files.items():
            zf.writestr(n, b)
    new = build_package(env["dir"] / "cand.zip", version="2.0.0", onnx_path=_model(env["dir"] / "c.onnx", 0.95),
                        classes=["forklift"], imgsz=64, zone=None, rule=None, dataset_version="1", train_meta={})
    try:
        v = gate.check(env["pid"], Path(new["path"]), {"task": "detection", "dataset_version": 1})
    except Exception as e:  # noqa: BLE001
        pytest.fail(f"gate.check raised {type(e).__name__}: {e}")
    assert v["status"] == "held"


def test_gate_check_without_dataset_version_in_train_meta(env: dict) -> None:
    """Older training rows may have no dataset_version: int(None) -> TypeError."""
    _dataset(env, 1)
    _build(env, "1.0.0", 0.9)
    new = build_package(env["dir"] / "cand.zip", version="2.0.0", onnx_path=_model(env["dir"] / "c.onnx", 0.95),
                        classes=["forklift"], imgsz=64, zone=None, rule=None, dataset_version="1", train_meta={})
    try:
        v = gate.check(env["pid"], Path(new["path"]), {"task": "detection"})
    except Exception as e:  # noqa: BLE001
        pytest.fail(f"gate.check raised {type(e).__name__}: {e}")
    assert v["status"] == "held"


# ------------------------------------------------------------------------------------------------ tiling

def test_tiled_packages_are_evaluated_with_tiling(env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """build_package stores tiling in rules.json inference.tiling, the gate reads manifest['tiling']."""
    _dataset(env, 1)
    seen: list = []
    real = accel.evaluate_detector

    def spy(*a: object, **k: object) -> dict:
        seen.append(k.get("tiling"))
        return real(*a, **k)

    tiles = {"tile": 32, "overlap": 0.2}
    for v, conf in (("1.0.0", 0.9), ("2.0.0", 0.9)):
        pkg = build_package(env["dir"] / f"t{v}.zip", version=v, onnx_path=_model(env["dir"] / f"t{v}.onnx", conf),
                            classes=["forklift"], imgsz=64, zone=None, rule=None, dataset_version="1",
                            train_meta={}, tiling=tiles)
        if v == "1.0.0":
            db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
                       db.new_id("run"), env["pid"], "package",
                       db.dumps({"version": v, "path": pkg["path"], "gate": {"status": "first"}}), db.now())
            time.sleep(0.01)
    with zipfile.ZipFile(pkg["path"]) as zf:
        man = json.loads(zf.read("manifest.json"))
        rules = json.loads(zf.read("rules.json"))
    assert "tiling" not in man and rules["inference"]["tiling"]["tile"] == 32
    monkeypatch.setattr(accel, "evaluate_detector", spy)
    gate.check(env["pid"], Path(pkg["path"]), {"task": "detection", "dataset_version": 1})
    assert seen == [tiles, tiles], f"gate evaluated tiled packages with tiling={seen}"


# --------------------------------------------------------------------------------------- what is "current"

def test_newest_allowed_deleted_and_only_held_left(env: dict) -> None:
    """Only held packages left on disk: the next one is held too (nothing approved to compare with), never "first"."""
    _dataset(env, 1)
    _build(env, "1.0.0", 0.9)
    _build(env, "2.0.0", 0.1)  # held
    Path(next(p for p in devices._packages(env["pid"]) if p["version"] == "1.0.0")["path"]).unlink()
    v3 = _build(env, "3.0.0", 0.05)
    assert (v3["status"], v3["code"]) == ("held", "no_baseline")
    assert _following(env) is None


def test_a_pin_to_an_old_version_does_not_change_the_baseline(env: dict) -> None:
    _dataset(env, 1)
    _build(env, "1.0.0", 0.3)
    _build(env, "2.0.0", 0.9)
    devices.set_target(env["pid"], "1.0.0")
    v3 = _build(env, "3.0.0", 0.3)  # as good as the pinned 1.0.0, worse than 2.0.0 that unpinned devices follow
    devices.set_target(env["pid"], None)
    assert v3["against"] == "2.0.0"
    assert _following(env) == ("3.0.0" if v3["status"] == "passed" else "2.0.0")


def test_a_pin_to_a_held_version_does_not_let_an_equally_bad_package_pass(env: dict) -> None:
    _dataset(env, 1)
    _build(env, "1.0.0", 0.9)
    _build(env, "2.0.0", 0.1)  # held
    devices.set_target(env["pid"], "2.0.0")
    v3 = _build(env, "3.0.0", 0.1)  # as bad as the held one
    devices.set_target(env["pid"], None)
    assert v3["against"] == "1.0.0" and v3["status"] == "held"
    assert _following(env) == "1.0.0"


# ------------------------------------------------------------------------------------------- tolerances

@pytest.mark.parametrize("cur", [round(x / 100, 2) for x in range(2, 101)])
def test_a_drop_of_exactly_one_point_is_allowed(cur: float) -> None:
    assert not gate.is_worse(round(cur - 0.01, 4), cur, gate.MAP50_TOLERANCE)
    assert gate.is_worse(round(cur - 0.0101, 4), cur, gate.MAP50_TOLERANCE)


@pytest.mark.parametrize("cur", [round(x / 100, 2) for x in range(5, 101)])
def test_a_drop_of_exactly_five_points_is_allowed(cur: float) -> None:
    assert not gate.is_worse(round(cur - 0.05, 4), cur, gate.RATE_TOLERANCE)
    assert gate.is_worse(round(cur - 0.0501, 4), cur, gate.RATE_TOLERANCE)


# ---------------------------------------------------------------------------------------------- release

def test_release_is_scoped_to_the_project_and_rejects_odd_versions(env: dict) -> None:
    _dataset(env, 1)
    _build(env, "1.0.0", 0.9)
    _build(env, "2.0.0", 0.1)
    other = db.new_id("prj")
    db.execute("INSERT INTO projects(id, name, prompt, stage, spec_json, spec_version, created_at, updated_at) "
               "VALUES(?,?,?,?,?,?,?,?)", other, "Other", "", "deploy", "{}", 1, db.now(), db.now())
    ui = env["ui"]
    assert ui.post(f"/api/projects/{other}/packages/2.0.0/release").status_code == 404
    assert ui.post("/api/projects/prj_nope/packages/2.0.0/release").status_code == 404
    for odd in ("2.0.0'%20OR%201=1--", "%2e%2e", "2.0.0%00", "x" * 5000, "%F0%9F%98%80"):
        assert ui.post(f"/api/projects/{env['pid']}/packages/{odd}/release").status_code in (404, 400), odd
    assert ui.post(f"/api/projects/{env['pid']}/packages/1.0.0/release").status_code == 400  # first: not held
    assert _following(env) == "1.0.0"
    r = ui.get(f"/api/projects/{env['pid']}/registry").json()
    assert next(v for v in r["versions"] if v["version"] == "2.0.0")["gate"]["status"] == "held"


def test_releasing_a_superseded_held_package_changes_nothing_for_devices(env: dict) -> None:
    """The UI button says 'Send 2.0.0 to the devices'; for a held package older than the newest allowed one the
    release does not send it anywhere."""
    _dataset(env, 1)
    _build(env, "1.0.0", 0.9)
    _build(env, "2.0.0", 0.1)
    _build(env, "3.0.0", 0.95)
    env["ui"].post(f"/api/projects/{env['pid']}/packages/2.0.0/release")
    assert _following(env) == "3.0.0"  # documents: nothing was sent


def test_double_release_race(env: dict) -> None:
    _dataset(env, 1)
    _build(env, "1.0.0", 0.9)
    _build(env, "2.0.0", 0.1)
    codes = [env["ui"].post(f"/api/projects/{env['pid']}/packages/2.0.0/release").status_code for _ in range(2)]
    assert codes == [200, 400]


def test_no_boxes_in_validation_holds_every_later_package(env: dict) -> None:
    ds = service.dataset_dir(env["pid"], 1)
    _dataset(env, 1)
    data = json.loads((ds / "annotations.coco.json").read_text())
    data["annotations"] = []
    (ds / "annotations.coco.json").write_text(json.dumps(data))
    _build(env, "1.0.0", 0.9)
    v2 = _build(env, "2.0.0", 0.9)  # the same model
    assert v2["status"] == "held" and v2["code"] == "no_boxes"

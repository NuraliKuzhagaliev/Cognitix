"""QA: run comparison and model choice for packaging. Edge cases beyond test_runs_compare.py: odd run rows, ownership,
the package job end to end with the chosen run, and the pipeline's package step."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cognitix import db, jobs, ml_service, pipeline, service
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)

STARTED: list[dict] = []


def _photos(monkeypatch: pytest.MonkeyPatch) -> None:
    real = service.get_project
    monkeypatch.setattr(service, "get_project", lambda p: {**real(p), "media_kind": "images"})


def _new_project(client: TestClient) -> str:  # noqa: F811
    return client.post("/api/projects", json={"name": "", "prompt": "Flag forklifts"}).json()["id"]


def _dataset(pid: str, version: int, at: float = 1000.0) -> None:
    db.execute("INSERT INTO datasets(id, project_id, version, stats_json, path, created_at) VALUES(?,?,?,?,?,?)",
               db.new_id("ds"), pid, version, db.dumps({}), "x", db.now() + at)


def _train(pid: str, tmp_path: Path, *, version: int | None = 2, metrics: object = None, at: float = 0.0,
           onnx: bool = True, **meta: object) -> str:
    rid = db.new_id("run")
    model = tmp_path / f"{rid}.onnx"
    if onnx:
        model.write_bytes(b"onnx")
    m: dict = {"onnx": str(model), **meta}
    if version is not None:
        m["dataset_version"] = version
    if metrics is not None:
        m["metrics"] = metrics
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "train", db.dumps(m), db.now() + at)
    return rid


def _pkg(pid: str, train_run: str, at: float, **meta: object) -> str:
    rid = db.new_id("run")
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "package", db.dumps({"train_run": train_run, "version": "1.0.0", **meta}), db.now() + at)
    return rid


@pytest.fixture()
def proj(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> str:  # noqa: F811
    """A photo detection project with real dataset rows v1 and v2 (v2 current); package jobs are recorded only."""
    _photos(monkeypatch)
    pid = _new_project(client)
    _dataset(pid, 1, at=900)
    _dataset(pid, 2, at=1000)
    STARTED.clear()

    def fake_start(p: str, kind: str, params: dict | None = None, job_id: str | None = None) -> dict:
        STARTED.append({"project": p, "kind": kind, **(params or {})})
        return {"id": f"job_{len(STARTED)}"}

    monkeypatch.setattr(jobs, "start", fake_start)
    return pid


# --- 1. Honest ranking and robustness to old/odd rows ---------------------------------------------------------------

def test_old_rows_without_task_arch_imgsz_duration_do_not_crash(client: TestClient, proj: str,  # noqa: F811
                                                                 tmp_path: Path) -> None:
    bare = _train(proj, tmp_path, version=None, at=1)  # no metrics, no version, nothing else
    agent = _train(proj, tmp_path, metrics={"map50_95": 0.5, "map50": 0.7}, at=2, trained_by="ml_engineer agent",
                   base_weights="yolo11n.pt")
    r = client.get(f"/api/projects/{proj}/train")
    assert r.status_code == 200, r.text
    rows = {x["id"]: x for x in r.json()["compare"]["runs"]}
    assert rows[bare]["arch"] is None and rows[bare]["imgsz"] is None and rows[bare]["duration_s"] is None
    assert rows[bare]["dataset_version"] is None and not rows[bare]["current_dataset"] and rows[bare]["score"] is None
    assert rows[agent]["source"] == "agent" and rows[agent]["arch"] == "yolo11n" and rows[agent]["best"]


def test_score_of_wrong_type_is_not_ranked(client: TestClient, proj: str, tmp_path: Path) -> None:  # noqa: F811
    _train(proj, tmp_path, metrics={"map50_95": "0.99"}, at=1)  # an agent script wrote a string
    real = _train(proj, tmp_path, metrics={"map50_95": 0.4}, at=0)
    cmp = ml_service.compare_runs(proj)
    assert cmp["best"] == real


def test_string_score_is_returned_raw_to_the_ui(client: TestClient, proj: str, tmp_path: Path) -> None:  # noqa: F811
    """formatScore() in the web calls score.toFixed(): a non-number score crashes the Train page."""
    s = _train(proj, tmp_path, metrics={"map50_95": "0.99"})
    row = next(x for x in ml_service.compare_runs(proj)["runs"] if x["id"] == s)
    assert isinstance(row["score"], (int, float)) or row["score"] is None, row["score"]


def test_bool_score_is_not_ranked(client: TestClient, proj: str, tmp_path: Path) -> None:  # noqa: F811
    _train(proj, tmp_path, metrics={"map50_95": True}, at=1)  # isinstance(True, int) is True in Python
    real = _train(proj, tmp_path, metrics={"map50_95": 0.4}, at=0)
    assert ml_service.compare_runs(proj)["best"] == real


def test_nan_score_never_wins(client: TestClient, proj: str, tmp_path: Path) -> None:  # noqa: F811
    good = _train(proj, tmp_path, metrics={"map50_95": 0.6}, at=0)
    nan = _train(proj, tmp_path, metrics={"map50_95": math.nan}, at=1)  # newer: first in the list
    best = ml_service.compare_runs(proj)["best"]
    assert best == good, f"NaN run {nan} marked best"


def test_metrics_not_a_dict_does_not_crash(client: TestClient, proj: str, tmp_path: Path) -> None:  # noqa: F811
    _train(proj, tmp_path, metrics=[0.5, 0.6])  # malformed agent result.json
    ml_service.compare_runs(proj)


def test_other_task_and_other_version_never_best(client: TestClient, proj: str, tmp_path: Path) -> None:  # noqa: F811
    _train(proj, tmp_path, version=1, metrics={"map50_95": 0.99})
    _train(proj, tmp_path, version=2, metrics={"balanced_accuracy": 0.99, "map50_95": 0.99}, task="classification")
    _train(proj, tmp_path, version="2", metrics={"map50_95": 0.99})  # version stored as a string: not the same frames?
    ok = _train(proj, tmp_path, version=2, metrics={"map50_95": 0.1})
    assert ml_service.compare_runs(proj)["best"] == ok


def test_best_with_deleted_onnx_breaks_the_default_package(client: TestClient, proj: str,  # noqa: F811
                                                           tmp_path: Path) -> None:
    """The default (no choice) package must not fail when a buildable model exists."""
    _train(proj, tmp_path, metrics={"map50_95": 0.9}, onnx=False, at=1)  # best, but its ONNX was deleted
    ok = _train(proj, tmp_path, metrics={"map50_95": 0.5}, at=0)
    r = client.post(f"/api/projects/{proj}/package")
    assert r.status_code == 200, r.text
    assert STARTED[-1]["train_run"] == ok


def test_default_fallback_skips_other_task_runs(client: TestClient, proj: str, tmp_path: Path) -> None:  # noqa: F811
    """No ranked run (all on an older dataset): the fallback is `_latest_train`, which has no task/ONNX check."""
    mine = _train(proj, tmp_path, version=1, metrics={"map50_95": 0.5}, at=1)
    _train(proj, tmp_path, version=1, metrics={"balanced_accuracy": 0.9}, task="classification", at=2)  # newest
    r = client.post(f"/api/projects/{proj}/package")
    assert r.status_code == 400 or STARTED[-1]["train_run"] == mine, STARTED


# --- 3. Abuse ---------------------------------------------------------------------------------------------------------

def test_run_of_another_project_is_refused(client: TestClient, proj: str, tmp_path: Path) -> None:  # noqa: F811
    other = _new_project(client)
    foreign = _train(other, tmp_path, metrics={"map50_95": 0.9})
    _train(proj, tmp_path, metrics={"map50_95": 0.5})
    r = client.post(f"/api/projects/{proj}/package", json={"train_run": foreign})
    assert r.status_code == 404 and not STARTED


@pytest.mark.parametrize("rid", ["../../etc/passwd", "run_x' OR '1'='1", "a" * 40, "", " ", "\u0000"])
def test_odd_ids_are_refused_or_default(client: TestClient, proj: str, tmp_path: Path, rid: str) -> None:  # noqa: F811
    best = _train(proj, tmp_path, metrics={"map50_95": 0.5})
    r = client.post(f"/api/projects/{proj}/package", json={"train_run": rid})
    if rid.strip() == "":
        # empty -> default; a lone space is treated as an id
        assert (r.status_code == 200 and STARTED[-1]["train_run"] == best) or r.status_code == 404, r.text
    else:
        assert r.status_code == 404, r.text


def test_too_long_id_is_422(client: TestClient, proj: str, tmp_path: Path) -> None:  # noqa: F811
    _train(proj, tmp_path, metrics={"map50_95": 0.5})
    assert client.post(f"/api/projects/{proj}/package", json={"train_run": "a" * 41}).status_code == 422
    assert client.post(f"/api/projects/{proj}/package", json={"train_run": 123}).status_code == 422


def test_package_while_training_runs(client: TestClient, proj: str, tmp_path: Path,  # noqa: F811
                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """Packaging while a training runs is refused: the comparison would miss the model being trained, and the
    pipeline could count a package as current although a newer model was about to land."""
    _train(proj, tmp_path, metrics={"map50_95": 0.5})
    monkeypatch.setattr(jobs, "active_job", lambda p, kind: {"id": "job_t"} if kind == "train" else None)
    r = client.post(f"/api/projects/{proj}/package")
    assert r.status_code == 400 and "training is running" in r.json()["message"]


# --- 2. The package job uses exactly the chosen run -------------------------------------------------------------------

def test_package_job_builds_the_chosen_run(client: TestClient, proj: str, tmp_path: Path,  # noqa: F811
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    from cognitix.ml import package, runtime

    chosen = _train(proj, tmp_path, metrics={"map50_95": 0.3}, at=1, classes=["a", "b"], imgsz=320,
                    base_weights="yolo11s.pt")
    newest = _train(proj, tmp_path, metrics={"map50_95": 0.9}, at=2, classes=["z"], imgsz=1280,
                    base_weights="yolo11n.pt")
    seen: dict = {}

    def fake_build(out: Path, **kw: object) -> dict:
        seen.update(kw)
        return {"size_bytes": 1, "sha256": "x", "files": [], "path": str(out)}

    monkeypatch.setattr(package, "build_package", fake_build)
    monkeypatch.setattr(runtime, "benchmark", lambda *a, **k: {"mean_ms": 1.0})
    monkeypatch.setattr(runtime, "run_images", lambda *a, **k: {"images": 0, "counts": {}, "latency": {}})

    class Ctx:
        def progress(self, *a: object, **k: object) -> None:
            pass

    res = ml_service._job_package(proj, {"train_run": chosen}, Ctx())  # type: ignore[arg-type]
    assert res["train_run"] == chosen != newest
    assert seen["classes"] == ["a", "b"] and seen["imgsz"] == 320 and str(seen["onnx_path"]).endswith(f"{chosen}.onnx")
    assert seen["train_meta"]["base_weights"] == "yolo11s.pt"
    # resume re-runs the stored params: the same model is packaged
    job = db.new_id("job")
    db.execute("INSERT INTO jobs(id, project_id, kind, status, params_json, created_at, updated_at) "
               "VALUES(?,?,?,?,?,?,?)", job, proj, "package", "failed", db.dumps({"train_run": chosen}),
               db.now(), db.now())
    jobs.resume(job)
    assert STARTED[-1] == {"project": proj, "kind": "package", "train_run": chosen}


# --- 4. Pipeline package step ----------------------------------------------------------------------------------------

def _pkg_step(pid: str) -> str:
    return next(s for s in pipeline.steps(pid) if s.id == "package").status


def test_pipeline_package_step(client: TestClient, proj: str, tmp_path: Path) -> None:  # noqa: F811
    best = _train(proj, tmp_path, metrics={"map50_95": 0.9}, at=1)
    newer_worse = _train(proj, tmp_path, metrics={"map50_95": 0.5}, at=2)
    old = _train(proj, tmp_path, version=1, metrics={"map50_95": 0.99}, at=0)
    assert _pkg_step(proj) == "todo"
    _pkg(proj, old, at=3)  # an older-dataset model, built after the newest training: not done
    assert _pkg_step(proj) == "todo"
    _pkg(proj, best, at=4)  # best (not newest) of the current dataset, built after the newest training: done
    assert _pkg_step(proj) == "done"
    assert newer_worse
    _train(proj, tmp_path, metrics={"map50_95": 0.1}, at=5)  # a new training on the same dataset: stale again
    assert _pkg_step(proj) == "todo"


def test_pipeline_package_of_foreign_run_id(client: TestClient, proj: str, tmp_path: Path) -> None:  # noqa: F811
    """pkg_train lookup has no project filter; ids are unique, so only a crafted row could exploit it."""
    _train(proj, tmp_path, metrics={"map50_95": 0.9}, at=1)
    other = _new_project(client)
    foreign = _train(other, tmp_path, metrics={"map50_95": 0.9})
    _pkg(proj, foreign, at=3)
    assert _pkg_step(proj) == "todo"

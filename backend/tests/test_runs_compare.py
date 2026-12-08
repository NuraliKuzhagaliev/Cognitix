"""Run comparison: the project's models side by side, the best of the current dataset marked, and the package built
from the best model unless the user picks another."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cognitix import db, jobs, ml_service, service
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)

STARTED: list[dict] = []


@pytest.fixture()
def project(client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:  # noqa: F811
    """A photo detection project (no zone needed) whose current dataset is v2; package jobs are recorded, not run."""
    pid = client.post("/api/projects", json={"name": "", "prompt": "Flag forklifts"}).json()["id"]
    monkeypatch.setattr(service, "list_datasets", lambda p: [{"id": "ds", "version": 2, "stats": {}}])
    real = service.get_project
    monkeypatch.setattr(service, "get_project", lambda p: {**real(p), "media_kind": "images"})
    STARTED.clear()

    def fake_start(p: str, kind: str, params: dict) -> dict:
        STARTED.append({"kind": kind, **params})
        return {"id": f"job_{len(STARTED)}"}

    monkeypatch.setattr(jobs, "start", fake_start)
    return pid


def _run(pid: str, tmp_path: Path, *, version: int, score: float | None, task: str | None = None, at: float = 0.0,
         onnx: bool = True, **meta: object) -> str:
    rid = db.new_id("run")
    model = tmp_path / f"{rid}.onnx"
    if onnx:
        model.write_bytes(b"onnx")
    metrics = {} if score is None else {"map50_95": score, "map50": min(1.0, score + 0.2),
                                        "balanced_accuracy": score, "miou": score}
    m = {"dataset_version": version, "metrics": metrics, "onnx": str(model), "imgsz": 640,
         "base_weights": "D:/data/weights/yolo11n.pt", "epochs": 10, "duration_s": 5.0, "device": "0", **meta}
    if task:
        m["task"] = task
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               rid, pid, "train", db.dumps(m), db.now() + at)
    return rid


def _package(pid: str, train_run: str, mean_ms: float, at: float = 0.0) -> None:
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               db.new_id("run"), pid, "package",
               db.dumps({"train_run": train_run, "version": "1.0.0", "benchmark": {"mean_ms": mean_ms},
                         "package": {"size_bytes": 1000}}), db.now() + at)


def test_best_is_the_top_score_of_the_current_dataset(client: TestClient, project: str,  # noqa: F811
                                                      tmp_path: Path) -> None:
    old_great = _run(project, tmp_path, version=1, score=0.99, at=1)  # other validation frames: not ranked
    good = _run(project, tmp_path, version=2, score=0.70, at=2, arch="yolo11s")
    newer_worse = _run(project, tmp_path, version=2, score=0.60, at=3)
    other_task = _run(project, tmp_path, version=2, score=0.95, task="classification", at=4, arch="resnet18")
    no_metrics = _run(project, tmp_path, version=2, score=None, at=5)
    cmp = client.get(f"/api/projects/{project}/train").json()["compare"]
    assert cmp["metric"] == "map50_95" and cmp["dataset_version"] == 2 and cmp["best"] == good
    rows = {r["id"]: r for r in cmp["runs"]}
    assert [r["id"] for r in cmp["runs"]] == [no_metrics, other_task, newer_worse, good, old_great]  # newest first
    assert rows[good]["best"] and rows[good]["arch"] == "yolo11s" and rows[good]["score"] == 0.70
    assert not rows[old_great]["current_dataset"] and not rows[old_great]["best"]
    assert not rows[other_task]["same_task"] and rows[other_task]["score"] is None
    assert rows[newer_worse]["arch"] == "yolo11n"  # from the base weights of an older run without `arch`
    assert rows[no_metrics]["score"] is None


def test_a_tie_goes_to_the_faster_package(client: TestClient, project: str, tmp_path: Path) -> None:  # noqa: F811
    slow = _run(project, tmp_path, version=2, score=0.8, at=1)
    fast = _run(project, tmp_path, version=2, score=0.8, at=2)
    unpackaged = _run(project, tmp_path, version=2, score=0.8, at=3)
    _package(project, slow, 140.0, at=4)
    _package(project, fast, 20.0, at=5)
    cmp = ml_service.compare_runs(project)
    assert cmp["best"] == fast and unpackaged != cmp["best"]
    rows = {r["id"]: r for r in cmp["runs"]}
    assert rows[fast]["packaged_latest"] and not rows[slow]["packaged_latest"]
    assert rows[slow]["package"]["mean_ms"] == 140.0


def test_package_defaults_to_the_best_and_accepts_a_choice(client: TestClient, project: str,  # noqa: F811
                                                           tmp_path: Path) -> None:
    best = _run(project, tmp_path, version=2, score=0.9, at=1)
    newest = _run(project, tmp_path, version=2, score=0.5, at=2)
    assert client.post(f"/api/projects/{project}/package").status_code == 200
    # It also records the newest training at that moment: the pipeline compares the package against it.
    assert STARTED[-1] == {"kind": "package", "train_run": best, "newest_train": newest}
    assert client.post(f"/api/projects/{project}/package", json={"train_run": newest}).status_code == 200
    assert STARTED[-1]["train_run"] == newest


def test_package_refuses_models_it_cannot_build(client: TestClient, project: str, tmp_path: Path) -> None:  # noqa: F811
    other_task = _run(project, tmp_path, version=2, score=0.9, task="segmentation")
    no_file = _run(project, tmp_path, version=2, score=0.9, onnx=False)
    for rid, code in ((other_task, 400), (no_file, 400), ("run_nope", 404)):
        r = client.post(f"/api/projects/{project}/package", json={"train_run": rid})
        assert r.status_code == code, (rid, r.text)
    assert not STARTED
    with pytest.raises(service.Invalid):  # nothing trained for this task: nothing to package
        ml_service.start_package(client.post("/api/projects", json={"name": "", "prompt": "x"}).json()["id"])


def test_without_a_current_run_the_newest_model_is_packaged(client: TestClient, project: str,  # noqa: F811
                                                            tmp_path: Path) -> None:
    _run(project, tmp_path, version=1, score=0.9, at=1)
    newest = _run(project, tmp_path, version=1, score=0.4, at=2)
    assert ml_service.compare_runs(project)["best"] is None
    client.post(f"/api/projects/{project}/package")
    assert STARTED[-1]["train_run"] == newest


def test_a_second_package_while_one_builds_is_refused(client: TestClient, project: str,  # noqa: F811
                                                      tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(project, tmp_path, version=2, score=0.9)
    monkeypatch.setattr(jobs, "active_job", lambda p, kind: {"id": "job_x"} if kind == "package" else None)
    r = client.post(f"/api/projects/{project}/package")
    assert r.status_code == 400 and "being built" in r.json()["message"] and not STARTED

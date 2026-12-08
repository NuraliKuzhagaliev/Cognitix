"""One-click pipeline: runs automatic steps in order and stops at every human gate (video, zone, cost, review).
Training and packaging are stubbed so the test needs neither ultralytics nor Claude."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from cognitix import agents, db, demo, llm, ml_service, pipeline, zeroshot
from test_route import client  # noqa: F401  (fixture: temp DB, demo video, stubbed planner and labeler)


def _run(client: TestClient, pid: str, **body: object) -> dict:  # noqa: F811
    job = client.post(f"/api/projects/{pid}/pipeline", json=body).json()
    for _ in range(900):
        j = client.get(f"/api/jobs/{job['id']}").json()
        if j["status"] in ("done", "failed"):
            assert j["status"] == "done", j["error"]
            return j["result"]
        time.sleep(0.1)
    raise AssertionError("pipeline job timed out")


TRAIN_CALLS: list[dict] = []


def _stub_training(monkeypatch) -> None:
    TRAIN_CALLS.clear()

    def fake_train(pid: str, epochs: int | None = None, max_hours: float | None = None, patience: int | None = None,
                   tiling: str = "auto", arch: str | None = None, imgsz: int | None = None,
                   plan_id: str | None = None) -> dict:
        TRAIN_CALLS.append({"epochs": epochs, "patience": patience, "tiling": tiling, "arch": arch, "imgsz": imgsz,
                            "plan_id": plan_id, "max_hours": max_hours})
        version = ml_service._latest_dataset(pid)["version"]
        db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
                   db.new_id("run"), pid, "train", db.dumps({"dataset_version": version, "max_hours": max_hours}),
                   db.now())
        return {"id": "job_fake_train"}

    def fake_engineer(pid: str, system: str, text: str, schema, estimate_usd: float = 0.03) -> llm.CallResult:
        assert "yolo11s" in system and '"task": "detection"' in text  # the catalog and the data facts are sent
        return llm.CallResult(data={"architecture": "yolo11s", "imgsz": 640, "tiling": "auto", "epochs_max": 200,
                                    "patience": 20, "reason": "Small boxes.", "risks": ["one camera"]},
                              cached=False, cost_usd=0.01, key_slot=3, model="stub")

    def fake_package(pid: str) -> None:
        train_id, _ = ml_service._latest_train(pid)
        p = client_project(pid)
        db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
                   db.new_id("run"), pid, "package",
                   db.dumps({"train_run": train_id, "zone_version": p["zone_version"],
                             "rule_version": p["rule_version"], "version": "1.0.0"}), db.now())

    monkeypatch.setattr(ml_service, "start_training", fake_train)
    monkeypatch.setattr(ml_service, "start_package", fake_package)
    monkeypatch.setattr(agents, "plan_training", fake_engineer)


def client_project(pid: str) -> dict:
    from cognitix import service
    return service.get_project(pid)


def test_pipeline_stops_at_each_gate_and_finishes(client: TestClient, monkeypatch) -> None:  # noqa: F811
    _stub_training(monkeypatch)
    monkeypatch.setattr(zeroshot, "available", lambda: False)  # no local detector: every frame goes to Claude
    pid = client.post("/api/projects", json={"name": "", "prompt": "Flag forklifts entering the walkway"}).json()["id"]
    st = client.get(f"/api/projects/{pid}/pipeline").json()
    assert st["next"]["id"] == "spec" and not st["done"]

    # 1. Spec is automatic; the video is the user's.
    assert _run(client, pid)["stopped_at"] == "video"
    client.post(f"/api/projects/{pid}/demo-video")
    for _ in range(600):
        if client.get(f"/api/projects/{pid}/pipeline").json()["next"]["id"] != "video":
            break
        time.sleep(0.1)

    # 2. Zone is drawn by the user.
    assert _run(client, pid)["stopped_at"] == "zone"
    client.put(f"/api/projects/{pid}/zone", json={"points": [list(p) for p in demo.ZONE]})

    # 3. Labeling costs money: no approval, or a too small one, stops before any spend.
    r = _run(client, pid)
    assert r["stopped_at"] == "label_approval" and r["estimate_usd"] > 0
    assert _run(client, pid, approved_usd=r["estimate_usd"] / 2)["stopped_at"] == "label_approval"
    assert db.one("SELECT COUNT(*) n FROM frames WHERE project_id=? AND status='proposed'", pid)["n"] == 0

    # 4. With approval it labels, then waits for the human review.
    assert _run(client, pid, approved_usd=r["estimate_usd"])["stopped_at"] == "review"
    for f in client.get(f"/api/projects/{pid}/frames").json()["frames"]:
        objs = client.get(f"/api/projects/{pid}/frames/{f['id']}").json()["objects"]
        for ob in objs:
            if ob["state"] == "proposed":
                client.post(f"/api/projects/{pid}/objects/{ob['id']}/accept")
        if not objs:
            client.post(f"/api/projects/{pid}/frames/{f['id']}/reviewed")

    # 5. Dataset and tracks/events run; Claude's ML engineer proposes a plan and the pipeline waits for the human.
    r = _run(client, pid, max_train_hours=2)
    assert r["stopped_at"] == "plan" and r["ran"] == ["dataset", "events", "plan"]
    assert not TRAIN_CALLS, "nothing trains before the plan is approved"
    st = client.get(f"/api/projects/{pid}/train").json()
    plan = st["plan"]
    assert plan["status"] == "proposed" and plan["source"] == "claude" and plan["current"]
    assert plan["proposed"]["architecture"] == "yolo11s" and plan["facts"]["boxes"]["images"] > 0
    assert _run(client, pid)["stopped_at"] == "plan"  # still waiting: no second plan, no spend
    assert db.one("SELECT COUNT(*) n FROM runs WHERE project_id=? AND kind='plan'", pid)["n"] == 1

    # A rejected plan waits for the human too: the pipeline does not pay Claude again on every run.
    client.post(f"/api/projects/{pid}/train/plan/{plan['id']}/decision", json={"approved": False})
    assert _run(client, pid)["stopped_at"] == "plan"
    assert db.one("SELECT COUNT(*) n FROM runs WHERE project_id=? AND kind='plan'", pid)["n"] == 1
    plan = client.post(f"/api/projects/{pid}/train/plan").json()  # the human asks again in Train

    # 6. The human approves with an edit; training starts with the approved settings, then the package is built.
    d = client.post(f"/api/projects/{pid}/train/plan/{plan['id']}/decision",
                    json={"approved": True, "architecture": "yolo11n"}).json()
    assert d["plan"]["status"] == "approved" and d["plan"]["edited"] == ["architecture"]
    assert TRAIN_CALLS[-1] == {"epochs": 200, "patience": 20, "tiling": "auto", "arch": "yolo11n", "imgsz": 640,
                               "plan_id": plan["id"], "max_hours": None}
    r = _run(client, pid, max_train_hours=2)
    assert r["stopped_at"] is None and r["ran"] == ["package"]
    st = client.get(f"/api/projects/{pid}/pipeline").json()
    assert st["done"] and all(s["status"] == "done" for s in st["steps"])

    # 7. A label edit makes the dataset (and everything after it) stale again.
    frame = client.get(f"/api/projects/{pid}/frames").json()["frames"][0]
    ob = client.get(f"/api/projects/{pid}/frames/{frame['id']}").json()["objects"][0]
    b = ob["box"]
    client.post(f"/api/projects/{pid}/objects/{ob['id']}/correct", json={"box": [b[0] + 0.01, b[1], b[2], b[3]]})
    st = client.get(f"/api/projects/{pid}/pipeline").json()
    assert st["next"]["id"] == "dataset"


def test_pipeline_status_unknown_project(client: TestClient) -> None:  # noqa: F811
    assert client.get("/api/projects/nope/pipeline").status_code == 404
    assert ml_service.TRAIN_PATIENCE < ml_service.TRAIN_EPOCHS_MAX and ml_service.TRAIN_MAX_HOURS > 1

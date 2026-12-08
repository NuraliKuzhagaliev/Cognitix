"""QA regressions for training plans (independent review): approval while a training runs, two approvals at once,
Claude's answer outside the catalog, cost of a failed answer, cheap and robust data facts, and a segmentation plan
(U-Net ResNet34) that really reaches the trainer and the package."""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cognitix import agents, db, jobs, llm, ml_service, service, train_plan
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)
from test_train_plan import STARTED, _answer, project  # noqa: F401  (fixture: detection project, jobs recorded)

REAL_JOBS_START = jobs.start  # the fixture above replaces it; some tests need the real de-duplication
REAL_FACTS = train_plan.facts


def _plan(client: TestClient, pid: str) -> dict:  # noqa: F811
    r = client.post(f"/api/projects/{pid}/train/plan")
    assert r.status_code == 200, r.text
    return r.json()


# ---------- criterion 1: nothing trains with settings a human did not approve ----------


def test_approving_while_a_training_runs_does_not_record_settings_that_never_trained(
        client: TestClient, project: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """A training (default yolo11n, e.g. 'train without a plan' or an earlier plan) is running. The human approves
    Claude's yolo11s/960 plan. jobs.start returns the running job instead of starting a new one, yet the plan is
    stored as approved with final=yolo11s/960 and train_job=<the yolo11n job>: the UI says 'Training started with it'
    and the pipeline treats the plan step as done, while nothing ever trains with the approved settings."""
    monkeypatch.setattr(jobs, "start", REAL_JOBS_START)
    db.execute("INSERT INTO jobs(id, project_id, kind, status, params_json, created_at, updated_at) "
               "VALUES(?,?,?,?,?,?,?)", "job_running", project, "train", "running",
               db.dumps({"dataset_version": 1, "arch": "yolo11n", "imgsz": 640, "plan_id": None}), db.now(), db.now())
    plan = _plan(client, project)
    r = client.post(f"/api/projects/{project}/train/plan/{plan['id']}/decision", json={"approved": True})
    if r.status_code == 200:
        job = r.json()["job"]
        final = r.json()["plan"]["final"]
        assert (job["params"].get("arch"), job["params"].get("imgsz"), job["params"].get("plan_id")) == (
            final["architecture"], final["imgsz"], plan["id"]), (
            f"plan approved as {final['architecture']}/{final['imgsz']} but the job it points to trains "
            f"{job['params'].get('arch')}/{job['params'].get('imgsz')} (job {job['id']})")
    else:
        assert r.status_code in (400, 409)
        assert train_plan.get(project, plan["id"])["status"] == "proposed"


def test_two_approvals_at_once_start_one_training_with_the_recorded_settings(
        client: TestClient, project: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Double click on 'Approve and train', or two tabs: both requests read status='proposed' before either writes,
    so both call start_training. One must be refused, and the stored `final` must be what the job trains."""
    plan = _plan(client, project)
    gate = threading.Barrier(2)
    original_validate = train_plan.validate

    def slow_validate(task: str, values: dict) -> dict:  # both requests are past the status check here
        try:
            gate.wait(timeout=2)
        except threading.BrokenBarrierError:
            pass  # a serialised decide() never lets the second request get this far: that is the fix
        return original_validate(task, values)

    monkeypatch.setattr(train_plan, "validate", slow_validate)
    results: list[object] = []

    def approve(edits: dict) -> None:
        try:
            results.append(train_plan.decide(project, plan["id"], True, edits))
        except service.Invalid as e:
            results.append(e)

    threads = [threading.Thread(target=approve, args=(e,)) for e in ({"imgsz": 640}, {"imgsz": 960})]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    ok = [r for r in results if isinstance(r, dict)]
    assert len(STARTED) == 1, f"{len(STARTED)} trainings started for one plan: {STARTED}"
    assert len(ok) == 1, "the second approval of the same plan must be refused"
    stored = train_plan.get(project, plan["id"])["final"]
    assert stored["imgsz"] == STARTED[0]["imgsz"]


def test_a_newer_plan_hides_the_approved_one_from_the_pipeline(client: TestClient, project: str) -> None:  # noqa: F811
    first = _plan(client, project)
    client.post(f"/api/projects/{project}/train/plan/{first['id']}/decision", json={"approved": True})
    assert train_plan.approved_for_current(project)["id"] == first["id"]
    _plan(client, project)  # the human asks again: the pipeline must wait for that one, not rerun the old one
    assert train_plan.approved_for_current(project) is None
    # Reject cannot be sent twice either, and a rejected plan cannot be approved afterwards.
    latest = train_plan.latest(project)
    assert client.post(f"/api/projects/{project}/train/plan/{latest['id']}/decision",
                       json={"approved": False}).status_code == 200
    for body in ({"approved": False}, {"approved": True}):
        assert client.post(f"/api/projects/{project}/train/plan/{latest['id']}/decision", json=body).status_code == 400
    assert len(STARTED) == 1


# ---------- criterion 2: human edits ----------


BAD_EDITS = [{"epochs_max": 0}, {"patience": 0}, {"patience": 101}, {"imgsz": 640.5}, {"imgsz": 4096},
             {"architecture": ""}, {"architecture": "x" * 41}, {"architecture": "yolo11s.pt"},
             {"architecture": "../yolo11n"}, {"tiling": None, "architecture": "resnet18"}, {"approved": "maybe"}]


def test_more_bad_edits_leave_the_plan_open(client: TestClient, project: str) -> None:  # noqa: F811
    plan = _plan(client, project)
    for edit in BAD_EDITS:
        r = client.post(f"/api/projects/{project}/train/plan/{plan['id']}/decision", json={"approved": True, **edit})
        assert r.status_code in (400, 422), (edit, r.status_code, r.text)
    assert train_plan.get(project, plan["id"])["status"] == "proposed" and not STARTED


# ---------- criterion 3: Claude's answer ----------


BAD_ANSWERS = [{"architecture": "yolo11x"}, {"architecture": "unet_resnet34"}, {"imgsz": 4096},
               {"tiling": "always"}, {"epochs_max": "many"}, {"architecture": None}]


def test_claude_answer_outside_the_catalog_falls_back_to_the_default(client: TestClient, project: str,  # noqa: F811
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in BAD_ANSWERS:
        monkeypatch.setattr(agents, "plan_training", lambda *a, _b=bad, **k: llm.CallResult(
            data=_answer(**_b), cached=False, cost_usd=0.02, key_slot=3, model="stub"))
        plan = _plan(client, project)
        assert plan["source"] == "default" and plan["status"] == "proposed" and plan["error"], bad
        assert plan["proposed"] == train_plan.CATALOG["detection"]["default"] and not STARTED


def test_a_paid_answer_that_is_refused_still_shows_its_cost(client: TestClient, project: str,  # noqa: F811
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude answered (and was paid, llm._record_usage ran) but the answer is outside the catalog: the plan card
    shows 'default plan' and the plan's cost_usd is 0.0 although the call cost money."""
    monkeypatch.setattr(agents, "plan_training", lambda *a, **k: llm.CallResult(
        data=_answer(architecture="yolo11x"), cached=False, cost_usd=0.02, key_slot=3, model="stub"))
    plan = _plan(client, project)
    assert plan["source"] == "default"
    assert plan["cost_usd"] == pytest.approx(0.02), "the spent money is not recorded on the plan"


def test_claude_text_is_capped(client: TestClient, project: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(agents, "plan_training", lambda *a, **k: llm.CallResult(
        data=_answer(risks=[f"r{i}" for i in range(10)], reason="я" * 50), cached=False, cost_usd=0.0, key_slot=3,
        model="stub"))
    plan = _plan(client, project)
    assert len(plan["risks"]) == 4 and plan["reason"] == "я" * 50


# ---------- criterion 6: facts ----------


def test_detection_facts_are_cheap_on_2000_images(tmp_path: Path) -> None:
    images = [{"id": i, "file_name": f"images/train/{i}.jpg", "width": 1920, "height": 1080} for i in range(2000)]
    anns = [{"id": k, "image_id": k % 2000, "category_id": k % 3, "bbox": [10, 10, 5 + k % 300, 8 + k % 200]}
            for k in range(30000)]
    (tmp_path / "annotations.coco.json").write_text(json.dumps({"images": images, "annotations": anns}),
                                                    encoding="utf-8")
    t0 = time.perf_counter()
    f = train_plan._detection_facts(tmp_path, ["a", "b", "c"])
    assert time.perf_counter() - t0 < 2.0
    assert f["images"] == 2000 and f["boxes_per_class"] == {"a": 10000, "b": 10000, "c": 10000}


def test_detection_facts_on_an_empty_dataset(tmp_path: Path) -> None:
    (tmp_path / "annotations.coco.json").write_text(json.dumps({"images": [], "annotations": []}), encoding="utf-8")
    assert train_plan._detection_facts(tmp_path, ["a"]) == {"images": 0, "empty_images": 0,
                                                           "median_frame_side_px": 0, "boxes_per_class": {}}


def test_segmentation_facts_without_masks_and_with_ignore_pixels(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    assert train_plan._segmentation_facts(tmp_path, ["spill"]) == {"masks_sampled": 0}
    d = tmp_path / "masks" / "train"
    d.mkdir(parents=True)
    m = np.zeros((10, 10), np.uint8)
    m[0, :5] = 1
    m[1, :] = 255  # a value outside the classes must not break the counts
    cv2.imwrite(str(d / "a.png"), m)
    (d / "broken.png").write_bytes(b"not a png")
    f = train_plan._segmentation_facts(tmp_path, ["spill"])
    assert f["masks_sampled"] == 1 and f["mean_share_of_frame"]["spill"] == 0.05


def test_facts_error_does_not_block_the_plan(client: TestClient, project: str,  # noqa: F811
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """A dataset whose annotations file is missing: the engineer still answers (facts_error), nothing crashes."""
    pid = project  # the fixture's list_datasets says version 1; the real facts() reads its directory
    ds_dir = service.dataset_dir(pid, 1)
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "manifest.json").write_text(json.dumps({"classes": ["forklift"]}), encoding="utf-8")
    f = REAL_FACTS(pid)
    assert "facts_error" in f and f["dataset_version"] == 1


# ---------- criterion 4: the chosen arch and size reach the trainer and the package ----------


def test_segmentation_plan_trains_unet_resnet34_and_packages(client: TestClient,  # noqa: F811
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("needs torch")
    from cognitix.ml import segment
    from test_segmentation import SPEC, _roboflow_zip, _wait

    pid = client.post("/api/projects", json={"name": "", "prompt": "How much of the floor is wet?"}).json()["id"]
    assert client.put(f"/api/projects/{pid}/spec", json=SPEC).status_code == 200
    client.post(f"/api/projects/{pid}/photos", files=[("files", ("rf.zip", _roboflow_zip(), "application/zip"))])
    _wait(client, pid, "photos")
    assert client.post(f"/api/projects/{pid}/datasets").status_code == 200

    seen: list[dict] = []

    def engineer(p: str, system: str, text: str, schema: type, estimate_usd: float = 0.03) -> llm.CallResult:
        seen.append({"system": system, "text": text, "schema": schema.model_json_schema()})
        return llm.CallResult(data={"architecture": "unet_resnet34", "imgsz": 384, "tiling": "off", "epochs_max": 3,
                                    "patience": 3, "reason": "Varied floors.", "risks": []},
                              cached=False, cost_usd=0.01, key_slot=3, model="stub")

    monkeypatch.setattr(agents, "plan_training", engineer)
    plan = _plan(client, pid)
    assert plan["source"] == "claude" and plan["proposed"]["architecture"] == "unet_resnet34"
    assert plan["facts"]["masks"]["masks_sampled"] > 0 and "spill" in plan["facts"]["masks"]["mean_share_of_frame"]
    assert seen[0]["schema"]["properties"]["architecture"]["enum"] == ["unet_resnet18", "unet_resnet34"]

    calls: list[dict] = []
    original = segment.train_segmenter

    def tiny(ds_dir: Path, run_dir: Path, **kw: object) -> dict:
        calls.append(dict(kw))
        return original(ds_dir, run_dir, **{**kw, "imgsz": 64, "batch": 4, "device": "cpu", "pretrained": False})

    monkeypatch.setattr(segment, "train_segmenter", tiny)
    # The UI sends the whole form; tiling 'auto' would be refused for segmentation, 'off' is accepted.
    bad = client.post(f"/api/projects/{pid}/train/plan/{plan['id']}/decision", json={"approved": True, "tiling": "auto"})
    assert bad.status_code == 400
    r = client.post(f"/api/projects/{pid}/train/plan/{plan['id']}/decision",
                    json={"approved": True, **plan["proposed"]})
    assert r.status_code == 200, r.text
    result = _wait(client, pid, "train")["result"]
    assert calls[0]["arch"] == "unet_resnet34" and calls[0]["imgsz"] == 384
    run = ml_service._latest_train(pid)[1]
    assert run["arch"] == "unet_resnet34" and run["plan"]["final"]["architecture"] == "unet_resnet34"
    assert "resnet34" in run["base_weights"] or run["base_weights"] == "none"
    assert result["task"] == "segmentation"
    assert client.post(f"/api/projects/{pid}/package").status_code == 200
    pkg = _wait(client, pid, "package")["result"]
    assert pkg["task"] == "segmentation"

"""Training plans: Claude's ML engineer may only choose what the task can train, a human approves or edits the plan,
and training starts only with an approved plan of the current dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cognitix import agents, db, jobs, llm, ml_service, service, train_plan
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)

STARTED: list[dict] = []
VERSION = [1]  # the latest dataset version of the fixture project


def _answer(**over: object) -> dict:
    return {"architecture": "yolo11s", "imgsz": 960, "tiling": "on", "epochs_max": 250, "patience": 30,
            "reason": "Many boxes are tiny.", "risks": ["one camera only"], **over}


@pytest.fixture()
def project(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> str:  # noqa: F811
    """A detection project whose latest dataset version is `version[0]`; training jobs are recorded, not run."""
    pid = client.post("/api/projects", json={"name": "", "prompt": "Flag forklifts"}).json()["id"]
    VERSION[0] = 1

    def datasets(p: str) -> list[dict]:
        return [{"id": "ds", "version": VERSION[0], "stats": {"task": "detection", "boxes": 5, "train": 8, "val": 2}}]

    monkeypatch.setattr(service, "list_datasets", datasets)
    monkeypatch.setattr(train_plan, "facts", lambda p: {"task": "detection", "dataset_version": VERSION[0]})
    STARTED.clear()

    def fake_start(p: str, kind: str, params: dict) -> dict:
        STARTED.append({"kind": kind, **params})
        return {"id": f"job_{len(STARTED)}"}

    monkeypatch.setattr(jobs, "start", fake_start)
    monkeypatch.setattr(agents, "plan_training", lambda *a, **k: llm.CallResult(
        data=_answer(), cached=False, cost_usd=0.012, key_slot=3, model="stub"))
    return pid


def test_validate_only_allows_what_the_task_can_train() -> None:
    assert train_plan.validate("detection", {}) == train_plan.CATALOG["detection"]["default"]
    assert train_plan.validate("segmentation", {"architecture": "unet_resnet34", "imgsz": 384})["imgsz"] == 384
    for task, bad in [("detection", {"architecture": "unet_resnet18"}), ("detection", {"architecture": "yolo11x"}),
                      ("detection", {"imgsz": 512}), ("classification", {"imgsz": 640}),
                      ("classification", {"tiling": "on"}), ("segmentation", {"epochs_max": 0}),
                      ("segmentation", {"patience": 101}), ("detection", {"imgsz": "big"})]:
        with pytest.raises(service.Invalid):
            train_plan.validate(task, bad)
    with pytest.raises(service.Invalid):
        train_plan.catalog("pose")


def test_schema_lists_only_catalog_choices() -> None:
    props = train_plan._schema("segmentation").model_json_schema()["properties"]
    assert props["architecture"]["enum"] == ["unet_resnet18", "unet_resnet34"]
    assert props["imgsz"]["enum"] == [384, 512, 640]


def test_approved_plan_starts_training_with_the_human_edits(client: TestClient, project: str) -> None:  # noqa: F811
    plan = client.post(f"/api/projects/{project}/train/plan").json()
    assert plan["status"] == "proposed" and plan["source"] == "claude" and plan["current"]
    assert plan["proposed"] == {"architecture": "yolo11s", "imgsz": 960, "tiling": "on", "epochs_max": 250,
                                "patience": 30}
    assert plan["cost_usd"] == 0.012 and plan["risks"] == ["one camera only"]
    assert not STARTED, "proposing a plan trains nothing"

    r = client.post(f"/api/projects/{project}/train/plan/{plan['id']}/decision",
                    json={"approved": True, "imgsz": 640, "epochs_max": 120})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["plan"]["status"] == "approved" and set(d["plan"]["edited"]) == {"imgsz", "epochs_max"}
    assert d["plan"]["final"]["architecture"] == "yolo11s" and d["job"]["id"] == "job_1"
    assert STARTED == [{"kind": "train", "dataset_version": 1, "epochs": 120, "patience": 30, "max_hours": 12.0,
                        "tiling": "on", "arch": "yolo11s", "imgsz": 640, "plan_id": plan["id"]}]
    assert train_plan.approved_for_current(project)["id"] == plan["id"]
    # A decided plan cannot be decided again.
    again = client.post(f"/api/projects/{project}/train/plan/{plan['id']}/decision", json={"approved": True})
    assert again.status_code == 400 and len(STARTED) == 1


def test_bad_edits_are_refused_and_the_plan_stays_open(client: TestClient, project: str) -> None:  # noqa: F811
    plan = client.post(f"/api/projects/{project}/train/plan").json()
    for edit in ({"architecture": "unet_resnet18"}, {"architecture": "rm -rf"}, {"imgsz": 512}, {"tiling": "maybe"},
                 {"epochs_max": 5000}):
        r = client.post(f"/api/projects/{project}/train/plan/{plan['id']}/decision", json={"approved": True, **edit})
        assert r.status_code in (400, 422), (edit, r.text)
    assert train_plan.get(project, plan["id"])["status"] == "proposed" and not STARTED


def test_rejected_stale_and_superseded_plans_never_train(client: TestClient, project: str) -> None:  # noqa: F811
    first = client.post(f"/api/projects/{project}/train/plan").json()
    second = client.post(f"/api/projects/{project}/train/plan").json()
    # Only the latest plan can be approved.
    r = client.post(f"/api/projects/{project}/train/plan/{first['id']}/decision", json={"approved": True})
    assert r.status_code == 400
    assert client.post(f"/api/projects/{project}/train/plan/{second['id']}/decision",
                       json={"approved": False}).json()["plan"]["status"] == "rejected"
    third = client.post(f"/api/projects/{project}/train/plan").json()
    VERSION[0] = 2  # a new dataset version: the plan no longer applies
    assert not train_plan.get(project, third["id"])["current"]
    r = client.post(f"/api/projects/{project}/train/plan/{third['id']}/decision", json={"approved": True})
    assert r.status_code == 400 and "changed" in r.json()["message"]
    assert not STARTED
    assert client.post(f"/api/projects/{project}/train/plan/plan_nope/decision",
                       json={"approved": True}).status_code == 404


def test_without_claude_the_default_plan_still_waits_for_approval(client: TestClient, project: str,  # noqa: F811
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*a: object, **k: object) -> llm.CallResult:
        raise llm.LlmError("No API key for the engineer role")

    monkeypatch.setattr(agents, "plan_training", fail)
    plan = client.post(f"/api/projects/{project}/train/plan").json()
    assert plan["source"] == "default" and "No API key" in plan["error"] and plan["status"] == "proposed"
    assert plan["proposed"] == train_plan.CATALOG["detection"]["default"] and not STARTED


def test_out_of_range_numbers_from_claude_are_clamped(client: TestClient, project: str,  # noqa: F811
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agents, "plan_training", lambda *a, **k: llm.CallResult(
        data=_answer(epochs_max=99999, patience=0), cached=False, cost_usd=0.0, key_slot=3, model="stub"))
    plan = client.post(f"/api/projects/{project}/train/plan").json()
    assert plan["proposed"]["epochs_max"] == 1000 and plan["proposed"]["patience"] == 1


def test_training_without_a_plan_uses_the_task_defaults(client: TestClient, project: str,  # noqa: F811
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    r = client.post(f"/api/projects/{project}/train", json={"epochs": 50, "patience": 10, "tiling": "off"})
    assert r.status_code == 200, r.text
    assert STARTED[-1] == {"kind": "train", "dataset_version": 1, "epochs": 50, "patience": 10,
                                "max_hours": 12.0, "tiling": "off", "arch": "yolo11n", "imgsz": 640, "plan_id": None}
    st = client.get(f"/api/projects/{project}/train").json()
    assert [a["id"] for a in st["catalog"]["archs"]] == ["yolo11n", "yolo11s"] and "can_train" in st


def test_segmentation_facts_from_masks(tmp_path: Path) -> None:
    import cv2

    d = tmp_path / "masks" / "train"
    d.mkdir(parents=True)
    for i, share in enumerate([0.0, 0.005, 0.25, 0.5]):
        m = np.zeros((100, 100), np.uint8)
        m.flat[: int(share * 10000)] = 1
        cv2.imwrite(str(d / f"{i}.png"), m)
    f = train_plan._segmentation_facts(tmp_path, ["spill"])
    assert f["masks_sampled"] == 4 and f["images_with_class"]["spill"] == 0.75
    assert f["mean_share_of_frame"]["spill"] == pytest.approx((0.005 + 0.25 + 0.5) / 4, abs=1e-4)
    assert f["images_where_objects_cover_under_1pct"] == 0.25


def test_unet_resnet34_has_the_same_shapes() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from cognitix.ml import segment

    for arch in ("unet_resnet18", "unet_resnet34"):
        out = segment.build_unet(3, False, arch)(torch.zeros(1, 3, 64, 64))
        assert tuple(out.shape) == (1, 3, 64, 64)
    small = sum(p.numel() for p in segment.build_unet(2, False, "unet_resnet18").parameters())
    big = sum(p.numel() for p in segment.build_unet(2, False, "unet_resnet34").parameters())
    assert big > small


def test_plan_rows_do_not_show_up_as_training_runs(client: TestClient, project: str) -> None:  # noqa: F811
    client.post(f"/api/projects/{project}/train/plan")
    assert client.get(f"/api/projects/{project}/train").json()["runs"] == []
    assert db.one("SELECT COUNT(*) n FROM runs WHERE project_id=? AND kind='plan'", project)["n"] == 1
    with pytest.raises(service.Invalid):
        ml_service.start_training(project, arch="resnet18")  # a classifier on a detection project


def test_detection_facts_name_the_classes(tmp_path: Path) -> None:
    import json

    coco = {"images": [{"id": 1, "file_name": "a.jpg", "width": 2000, "height": 1000},
                       {"id": 2, "file_name": "b.jpg", "width": 2000, "height": 1000}],
            "annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
                            {"image_id": 1, "category_id": 0, "bbox": [0, 0, 400, 400]}],
            "categories": [{"id": 0, "name": "forklift"}, {"id": 1, "name": "helmet"}]}
    (tmp_path / "annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    f = train_plan._detection_facts(tmp_path, ["forklift", "helmet"])
    assert f["boxes_per_class"] == {"forklift": 1, "helmet": 1} and f["empty_images"] == 1
    assert f["median_frame_side_px"] == 2000
    # The 10-px helmet is 3.2 px at 640 and 4.8 px at 960: tiny at both sizes; the forklift is not.
    assert f["boxes_under_12px_at_640"] == 0.5 and f["boxes_under_12px_at_960"] == 0.5


def test_two_requests_at_once_pay_for_one_plan(client: TestClient, project: str,  # noqa: F811
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    calls: list[int] = []

    def slow(*a: object, **k: object) -> llm.CallResult:
        calls.append(1)
        time.sleep(0.5)
        return llm.CallResult(data=_answer(), cached=False, cost_usd=0.01, key_slot=3, model="stub")

    monkeypatch.setattr(agents, "plan_training", slow)
    got: list[str] = []
    threads = [threading.Thread(target=lambda: got.append(train_plan.propose(project)["id"])) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(calls) == 1 and len(set(got)) == 1
    assert train_plan.propose(project)["id"] != got[0]  # asked again later: a new plan


def test_the_pipeline_time_limit_reaches_the_approved_training(client: TestClient, project: str) -> None:  # noqa: F811
    plan = train_plan.propose(project, max_hours=2.0)
    train_plan.decide(project, plan["id"], True)
    assert STARTED[-1]["max_hours"] == 2.0


def test_bigger_yolo_runs_size_the_batch_to_the_gpu() -> None:
    assert ml_service.yolo_batch("yolo11n", 640, "0") == 16  # every measured run
    assert ml_service.yolo_batch("yolo11s", 960, "cpu") == 16
    assert ml_service.yolo_batch("yolo11s", 640, "0") == 0.6 and ml_service.yolo_batch("yolo11n", 960, "0") == 0.6

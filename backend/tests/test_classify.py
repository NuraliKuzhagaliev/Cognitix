"""Classification projects: Claude labels the zone crop, a human sets the class, ResNet18 trains, the package runs."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cognitix import agents, db, llm, service
from cognitix.ml import runtime
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)

SPEC = {"title": "Zone occupied", "task": "classification", "event": None, "question": None,
        "objects": [{"name": "occupied", "label_ru": "Занята", "description": "something stands in the zone"},
                    {"name": "free", "label_ru": "Свободна", "description": "the zone is empty"}]}
ZONE = {"points": [[0.55, 0.2], [0.95, 0.2], [0.95, 0.8], [0.55, 0.8]], "name": "Bay"}


def _photo(occupied: bool, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(110, 12, (240, 320, 3)), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (20, 60), (100, 180), (0, 200, 240), -1)  # a box OUTSIDE the zone on every photo
    if occupied:
        cv2.rectangle(img, (200, 70), (290, 180), (0, 200, 240), -1)  # inside the zone
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _wait(client: TestClient, pid: str, kind: str, timeout: float = 600) -> dict:  # noqa: F811
    end = time.time() + timeout
    while time.time() < end:
        jobs = [j for j in client.get(f"/api/projects/{pid}/jobs").json() if j["kind"] == kind]
        if jobs and jobs[0]["status"] in ("done", "failed"):
            assert jobs[0]["status"] == "done", jobs[0]["error"]
            return jobs[0]
        time.sleep(0.1)
    raise AssertionError(f"{kind} timed out")


def test_spec_needs_two_classes_and_keeps_the_task() -> None:
    assert service.task_of(None) == "detection" and service.task_of({"task": "weird"}) == "detection"
    with pytest.raises(service.Invalid, match="2 classes"):
        service.clean_spec({**SPEC, "objects": SPEC["objects"][:1]})
    assert service.clean_spec(SPEC)["task"] == "classification"
    assert service.class_region(ZONE) == [0.5, 0.15, 1.0, 0.85] and service.class_region(None) == [0, 0, 1, 1]


def test_classification_project_end_to_end(client: TestClient, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
                                           tmp_path: Path) -> None:
    from cognitix.ml import classify

    monkeypatch.setattr(classify, "PRETRAINED", False)  # no weight download in tests
    pid = client.post("/api/projects", json={"name": "", "prompt": "Is the bay occupied?"}).json()["id"]
    assert client.put(f"/api/projects/{pid}/spec", json=SPEC).status_code == 200
    labels = [i % 2 == 0 for i in range(24)]
    files = [("files", (f"p{i:02d}.jpg", _photo(occ, i), "image/jpeg")) for i, occ in enumerate(labels)]
    client.post(f"/api/projects/{pid}/photos", files=files)
    _wait(client, pid, "photos")
    assert client.put(f"/api/projects/{pid}/zone", json=ZONE).status_code == 200
    p = client.get(f"/api/projects/{pid}").json()
    assert p["task"] == "classification" and p["class_region"] == [0.5, 0.15, 1.0, 0.85]
    est = client.get(f"/api/projects/{pid}/labeling/estimate").json()
    assert est["per_frame_usd"] == agents.CLASSIFIER_ESTIMATE_USD and est["label_tiles"]["active"] is False
    assert client.post(f"/api/projects/{pid}/prelabel").status_code == 400, "no free box detector for classes"
    for agent in ("ml_engineer", "label_auditor"):  # both work on boxes, not on frame classes
        r = client.post(f"/api/projects/{pid}/agents/{agent}/start")
        assert r.status_code == 400 and "lassification" in r.json()["message"], r.text

    seen: list[tuple[int, int]] = []

    def fake_classify(project_id, jpeg, sha, classes, spec_version, request_text="", zoned=False):
        assert zoned, "Claude is told that grey means outside the zone"
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        seen.append(img.shape[:2])
        yellow = (img[:, :, 2] > 200).mean() > 0.1  # the zone crop shows the inside box only
        return llm.CallResult(data={"label": "occupied" if yellow else "free", "confidence": 0.9, "uncertain": False,
                                    "note": ""}, cached=False, cost_usd=0.001, key_slot=3, model="stub")

    monkeypatch.setattr(agents, "classify_frame", fake_classify)
    client.post(f"/api/projects/{pid}/labeling")
    job = _wait(client, pid, "label")
    assert job["result"]["frames"] == 24 and len(seen) == 24
    assert all(abs(w / h - (0.5 * 320) / (0.7 * 240)) < 0.05 for h, w in seen), "Claude sees the zone crop"

    frames = client.get(f"/api/projects/{pid}/frames").json()["frames"]
    for f in frames:
        detail = client.get(f"/api/projects/{pid}/frames/{f['id']}").json()
        assert len(detail["objects"]) == 1 and detail["objects"][0]["box"] == p["class_region"]
        r = client.post(f"/api/projects/{pid}/frames/{f['id']}/class", json={"cls": detail["objects"][0]["cls"]})
        assert r.status_code == 200 and r.json()["frame"]["status"] == "validated"
    # A human correction: the class changes, still one label on the frame.
    first = frames[0]["id"]
    other = "free" if client.get(f"/api/projects/{pid}/frames/{first}").json()["objects"][0]["cls"] == "occupied" \
        else "occupied"
    client.post(f"/api/projects/{pid}/frames/{first}/class", json={"cls": other})
    client.post(f"/api/projects/{pid}/frames/{first}/class", json={"cls": other})
    objs = [o for o in client.get(f"/api/projects/{pid}/frames/{first}").json()["objects"] if o["state"] != "rejected"]
    assert [o["cls"] for o in objs] == [other] and objs[0]["state"] == "corrected"
    client.post(f"/api/projects/{pid}/frames/{first}/class", json={"cls": "occupied" if other == "free" else "free"})

    ds = client.post(f"/api/projects/{pid}/datasets").json()
    st = ds["stats"]
    assert st["images"] == 24 and st["train"] + st["val"] == 24 and st["val"] >= 4
    assert st["per_class"]["occupied"]["val"] >= 1 and st["per_class"]["free"]["val"] >= 1
    ds_dir = service.dataset_dir(pid, ds["version"])
    crop = cv2.imread(str(next((ds_dir / "images").rglob("*.jpg"))))
    assert crop.shape[:2] == (168, 160), "the dataset stores the zone crop"
    assert np.abs(crop[2, 2].astype(int) - runtime.ZONE_FILL).max() < 12, "the margin outside the zone is greyed"
    # Boxes and frame classes are different labels: the task type is fixed once frames are labeled.
    r = client.put(f"/api/projects/{pid}/spec", json={**SPEC, "task": "detection"})
    assert r.status_code == 400 and "task type" in r.json()["message"]

    if importlib.util.find_spec("torch") is None:  # CI installs only the server requirements (requirements.txt)
        pytest.skip("training and packaging the classifier need torch (backend/requirements-ml.txt)")
    r = client.post(f"/api/projects/{pid}/train", json={"epochs": 8, "patience": 8})
    assert r.status_code == 200, r.text
    train = _wait(client, pid, "train")["result"]
    assert train["task"] == "classification" and train["epochs"] >= 1
    assert 0.0 <= train["metrics"]["accuracy"] <= 1.0 and set(train["metrics"]["per_class"]) == {"occupied", "free"}

    assert client.post(f"/api/projects/{pid}/package").status_code == 200
    res = _wait(client, pid, "package")["result"]
    assert res["task"] == "classification" and sum(res["edge_run"]["counts"].values()) == 24
    zpath = Path(db.loads(db.one("SELECT meta_json FROM runs WHERE project_id=? AND kind='package'", pid)["meta_json"])
                 ["path"])
    out = tmp_path / "pkg"
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(out)
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "busy.jpg").write_bytes(_photo(True, 99))
    proc = subprocess.run([sys.executable, str(out / "run.py"), "--images", str(photos)], capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "busy.jpg:" in proc.stdout and "1 image(s)" in proc.stdout

    # Every crop depends on the zone: redrawing it makes the dataset (and so training and package) stale.
    steps = {s["id"]: s["status"] for s in client.get(f"/api/projects/{pid}/pipeline").json()["steps"]}
    assert steps["dataset"] == "done" and steps["package"] == "done"
    moved = {**ZONE, "points": [[0.5, 0.2], [0.95, 0.2], [0.95, 0.8], [0.5, 0.8]]}
    assert client.put(f"/api/projects/{pid}/zone", json=moved).status_code == 200
    steps = {s["id"]: s["status"] for s in client.get(f"/api/projects/{pid}/pipeline").json()["steps"]}
    assert steps["dataset"] != "done" and steps["train"] != "done", steps


def _bright_classifier(path: Path) -> None:
    """An ONNX classifier with the package's interface (input "images" [1, 3, 224, 224], output "probs" [1, 2]) that
    says "occupied" when the crop is bright: enough to test the timeline logic. Built with the onnx helper, so the test
    does not need torch (CI installs only the server requirements)."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    from cognitix.ml.classify import IMGSZ

    w = np.array([[10 / 3, -10 / 3]] * 3, np.float32)  # mean of the 3 channel means x 10, as logits (+, -)
    graph = helper.make_graph(
        [helper.make_node("GlobalAveragePool", ["images"], ["pooled"]),
         helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
         helper.make_node("MatMul", ["flat", "w"], ["logits"]),
         helper.make_node("Softmax", ["logits"], ["probs"], axis=1)],
        "bright",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, IMGSZ, IMGSZ])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.flatten().tolist())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8  # readable by any onnxruntime of the last years
    onnx.save(model, str(path))


def test_state_timeline_on_a_video(tmp_path: Path) -> None:
    """A constant-output classifier would never change state; a real one flips once the zone fills."""
    onnx = tmp_path / "m.onnx"
    _bright_classifier(onnx)
    path = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(60):  # 3 s dark, one bright flash frame, then bright from 4 s
        bright = i >= 40 or i == 15
        writer.write(np.full((120, 160, 3), 220 if bright else 20, np.uint8))
    writer.release()
    res = runtime.run_classifier_video(onnx, ["occupied", "free"], path, per_second=10, confirm=3)
    assert [c["to"] for c in res["changes"]] == ["occupied"], "a one-frame flash does not flip the state"
    assert res["changes"][0]["t"] == pytest.approx(4.0, abs=0.11)
    assert res["seconds_per_class"]["free"] == pytest.approx(4.0, abs=0.11)


def test_zone_crop_greys_everything_outside_the_polygon() -> None:
    img = np.full((100, 200, 3), 255, np.uint8)
    crop = runtime.zone_crop(img, [0.0, 0.0, 1.0, 1.0], [[0, 0], [1, 0], [0, 1]])  # the upper-left triangle
    assert crop[5, 5].tolist() == [255] * 3 and crop[95, 195].tolist() == [runtime.ZONE_FILL] * 3
    part = runtime.zone_crop(img, [0.5, 0.5, 1.0, 1.0], [[0, 0], [0.9, 0], [0, 0.9]])
    assert part.shape[:2] == (50, 100) and (part == runtime.ZONE_FILL).all(), "region coords are the full frame's"
    assert img.min() == 255, "the source frame is not modified"
    assert runtime.zone_crop(img, None).shape == img.shape


def test_training_refuses_a_one_class_validation_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """A constant model scores 100% balanced accuracy on a one-class val set, so such a split is refused."""
    from cognitix import ml_service

    stats = {"train": 40, "val": 10, "per_class": {"occupied": {"train": 20, "val": 0}, "free": {"train": 20, "val": 10}}}
    monkeypatch.setattr(ml_service, "_latest_dataset", lambda pid: {"version": 1, "stats": stats})
    monkeypatch.setattr(service, "get_project", lambda pid: {"task": "classification"})
    with pytest.raises(service.Invalid, match="only one class"):
        ml_service.start_training("prj_x")

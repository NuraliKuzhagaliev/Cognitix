"""Free local pre-labeling: confident frames get detector proposals, uncertain ones stay for Claude and only they are
priced. The detector is stubbed (no weights download)."""

from __future__ import annotations

import json
import time

from fastapi.testclient import TestClient

from cognitix import db, demo, service, zeroshot
from test_route import client  # noqa: F401  (fixture: temp DB, demo video, stubbed planner and labeler)


def _wait(client: TestClient, job_id: str) -> dict:  # noqa: F811
    for _ in range(600):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "failed"):
            assert j["status"] == "done", j["error"]
            return j
        time.sleep(0.1)
    raise AssertionError("job timed out")


def _project_with_video(client: TestClient) -> str:  # noqa: F811
    pid = client.post("/api/projects", json={"name": "", "prompt": "Flag forklifts entering the walkway"}).json()["id"]
    client.post(f"/api/projects/{pid}/plan")
    job = client.post(f"/api/projects/{pid}/demo-video").json()
    _wait(client, job["id"])
    return pid


def test_confident_frames_are_free_and_uncertain_go_to_claude(client: TestClient, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(zeroshot, "available", lambda: True)
    seen: list[dict] = []

    def fake_detect(path, class_prompts):
        seen.append(class_prompts)
        fr = db.one("SELECT project_id, t FROM frames WHERE path=?", str(path))
        rank = db.one("SELECT COUNT(*) n FROM frames WHERE project_id=? AND t<?", fr["project_id"], fr["t"])["n"]
        if rank % 2 == 0:  # every other keyframe: one sure box -> confident
            return [zeroshot.Detection("forklift", [0.1, 0.2, 0.3, 0.5], 0.6, "forklift")], 5.0
        return [zeroshot.Detection("forklift", [0.5, 0.5, 0.7, 0.8], 0.15, "truck")], 5.0  # ambiguous

    monkeypatch.setattr(zeroshot, "detect", fake_detect)
    pid = _project_with_video(client)
    before = client.get(f"/api/projects/{pid}/labeling/estimate").json()
    assert before["prelabel"]["frames_todo"] == 16 and before["frames_to_pay"] == 16

    result = _wait(client, client.post(f"/api/projects/{pid}/prelabel").json()["id"])["result"]
    even = 8  # every other one of the 16 keyframes
    assert result["confident"] == even and result["to_claude"] == 16 - even
    assert seen[0] == {"forklift": ["forklift"]}, "planner spec without prompts falls back to the class id"

    after = client.get(f"/api/projects/{pid}/labeling/estimate").json()
    assert after["frames_to_pay"] == 16 - even + 3, "uncertain frames plus 3 check frames (a quarter of 8, at least 3)"
    assert after["prelabel"]["frames_todo"] == 0
    det = db.all_rows("SELECT * FROM objects WHERE project_id=? AND source='detector'", pid)
    assert len(det) == even and all(o["state"] == "proposed" for o in det)
    assert all(db.loads(o["provenance_json"])["agent"] == "detector" for o in det)

    assert after["frames_check"] == 3 and after["max_usd"] > after["estimate_usd"]

    # The stub detector's box is wrong, so Claude's check fails and every detector frame goes to Claude.
    job = _wait(client, client.post(f"/api/projects/{pid}/labeling").json()["id"])
    assert job["result"]["detector_check"] == {**job["result"]["detector_check"], "checked": 3, "exact": 0,
                                               "passed": False}
    assert db.one("SELECT COUNT(*) n FROM frames WHERE project_id=? AND status='pending'", pid)["n"] == 0
    assert db.one("SELECT COUNT(*) n FROM objects WHERE project_id=? AND source='detector'", pid)["n"] == 0
    # A second pre-label run has nothing to do.
    assert _wait(client, client.post(f"/api/projects/{pid}/prelabel").json()["id"])["result"]["frames"] == 0


def test_trusted_detector_saves_claude_frames(client: TestClient, monkeypatch) -> None:  # noqa: F811
    from cognitix import config
    truth = {r["frame"]: r["boxes"] for r in json.loads((config.DATA_DIR / "demo" / "warehouse_demo.gt.json").read_text())}
    monkeypatch.setattr(zeroshot, "available", lambda: True)

    def exact_detect(path, class_prompts):  # the detector agrees with the (stubbed) Claude labeler
        frame_no = db.one("SELECT frame_no FROM frames WHERE path=?", str(path))["frame_no"]
        return [zeroshot.Detection("forklift", [int(v * 1000) / 1000 for v in b], 0.7, "forklift")
                for b in truth[frame_no].values()], 1.0

    monkeypatch.setattr(zeroshot, "detect", exact_detect)
    pid = _project_with_video(client)
    _wait(client, client.post(f"/api/projects/{pid}/prelabel").json()["id"])
    est = client.get(f"/api/projects/{pid}/labeling/estimate").json()
    assert est["frames_selected"] == 0 and est["frames_check"] == 4, est

    from cognitix import agents
    calls: list[str] = []
    real = agents.label_frame
    monkeypatch.setattr(agents, "label_frame", lambda *a, **k: (calls.append(a[2]), real(*a, **k))[1])
    job = _wait(client, client.post(f"/api/projects/{pid}/labeling").json()["id"])
    assert job["result"]["detector_check"]["passed"] and len(calls) == 4, "Claude saw only the 4 check frames"
    assert db.one("SELECT COUNT(*) n FROM objects WHERE project_id=? AND source='claude'", pid)["n"] == 0
    after = client.get(f"/api/projects/{pid}/labeling/estimate").json()
    assert after["frames_to_pay"] == 0 and after["detector_check"]["passed"]


def test_detector_box_is_reviewed_like_any_proposal(client: TestClient, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(zeroshot, "available", lambda: True)
    monkeypatch.setattr(zeroshot, "detect",
                        lambda p, c: ([zeroshot.Detection("forklift", [0.1, 0.2, 0.3, 0.5], 0.7, "forklift")], 1.0))
    pid = _project_with_video(client)
    _wait(client, client.post(f"/api/projects/{pid}/prelabel").json()["id"])
    ob = db.one("SELECT id FROM objects WHERE project_id=? AND source='detector'", pid)
    r = client.post(f"/api/projects/{pid}/objects/{ob['id']}/accept").json()
    assert r["object"]["state"] == "accepted" and r["object"]["source"] == "detector"
    value = client.get(f"/api/projects/{pid}/value").json()
    assert value["detector_boxes_total"] == 16 and value["detector_accepted"] == 1


def test_prompts_are_cleaned_and_class_id_comes_first() -> None:
    spec = service.clean_spec({"objects": [{"name": "Hard Hat", "label_ru": "Каска", "description": "",
                                            "detector_prompts": ["Helmet", "hard hat", "<script>", "a" * 80]}]})
    assert spec["objects"][0]["prompts"] == ["hard hat", "helmet"]
    assert zeroshot.prompts_for(spec) == {"hard_hat": ["hard hat", "helmet"]}


def test_confidence_bands() -> None:
    sure = zeroshot.Detection("x", [0, 0, 1, 1], 0.5, "x")
    vague = zeroshot.Detection("x", [0, 0, 1, 1], 0.15, "x")
    assert zeroshot.is_confident([sure]) and not zeroshot.is_confident([sure, vague])
    assert not zeroshot.is_confident([]) and not zeroshot.is_confident([vague])
    same = zeroshot.Detection("x", [0.01, 0, 1, 1], 0.2, "y")
    assert zeroshot._dedupe([sure, same]) == [sure], "a synonym boxing the same object is dropped"
    assert demo.ZONE  # fixture module sanity

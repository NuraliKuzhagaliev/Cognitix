"""Free local pre-labeling: confident frames get detector proposals, uncertain ones stay for Claude and only they are
priced. The detector is stubbed (no weights download)."""

from __future__ import annotations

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
        frame_no = db.one("SELECT frame_no FROM frames WHERE path=?", str(path))["frame_no"]
        if frame_no % 2 == 0:  # even frames: one sure box -> confident
            return [zeroshot.Detection("forklift", [0.1, 0.2, 0.3, 0.5], 0.6, "forklift")], 5.0
        return [zeroshot.Detection("forklift", [0.5, 0.5, 0.7, 0.8], 0.15, "truck")], 5.0  # ambiguous

    monkeypatch.setattr(zeroshot, "detect", fake_detect)
    pid = _project_with_video(client)
    before = client.get(f"/api/projects/{pid}/labeling/estimate").json()
    assert before["prelabel"]["frames_todo"] == 16 and before["frames_to_pay"] == 16

    result = _wait(client, client.post(f"/api/projects/{pid}/prelabel").json()["id"])["result"]
    even = sum(1 for r in db.all_rows("SELECT frame_no FROM frames WHERE project_id=?", pid) if r["frame_no"] % 2 == 0)
    assert result["confident"] == even and result["to_claude"] == 16 - even
    assert seen[0] == {"forklift": ["forklift"]}, "planner spec without prompts falls back to the class id"

    after = client.get(f"/api/projects/{pid}/labeling/estimate").json()
    assert after["frames_to_pay"] == 16 - even and after["prelabel"]["frames_todo"] == 0
    det = db.all_rows("SELECT * FROM objects WHERE project_id=? AND source='detector'", pid)
    assert len(det) == even and all(o["state"] == "proposed" for o in det)
    assert all(db.loads(o["provenance_json"])["agent"] == "detector" for o in det)

    # Claude then labels only the uncertain frames; a second pre-label run has nothing to do.
    _wait(client, client.post(f"/api/projects/{pid}/labeling").json()["id"])
    assert db.one("SELECT COUNT(*) n FROM frames WHERE project_id=? AND status='pending'", pid)["n"] == 0
    claude_frames = db.one("SELECT COUNT(DISTINCT frame_id) n FROM objects WHERE project_id=? AND source='claude'", pid)["n"]
    assert claude_frames <= 16 - even
    assert _wait(client, client.post(f"/api/projects/{pid}/prelabel").json()["id"])["result"]["frames"] == 0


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

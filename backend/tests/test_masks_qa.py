"""QA regressions for masks from boxes: undo after a mask, a box moved while the segmenter runs, a broken frame in
the job, the masked count."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cognitix import masks, service
from test_classify import _wait
from test_masks import SPEC, _fake_segment, _photo
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)

@pytest.fixture(autouse=True)
def _segmenter_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model is faked in these tests; CI installs no ultralytics, which would make masks.available() False."""
    monkeypatch.setattr(masks, "available", lambda: True)


BOX = [110 / 320, 70 / 240, 210 / 320, 170 / 240]


def _project(client: TestClient, n: int = 2) -> tuple[str, list[dict]]:  # noqa: F811
    pid = client.post("/api/projects", json={"name": "", "prompt": "find crates"}).json()["id"]
    assert client.put(f"/api/projects/{pid}/spec", json=SPEC).status_code == 200
    client.post(f"/api/projects/{pid}/photos", files=[("files", (f"p{i}.jpg", _photo(), "image/jpeg")) for i in range(n)])
    _wait(client, pid, "photos")
    return pid, client.get(f"/api/projects/{pid}/frames").json()["frames"]


def test_undo_of_an_earlier_action_keeps_a_mask_made_later(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(masks, "segment_boxes", _fake_segment)
    pid, frames = _project(client)
    fid = frames[0]["id"]
    a = client.post(f"/api/projects/{pid}/frames/{fid}/objects", json={"cls": "crate", "box": BOX}).json()["object"]
    client.post(f"/api/projects/{pid}/objects/{a['id']}/correct", json={"cls": "crate"})  # a revision with mask=None
    r = client.post(f"/api/projects/{pid}/frames/{fid}/masks", json={"object_ids": [a["id"]]}).json()
    assert r["masks"] == 1
    back = client.post(f"/api/projects/{pid}/undo").json()  # undoes the class "correct", not the mask
    obj = {o["id"]: o for o in back["frame"]["objects"]}[a["id"]]
    assert obj["box"] == BOX
    assert obj["mask"], "the box did not change, so undoing an older decision must not wipe the newer mask"


def test_a_box_moved_while_the_segmenter_runs_does_not_get_the_old_mask(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    pid, frames = _project(client)
    fid = frames[0]["id"]
    a = client.post(f"/api/projects/{pid}/frames/{fid}/objects", json={"cls": "crate", "box": BOX}).json()["object"]
    moved_to = [0.0, 0.0, 0.2, 0.2]

    def slow_segment(image_bgr, boxes):
        out = _fake_segment(image_bgr, boxes)
        service.object_action(pid, a["id"], "correct", box=moved_to)  # the user drags the box during the model call
        return out

    monkeypatch.setattr(masks, "segment_boxes", slow_segment)
    service.make_frame_masks(pid, fid, [a["id"]])
    obj = service._snapshot(a["id"])
    assert obj["box"] == moved_to
    assert obj["mask"] is None, "a mask made from the old box must not be stored on the moved box"


def test_one_unreadable_frame_does_not_stop_the_masks_job(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(masks, "segment_boxes", _fake_segment)
    pid, frames = _project(client, 3)
    for f in frames:
        client.post(f"/api/projects/{pid}/frames/{f['id']}/objects", json={"cls": "crate", "box": BOX})
        client.post(f"/api/projects/{pid}/frames/{f['id']}/reviewed")
    first = min(frames, key=lambda f: f["t"])
    path = service.db.one("SELECT path FROM frames WHERE id=?", first["id"])["path"]
    with open(path, "wb") as fh:
        fh.write(b"not an image")
    client.post(f"/api/projects/{pid}/masks")
    job = _wait(client, pid, "masks")
    assert job["status"] == "done", f"job {job['status']}: {job.get('error')}"
    assert job["result"]["masks"] == 2 and job["result"]["frames"] == 2
    assert len(job["result"]["skipped_frames"]) == 1 and "cannot be read" in job["result"]["skipped_frames"][0]


def test_masked_count_is_not_larger_than_the_reviewed_box_count(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The UI shows "Masks: {objects_masked} of {accepted + corrected + added} boxes"."""
    monkeypatch.setattr(masks, "segment_boxes", _fake_segment)
    pid, frames = _project(client)
    fid = frames[0]["id"]
    oid = service.db.new_id("obj")
    ts = service.db.now()
    service.db.execute(  # a detector proposal, not yet reviewed
        "INSERT INTO objects(id, project_id, frame_id, cls, box_json, original_box_json, source, state, confidence, note, "
        "provenance_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        oid, pid, fid, "crate", service.db.dumps(BOX), service.db.dumps(BOX), "detector", "proposed", 0.9, None, None, ts, ts)
    c = client.post(f"/api/projects/{pid}/frames/{fid}/masks", json={}).json()["counts"]
    assert c["objects_masked"] <= c["objects_accepted"] + c["objects_corrected"] + c["objects_added"], c

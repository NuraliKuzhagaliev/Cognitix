"""Labeling large frames in tiles: windows, merging Claude's tile answers, the auto decision and the paid calls."""

from __future__ import annotations

import io
import json
import time
import zipfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cognitix import agents, db, labeltiles, llm
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)


def test_windows_only_for_large_frames() -> None:
    assert labeltiles.windows(1920, 1080) == [], "a Full HD frame is labeled whole"
    wins = labeltiles.windows(3840, 2160)
    assert len(wins) == 6 and all(x1 - x0 == labeltiles.TILE for x0, _, x1, _ in wins)


def test_merge_maps_tile_boxes_and_drops_duplicates() -> None:
    w, h = 3840, 2160
    win_a, win_b = (0, 0, 1536, 1536), (1152, 0, 2688, 1536)  # overlap 384 px
    # A small helmet at frame px (1200..1240, 100..140) is inside both tiles: one box must stay.
    helmet_a = {"label": "helmet", "confidence": 0.9, "box": [round(1200 / 1536 * 1000), round(100 / 1536 * 1000),
                                                              round(1240 / 1536 * 1000), round(140 / 1536 * 1000)]}
    helmet_b = {"label": "helmet", "confidence": 0.8, "box": [round(48 / 1536 * 1000), round(100 / 1536 * 1000),
                                                              round(88 / 1536 * 1000), round(140 / 1536 * 1000)]}
    # A person cut by tile A's right edge, whole on the full frame.
    person_full = {"label": "person", "confidence": 0.7, "box": [round(1400 / w * 1000), round(200 / h * 1000),
                                                                 round(1700 / w * 1000), round(900 / h * 1000)]}
    person_cut = {"label": "person", "confidence": 0.95, "box": [round(1400 / 1536 * 1000), round(200 / 1536 * 1000),
                                                                 1000, round(900 / 1536 * 1000)]}
    out = labeltiles.merge([person_full], [(win_a, [helmet_a, person_cut]), (win_b, [helmet_b])], w, h)
    by_cls = {o["label"]: o for o in out}
    assert sorted(o["label"] for o in out) == ["helmet", "person"]
    assert by_cls["person"]["confidence"] == 0.7, "the cut half gives way to the whole box"
    hb = by_cls["helmet"]["box"]
    assert abs(hb[0] / 1000 * w - 1200) < 4 and abs(hb[3] / 1000 * h - 140) < 4, "tile pixels -> frame 0..1000"


def test_tiny_share() -> None:
    assert labeltiles.tiny_share([], []) is None
    # 40 px on a 3840 frame -> ~10.7 px for Claude (tiny); 200 px -> 53 px (not tiny)
    assert labeltiles.tiny_share([(40, 40), (200, 200)], [3840, 3840]) == 0.5


def _photo(seed: int) -> bytes:
    img = np.full((2160, 3840, 3), 60 + seed * 30, np.uint8)
    cv2.rectangle(img, (1200, 100), (1240, 140), (0, 220, 255), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _wait(client: TestClient, pid: str, kind: str) -> dict:  # noqa: F811
    for _ in range(600):
        jobs = [j for j in client.get(f"/api/projects/{pid}/jobs").json() if j["kind"] == kind]
        if jobs and jobs[0]["status"] in ("done", "failed"):
            return jobs[0]
        time.sleep(0.05)
    raise AssertionError(f"{kind} timed out")


def test_tiled_labeling_end_to_end(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    pid = client.post("/api/projects", json={"name": "Far", "prompt": "Find forklifts"}).json()["id"]
    client.post(f"/api/projects/{pid}/plan")  # stubbed spec: class "forklift"
    # A COCO archive: one 4K photo with a tiny reviewed-later box (the evidence for "auto"), two unlabeled photos.
    doc = {"images": [{"id": i, "file_name": f"p{i}.jpg", "width": 3840, "height": 2160} for i in (1, 2, 3)],
           "categories": [{"id": 1, "name": "forklift"}],
           "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1200, 100, 40, 40]}]}
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as zf:
        zf.writestr("_annotations.coco.json", json.dumps(doc))
        for i in (1, 2, 3):
            zf.writestr(f"p{i}.jpg", _photo(i))
    job = client.post(f"/api/projects/{pid}/photos", data={"labels_reviewed": "false"},
                      files=[("files", ("far.zip", bio.getvalue(), "application/zip"))]).json()
    assert _wait(client, pid, "photos")["status"] == "done", job

    est = client.get(f"/api/projects/{pid}/labeling/estimate").json()
    plan = est["label_tiles"]
    assert plan["mode"] == "auto" and plan["active"] and plan["reason"] == "tiny_objects" and plan["tiles_per_frame"] == 6
    assert est["frames_to_pay"] == 2 and est["per_frame_usd"] == pytest.approx(agents.LABELER_ESTIMATE_USD * 7)

    calls: list[tuple[int, int]] = []

    def fake_label(project_id, jpeg, sha, classes, spec_version, size, request_text=""):
        calls.append(size)
        w, h = size
        # Every image "contains" the helmet-sized forklift only when it is a tile (whole frames are too small).
        objs = [] if ":tile:" not in sha or not sha.endswith(":0,0,1536,1536") else [
            {"label": "forklift", "box": [781, 65, 807, 91], "confidence": 0.9, "uncertain": False, "note": ""}]
        return llm.CallResult(data={"objects": objs, "frame_note": ""}, cached=False, cost_usd=0.01, key_slot=3,
                              model="stub")

    monkeypatch.setattr(agents, "label_frame", fake_label)
    client.post(f"/api/projects/{pid}/labeling")
    j = _wait(client, pid, "label")
    assert j["status"] == "done", j["error"]
    assert len(calls) == 2 * 7, "two pending frames: whole frame + 6 tiles each"
    assert j["result"]["cost_usd"] == pytest.approx(0.14)
    boxes = [db.loads(o["box_json"]) for o in db.all_rows(
        "SELECT box_json FROM objects WHERE project_id=? AND source='claude'", pid)]
    assert len(boxes) == 2
    for b in boxes:  # the tile box mapped back to the 4K frame: x ~1200 px, y ~100 px
        assert abs(b[0] * 3840 - 1200) < 6 and abs(b[1] * 2160 - 100) < 6

    # "off" labels whole frames only and the estimate drops back to one call per frame.
    assert client.put(f"/api/projects/{pid}/labeling/tiles", json={"mode": "off"}).json()["active"] is False
    assert client.put(f"/api/projects/{pid}/labeling/tiles", json={"mode": "sideways"}).status_code == 422


def test_auto_uses_the_detector_sizes_even_without_stored_boxes(client: TestClient) -> None:  # noqa: F811
    from cognitix import service

    pid = client.post("/api/projects", json={"name": "Far", "prompt": "Find forklifts"}).json()["id"]
    files = [("files", (f"p{i}.jpg", _photo(i), "image/jpeg")) for i in (1, 2)]
    client.post(f"/api/projects/{pid}/photos", files=files)
    assert _wait(client, pid, "photos")["status"] == "done"
    assert service.label_tiles_plan(pid)["reason"] == "no_boxes_yet"
    # The free detector saw 10 boxes on frames it was not sure about, 6 of them tiny for Claude.
    db.set_setting(f"label_tiles_evidence:{pid}", {"boxes": 10, "tiny": 6})
    plan = service.label_tiles_plan(pid)
    assert plan["active"] and plan["reason"] == "tiny_objects" and plan["tiny_share"] == 0.6
    db.set_setting(f"label_tiles_evidence:{pid}", {"boxes": 10, "tiny": 1})
    assert service.label_tiles_plan(pid)["reason"] == "large_objects"

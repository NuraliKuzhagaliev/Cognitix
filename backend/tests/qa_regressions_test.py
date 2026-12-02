"""QA regression tests (independent review, 2026-12-02).

Each test pins a bug found in review against the running 16:16 server build; all are fixed in the current code.
No Claude spend: the planner/labeler are stubbed by the `client` fixture from test_route.
"""

from __future__ import annotations

import zipfile

import pytest
from fastapi.testclient import TestClient

from cognitix import agents, llm

from test_route import SPEC, _wait, client  # noqa: F401  (fixture re-export)


def _project_with_video(client: TestClient, spec: dict | None = None) -> tuple[str, list[dict]]:
    pid = client.post("/api/projects", json={"name": "qa", "prompt": "qa"}).json()["id"]
    client.put(f"/api/projects/{pid}/spec", json=spec or SPEC)
    client.post(f"/api/projects/{pid}/demo-video")
    _wait(client, pid, "ingest")
    return pid, client.get(f"/api/projects/{pid}/frames").json()["frames"]


def _add_box(client: TestClient, pid: str, fid: str) -> dict:
    r = client.post(f"/api/projects/{pid}/frames/{fid}/objects", json={"cls": "forklift", "box": [0.1, 0.1, 0.3, 0.3]})
    assert r.status_code == 200, r.text
    return r.json()["object"]


def _object(client: TestClient, pid: str, fid: str, oid: str) -> dict | None:
    objs = client.get(f"/api/projects/{pid}/frames/{fid}").json()["objects"]
    return next((o for o in objs if o["id"] == oid), None)


def test_dataset_zip_data_yaml_is_portable(client: TestClient) -> None:
    pid, frames = _project_with_video(client)
    _add_box(client, pid, frames[0]["id"])
    ds = client.post(f"/api/projects/{pid}/datasets").json()
    from cognitix import config

    p = config.DATA_DIR / "qa.zip"
    p.write_bytes(client.get(ds["download_url"]).content)
    with zipfile.ZipFile(p) as zf:
        yaml = zf.read("data.yaml").decode()
    assert "path: ." in yaml and ":/" not in yaml, yaml


# regression: object_action does not check that the object belongs to {pid} (fixed in code after 16:28)
def test_object_action_through_foreign_project_url_changes_nothing(client: TestClient) -> None:
    pid_a, frames_a = _project_with_video(client)
    pid_b = client.post("/api/projects", json={"name": "b", "prompt": "b"}).json()["id"]
    obj = _add_box(client, pid_a, frames_a[0]["id"])
    r = client.post(f"/api/projects/{pid_b}/objects/{obj['id']}/correct", json={"box": [0.5, 0.5, 0.7, 0.7]})
    assert r.status_code == 404
    assert _object(client, pid_a, frames_a[0]["id"], obj["id"])["box"] == [0.1, 0.1, 0.3, 0.3]


# regression: undo after a new video upload hits a deleted frame -> 500 (fixed in code after 16:28)
def test_undo_after_video_replaced_is_not_a_server_error(client: TestClient) -> None:
    pid, frames = _project_with_video(client)
    _add_box(client, pid, frames[0]["id"])
    client.post(f"/api/projects/{pid}/demo-video")
    _wait(client, pid, "ingest")
    r = client.post(f"/api/projects/{pid}/undo")
    assert r.status_code in (200, 400)


# regression: undo of 'add' leaves an unreviewed (pending) frame validated and empty (fixed in code after 16:28)
def test_undo_add_on_pending_frame_restores_pending(client: TestClient) -> None:
    pid, frames = _project_with_video(client)
    fid = frames[0]["id"]
    assert frames[0]["status"] == "pending"
    _add_box(client, pid, fid)
    client.post(f"/api/projects/{pid}/undo")
    assert client.get(f"/api/projects/{pid}/frames/{fid}").json()["status"] == "pending"


# regression: undo of 'mark reviewed' on an empty proposed frame is re-validated at once (fixed in code after 16:28)
def test_undo_mark_reviewed_on_empty_frame(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def empty_label(pid, jpeg, sha, classes, spec_version, size, request_text=""):
        return llm.CallResult(data={"objects": [], "frame_note": ""}, cached=False, cost_usd=0.0, key_slot=2,
                              model="stub")

    monkeypatch.setattr(agents, "label_frame", empty_label)
    pid, frames = _project_with_video(client)
    client.post(f"/api/projects/{pid}/labeling")
    _wait(client, pid, "label")
    fid = frames[0]["id"]
    assert client.get(f"/api/projects/{pid}/frames/{fid}").json()["status"] == "proposed"
    assert client.post(f"/api/projects/{pid}/frames/{fid}/reviewed").status_code == 200
    client.post(f"/api/projects/{pid}/undo")
    assert client.get(f"/api/projects/{pid}/frames/{fid}").json()["status"] == "proposed"


# regression: zone points with <2 coordinates -> IndexError -> 500 (fixed in code after 16:28)
def test_zone_with_malformed_points_is_400(client: TestClient) -> None:
    pid = client.post("/api/projects", json={"name": "z", "prompt": "z"}).json()["id"]
    r = client.put(f"/api/projects/{pid}/zone", json={"points": [[0.1], [0.2], [0.3]]})
    assert r.status_code in (400, 422)


# regression: non-numeric rule values -> ValueError -> 500 (fixed in code after 16:28)
def test_rule_with_non_numeric_value_is_400(client: TestClient) -> None:
    pid = client.post("/api/projects", json={"name": "r", "prompt": "r"}).json()["id"]
    r = client.put(f"/api/projects/{pid}/rule", json={"min_outside_frames": "abc"})
    assert r.status_code in (400, 422)


# regression: renaming a class in the spec silently drops all verified boxes from export (fixed in code after 16:28)
def test_class_rename_after_review_keeps_boxes_or_is_refused(client: TestClient) -> None:
    pid, frames = _project_with_video(client)
    _add_box(client, pid, frames[0]["id"])
    renamed = {**SPEC, "objects": [{**SPEC["objects"][0], "name": "Погрузчик"}]}
    r = client.put(f"/api/projects/{pid}/spec", json=renamed)
    if r.status_code == 200:
        ds = client.post(f"/api/projects/{pid}/datasets").json()
        assert ds["stats"]["boxes"] == 1, ds["stats"]

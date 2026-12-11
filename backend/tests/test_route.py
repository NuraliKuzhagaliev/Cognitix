"""The core route end to end, through HTTP, with a stubbed labeler (no Claude spend):
create project -> describe -> upload video -> proposals on keyframes -> fix a box -> export -> reload.
Then zone -> tracks -> events, and a zone change re-checks events on cached tracks."""

from __future__ import annotations

import functools
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cognitix import agents, config, db, demo, llm, service

SPEC = {
    "title": "Погрузчики в пешеходной зоне",
    "objects": [{"name": "forklift", "label_ru": "Погрузчик", "description": "вилочный погрузчик"}],
    "event": {"type": "zone_entry", "subject": "forklift", "zone_name": "Пешеходная зона",
              "interpretation": "точка у пола переходит снаружи внутрь", "ignore": ["стоянка"],
              "anchor": "bottom_center", "min_outside_frames": 2, "min_inside_frames": 2, "cooldown_s": 5},
    "expected_output": "события с таймкодом", "question": None, "assumptions": [],
}


@functools.lru_cache(maxsize=1)
def _rendered_demo() -> Path:
    """The demo video is rendered once per test process (about 20 s) and copied for each test."""
    return demo.render(Path(tempfile.mkdtemp(prefix="cognitix-demo-")) / "warehouse_demo.mp4")


def _demo_copy(folder: Path) -> Path:
    src = _rendered_demo()
    folder.mkdir(parents=True, exist_ok=True)
    for f in (src, src.with_suffix(".gt.json")):
        shutil.copy2(f, folder / f.name)
    return folder / src.name


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.sqlite3")
    db.init(tmp_path / "test.sqlite3")
    video_path = _demo_copy(tmp_path / "demo")
    truth = {r["frame"]: r["boxes"] for r in json.loads(video_path.with_suffix(".gt.json").read_text())}
    monkeypatch.setattr(demo, "ensure_demo_video", lambda _p: video_path)

    def fake_plan(pid, prompt, jpeg):
        return SPEC, llm.CallResult(data=SPEC, cached=False, cost_usd=0.0, key_slot=1, model="stub")

    def fake_label(pid, jpeg, sha, classes, spec_version, size, request_text=''):
        frame = db.one("SELECT frame_no FROM frames WHERE sha=?", sha)["frame_no"]
        objs = [{"label": "forklift", "box": [int(v * 1000) for v in b], "confidence": 0.9 if k == "A" else 0.5,
                 "uncertain": k == "B", "note": ""} for k, b in truth[frame].items()]
        return llm.CallResult(data={"objects": objs, "frame_note": ""}, cached=False, cost_usd=0.0, key_slot=2,
                              model="stub")

    monkeypatch.setattr(agents, "plan", fake_plan)
    monkeypatch.setattr(agents, "label_frame", fake_label)
    from cognitix.api import app

    with TestClient(app) as c:
        yield c


def _wait(client: TestClient, pid: str, kind: str) -> dict:
    for _ in range(600):
        jobs = [j for j in client.get(f"/api/projects/{pid}/jobs").json() if j["kind"] == kind]
        if jobs and jobs[0]["status"] in ("done", "failed"):
            assert jobs[0]["status"] == "done", jobs[0]["error"]
            return jobs[0]
        time.sleep(0.1)
    raise AssertionError(f"job {kind} timed out")


def test_core_route(client: TestClient) -> None:
    pid = client.post("/api/projects", json={"name": "", "prompt": "Отмечай моменты, когда погрузчик въезжает в "
                                              "пешеходную зону. Стоящий рядом погрузчик событием не считай."}).json()["id"]
    assert client.post(f"/api/projects/{pid}/plan").json()["project"]["spec"]["objects"][0]["name"] == "forklift"
    client.post(f"/api/projects/{pid}/demo-video")
    _wait(client, pid, "ingest")
    est = client.get(f"/api/projects/{pid}/labeling/estimate").json()
    assert est["frames_selected"] == 16 and est["estimate_usd"] > 0

    client.post(f"/api/projects/{pid}/labeling")
    _wait(client, pid, "label")
    data = client.get(f"/api/projects/{pid}/frames").json()
    assert data["queue"], "frames with uncertain proposals must be queued"
    first = client.get(f"/api/projects/{pid}/frames/{data['queue'][0]}").json()
    assert first["disputed"], "disputed frames come first"

    # Fix one box, accept the rest, on every frame.
    fixed_id = None
    for fid in data["queue"]:
        frame = client.get(f"/api/projects/{pid}/frames/{fid}").json()
        for ob in frame["objects"]:
            if fixed_id is None:
                b = ob["box"]
                r = client.post(f"/api/projects/{pid}/objects/{ob['id']}/correct",
                                json={"box": [b[0] + 0.01, b[1], b[2] + 0.01, b[3]]})
                assert r.status_code == 200 and r.json()["object"]["state"] == "corrected"
                fixed_id = ob["id"]
            else:
                client.post(f"/api/projects/{pid}/objects/{ob['id']}/accept")
    # Undo / redo of the last action works.
    assert client.post(f"/api/projects/{pid}/undo").status_code == 200

    ds = client.post(f"/api/projects/{pid}/datasets").json()
    assert ds["version"] == 1 and ds["stats"]["corrected"] == 1 and ds["stats"]["val"] >= 1
    zip_bytes = client.get(ds["download_url"]).content
    zpath = config.DATA_DIR / "ds.zip"
    zpath.write_bytes(zip_bytes)
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        assert "data.yaml" in names and "annotations.coco.json" in names
        manifest = json.loads(zf.read("manifest.json"))
        fixed = next(o for o in manifest["objects"] if o["object_id"] == fixed_id)
        assert fixed["original_box"] != fixed["box"] and fixed["source"] == "claude"

    # "Reload": a fresh read returns the saved correction and its history.
    obj_frame = next(f for f in client.get(f"/api/projects/{pid}/frames").json()["frames"]
                     if any(o["id"] == fixed_id for o in client.get(f"/api/projects/{pid}/frames/{f['id']}").json()["objects"]))
    again = client.get(f"/api/projects/{pid}/frames/{obj_frame['id']}").json()
    assert any(h["action"] == "correct" for h in again["history"])

    # Zone + tracks + events: A enters twice, parked B never.
    zone = [list(p) for p in demo.ZONE]
    client.put(f"/api/projects/{pid}/zone", json={"points": zone})
    client.post(f"/api/projects/{pid}/tracks")
    _wait(client, pid, "track")
    events = client.get(f"/api/projects/{pid}/events").json()
    assert len(events) == 2, events
    # Moving the zone away re-checks on cached tracks: no events, no tracking job.
    r = client.put(f"/api/projects/{pid}/zone", json={"points": [[0.0, 0.5], [0.05, 0.5], [0.05, 0.6]]}).json()
    assert r["recheck"]["events"] == 0


def test_corrupted_video_is_reported(client: TestClient) -> None:
    pid = client.post("/api/projects", json={"name": "x", "prompt": "y"}).json()["id"]
    r = client.post(f"/api/projects/{pid}/video", files={"file": ("broken.mp4", b"not a video at all", "video/mp4")})
    assert r.status_code == 200
    job = None
    for _ in range(100):
        job = client.get(f"/api/projects/{pid}/jobs").json()[0]
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert job and job["status"] == "failed"
    assert service.get_project(pid)["video"]["status"] == "error"


def test_budget_limit_blocks_spend(client: TestClient) -> None:
    pid = client.post("/api/projects", json={"name": "x", "prompt": "y"}).json()["id"]
    client.patch(f"/api/projects/{pid}", json={"budget_limit_usd": 0.01})
    with pytest.raises(llm.BudgetExceeded):
        llm.check_budget("labeler", pid, 0.03)

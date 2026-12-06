"""Several videos in one project: joined on the server, clip boundaries become cuts, more clips can be added later."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cognitix import config, db
from test_ml_runtime import write_video
from test_route import _wait, client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="joining clips needs ffmpeg")


def _new(client: TestClient) -> str:  # noqa: F811
    pid = client.post("/api/projects", json={"name": "Clips", "prompt": "Find forklifts"}).json()["id"]
    client.post(f"/api/projects/{pid}/plan")  # stubbed planner: spec with "forklift"
    return pid


def _files(*paths: Path) -> list[tuple[str, tuple[str, bytes, str]]]:
    return [("files", (p.name, p.read_bytes(), "video/mp4")) for p in paths]


def _last_ingest(client: TestClient, pid: str) -> dict:  # noqa: F811
    """The newest ingest job once it has finished, failed or not (test_route._wait asserts success)."""
    for _ in range(600):
        job = [j for j in client.get(f"/api/projects/{pid}/jobs").json() if j["kind"] == "ingest"][0]
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.1)
    raise AssertionError("ingest timed out")


def _frames(client: TestClient, pid: str) -> list[dict]:  # noqa: F811
    return client.get(f"/api/projects/{pid}/frames").json()["frames"]


def test_two_clips_become_one_timeline_with_a_cut(client: TestClient, tmp_path: Path) -> None:  # noqa: F811
    a = write_video(tmp_path / "dock_a.mp4", frames=50, size=(320, 240), fps=10.0)
    b = write_video(tmp_path / "dock_b.mp4", frames=30, size=(480, 270), fps=15.0)  # other size and rate
    pid = _new(client)
    r = client.post(f"/api/projects/{pid}/videos", files=_files(a, b))
    assert r.status_code == 200, r.text
    _wait(client, pid, "ingest")

    p = client.get(f"/api/projects/{pid}").json()
    v = p["video"]
    assert v["status"] == "ready" and [c["name"] for c in v["clips"]] == ["dock_a.mp4", "dock_b.mp4"]
    assert (v["info"]["width"], v["info"]["height"], v["info"]["fps"]) == (320, 240, 10.0), "the first clip sets the frame"
    a_clip, b_clip = v["clips"]
    assert a_clip["frames"] == 50 and b_clip["start_frame"] == 50 and b_clip["frames"] == 20, "15 fps -> 10 fps"
    assert v["info"]["frame_count"] == 70 and p["cuts"] == [5.0]
    assert b_clip["source"] == {"width": 480, "height": 270, "fps": 15.0}

    frames = _frames(client, pid)
    in_a = [f for f in frames if f["frame_no"] < 50]
    in_b = [f for f in frames if f["frame_no"] >= 50]
    assert len(in_a) >= config.MIN_CLIP_KEYFRAMES and len(in_b) >= config.MIN_CLIP_KEYFRAMES, "every clip is sampled"
    assert client.get(f"/api/projects/{pid}/video/preview").status_code == 200
    jpeg = client.get(f"/api/projects/{pid}/video/frame", params={"frame_no": 60})
    assert jpeg.status_code == 200 and jpeg.content[:2] == b"\xff\xd8"
    assert not list((config.DATA_DIR / "projects" / pid / "uploads").rglob("*.mp4")), "uploads are cleaned up"


def test_more_clips_are_added_without_touching_labeled_frames(client: TestClient, tmp_path: Path) -> None:  # noqa: F811
    pid = _new(client)
    single = write_video(tmp_path / "first.mp4", frames=40, size=(320, 240), fps=10.0)
    client.post(f"/api/projects/{pid}/video", files=[("file", ("first.mp4", single.read_bytes(), "video/mp4"))])
    _wait(client, pid, "ingest")
    # A human box on one frame: it must survive the append.
    fid = _frames(client, pid)[0]["id"]
    added = client.post(f"/api/projects/{pid}/frames/{fid}/objects", json={"cls": "forklift", "box": [0.1, 0.1, 0.4, 0.5]})
    assert added.status_code == 200, added.text
    before = {f["id"]: (f["frame_no"], f["status"]) for f in _frames(client, pid)}
    client.put(f"/api/projects/{pid}/cuts", json={"cuts": [2.0]})

    more = write_video(tmp_path / "second.mp4", frames=30, size=(320, 240), fps=10.0)
    r = client.post(f"/api/projects/{pid}/videos", files=_files(more), data={"append": "true"})
    assert r.status_code == 200, r.text
    job = _last_ingest(client, pid)
    assert job["status"] == "done", job["error"]
    assert job["result"]["added_clips"] == 1 and job["result"]["clips"] == 2

    p = client.get(f"/api/projects/{pid}").json()
    assert [c["name"] for c in p["video"]["clips"]] == ["first.mp4", "second.mp4"]
    assert p["cuts"] == [2.0, 4.0], "the user's cut is kept, the new join is added"
    after = {f["id"]: (f["frame_no"], f["status"]) for f in _frames(client, pid)}
    assert all(after[k] == v for k, v in before.items()), "existing frames keep their numbers and status"
    new = [no for k, (no, _) in after.items() if k not in before]
    assert len(new) >= config.MIN_CLIP_KEYFRAMES and all(40 <= no < 70 for no in new), "keyframes only from the new clip"
    assert db.one("SELECT COUNT(*) n FROM objects WHERE project_id=?", pid)["n"] == 1
    assert not list((config.DATA_DIR / "projects" / pid).glob("source.mp4")), "the old single video is replaced"


def test_bad_uploads_are_refused(client: TestClient, tmp_path: Path) -> None:  # noqa: F811
    pid = _new(client)
    clip = write_video(tmp_path / "a.mp4", frames=10, size=(160, 120))
    r = client.post(f"/api/projects/{pid}/videos", files=_files(clip) + [("files", ("notes.txt", b"x", "text/plain"))])
    assert r.status_code == 400 and "notes.txt" in r.json()["message"]
    r = client.post(f"/api/projects/{pid}/videos", files=_files(clip), data={"append": "true"})
    assert r.status_code == 400 and "first" in r.json()["message"], "nothing to append to yet"
    r = client.post(f"/api/projects/{pid}/videos", files=_files(*[clip] * (config.MAX_CLIPS + 1)))
    assert r.status_code == 400 and str(config.MAX_CLIPS) in r.json()["message"]
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video at all")
    client.post(f"/api/projects/{pid}/videos", files=_files(clip, broken))
    job = _last_ingest(client, pid)
    assert job["status"] == "failed" and "broken.mp4" in job["error"]
    assert client.get(f"/api/projects/{pid}").json()["video"]["status"] == "error"


def test_failed_append_leaves_the_project_as_it_was(client: TestClient, tmp_path: Path,  # noqa: F811
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from cognitix import video

    pid = _new(client)
    a, b = (write_video(tmp_path / f"{n}.mp4", frames=30, size=(320, 240)) for n in "ab")
    client.post(f"/api/projects/{pid}/videos", files=_files(a, b))
    _wait(client, pid, "ingest")
    before = client.get(f"/api/projects/{pid}").json()["video"]
    frames_before = {f["id"] for f in _frames(client, pid)}

    def broken(*_a, **_k):
        raise video.VideoError("Could not extract frames from the video.")

    monkeypatch.setattr(video, "select_keyframes", broken)  # fails after the new clip was converted and joined
    client.post(f"/api/projects/{pid}/videos", files=_files(write_video(tmp_path / "c.mp4", frames=30, size=(320, 240))),
                data={"append": "true"})
    assert _last_ingest(client, pid)["status"] == "failed"
    after = client.get(f"/api/projects/{pid}").json()["video"]
    assert after["path"] == before["path"] and after["status"] == "ready" and len(after["clips"]) == 2
    assert {f["id"] for f in _frames(client, pid)} == frames_before
    d = config.DATA_DIR / "projects" / pid
    assert sorted(p.name for p in (d / "clips").glob("*.mp4")) == ["00.mp4", "01.mp4"]
    assert [p.name for p in d.glob("source-*clips.mp4")] == [Path(before["path"]).name]


def test_total_length_is_capped(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(config, "MAX_VIDEO_TOTAL_S", 6)
    pid = _new(client)
    a, b = (write_video(tmp_path / f"{n}.mp4", frames=40, size=(320, 240), fps=10.0) for n in "ab")
    client.post(f"/api/projects/{pid}/videos", files=_files(a, b))
    job = _last_ingest(client, pid)
    assert job["status"] == "failed" and "min" in job["error"]
    assert not list((config.DATA_DIR / "projects" / pid / "clips").glob("*.mp4")), "nothing converted"


def test_one_media_change_at_a_time(client: TestClient, tmp_path: Path) -> None:  # noqa: F811
    from cognitix import service

    pid = _new(client)
    clip = write_video(tmp_path / "a.mp4", frames=10, size=(160, 120))
    with service._media_change(pid):  # another upload to this project is being saved
        for url, files in ((f"/api/projects/{pid}/videos", _files(clip, clip)),
                           (f"/api/projects/{pid}/video", [("file", ("a.mp4", clip.read_bytes(), "video/mp4"))])):
            r = client.post(url, files=files)
            assert r.status_code == 400 and "in progress" in r.json()["message"]

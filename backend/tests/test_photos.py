"""Photo projects: loose photos, a YOLO or COCO dataset in a .zip, archive safety, and a detection-only package."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cognitix import db, media_import
from cognitix.ml import package, runtime
from test_ml_runtime import make_constant_onnx
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)


def _jpeg(seed: int, w: int = 320, h: int = 240) -> bytes:
    img = np.full((h, w, 3), 40 + seed * 20, np.uint8)
    cv2.rectangle(img, (40, 60), (140, 200), (0, 200, 255), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _yolo_zip(n: int = 6) -> bytes:
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as zf:
        zf.writestr("ppe/data.yaml", "names:\n  0: Hard Hat\n  1: Person\n")
        for i in range(n):
            split = "train" if i < n - 2 else "val"
            zf.writestr(f"ppe/images/{split}/img{i}.jpg", _jpeg(i))
            # one hard hat on every image, a person on even ones; one malformed line is skipped
            lines = ["0 0.28 0.54 0.31 0.58", "garbage"] + (["1 0.5 0.5 0.2 0.4"] if i % 2 == 0 else [])
            zf.writestr(f"ppe/labels/{split}/img{i}.txt", "\n".join(lines))
        zf.writestr("../../evil.txt", "never written anywhere")  # path traversal attempt: ignored
    return bio.getvalue()


def _coco_zip() -> bytes:
    bio = io.BytesIO()
    doc = {"images": [{"id": 1, "file_name": "a.jpg", "width": 320, "height": 240},
                      {"id": 2, "file_name": "b.jpg", "width": 320, "height": 240}],
           "categories": [{"id": 7, "name": "Safety Vest"}],
           "annotations": [{"id": 1, "image_id": 1, "category_id": 7, "bbox": [32, 24, 64, 48]}]}
    with zipfile.ZipFile(bio, "w") as zf:
        zf.writestr("export/_annotations.coco.json", json.dumps(doc))
        zf.writestr("export/a.jpg", _jpeg(1))
        zf.writestr("export/b.jpg", _jpeg(2))
    return bio.getvalue()


def _wait(client: TestClient, job_id: str) -> dict:  # noqa: F811
    for _ in range(600):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("job timed out")


def _new(client: TestClient) -> str:  # noqa: F811
    return client.post("/api/projects", json={"name": "PPE", "prompt": "Find hard hats"}).json()["id"]


def test_yolo_dataset_is_imported_as_reviewed_labels(client: TestClient, tmp_path: Path) -> None:  # noqa: F811
    pid = _new(client)
    job = client.post(f"/api/projects/{pid}/photos", files=[("files", ("ppe.zip", _yolo_zip(), "application/zip"))]).json()
    j = _wait(client, job["id"])
    assert j["status"] == "done", j["error"]
    assert j["result"] == {**j["result"], "images": 6, "label_format": "yolo", "imported_boxes": 9,
                           "labels_reviewed": True}
    p = client.get(f"/api/projects/{pid}").json()
    assert p["media_kind"] == "images" and [o["name"] for o in p["spec"]["objects"]] == ["hard_hat", "person"]
    assert p["spec"]["objects"][0]["label_ru"] == "Hard Hat"
    assert p["counts"]["frames_validated"] == 6 and p["counts"]["objects_proposed"] == 0
    assert not list(tmp_path.rglob("evil.txt")), "archive member paths are never used as file paths"

    # The imported labels go straight into a dataset version; video-only steps are skipped.
    ds = client.post(f"/api/projects/{pid}/datasets").json()
    assert ds["stats"]["boxes"] == 9
    st = client.get(f"/api/projects/{pid}/pipeline").json()
    steps = {s["id"]: s for s in st["steps"]}
    assert steps["zone"]["detail"].get("skipped") and steps["events"]["detail"].get("skipped")
    assert st["next"]["id"] == "plan"  # the ML engineer plans the training next, then a human approves it
    r = client.post(f"/api/projects/{pid}/tracks")
    assert r.status_code == 400 and "photos" in r.json()["message"]

    # Re-planning from the prompt keeps the classes the imported boxes use.
    client.post(f"/api/projects/{pid}/plan")
    names = [o["name"] for o in client.get(f"/api/projects/{pid}").json()["spec"]["objects"]]
    assert {"hard_hat", "person"} <= set(names), names


def test_coco_dataset_and_unreviewed_labels(client: TestClient) -> None:  # noqa: F811
    pid = _new(client)
    job = client.post(f"/api/projects/{pid}/photos", data={"labels_reviewed": "false"},
                      files=[("files", ("coco.zip", _coco_zip(), "application/zip"))]).json()
    j = _wait(client, job["id"])
    assert j["status"] == "done", j["error"]
    assert j["result"]["label_format"] == "coco" and j["result"]["imported_boxes"] == 1
    obj = db.one("SELECT * FROM objects WHERE project_id=?", pid)
    assert obj["source"] == "import" and obj["state"] == "proposed" and obj["cls"] == "safety_vest"
    assert db.loads(obj["box_json"]) == [0.1, 0.1, 0.3, 0.3]
    p = client.get(f"/api/projects/{pid}").json()
    assert p["counts"]["frames_proposed"] == 1, "the labeled photo waits for review"
    assert client.get(f"/api/projects/{pid}/labeling/estimate").json()["frames_selected"] == 1, "the other goes to Claude"


def test_loose_photos_become_pending_frames(client: TestClient) -> None:  # noqa: F811
    pid = _new(client)
    files = [("files", (f"cam{i}.jpg", _jpeg(i), "image/jpeg")) for i in range(3)]
    files.append(("files", ("notes.txt", b"not an image", "text/plain")))
    j = _wait(client, client.post(f"/api/projects/{pid}/photos", files=files).json()["id"])
    assert j["status"] == "done" and j["result"]["images"] == 3 and j["result"]["label_format"] is None
    frames = client.get(f"/api/projects/{pid}/frames").json()["frames"]
    assert len(frames) == 3 and {f["status"] for f in frames} == {"pending"}
    assert all(f["note"].endswith(".jpg") for f in frames), "the original name is shown instead of a timecode"


def test_broken_and_hostile_archives_are_rejected(client: TestClient, tmp_path: Path) -> None:  # noqa: F811
    pid = _new(client)
    j = _wait(client, client.post(f"/api/projects/{pid}/photos",
                                  files=[("files", ("x.zip", b"not a zip", "application/zip"))]).json()["id"])
    assert j["status"] == "failed" and "zip" in j["error"]

    bomb = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.jpg", b"\0" * (30 * 1024 * 1024))
    with pytest.raises(media_import.ImportError_, match="compression ratio"):
        media_import.read_zip(bomb)


def _voc_xml(name: str, objects: list[tuple[str, tuple[int, int, int, int]]], doctype: str = "") -> str:
    objs = "".join(f"<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax>"
                   f"<ymax>{d}</ymax></bndbox></object>" for n, (a, b, c, d) in objects)
    return (f"{doctype}<annotation><filename>{name}</filename><size><width>320</width><height>240</height>"
            f"<depth>3</depth></size>{objs}</annotation>")


def test_pascal_voc_dataset(client: TestClient) -> None:  # noqa: F811
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as zf:
        zf.writestr("VOC/JPEGImages/a.jpg", _jpeg(1))
        zf.writestr("VOC/JPEGImages/b.jpg", _jpeg(2))
        zf.writestr("VOC/Annotations/a.xml", _voc_xml("a.jpg", [("helmet", (33, 25, 96, 72)), ("person", (1, 1, 160, 240))]))
        zf.writestr("VOC/Annotations/b.xml", _voc_xml("b.jpg", [("helmet", (161, 121, 320, 240))]))
    pid = _new(client)
    j = _wait(client, client.post(f"/api/projects/{pid}/photos",
                                  files=[("files", ("voc.zip", bio.getvalue(), "application/zip"))]).json()["id"])
    assert j["status"] == "done", j["error"]
    assert j["result"]["label_format"] == "voc" and j["result"]["imported_boxes"] == 3
    boxes = {db.loads(o["box_json"])[0]: o["cls"] for o in db.all_rows("SELECT * FROM objects WHERE project_id=?", pid)}
    assert boxes == {0.1: "helmet", 0.0: "person", 0.5: "helmet"}, "1-based VOC pixels -> 0..1"


def test_voc_with_doctype_is_refused(tmp_path: Path) -> None:
    bomb = '<!DOCTYPE lolz [<!ENTITY lol "lol">]>'
    path = tmp_path / "evil.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("JPEGImages/a.jpg", _jpeg(1))
        zf.writestr("Annotations/a.xml", _voc_xml("a.jpg", [("x", (1, 1, 10, 10))], doctype=bomb))
    with pytest.raises(media_import.ImportError_, match="DOCTYPE"):
        media_import.read_zip(path)


def test_dataset_archives_may_exceed_the_video_cap() -> None:
    from cognitix import api, config
    cap, _ = api._request_cap("/api/projects/prj_x/photos")
    assert cap > config.MAX_PHOTOS_UPLOAD_BYTES > config.MAX_UPLOAD_BYTES
    assert api._request_cap("/api/projects/prj_x/video")[0] < config.MAX_PHOTOS_UPLOAD_BYTES


def test_class_ids_from_dataset_names() -> None:
    assert media_import.class_id("Hard Hat") == "hard_hat"
    assert media_import.class_id("no-helmet!") == "no_helmet"
    assert media_import.class_id("Каска") == "object"


def test_detection_only_package_runs_on_images(tmp_path: Path) -> None:
    model = make_constant_onnx(tmp_path / "m.onnx", 320, 1, (160.0, 160.0, 64.0, 64.0))
    photos = tmp_path / "photos"
    photos.mkdir()
    for i in range(3):
        (photos / f"p{i}.jpg").write_bytes(_jpeg(i))
    bench = runtime.benchmark(model, ["hard_hat"], None, imgsz=320, images=runtime.list_images(photos))
    assert bench["frames"] == 3
    pkg = package.build_package(tmp_path / "pkg.zip", version="1.0.0", onnx_path=model, classes=["hard_hat"],
                                imgsz=320, zone=None, rule=None, dataset_version="1", train_meta={})
    out = tmp_path / "pkg"
    with zipfile.ZipFile(pkg["path"]) as zf:
        zf.extractall(out)
    res = subprocess.run([sys.executable, str(out / "run.py"), "--images", str(photos)],
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert "3 image(s)" in res.stdout and "hard_hat" in res.stdout

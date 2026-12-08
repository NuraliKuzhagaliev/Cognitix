"""Segmentation projects: COCO masks import (Roboflow layout), class-index PNG dataset, U-Net training, the CPU runtime
that measures area, the package, and the pipeline's masks step.

Everything but the training itself runs without torch (CI installs only the server requirements): the runtime is
tested with a tiny ONNX segmenter built with the onnx helper.
"""

from __future__ import annotations

import importlib.util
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

from cognitix import masks, media_import, ml_service, service
from cognitix.ml import package, runtime
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)

SPILL_BGR = (40, 60, 150)  # reddish-brown liquid on a grey floor
FLOOR = 170
SPEC = {"title": "Spill", "task": "segmentation", "event": None, "question": None,
        "objects": [{"name": "spill", "label_ru": "Разлив", "description": "liquid on the floor"}]}

# pycocotools reference: compressed RLE strings and the pixel count of the mask they encode (rle_decode was checked
# against pycocotools on 30 random masks; two are kept here so CI needs no pycocotools).
RLE_REF = [
    ({"size": [27, 111], "counts": "0em2"}, 2997),
    ({"size": [16, 35], "counts": r"0<100H04020M1:1GNO0K0013O91OO50@0=0G0N090N0F010O0211OM040M0720NM040L0L17O90B0a00]O0O18"
                                  r"OI0a00L0N0H16OJ00000N0N27NM0c00\O1S1OjN0004"}, 486),
]


def _red_segmenter(path: Path, imgsz: int = 64) -> None:
    """An ONNX segmenter with the package interface (input "images" [1, 3, S, S] ImageNet-normalised RGB, output
    "probs" [1, 2, S, S]): a pixel is "spill" when it is much redder than blue. Enough to test the runtime."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    w = np.array([[[[0.0]], [[0.0]], [[0.0]]], [[[5.0]], [[0.0]], [[-5.0]]]], np.float32)  # [2, 3, 1, 1]
    b = np.array([0.0, -2.5], np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["images", "w", "b"], ["logits"]),
         helper.make_node("Softmax", ["logits"], ["probs"], axis=1)],
        "red",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, imgsz, imgsz])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, 2, imgsz, imgsz])],
        [helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.flatten().tolist()),
         helper.make_tensor("b", TensorProto.FLOAT, b.shape, b.tolist())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def _floor(w: int = 128, h: int = 96, spill: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """A grey floor; `spill` = (cx, cy, ax, ay) draws an elliptic spill."""
    img = np.full((h, w, 3), FLOOR, np.uint8)
    if spill:
        cx, cy, ax, ay = spill
        cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, SPILL_BGR, -1)
    return img


# ---------------------------------------------------------------- runtime


def test_segmenter_measures_area_of_frame_and_zone(tmp_path: Path) -> None:
    onnx = tmp_path / "m.onnx"
    _red_segmenter(onnx)
    img = _floor(spill=(40, 48, 20, 12))
    truth = float((img[:, :, 2] == SPILL_BGR[2]).mean())
    seg = runtime.Segmenter(onnx, ["spill"], imgsz=64)
    pred = seg.predict(img)
    assert pred["area"]["spill"] == pytest.approx(truth, abs=0.01)
    assert "zone_area" not in pred
    (region,) = pred["regions"]
    assert region["cls"] == "spill" and region["area"] == pytest.approx(truth, abs=0.01)
    x1, y1, x2, y2 = region["box"]
    assert x1 == pytest.approx(20 / 128, abs=0.03) and x2 == pytest.approx(60 / 128, abs=0.03)
    assert y1 == pytest.approx(36 / 96, abs=0.03) and y2 == pytest.approx(60 / 96, abs=0.03)
    assert 3 <= len(region["outline"]) <= runtime.SEG_MAX_POINTS
    # The left half of the frame holds the whole spill: its share of that zone is twice its share of the frame.
    zoned = runtime.Segmenter(onnx, ["spill"], imgsz=64, polygon=[[0, 0], [0.5, 0], [0.5, 1], [0, 1]]).predict(img)
    assert zoned["zone_area"]["spill"] == pytest.approx(2 * truth, abs=0.02)
    right = runtime.Segmenter(onnx, ["spill"], imgsz=64, polygon=[[0.6, 0], [1, 0], [1, 1], [0.6, 1]]).predict(img)
    assert right["zone_area"]["spill"] == 0.0


def test_segmenter_drops_specks_and_checks_the_model(tmp_path: Path) -> None:
    onnx = tmp_path / "m.onnx"
    _red_segmenter(onnx)
    img = _floor(spill=(40, 48, 20, 12))
    img[5:7, 120:122] = SPILL_BGR  # a 2x2 speck: about 0.07% of the model's 64x48 label map
    assert len(runtime.Segmenter(onnx, ["spill"], imgsz=64, min_part=0).predict(img)["regions"]) == 2
    seg = runtime.Segmenter(onnx, ["spill"], imgsz=64, min_part=0.002)
    assert len(seg.predict(img)["regions"]) == 1, "the speck is noise, not a second spill"
    assert seg.predict(_floor())["area"]["spill"] == 0.0 and seg.predict(_floor())["regions"] == []
    with pytest.raises(ValueError, match="expected 3"):
        runtime.Segmenter(onnx, ["spill", "oil"], imgsz=64)


def _spill_video(path: Path, fps: float = 10.0) -> None:
    """3 s clean floor, a one-frame flash of a spill, a spill from 4 s to 7 s, clean again until 9 s."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (128, 96))
    for i in range(90):
        spill = 40 <= i < 70 or i == 15
        writer.write(_floor(spill=(64, 50, 24, 14) if spill else None))
    writer.release()


def test_area_timeline_on_a_video(tmp_path: Path) -> None:
    onnx = tmp_path / "m.onnx"
    _red_segmenter(onnx)
    video = tmp_path / "v.mp4"
    _spill_video(video)
    res = runtime.run_segmenter_video(onnx, ["spill"], video, imgsz=64, per_second=10, min_area=0.01, confirm=3)
    assert [(e["type"], e["cls"]) for e in res["events"]] == [("appeared", "spill"), ("cleared", "spill")], \
        "a one-frame flash raises nothing"
    assert res["events"][0]["t"] == pytest.approx(4.0, abs=0.11) and res["events"][1]["t"] == pytest.approx(7.0, abs=0.11)
    assert res["events"][0]["area"] > 0.05 and res["events"][1]["area"] == 0.0
    assert res["seconds_present"]["spill"] == pytest.approx(3.0, abs=0.2)
    assert res["peak_area"]["spill"]["area"] > 0.05 and res["measure"] == "frame"
    assert len(res["timeline"]) == res["samples"] == 90
    sparse = runtime.run_segmenter_video(onnx, ["spill"], video, imgsz=64, per_second=2, confirm=2)
    assert sparse["samples"] == 18 and [e["type"] for e in sparse["events"]] == ["appeared", "cleared"]
    with pytest.raises(ValueError):
        runtime.run_segmenter_video(onnx, ["spill"], video, imgsz=64, min_area=0)


def test_package_runs_segmentation_offline(tmp_path: Path) -> None:
    onnx = tmp_path / "m.onnx"
    _red_segmenter(onnx)
    zone = {"name": "aisle", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}
    pkg = package.build_package(tmp_path / "p.zip", version="1.0.0", onnx_path=onnx, classes=["spill"], imgsz=64,
                                zone=zone, rule=None, dataset_version="1", train_meta={}, task="segmentation")
    out = tmp_path / "pkg"
    with zipfile.ZipFile(pkg["path"]) as zf:
        zf.extractall(out)
    rules = json.loads((out / "rules.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert rules["task"] == "segmentation" and rules["zone"] == zone and rules["inference"] == package.SEG_INFERENCE
    assert manifest["task"] == "segmentation" and manifest["preprocessing"] == package.SEG_PREPROCESSING
    assert "not square metres" in (out / "README.txt").read_text(encoding="utf-8")

    photos = tmp_path / "photos"
    photos.mkdir()
    cv2.imwrite(str(photos / "wet.jpg"), _floor(spill=(64, 50, 24, 14)))
    cv2.imwrite(str(photos / "dry.jpg"), _floor())
    res = runtime.run_package_dir(out, images_dir=photos)
    assert res["task"] == "segmentation" and res["images"] == 2 and res["counts"] == {"spill": 1}
    assert {r["image"]: r["zone_area"]["spill"] > 0.05 for r in res["results"]} == {"dry.jpg": False, "wet.jpg": True}
    video = tmp_path / "v.mp4"
    _spill_video(video)
    vres = runtime.run_package_dir(out, video)
    assert vres["measure"] == "zone" and [e["type"] for e in vres["events"]] == ["appeared", "cleared"]

    proc = subprocess.run([sys.executable, str(out / "run.py"), "--images", str(photos)], capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "wet.jpg: spill" in proc.stdout and "dry.jpg: spill 0.00%" in proc.stdout
    proc = subprocess.run([sys.executable, str(out / "run.py"), "--video", str(video)], capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "spill appeared" in proc.stdout and "spill cleared" in proc.stdout and "peak area" in proc.stdout

    bench = runtime.benchmark(onnx, ["spill"], video, imgsz=64, max_frames=10, task="segmentation")
    assert bench["task"] == "segmentation" and bench["frames"] == 10 and bench["mean_ms"] > 0
    with pytest.raises(ValueError, match="unknown task"):
        package.build_package(tmp_path / "q.zip", version="1", onnx_path=onnx, classes=["spill"], imgsz=64, zone=None,
                              rule=None, dataset_version="1", train_meta={}, task="pose")


# ---------------------------------------------------------------- COCO masks import


@pytest.mark.parametrize("rle,pixels", RLE_REF)
def test_compressed_rle_matches_pycocotools(rle: dict, pixels: int) -> None:
    m = masks.rle_decode(rle)
    assert m.shape == tuple(rle["size"]) and int(m.sum()) == pixels


def test_uncompressed_rle_round_trip() -> None:
    mask = np.zeros((30, 40), bool)
    mask[5:20, 8:30] = True
    mask[10:14, 12:16] = False  # a hole
    assert np.array_equal(masks.rle_decode(masks.rle_encode(mask)), mask)
    with pytest.raises(ValueError):
        masks.rle_decode({"size": [2, 2], "counts": [3, 5]})


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _roboflow_zip() -> bytes:
    """Roboflow's COCO Segmentation export: one _annotations.coco.json per split folder, a supercategory with id 0,
    polygons for most objects and compressed RLE for some, clean floors without annotations."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for split, n in (("train", 8), ("valid", 4)):
            doc: dict = {"images": [], "annotations": [], "categories": [
                {"id": 0, "name": "spills", "supercategory": "none"}, {"id": 1, "name": "spill", "supercategory": "spills"}]}
            for i in range(n):
                name = f"img{i}_jpg.rf.{split}{i}.jpg"
                spill = (40 + 5 * i, 48, 20, 12) if i % 4 else None  # every 4th frame is a clean floor
                zf.writestr(f"{split}/{name}", _jpeg(_floor(spill=spill)))
                doc["images"].append({"id": i, "file_name": name, "width": 128, "height": 96})
                if spill:
                    cx, cy, ax, ay = spill
                    m = np.zeros((96, 128), np.uint8)
                    cv2.ellipse(m, (cx, cy), (ax, ay), 0, 0, 360, 1, -1)
                    if i == 2:  # RLE (uncompressed, as some exports write it)
                        seg: object = masks.rle_encode(m.astype(bool))
                    else:
                        cnt = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0].reshape(-1, 2)
                        seg = [cnt.astype(float).flatten().tolist()]
                    doc["annotations"].append({"id": len(doc["annotations"]) + 1, "image_id": i, "category_id": 1,
                                               "bbox": [cx - ax, cy - ay, 2 * ax, 2 * ay], "segmentation": seg,
                                               "area": float(m.sum()), "iscrowd": 0})
            zf.writestr(f"{split}/_annotations.coco.json", json.dumps(doc))
        zf.writestr("README.roboflow.txt", "exported")
    return buf.getvalue()


def test_coco_import_reads_every_split(tmp_path: Path) -> None:
    path = tmp_path / "rf.zip"
    path.write_bytes(_roboflow_zip())
    plan = media_import.read_zip(path)
    assert plan.label_format == "coco" and plan.class_names == ["spill"], "the unused supercategory is dropped"
    assert len(plan.images) == 12
    labelled = {Path(im.name).parent.name: 0 for im in plan.images}
    for im in plan.images:
        labelled[Path(im.name).parent.name] += bool(im.boxes)
        assert len(im.segs) == len(im.boxes) and all(s is not None for s in im.segs)
    assert labelled == {"train": 6, "valid": 3}, "both annotation files are read, not only the first one"


def test_coco_import_matches_by_name_when_the_layout_differs(tmp_path: Path) -> None:
    """A COCO file at the root naming images without their folder still labels them; a file name that two folders
    share is not guessed."""
    m = np.zeros((96, 128), np.uint8)
    cv2.ellipse(m, (40, 48), (20, 12), 0, 0, 360, 1, -1)
    doc = {"images": [{"id": 1, "file_name": "a.jpg", "width": 128, "height": 96},
                      {"id": 2, "file_name": "dup.jpg", "width": 128, "height": 96}],
           "annotations": [{"id": k, "image_id": k, "category_id": 1, "bbox": [20, 36, 40, 24],
                            "segmentation": masks.rle_encode(m.astype(bool))} for k in (1, 2)],
           "categories": [{"id": 1, "name": "spill"}]}
    path = tmp_path / "flat.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("annotations.json", json.dumps(doc))
        zf.writestr("images/a.jpg", _jpeg(_floor(spill=(40, 48, 20, 12))))
        zf.writestr("x/dup.jpg", _jpeg(_floor()))
        zf.writestr("dup.jpg", _jpeg(_floor(spill=(40, 48, 20, 12))))
    boxes = {im.name: len(im.boxes) for im in media_import.read_zip(path).images}
    assert boxes == {"images/a.jpg": 1, "x/dup.jpg": 0, "dup.jpg": 1}


def test_coco_segmentation_to_rings_scales_and_rejects_junk() -> None:
    poly = [[10.0, 10.0, 50.0, 10.0, 50.0, 30.0, 10.0, 30.0]]
    rings = masks.coco_segmentation_to_rings(poly, 64, 48, 128, 96)  # the COCO file was made at half size
    area = masks.rasterize(rings, 96, 128).sum()
    assert area == pytest.approx(80 * 40, rel=0.05)
    assert masks.coco_segmentation_to_rings({"size": [4, 4], "counts": "@@@"}, 4, 4, 4, 4) == []
    assert masks.coco_segmentation_to_rings([[1, 2, 3]], 4, 4, 4, 4) == []
    assert masks.coco_segmentation_to_rings("junk", 4, 4, 4, 4) == []


# ---------------------------------------------------------------- project end to end


def _wait(client: TestClient, pid: str, kind: str, timeout: float = 900) -> dict:  # noqa: F811
    end = time.time() + timeout
    while time.time() < end:
        jobs = [j for j in client.get(f"/api/projects/{pid}/jobs").json() if j["kind"] == kind]
        if jobs and jobs[0]["status"] in ("done", "failed"):
            assert jobs[0]["status"] == "done", jobs[0]["error"]
            return jobs[0]
        time.sleep(0.1)
    raise AssertionError(f"{kind} timed out")


def test_segmentation_project_end_to_end(client: TestClient, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
                                         tmp_path: Path) -> None:
    pid = client.post("/api/projects", json={"name": "", "prompt": "How much of the floor is wet?"}).json()["id"]
    assert client.put(f"/api/projects/{pid}/spec", json=SPEC).status_code == 200
    client.post(f"/api/projects/{pid}/photos", files=[("files", ("rf.zip", _roboflow_zip(), "application/zip"))])
    res = _wait(client, pid, "photos")["result"]
    assert res["imported_boxes"] == 9 and res["imported_masks"] == 9 and res["labels_reviewed"] is True
    p = client.get(f"/api/projects/{pid}").json()
    assert p["task"] == "segmentation" and p["counts"]["objects_masked"] == 9

    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}/pipeline").json()["steps"]}
    assert steps["zone"]["detail"]["skipped"] and steps["events"]["detail"]["skipped"]
    assert steps["masks"]["status"] == "done" and steps["masks"]["detail"]["boxes_todo"] == 0

    ds = client.post(f"/api/projects/{pid}/datasets").json()
    st = ds["stats"]
    assert st["task"] == "segmentation" and st["masks"] == 9 and st["mask_images"] == 12
    assert st["mask_images_train"] + st["mask_images_val"] == 12 and st["mask_images_val"] >= 1
    ds_dir = service.dataset_dir(pid, ds["version"])
    pngs = sorted((ds_dir / "masks").rglob("*.png"))
    assert len(pngs) == 12
    for png in pngs:  # clean floors are all-background masks of their own frame size
        mask = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        img = cv2.imread(str(ds_dir / "images" / png.parent.name / (png.stem + ".jpg")))
        assert mask.shape == img.shape[:2] and set(np.unique(mask)) <= {0, 1}
        red = (img[:, :, 2].astype(int) - img[:, :, 0]) > 60
        assert np.array_equal(mask == 1, red) or abs(int((mask == 1).sum()) - int(red.sum())) < 0.08 * max(1, red.sum())
    assert ml_service._dataset_task(st) == "segmentation"
    assert {s["id"]: s["status"] for s in client.get(f"/api/projects/{pid}/pipeline").json()["steps"]}["dataset"] == "done"

    # A box without a mask keeps its frame out of the PNGs, and the pipeline's masks step has work again.
    frames = client.get(f"/api/projects/{pid}/frames").json()["frames"]
    some = next(f for f in frames if client.get(f"/api/projects/{pid}/frames/{f['id']}").json()["objects"])
    r = client.post(f"/api/projects/{pid}/frames/{some['id']}/objects", json={"cls": "spill", "box": [0.7, 0.1, 0.9, 0.3]})
    assert r.status_code == 200, r.text
    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}/pipeline").json()["steps"]}
    assert steps["masks"]["status"] == "todo" and steps["masks"]["detail"]["boxes_todo"] == 1
    assert steps["dataset"]["status"] != "done"

    if importlib.util.find_spec("torch") is None:  # CI installs only the server requirements (requirements.txt)
        pytest.skip("training the segmenter needs torch (backend/requirements-ml.txt)")
    from cognitix.ml import segment

    original = segment.train_segmenter

    def tiny(ds_dir: Path, run_dir: Path, **kw: object) -> dict:
        return original(ds_dir, run_dir, **{**kw, "imgsz": 64, "batch": 4, "device": "cpu", "pretrained": False})

    monkeypatch.setattr(segment, "train_segmenter", tiny)
    r = client.post(f"/api/projects/{pid}/train", json={"epochs": 4, "patience": 4})
    assert r.status_code == 200, r.text
    train = _wait(client, pid, "train")["result"]
    assert train["task"] == "segmentation" and train["epochs"] >= 1
    assert 0.0 <= train["metrics"]["miou"] <= 1.0 and set(train["metrics"]["per_class"]) == {"spill"}

    assert client.post(f"/api/projects/{pid}/package").status_code == 200
    pkg = _wait(client, pid, "package")["result"]
    run = pkg["edge_run"]
    assert pkg["task"] == "segmentation" and run["frames"] == 12 and run["measure"] == "frame"
    assert 1 <= len(run["top"]) <= ml_service.SEG_TOP_IMAGES and all(t["frame_id"] for t in run["top"])


def test_training_refuses_a_dataset_of_another_task(client: TestClient) -> None:  # noqa: F811
    pid = client.post("/api/projects", json={"name": "", "prompt": "spill"}).json()["id"]
    assert client.put(f"/api/projects/{pid}/spec", json={**SPEC, "task": "detection"}).status_code == 200
    client.post(f"/api/projects/{pid}/photos", files=[("files", ("rf.zip", _roboflow_zip(), "application/zip"))])
    _wait(client, pid, "photos")
    assert client.post(f"/api/projects/{pid}/datasets").status_code == 200
    assert client.put(f"/api/projects/{pid}/spec", json=SPEC).status_code == 200  # boxes stay boxes: allowed
    r = client.post(f"/api/projects/{pid}/train", json={"epochs": 1})
    assert r.status_code == 400 and "built for detection" in r.json()["message"]
    steps = {s["id"]: s["status"] for s in client.get(f"/api/projects/{pid}/pipeline").json()["steps"]}
    assert steps["dataset"] != "done", "a detection dataset is stale for a segmentation project"


def test_flat_zone_is_refused_and_unlisted_photos_wait_for_review(client: TestClient) -> None:  # noqa: F811
    pid = client.post("/api/projects", json={"name": "", "prompt": "spill"}).json()["id"]
    assert client.put(f"/api/projects/{pid}/spec", json=SPEC).status_code == 200
    r = client.put(f"/api/projects/{pid}/zone", json={"points": [[0, 0.5], [0.5, 0.5], [1, 0.5]], "name": "line"})
    assert r.status_code == 400 and "too small or flat" in r.json()["message"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("rf.zip", b"")  # ignored: not an image
        with zipfile.ZipFile(io.BytesIO(_roboflow_zip())) as src:
            for name in src.namelist():
                zf.writestr(name, src.read(name))
        zf.writestr("unlabelled/extra.jpg", _jpeg(_floor(spill=(64, 50, 24, 14))))
    client.post(f"/api/projects/{pid}/photos", files=[("files", ("rf.zip", buf.getvalue(), "application/zip"))])
    _wait(client, pid, "photos")
    frames = client.get(f"/api/projects/{pid}/frames").json()["frames"]
    status = {f["note"]: f["status"] for f in frames} if frames and "note" in frames[0] else None
    counts = client.get(f"/api/projects/{pid}").json()["counts"]
    assert counts["frames"] == 13 and counts["frames_validated"] == 12, "the unlisted photo is not a reviewed negative"
    if status is not None:
        assert status["unlabelled/extra.jpg"] == "pending"

"""Mask editor: holes in stored rings, a hand-edited mask saved from a PNG of the box region, undo, and the export
(COCO RLE for masks with holes, class-index PNG masks for segmentation training)."""

from __future__ import annotations

import base64
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cognitix import masks, service
from cognitix.export import polygon_area
from test_classify import _wait
from test_masks import SPEC, _photo
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)

W, H = 320, 240  # _photo() size
BOX = [100 / W, 60 / H, 220 / W, 180 / H]


def _donut(h: int, w: int, c: tuple[int, int], r_out: int, r_in: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, c, r_out, 1, -1)
    cv2.circle(m, c, r_in, 0, -1)
    return m.astype(bool)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def _rle_decode(rle: dict) -> np.ndarray:
    h, w = rle["size"]
    flat = np.zeros(h * w, np.uint8)
    pos, val = 0, 0
    for n in rle["counts"]:
        flat[pos:pos + n] = val
        pos, val = pos + n, 1 - val
    assert pos == h * w, "the runs cover every pixel"
    return flat.reshape((h, w), order="F").astype(bool)


def test_holes_survive_the_round_trip() -> None:
    m = _donut(200, 300, (150, 100), 70, 30)
    rings = masks.mask_to_polygons(m)
    assert len(rings) == 2 and masks.has_holes(rings)
    back = masks.rasterize(rings, 200, 300)
    assert _iou(back, m) > 0.97 and not back[100, 150], "the hole stays a hole"
    assert polygon_area(rings, 300, 200) == pytest.approx(m.sum(), rel=0.05), "the hole is subtracted from the area"
    solid = masks.mask_to_polygons(_donut(200, 300, (150, 100), 70, 0))
    assert not masks.has_holes(solid)
    pin = _donut(200, 300, (150, 100), 70, 1)  # a 1-px pinhole is noise, not a hole
    assert len(masks.mask_to_polygons(pin)) == 1


def test_a_hand_edit_survives_save_cycles_unchanged() -> None:
    """Open-and-save repeatedly (rings -> pixels -> rings) must not grow or shrink a hand-edited mask."""
    rng = np.random.default_rng(0)
    blob = np.zeros((300, 400), np.uint8)
    for _ in range(12):  # an irregular painted shape with strokes and a cut
        cv2.circle(blob, (int(rng.integers(120, 280)), int(rng.integers(80, 220))), int(rng.integers(12, 40)), 1, -1)
    cv2.line(blob, (90, 150), (310, 170), 0, 9)
    start = blob.astype(bool)
    m = start
    for _ in range(5):
        m = masks.rasterize(masks.mask_to_polygons(m, hand=True), 300, 400)
    assert abs(int(m.sum()) - int(start.sum())) <= start.sum() * 0.002, (int(start.sum()), int(m.sum()))
    assert _iou(m, start) > 0.995


def test_rle_is_column_major_and_starts_with_background() -> None:
    m = np.zeros((4, 5), bool)
    m[0, 0] = m[1:3, 2] = m[3, 4] = True
    rle = masks.rle_encode(m)
    assert rle["size"] == [4, 5] and rle["counts"][0] == 0, "the first pixel is set: zero background run first"
    assert np.array_equal(_rle_decode(rle), m)
    m2 = _donut(40, 60, (30, 20), 15, 6)
    assert np.array_equal(_rle_decode(masks.rle_encode(m2)), m2)


def test_mask_from_png_reads_the_box_region() -> None:
    x0, y0, x1, y1 = masks.box_region(BOX, W, H)
    assert (x0, y0, x1, y1) == (100, 60, 220, 180)
    region = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    region[10:20, 30:50, 3] = 255  # painted pixels are opaque
    region[50:60, 30:50, 3] = 60  # faint anti-aliased edges do not count
    ok, buf = cv2.imencode(".png", region)
    full = masks.mask_from_png(buf.tobytes(), BOX, W, H)
    assert full.shape == (H, W) and full.sum() == 200 and full[70, 130] and not full[115, 135]
    ok, small = cv2.imencode(".png", region[:-1])
    with pytest.raises(ValueError, match="the box is 120x120"):
        masks.mask_from_png(small.tobytes(), BOX, W, H)
    with pytest.raises(ValueError, match="not a PNG"):
        masks.mask_from_png(b"nope", BOX, W, H)


def _region_png(paint: np.ndarray | None = None) -> str:
    """A PNG of the BOX region; `paint` is a bool mask of the whole frame."""
    x0, y0, x1, y1 = masks.box_region(BOX, W, H)
    rgba = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    if paint is not None:
        rgba[paint[y0:y1, x0:x1], :] = (60, 200, 120, 255)
    ok, buf = cv2.imencode(".png", rgba)
    return base64.b64encode(buf.tobytes()).decode()


def test_edit_a_mask_by_hand_undo_and_export(client: TestClient) -> None:  # noqa: F811
    pid = client.post("/api/projects", json={"name": "", "prompt": "find crates"}).json()["id"]
    assert client.put(f"/api/projects/{pid}/spec", json=SPEC).status_code == 200
    client.post(f"/api/projects/{pid}/photos", files=[("files", (f"p{i}.jpg", _photo(), "image/jpeg")) for i in range(5)])
    _wait(client, pid, "photos")
    frames = sorted(client.get(f"/api/projects/{pid}/frames").json()["frames"], key=lambda f: f["t"])
    fid = frames[0]["id"]
    a = client.post(f"/api/projects/{pid}/frames/{fid}/objects", json={"cls": "crate", "box": BOX}).json()["object"]
    url = f"/api/projects/{pid}/objects/{a['id']}/mask"

    donut = _donut(H, W, (160, 120), 50, 20)
    r = client.put(url, json={"box": BOX, "png_base64": _region_png(donut)})
    assert r.status_code == 200, r.text
    obj = r.json()["object"]
    assert obj["mask"] and masks.has_holes(obj["mask"]) and r.json()["counts"]["objects_masked"] == 1
    assert _iou(masks.rasterize(obj["mask"], H, W), donut) > 0.95
    assert any(h["action"] == "mask" for h in r.json()["frame"]["history"]), "shown in the frame history"

    # Refused: a box that has moved since the editor opened, a wrong size, broken base64.
    assert client.put(url, json={"box": [0.1, 0.1, 0.5, 0.5], "png_base64": _region_png(donut)}).status_code == 400
    ok, tiny = cv2.imencode(".png", np.zeros((5, 5, 4), np.uint8))
    bad = client.put(url, json={"box": BOX, "png_base64": base64.b64encode(tiny.tobytes()).decode()})
    assert bad.status_code == 400 and "px" in bad.json()["message"]
    assert client.put(url, json={"box": BOX, "png_base64": "%%%"}).status_code == 400

    # An empty canvas removes the mask; undo brings the donut back, undo again goes back to no mask.
    r = client.put(url, json={"box": BOX, "png_base64": _region_png(None)}).json()
    assert r["object"]["mask"] is None and r["counts"]["objects_masked"] == 0
    back = client.post(f"/api/projects/{pid}/undo").json()
    assert back["undone"] == "mask"
    assert masks.has_holes({o["id"]: o for o in back["frame"]["objects"]}[a["id"]]["mask"])
    back = client.post(f"/api/projects/{pid}/undo").json()
    assert {o["id"]: o for o in back["frame"]["objects"]}[a["id"]]["mask"] is None
    r = client.put(url, json={"box": BOX, "png_base64": _region_png(donut)}).json()
    assert r["object"]["mask"]

    # A rejected box cannot get a mask.
    rid, ts = service.db.new_id("obj"), service.db.now()
    service.db.execute(
        "INSERT INTO objects(id, project_id, frame_id, cls, box_json, original_box_json, source, state, confidence, note, "
        "provenance_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rid, pid, frames[3]["id"], "crate", service.db.dumps(BOX), service.db.dumps(BOX), "detector", "rejected", 0.9,
        None, None, ts, ts)
    r = client.put(f"/api/projects/{pid}/objects/{rid}/mask", json={"box": BOX, "png_base64": _region_png(donut)})
    assert r.status_code == 400 and "rejected" in r.json()["message"]
    b = client.post(f"/api/projects/{pid}/frames/{frames[1]['id']}/objects", json={"cls": "crate", "box": BOX}).json()
    burl = f"/api/projects/{pid}/objects/{b['object']['id']}/mask"
    solid = _donut(H, W, (160, 120), 40, 0)
    assert client.put(burl, json={"box": BOX, "png_base64": _region_png(solid)}).status_code == 200
    # Frame 3: a box without a mask, so this image gets no PNG.
    client.post(f"/api/projects/{pid}/frames/{frames[2]['id']}/objects", json={"cls": "crate", "box": BOX})
    for f in frames:
        client.post(f"/api/projects/{pid}/frames/{f['id']}/reviewed")

    ds = client.post(f"/api/projects/{pid}/datasets").json()
    st = ds["stats"]
    assert st["masks"] == 2 and st["masks_rle"] == 1 and st["boxes"] == 3
    assert st["mask_images"] == 4, "two masked frames and two empty frames; the frame with an unmasked box is left out"
    root = service.dataset_dir(pid, ds["version"])
    coco = json.loads((root / "annotations.coco.json").read_text(encoding="utf-8"))
    images = {i["id"]: i for i in coco["images"]}
    by_file = {images[x["image_id"]]["file_name"]: x for x in coco["annotations"] if "segmentation" in x}
    rle_ann = next(x for x in by_file.values() if isinstance(x["segmentation"], dict))
    assert _iou(_rle_decode(rle_ann["segmentation"]), donut) > 0.95
    assert rle_ann["area"] == pytest.approx(donut.sum(), rel=0.06)
    poly_ann = next(x for x in by_file.values() if isinstance(x["segmentation"], list))
    assert isinstance(poly_ann["segmentation"][0], list)

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert "class k-1" in manifest["masks"]
    pngs = sorted((root / "masks").rglob("*.png"))
    assert len(pngs) == 4
    first = next(p for p in pngs if p.stem == f"f{frames[0]['frame_no']:06d}")
    sem = cv2.imread(str(first), cv2.IMREAD_UNCHANGED)
    assert sem.shape == (H, W) and sem.dtype == np.uint8
    assert sem[120, 160 + 35] == 1 and sem[120, 160] == 0 and sem[5, 5] == 0, "class 1 on the ring, 0 in the hole"
    third = f"f{frames[2]['frame_no']:06d}.png"
    assert all(p.name != third for p in pngs)


def test_classification_projects_cannot_save_masks(client: TestClient) -> None:  # noqa: F811
    pid = client.post("/api/projects", json={"name": "", "prompt": "bay occupied?"}).json()["id"]
    spec = {"title": "Bay", "task": "classification", "event": None, "question": None,
            "objects": [{"name": "busy", "label_ru": "Занята", "description": ""},
                        {"name": "free", "label_ru": "Свободна", "description": ""}]}
    assert client.put(f"/api/projects/{pid}/spec", json=spec).status_code == 200
    r = client.put(f"/api/projects/{pid}/objects/obj_x/mask", json={"box": BOX, "png_base64": _region_png(None)})
    assert r.status_code == 400 and "classification" in r.json()["message"]

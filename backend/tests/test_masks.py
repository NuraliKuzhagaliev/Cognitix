"""Masks from boxes: polygons from a binary mask, storage next to the box, export as COCO segmentation."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cognitix import masks, service
from test_classify import _wait
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)

@pytest.fixture(autouse=True)
def _segmenter_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model is faked in these tests; CI installs no ultralytics, which would make masks.available() False."""
    monkeypatch.setattr(masks, "available", lambda: True)


SPEC = {"title": "Boxes", "event": None, "question": None,
        "objects": [{"name": "crate", "label_ru": "Ящик", "description": "a yellow crate"}]}


def _photo() -> bytes:
    img = np.full((240, 320, 3), 90, np.uint8)
    cv2.circle(img, (160, 120), 50, (0, 200, 240), -1)  # a round object: its mask is clearly not the box
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_mask_to_polygons_keeps_the_shape_and_drops_specks() -> None:
    m = np.zeros((100, 200), np.uint8)
    cv2.circle(m, (100, 50), 30, 1, -1)
    m[2, 2] = 1  # a one-pixel speck
    rings = masks.mask_to_polygons(m)
    assert len(rings) == 1, "the speck is dropped"
    xs, ys = rings[0][0::2], rings[0][1::2]
    assert all(0 <= v <= 1 for v in rings[0])
    assert abs((min(xs) + max(xs)) / 2 - 0.5) < 0.02 and abs((min(ys) + max(ys)) / 2 - 0.5) < 0.03
    from cognitix.export import polygon_area

    assert polygon_area(rings, 200, 100) == pytest.approx(np.pi * 30 ** 2, rel=0.05)
    assert masks.mask_to_polygons(np.zeros((10, 10), np.uint8)) == []


def _fake_segment(image_bgr, boxes):
    """A disc inscribed in each box: shaped like a real mask, without the model."""
    h, w = image_bgr.shape[:2]
    out = []
    for b in boxes:
        m = np.zeros((h, w), np.uint8)
        cx, cy = int((b[0] + b[2]) / 2 * w), int((b[1] + b[3]) / 2 * h)
        cv2.circle(m, (cx, cy), int(min(b[2] - b[0], b[3] - b[1]) * min(w, h) / 2), 1, -1)
        out.append(masks.mask_to_polygons(m))
    return out, 12.0


def test_masks_from_boxes_end_to_end(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(masks, "segment_boxes", _fake_segment)
    pid = client.post("/api/projects", json={"name": "", "prompt": "find crates"}).json()["id"]
    assert client.put(f"/api/projects/{pid}/spec", json=SPEC).status_code == 200
    client.post(f"/api/projects/{pid}/photos", files=[("files", (f"p{i}.jpg", _photo(), "image/jpeg")) for i in range(5)])
    _wait(client, pid, "photos")
    frames = client.get(f"/api/projects/{pid}/frames").json()["frames"]
    fid = frames[0]["id"]
    box = [110 / 320, 70 / 240, 210 / 320, 170 / 240]
    a = client.post(f"/api/projects/{pid}/frames/{fid}/objects", json={"cls": "crate", "box": box}).json()["object"]
    b = client.post(f"/api/projects/{pid}/frames/{fid}/objects", json={"cls": "crate", "box": [0.0, 0.0, 0.2, 0.2]}).json()["object"]
    assert a["mask"] is None and client.get(f"/api/projects/{pid}").json()["counts"]["objects_masked"] == 0

    r = client.post(f"/api/projects/{pid}/frames/{fid}/masks", json={"object_ids": [a["id"]]}).json()
    assert r["masks"] == 1 and r["counts"]["objects_masked"] == 1 and r["model"] == masks.MODEL_NAME
    objs = {o["id"]: o for o in r["frame"]["objects"]}
    assert objs[a["id"]]["mask"] and objs[b["id"]]["mask"] is None, "only the asked box"
    # Without object_ids: the boxes that have no mask yet; existing masks are kept.
    r = client.post(f"/api/projects/{pid}/frames/{fid}/masks", json={}).json()
    assert r["masks"] == 1 and r["counts"]["objects_masked"] == 2
    bad = client.post(f"/api/projects/{pid}/frames/{fid}/masks", json={"object_ids": ["obj_nope"]})
    assert bad.status_code == 400

    # A moved box drops its mask; undo brings the box and the mask back.
    moved = client.post(f"/api/projects/{pid}/objects/{a['id']}/correct", json={"box": [0.3, 0.25, 0.7, 0.75]}).json()
    assert moved["object"]["mask"] is None and moved["counts"]["objects_masked"] == 1
    back = client.post(f"/api/projects/{pid}/undo").json()
    assert {o["id"]: o for o in back["frame"]["objects"]}[a["id"]]["mask"], "undo restores the mask"
    # A class change keeps the box, so it keeps the mask.
    kept = client.post(f"/api/projects/{pid}/objects/{a['id']}/correct", json={"cls": "crate"}).json()
    assert kept["object"]["mask"]
    rejected = client.post(f"/api/projects/{pid}/objects/{b['id']}/reject").json()
    assert rejected["counts"]["objects_masked"] == 1, "rejected boxes do not count"

    # The project job masks every reviewed box without one.
    fid2 = frames[1]["id"]
    client.post(f"/api/projects/{pid}/frames/{fid2}/objects", json={"cls": "crate", "box": box})
    for f in frames[:2]:
        client.post(f"/api/projects/{pid}/frames/{f['id']}/reviewed")
    assert client.post(f"/api/projects/{pid}/masks").status_code == 200
    job = _wait(client, pid, "masks")
    assert job["result"]["masks"] == 1 and job["result"]["frames"] == 1

    ds = client.post(f"/api/projects/{pid}/datasets").json()
    assert ds["stats"]["masks"] == 2 and ds["stats"]["boxes"] == 2
    coco = json.loads((service.dataset_dir(pid, ds["version"]) / "annotations.coco.json").read_text(encoding="utf-8"))
    seg = [x for x in coco["annotations"] if "segmentation" in x]
    assert len(seg) == 2
    ann = seg[0]
    bx, by, bw, bh = ann["bbox"]
    xs, ys = ann["segmentation"][0][0::2], ann["segmentation"][0][1::2]
    assert bx - 1 <= min(xs) and max(xs) <= bx + bw + 1 and by - 1 <= min(ys) and max(ys) <= by + bh + 1, "pixels"
    assert ann["area"] < bw * bh * 0.85, "area is the mask's (a disc), not the box's"


def test_classification_projects_have_no_masks(client: TestClient) -> None:  # noqa: F811
    pid = client.post("/api/projects", json={"name": "", "prompt": "bay occupied?"}).json()["id"]
    spec = {"title": "Bay", "task": "classification", "event": None, "question": None,
            "objects": [{"name": "busy", "label_ru": "Занята", "description": ""},
                        {"name": "free", "label_ru": "Свободна", "description": ""}]}
    assert client.put(f"/api/projects/{pid}/spec", json=spec).status_code == 200
    r = client.post(f"/api/projects/{pid}/masks")
    assert r.status_code == 400 and "classification" in r.json()["message"]


def test_segment_boxes_never_pairs_a_mask_with_the_wrong_box(monkeypatch: pytest.MonkeyPatch) -> None:
    """ultralytics drops masks whose score is not above conf (MobileSAM scores can be <= 0 even with conf=0): a
    shorter list is retried box by box, and the dropped box gets no mask instead of its neighbour's."""
    class Tensor:  # the bit of a torch tensor segment_boxes uses (.cpu().numpy()); CI has no torch
        def __init__(self, a: np.ndarray) -> None:
            self.a = a

        def cpu(self) -> "Tensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.a

    calls: list[dict] = []

    class Model:
        def __init__(self, drop_x1: float | None) -> None:
            self.drop_x1 = drop_x1  # the box starting at this x (px) loses its mask, as a low-score mask would

        def predict(self, img, **kw):
            calls.append(kw)
            kept = [b for b in kw["bboxes"] if b[0] != self.drop_x1]
            data = np.zeros((len(kept), 20, 30), np.float32)
            for i, b in enumerate(kept):  # each mask fills its own box, so a shifted mask would be visible
                data[i, int(b[1]):int(b[3]), int(b[0]):int(b[2])] = 1
            return [type("R", (), {"masks": type("M", (), {"data": Tensor(data)})() if kept else None})()]

    img = np.zeros((20, 30, 3), np.uint8)
    boxes = [[0.1, 0.1, 0.5, 0.5], [0.5, 0.5, 0.9, 0.9]]
    monkeypatch.setattr(masks, "_model", Model(None))
    polys, _ = masks.segment_boxes(img, boxes)
    assert len(polys) == 2 and all(polys) and len(calls) == 1
    assert calls[0]["conf"] == 0.0 and calls[0]["device"] == "cpu"

    calls.clear()
    monkeypatch.setattr(masks, "_model", Model(0.1 * 30))  # the first box's mask is dropped
    polys, _ = masks.segment_boxes(img, boxes)
    assert len(calls) == 3, "one batch call, then one call per box"
    assert polys[0] == [], "the dropped box gets no mask"
    xs = polys[1][0][0::2]
    assert min(xs) >= 0.45, "the second box keeps its own mask, not the first box's"


def test_an_unknown_segmenter_name_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(masks, "_model", None)
    monkeypatch.setattr(masks, "MODEL_NAME", "sam_h.pt")
    with pytest.raises(masks.SegmenterError, match="must be one of"):
        masks.segment_boxes(np.zeros((20, 30, 3), np.uint8), [[0.1, 0.1, 0.5, 0.5]])

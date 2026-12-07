"""QA regressions for the mask editor (independent review): a segmenter run racing a hand edit, small parts and holes
drawn on purpose, stale edits (NaN box, another tab), a repeated mask in the undo history, a PNG bomb, and geometry."""

from __future__ import annotations

import base64
import json
import math

import cv2
import numpy as np
from fastapi.testclient import TestClient

from cognitix import masks, service
from test_classify import _wait
from test_mask_edit import BOX, H, W, _donut, _iou, _region_png, _rle_decode
from test_masks import SPEC, _fake_segment, _photo
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)


def _project_with_box(client: TestClient) -> tuple[str, str, str]:  # noqa: F811
    pid = client.post("/api/projects", json={"name": "", "prompt": "find crates"}).json()["id"]
    assert client.put(f"/api/projects/{pid}/spec", json=SPEC).status_code == 200
    client.post(f"/api/projects/{pid}/photos", files=[("files", (f"p{i}.jpg", _photo(), "image/jpeg")) for i in range(2)])
    _wait(client, pid, "photos")
    fid = sorted(client.get(f"/api/projects/{pid}/frames").json()["frames"], key=lambda f: f["t"])[0]["id"]
    oid = client.post(f"/api/projects/{pid}/frames/{fid}/objects", json={"cls": "crate", "box": BOX}).json()["object"]["id"]
    return pid, fid, oid


def _mask_of(client: TestClient, pid: str, fid: str, oid: str):  # noqa: F811
    fr = client.get(f"/api/projects/{pid}/frames/{fid}").json()
    return {o["id"]: o for o in fr["objects"]}[oid]["mask"]


# ---------- the segmenter must not overwrite a hand edit saved while it runs ----------

def test_segmenter_running_meanwhile_keeps_the_hand_edit(client: TestClient, monkeypatch) -> None:  # noqa: F811
    """Make masks (M / the project job) picks boxes with mask_json IS NULL, runs seconds, then writes with a check on
    box_json and state only. A hand edit saved in those seconds is silently replaced and is not recoverable by undo."""
    pid, fid, oid = _project_with_box(client)
    donut = _donut(H, W, (160, 120), 50, 20)
    monkeypatch.setattr(masks, "available", lambda: True)

    def slow_segment(image_bgr, boxes):
        # The user saves a hand-edited mask while the model is still running.
        service.save_object_mask(pid, oid, BOX, base64.b64decode(_region_png(donut)))
        return _fake_segment(image_bgr, boxes)

    monkeypatch.setattr(masks, "segment_boxes", slow_segment)
    r = client.post(f"/api/projects/{pid}/frames/{fid}/masks", json={})
    assert r.status_code == 200, r.text
    final = _mask_of(client, pid, fid, oid)
    assert masks.has_holes(final), "the hand edit (a donut with a hole) must survive the segmenter that started earlier"


# ---------- noise filters are for the segmenter, not for what a human painted ----------

def test_small_part_painted_by_hand_is_kept(client: TestClient) -> None:  # noqa: F811
    pid, fid, oid = _project_with_box(client)
    paint = np.zeros((H, W), bool)
    paint[62:178, 102:200] = True  # the object: 116x98 px
    paint[150:155, 208:214] = True  # a detached part painted on purpose (a hand, a mirror): 5x6 px, ~0.3%
    r = client.put(f"/api/projects/{pid}/objects/{oid}/mask", json={"box": BOX, "png_base64": _region_png(paint)})
    assert r.status_code == 200, r.text
    back = masks.rasterize(r.json()["object"]["mask"], H, W)
    assert back[152, 210], "a part the user painted must not vanish on save (MIN_PART is meant for decoder specks)"


def test_a_visible_hole_in_a_large_object_is_kept() -> None:
    """A 4K-ish object of 1000x1000 px: a 60x60 px hole (3600 px, 0.36%) is clearly visible and was cut on purpose,
    but is under MIN_HOLE (0.5% of the part) and disappears."""
    m = np.zeros((1200, 1200), bool)
    m[100:1100, 100:1100] = True
    m[500:560, 500:560] = False
    rings = masks.mask_to_polygons(m)
    assert masks.has_holes(rings), "the cut hole is kept"


# ---------- stale edits are refused ----------

def test_a_nan_box_is_refused(client: TestClient) -> None:  # noqa: F811
    pid, fid, oid = _project_with_box(client)
    # Python's json.loads (used by Starlette) accepts the NaN literal, and pydantic floats allow it by default.
    body = json.dumps({"box": [math.nan] * 4, "png_base64": _region_png(_donut(H, W, (160, 120), 40, 0))})
    r = client.put(f"/api/projects/{pid}/objects/{oid}/mask", content=body, headers={"content-type": "application/json"})
    assert r.status_code in (400, 422), "abs(nan - b) > 1e-6 is False, so a NaN box counts as 'unchanged'"


def test_an_edit_from_another_tab_does_not_overwrite_a_newer_one(client: TestClient) -> None:  # noqa: F811
    pid, fid, oid = _project_with_box(client)
    url = f"/api/projects/{pid}/objects/{oid}/mask"
    opened = {o["id"]: o for o in client.get(f"/api/projects/{pid}/frames/{fid}").json()["objects"]}[oid]["updated_at"]
    donut = _donut(H, W, (160, 120), 50, 20)
    solid = _donut(H, W, (160, 120), 40, 0)
    a = client.put(url, json={"box": BOX, "png_base64": _region_png(donut), "updated_at": opened})  # tab A saves first
    assert a.status_code == 200
    b = client.put(url, json={"box": BOX, "png_base64": _region_png(solid), "updated_at": opened})  # tab B, opened before
    assert b.status_code == 400 and "elsewhere" in b.json()["message"]
    assert masks.has_holes(_mask_of(client, pid, fid, oid)), "tab A's edit stays"
    ok = client.put(url, json={"box": BOX, "png_base64": _region_png(solid), "updated_at": a.json()["object"]["updated_at"]})
    assert ok.status_code == 200, "reopened on the current version: saved"


def test_a_mask_made_again_over_a_hand_edit_can_be_undone(client: TestClient, monkeypatch) -> None:  # noqa: F811
    pid, fid, oid = _project_with_box(client)
    monkeypatch.setattr(masks, "available", lambda: True)
    monkeypatch.setattr(masks, "segment_boxes", _fake_segment)
    donut = _donut(H, W, (160, 120), 50, 20)
    client.put(f"/api/projects/{pid}/objects/{oid}/mask", json={"box": BOX, "png_base64": _region_png(donut)})
    r = client.post(f"/api/projects/{pid}/frames/{fid}/masks", json={"object_ids": [oid], "redo": True}).json()
    assert r["masks"] == 1 and not masks.has_holes(_mask_of(client, pid, fid, oid))
    assert r["frame"]["history"][0]["action"] == "remask"
    assert client.post(f"/api/projects/{pid}/undo").json()["undone"] == "remask"
    assert masks.has_holes(_mask_of(client, pid, fid, oid)), "the hand edit comes back"


def test_a_png_declaring_a_huge_size_is_refused_before_decoding() -> None:
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    # 60000 x 60000 px, 8-bit RGBA: 14 GB once decoded, a few bytes on the wire (no image data at all).
    header = masks.PNG_SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", 60000, 60000, 8, 6, 0, 0, 0))
    try:
        masks.mask_from_png(header + chunk(b"IEND", b""), BOX, W, H)
    except ValueError as exc:
        assert "60000x60000" in str(exc)
    else:
        raise AssertionError("must be refused")


# ---------- regressions that should hold ----------

def test_undo_mask_edit_across_box_moves(client: TestClient) -> None:  # noqa: F811
    pid, fid, oid = _project_with_box(client)
    url = f"/api/projects/{pid}/objects/{oid}/mask"
    solid = _donut(H, W, (160, 120), 45, 0)
    donut = _donut(H, W, (160, 120), 50, 20)
    assert client.put(url, json={"box": BOX, "png_base64": _region_png(solid)}).status_code == 200  # m0
    assert client.put(url, json={"box": BOX, "png_base64": _region_png(donut)}).status_code == 200  # m1
    moved = [0.2, 0.2, 0.6, 0.7]
    assert client.post(f"/api/projects/{pid}/objects/{oid}/correct", json={"box": moved}).json()["object"]["mask"] is None
    # The editor opened before the move cannot save onto the moved box.
    assert client.put(url, json={"box": BOX, "png_base64": _region_png(solid)}).status_code == 400
    assert client.post(f"/api/projects/{pid}/objects/{oid}/correct", json={"box": BOX}).json()["object"]["mask"] is None
    client.post(f"/api/projects/{pid}/undo")  # move back undone -> box moved, no mask
    client.post(f"/api/projects/{pid}/undo")  # move undone -> box BOX, donut
    assert masks.has_holes(_mask_of(client, pid, fid, oid))
    assert client.post(f"/api/projects/{pid}/undo").json()["undone"] == "mask"  # donut -> solid
    m = _mask_of(client, pid, fid, oid)
    assert m and not masks.has_holes(m) and _iou(masks.rasterize(m, H, W), solid) > 0.95


def test_undo_reject_of_user_box_restores_hand_mask(client: TestClient) -> None:  # noqa: F811
    pid, fid, oid = _project_with_box(client)
    donut = _donut(H, W, (160, 120), 50, 20)
    client.put(f"/api/projects/{pid}/objects/{oid}/mask", json={"box": BOX, "png_base64": _region_png(donut)})
    client.post(f"/api/projects/{pid}/objects/{oid}/reject")  # a user box is deleted
    assert client.put(f"/api/projects/{pid}/objects/{oid}/mask",
                      json={"box": BOX, "png_base64": _region_png(donut)}).status_code == 404
    client.post(f"/api/projects/{pid}/undo")
    assert masks.has_holes(_mask_of(client, pid, fid, oid))


def test_wrong_project_and_unknown_object_are_404(client: TestClient) -> None:  # noqa: F811
    pid, fid, oid = _project_with_box(client)
    other = client.post("/api/projects", json={"name": "", "prompt": "x"}).json()["id"]
    client.put(f"/api/projects/{other}/spec", json=SPEC)
    png = _region_png(None)
    assert client.put(f"/api/projects/{other}/objects/{oid}/mask", json={"box": BOX, "png_base64": png}).status_code == 404
    assert client.put(f"/api/projects/{pid}/objects/obj_nope/mask", json={"box": BOX, "png_base64": png}).status_code == 404
    assert client.put(f"/api/projects/prj_nope/objects/{oid}/mask", json={"box": BOX, "png_base64": png}).status_code == 404


def test_rle_edge_cases() -> None:
    z = np.zeros((3, 4), bool)
    assert masks.rle_encode(z)["counts"] == [12]
    o = np.ones((3, 4), bool)
    assert masks.rle_encode(o)["counts"] == [0, 12]
    assert np.array_equal(_rle_decode(masks.rle_encode(o)), o)


def test_island_inside_a_hole_keeps_all_three_levels() -> None:
    m = np.zeros((400, 400), np.uint8)
    cv2.circle(m, (200, 200), 150, 1, -1)
    cv2.circle(m, (200, 200), 90, 0, -1)
    cv2.circle(m, (200, 200), 40, 1, -1)  # island: 5000 px vs 70000 px of the ring part -> 7%, above MIN_PART
    rings = masks.mask_to_polygons(m.astype(bool))
    back = masks.rasterize(rings, 400, 400)
    assert back[200, 200] and not back[200, 200 + 65] and back[200, 200 + 120]
    from cognitix.export import polygon_area

    assert abs(polygon_area(rings, 400, 400) - m.sum()) / m.sum() < 0.05


def test_box_region_matches_frame_edges() -> None:
    for w, h in ((1280, 720), (1920, 1080), (3840, 2160), (641, 479)):
        for box in ([0.0, 0.0, 1.0, 1.0], [0.6994, 0.3332, 1.0, 0.8048], [0.1, 0.1, 0.103, 0.103], [0.997, 0.997, 1.0, 1.0]):
            x0, y0, x1, y1 = masks.box_region(box, w, h)
            assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, (w, h, box)

"""Dataset health check: balance, empty frames, tiny boxes, near-duplicates (and copies across train and val), the
cache, the endpoint, and keeping copies of one photo in one split when a dataset version is built."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cognitix import dataset_health as H
from cognitix import export, ml_service, service
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)


def _picture(seed: int, w: int = 320, h: int = 240) -> np.ndarray:
    """A smooth random picture: distinct seeds give unrelated dHashes, a resized re-encoded copy a close one."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _save(path: Path, img: np.ndarray, quality: int = 95) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    path.write_bytes(buf.tobytes())
    return path


def _copy(img: np.ndarray) -> np.ndarray:
    """What a photo set holds twice: the same shot resized (re-encoded on save)."""
    h, w = img.shape[:2]
    return cv2.resize(cv2.resize(img, (w * 3 // 4, h * 3 // 4)), (w, h))


def _detection_dataset(root: Path, images: list[dict], classes: list[str]) -> Path:
    """images: {"split", "img", "boxes": [(class index, x, y, w, h)]} → an exported detection version."""
    root.mkdir(parents=True, exist_ok=True)
    coco: dict = {"images": [], "annotations": [], "categories": [{"id": i, "name": c} for i, c in enumerate(classes)]}
    for n, im in enumerate(images, start=1):
        name = f"images/{im['split']}/f{n:04d}.jpg"
        _save(root / name, im["img"])
        h, w = im["img"].shape[:2]
        coco["images"].append({"id": n, "file_name": name, "width": w, "height": h})
        for k, (c, x, y, bw, bh) in enumerate(im.get("boxes", [])):
            coco["annotations"].append({"id": n * 100 + k, "image_id": n, "category_id": c, "bbox": [x, y, bw, bh]})
    (root / "annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({"classes": classes}), encoding="utf-8")
    return root


def _codes(result: dict) -> dict[str, dict]:
    return {f["code"]: f for f in result["findings"]}


# ---------- hashes and groups ----------


def test_a_resized_copy_is_a_near_duplicate_and_another_picture_is_not(tmp_path: Path) -> None:
    a = _save(tmp_path / "a.jpg", _picture(1))
    copy = _save(tmp_path / "copy.jpg", _copy(_picture(1)), quality=70)
    other = _save(tmp_path / "b.jpg", _picture(2))
    ha, hc, hb = (H.dhash(p) for p in (a, copy, other))
    assert ha is not None and hc is not None and hb is not None
    assert bin(ha ^ hc).count("1") <= H.NEAR_DUP_BITS < bin(ha ^ hb).count("1")
    assert H.dhash(tmp_path / "missing.jpg") is None
    (tmp_path / "junk.jpg").write_bytes(b"not an image")
    assert H.dhash(tmp_path / "junk.jpg") is None


def test_groups_join_chains_of_copies_and_leave_singles_out(tmp_path: Path) -> None:
    pic = _picture(5)
    paths = {"a": _save(tmp_path / "a.jpg", pic), "b": _save(tmp_path / "b.jpg", _copy(pic), quality=70),
             "c": _save(tmp_path / "c.jpg", pic, quality=60), "solo": _save(tmp_path / "s.jpg", _picture(6)),
             "bad": tmp_path / "missing.jpg"}
    groups = H.duplicate_groups(paths)
    assert set(groups) == {"a", "b", "c"} and len(set(groups.values())) == 1
    assert H.scan([7])["pairs"] == 0
    found = H.scan([0, 0b111, 0b11111111], val=[False, True, True])  # 3 bits apart, then 5 and 8
    assert found["pairs"] == 1 and found["leak"].tolist() == [False, True, False] and found["examples"] == [(0, 1)]



def test_mirrored_and_rotated_copies_are_copies_too(tmp_path: Path) -> None:
    """Dataset exports add flipped and rotated copies of a photo; a split must keep them with the original."""
    pic = _picture(7)
    paths = {"a": _save(tmp_path / "a.jpg", pic), "flip": _save(tmp_path / "f.jpg", np.ascontiguousarray(pic[:, ::-1])),
             "rot": _save(tmp_path / "r.jpg", np.ascontiguousarray(np.rot90(pic))),
             "flipud": _save(tmp_path / "u.jpg", np.ascontiguousarray(pic[::-1])),
             "solo": _save(tmp_path / "s.jpg", _picture(8))}
    groups = H.duplicate_groups(paths)
    assert set(groups) == {"a", "flip", "rot", "flipud"} and len(set(groups.values())) == 1
    plain = H.scan([H.dhash(paths[k]) for k in ("a", "flip", "rot")])  # the plain hash alone misses them
    assert plain["pairs"] == 0
    variants = [H.dhash_all(paths[k]) for k in ("a", "flip", "rot", "solo")]
    found = H.scan([v[0] for v in variants], val=[False, True, True, True], variants=variants)
    assert found["pairs"] == 3 and found["leak"].tolist() == [False, True, True, False]


def test_the_mirror_aware_scan_stays_fast() -> None:
    import time

    rng = np.random.default_rng(0)
    variants = [[int(x) for x in rng.integers(0, 2**63, 8, dtype=np.uint64)] for _ in range(6000)]
    t = time.perf_counter()
    H.scan([v[0] for v in variants], val=[i % 5 == 0 for i in range(6000)], components=True, variants=variants)
    assert time.perf_counter() - t < 20  # 6000 photos, every one against every other in 8 orientations

def test_a_fixed_camera_does_not_make_the_scan_quadratic_in_memory() -> None:
    """3000 identical frames are 4.5 million pairs: counted, not listed."""
    found = H.scan([42] * 3000, val=[i >= 2400 for i in range(3000)], components=True)
    assert found["pairs"] == found["exact_pairs"] == 3000 * 2999 // 2
    assert found["leak"].sum() == 600 and set(found["components"].tolist()) == {0}


def test_a_group_goes_whole_to_one_split_and_validation_keeps_its_size() -> None:
    frames = [{"id": i, "t": float(n)} for n, i in enumerate(["p1", "p2", "p3", "p4", "p5"])]
    split = {"p1": "train", "p2": "train", "p3": "train", "p4": "val", "p5": "val"}
    # p4 is a copy of p1: it joins p1 in training, and the latest training photo (p3) refills validation.
    out, how = export.keep_groups_together(split, frames, {"p1": "p1", "p4": "p1"})
    assert how == "kept_together" and out == {**split, "p4": "train", "p3": "val"}
    # Every validation photo is a copy of a training one: whole groups move instead, none is split.
    out, how = export.keep_groups_together(split, frames, {"p1": "p1", "p4": "p1", "p2": "p2", "p5": "p2"})
    assert how == "kept_together" and out["p1"] == out["p4"] == "train" and out["p2"] == out["p5"] == "val"
    assert list(out.values()).count("val") == 3
    # One group holds every photo: no split can separate it, so the time split stays and says so.
    everything = {f: "p1" for f in split}
    assert export.keep_groups_together(split, frames, everything) == (split, "could_not_separate")
    assert export.keep_groups_together(split, frames, None) == (split, None)


def test_a_class_is_not_taken_out_of_validation() -> None:
    """A fixed camera's free parking spot looks the same every day: all "free" photos are one group. Moving it to
    training would leave validation without "free", so that group stays split by time and the build says so; the
    other groups are still kept together."""
    frames = [{"id": f"p{n}", "t": float(n)} for n in range(10)]
    split = {f"p{n}": "val" if n >= 7 else "train" for n in range(10)}
    free = ["p0", "p2", "p4", "p7"]
    classes_of = {f: {"free" if f in free else "occupied"} for f in split}
    groups = {**{f: "p0" for f in free}, "p1": "p1", "p8": "p1"}  # and p8 is a copy of training photo p1
    out, how = export.keep_groups_together(split, frames, groups, classes_of)
    assert how == "could_not_separate"
    assert out["p7"] == "val" and out["p0"] == "train", "the free group keeps its time split"
    assert out["p8"] == out["p1"] == "train", "the other copy still joins its original"
    assert {c for f, part in out.items() if part == "val" for c in classes_of[f]} == {"free", "occupied"}
    # Without the class guard the free group moves whole into training.
    out, how = export.keep_groups_together(split, frames, groups)
    assert how == "kept_together" and out["p7"] == "train"


def test_refill_keeps_a_class_in_training() -> None:
    """Refilling validation skips a group that holds a class's last training images (QA cases)."""
    frames = [{"id": f"f{n}", "t": float(n)} for n in range(15)]
    split = {f"f{n}": "val" if n >= 12 else "train" for n in range(15)}
    classes_of = {f: {"B"} if f in ("f11", "f12") else {"A"} for f in split}
    out, how = export.keep_groups_together(split, frames, {"f3": "g", "f14": "g"}, classes_of)
    assert how == "kept_together" and out["f11"] == "train" and out["f10"] == "val"
    # A clean split exists when refill takes an A photo instead of the last B one in training.
    frames = [{"id": f"f{n}", "t": float(n)} for n in range(10)]
    split = {f"f{n}": "val" if n >= 8 else "train" for n in range(10)}
    classes_of = {f: {"B"} if f in ("f7", "f8") else {"A"} for f in split}
    out, how = export.keep_groups_together(split, frames, {"f2": "g", "f9": "g"}, classes_of)
    assert how == "kept_together" and out["f7"] == "train" and out["f6"] == "val" and out["f9"] == "train"
    # A frame missing from classes_of counts as having no class.
    out, how = export.keep_groups_together(split, frames, {"f0": "g", "f8": "g"}, {"f8": {"B"}})
    assert how in ("kept_together", "could_not_separate")


def test_a_huge_group_does_not_swallow_validation() -> None:
    """Refilling validation skips a group more than twice its size."""
    frames = [{"id": f"p{n}", "t": float(n)} for n in range(10)]
    split = {f"p{n}": "val" if n >= 8 else "train" for n in range(10)}
    groups = {f"p{n}": "p2" for n in range(2, 9)}  # p2..p8: one photo, p8 was in validation
    out, how = export.keep_groups_together(split, frames, groups)
    assert how == "kept_together" and out["p8"] == "train" and out["p9"] == "val"
    assert sorted(f for f, part in out.items() if part == "val") == ["p1", "p9"]


# ---------- the check ----------


def _sizeable_dataset(root: Path, *, leak: bool) -> Path:
    """60 training and 12 validation images of a forklift (plenty) and a person (rare), boxes tiny on a third."""
    images = []
    for i in range(72):
        boxes = [(0, 20, 20, 120, 100)]
        if i % 3 == 0:
            boxes.append((0, 200, 150, 4, 4))  # 4 px of 320 → 8 px at 640: tiny
        if i < 4:
            boxes.append((1, 50, 50, 60, 80))
        images.append({"split": "train" if i < 60 else "val", "img": _picture(100 + i), "boxes": boxes})
    if leak:  # five validation images are copies of training ones
        for k in range(5):
            images[60 + k]["img"] = _copy(images[k]["img"])
    return _detection_dataset(root, images, ["forklift", "person"])


def test_a_photo_set_with_copies_across_the_split_is_flagged(tmp_path: Path) -> None:
    ds = _sizeable_dataset(tmp_path / "v1", leak=True)
    r = H.check(ds, "detection", "images")
    codes = _codes(r)
    assert codes["val_leak"]["level"] == "warn" and codes["val_leak"]["params"] == {"n": 5, "val": 12}
    assert codes["rare_class"]["params"]["classes"] == ["person"] and codes["rare_class"]["params"]["counts"] == {
        "person": 4}
    assert codes["imbalance"]["params"]["most"] == "forklift" and codes["imbalance"]["params"]["ratio"] == 24.0
    assert codes["class_missing_val"]["params"]["classes"] == ["person"]
    assert "no_empty" in codes  # every image has an object: the model never sees a frame with nothing on it
    assert codes["tiny_boxes"]["params"]["tiling"] is True and codes["tiny_boxes"]["params"]["share"] == round(
        24 / 100, 3)
    assert codes["duplicates"]["level"] == "info" and codes["duplicates"]["params"]["images"] == 10
    assert not r["ok"] and r["summary"]["train"] == 60 and r["summary"]["val"] == 12
    assert r["summary"]["classes"]["person"] == {"train": 4, "val": 0}
    names = [a["name"] for a in r["augmentations"]]
    # CI installs no ultralytics: the card then says training uses its defaults instead of listing them.
    assert names[:3] == ["mosaic", "close_mosaic", "hsv"] or names == ["ultralytics_defaults"]
    dup = r["summary"]["duplicates"]
    assert dup["val_with_train_duplicate"] == 5 and len(dup["leak_examples"]) == 5


def test_in_a_video_similar_frames_across_the_split_are_only_noted(tmp_path: Path) -> None:
    r = H.check(_sizeable_dataset(tmp_path / "v1", leak=True), "detection", "video")
    codes = _codes(r)
    assert "val_leak" not in codes and codes["val_similar_video"]["level"] == "info"


def test_a_few_copies_across_the_split_are_info_not_a_warning(tmp_path: Path) -> None:
    images = [{"split": "train" if i < 60 else "val", "img": _picture(300 + i), "boxes": [] if i % 2 else
               [(0, 20, 20, 120, 100)]} for i in range(80)]
    images[60]["img"] = _copy(images[0]["img"])  # 1 of 20 validation images
    r = H.check(_detection_dataset(tmp_path / "v1", images, ["forklift"]), "detection", "images")
    codes = _codes(r)
    assert codes["val_leak_few"]["level"] == "info" and codes["val_leak_few"]["params"] == {"n": 1, "val": 20}
    assert r["ok"] and r["summary"]["empty_images"] == 40


def test_small_mostly_empty_and_unreadable(tmp_path: Path) -> None:
    images = [{"split": "train" if i < 22 else "val", "img": _picture(400 + i),
               "boxes": [(0, 10, 10, 100, 100)] if i < 3 else []} for i in range(25)]
    ds = _detection_dataset(tmp_path / "v1", images, ["spill"])
    (ds / "images/train/f0005.jpg").write_bytes(b"truncated")
    codes = _codes(H.check(ds, "segmentation", "images"))
    assert codes["small_train"]["params"] == {"n": 22, "min": H.SMALL_TRAIN}
    assert codes["small_val"]["params"] == {"n": 3, "min": H.SMALL_VAL}
    assert codes["mostly_empty"]["params"]["share"] == round(22 / 25, 3)
    assert codes["unreadable"]["params"] == {"n": 1}
    assert "tiling" in codes.get("tiny_boxes", {"params": {"tiling": False}})["params"]


def test_classification_counts_images_per_class(tmp_path: Path) -> None:
    ds = tmp_path / "v1"
    rows = []
    for i in range(70):
        cls, split = (0, "train" if i < 50 else "val") if i < 66 else (1, "train")
        rel = f"crops/{split}/c{i}.jpg"
        _save(ds / rel, _picture(500 + i, 96, 96))
        rows.append({"path": rel, "class_index": cls, "split": split})
    with (ds / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class_index", "split"])
        w.writeheader()
        w.writerows(rows)
    (ds / "manifest.json").write_text(json.dumps({"classes": ["clear", "blocked"]}), encoding="utf-8")
    r = H.check(ds, "classification", "video")
    codes = _codes(r)
    assert codes["rare_class"]["params"]["counts"] == {"blocked": 4}
    assert codes["class_missing_val"]["params"]["classes"] == ["blocked"]
    assert "no_empty" not in codes and "tiny_boxes" not in codes and r["summary"]["tiny_share"] is None
    assert r["augmentations"][0]["name"] == "random_resized_crop"


def test_the_result_is_cached_per_task_and_media(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _sizeable_dataset(tmp_path / "v1", leak=False)
    first = H.check(ds, "detection", "images")
    assert (ds / "health.json").is_file()
    calls = []
    real = H._duplicates
    monkeypatch.setattr(H, "_duplicates", lambda *a: calls.append(1) or real(*a))
    assert H.check(ds, "detection", "images") == json.loads(json.dumps(first)) and not calls
    H.check(ds, "detection", "video")  # another reading of the same files: computed again
    H.check(ds, "detection", "images", use_cache=False)
    assert len(calls) == 2
    (ds / "health.json").write_text("{broken", encoding="utf-8")
    assert H.check(ds, "detection", "images")["task"] == "detection"


# ---------- endpoint ----------


def test_the_endpoint_checks_the_latest_or_a_chosen_version(client: TestClient, tmp_path: Path,  # noqa: F811
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    pid = client.post("/api/projects", json={"name": "", "prompt": "Flag forklifts"}).json()["id"]
    r = client.get(f"/api/projects/{pid}/dataset-health")
    assert r.status_code == 400 and r.json()["error"]  # no dataset yet
    _sizeable_dataset(tmp_path / "v2", leak=True)
    monkeypatch.setattr(service, "list_datasets", lambda p: [{"id": "d2", "version": 2, "stats": {"task": "detection"}},
                                                             {"id": "d1", "version": 1, "stats": {}}])
    monkeypatch.setattr(service, "dataset_dir", lambda p, v: tmp_path / f"v{v}")
    real = service.get_project
    monkeypatch.setattr(service, "get_project", lambda p: {**real(p), "media_kind": "images"})
    body = client.get(f"/api/projects/{pid}/dataset-health").json()
    assert body["dataset_version"] == 2 and "val_leak" in _codes(body)
    assert client.get(f"/api/projects/{pid}/dataset-health?version=7").status_code == 404
    r = client.get(f"/api/projects/{pid}/dataset-health?version=1")  # v1's files are gone
    assert r.status_code == 400 and "damaged" in r.json()["message"]
    assert client.get(f"/api/projects/{pid}/dataset-health?version=0").status_code in (400, 422)
    assert client.get("/api/projects/prj_nope/dataset-health").status_code == 404


def test_the_training_plan_sees_the_findings(client: TestClient, tmp_path: Path,  # noqa: F811
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    from cognitix import train_plan

    pid = client.post("/api/projects", json={"name": "", "prompt": "Flag forklifts"}).json()["id"]
    _sizeable_dataset(tmp_path / "v1", leak=True)
    monkeypatch.setattr(service, "list_datasets", lambda p: [{"id": "d1", "version": 1, "stats": {"task": "detection"}}])
    monkeypatch.setattr(service, "dataset_dir", lambda p, v: tmp_path / f"v{v}")
    real = service.get_project
    monkeypatch.setattr(service, "get_project", lambda p: {**real(p), "media_kind": "images", "task": "detection"})
    found = {f["code"]: f for f in train_plan.facts(pid)["health_findings"]}
    assert found["val_leak"] == {"code": "val_leak", "n": 5, "val": 12} and "rare_class" in found

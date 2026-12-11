"""QA tests for the dataset health check (dataset_health.check, duplicate grouping, keep_groups_together, endpoint).

The four bugs this file first documented (a damaged annotation as a 500, the cache ignoring imgsz, a non-object
cache file, 400 for an unknown project) are fixed; the tests now guard them.
"""

from __future__ import annotations

import csv
import itertools
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cognitix import dataset_health as H
from cognitix import export, ml_service, service
from test_route import client  # noqa: F401  (fixture: temp DB, stubbed planner and labeler)


def _picture(seed: int, w: int = 320, h: int = 240) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return cv2.resize(rng.integers(0, 255, (6, 8, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)


def _save(path: Path, img: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    path.write_bytes(buf.tobytes())
    return path


def _coco_dataset(root: Path, images: list[dict], classes: list[str], *, write_files: bool = True) -> Path:
    """images: {"split", "seed", "w", "h", "boxes": [(category_id, x, y, bw, bh)]}; w/h go into COCO as given."""
    root.mkdir(parents=True, exist_ok=True)
    coco: dict = {"images": [], "annotations": [], "categories": [{"id": i, "name": c} for i, c in enumerate(classes)]}
    for n, im in enumerate(images, start=1):
        name = f"images/{im['split']}/f{n:04d}.jpg"
        if write_files:
            _save(root / name, _picture(im.get("seed", n)))
        coco["images"].append({"id": n, "file_name": name, "width": im.get("w", 320), "height": im.get("h", 240)})
        for k, (c, x, y, bw, bh) in enumerate(im.get("boxes", [])):
            coco["annotations"].append({"id": n * 100 + k, "image_id": n, "category_id": c, "bbox": [x, y, bw, bh]})
    (root / "annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({"classes": classes}), encoding="utf-8")
    return root


def _codes(result: dict) -> dict[str, dict]:
    return {f["code"]: f for f in result["findings"]}


# ---------- edge cases of check() ----------


def test_an_empty_dataset_is_reported_not_crashed(tmp_path: Path) -> None:
    ds = _coco_dataset(tmp_path / "v1", [], ["a"])
    r = H.check(ds, "detection", "images")
    codes = _codes(r)
    assert codes["small_train"]["params"]["n"] == 0 and codes["small_val"]["params"]["n"] == 0
    assert r["summary"]["empty_images"] == 0 and r["summary"]["tiny_share"] is None
    assert r["summary"]["duplicates"]["pairs"] == 0 and not r["ok"]


def test_no_validation_images_gives_small_val_and_no_leak_division(tmp_path: Path) -> None:
    images = [{"split": "train", "seed": i, "boxes": [(0, 10, 10, 80, 80)] if i % 2 else []} for i in range(30)]
    images[1]["seed"] = images[0]["seed"]  # an exact copy inside training
    r = H.check(_coco_dataset(tmp_path / "v1", images, ["a"]), "detection", "images")
    codes = _codes(r)
    assert codes["small_val"]["params"] == {"n": 0, "min": H.SMALL_VAL}
    assert "val_leak" not in codes and "val_leak_few" not in codes and "duplicates" in codes
    assert codes["class_missing_val"]["params"]["classes"] == ["a"]


def test_category_ids_out_of_range_do_not_crash_and_are_not_counted(tmp_path: Path) -> None:
    images = [{"split": "train" if i < 25 else "val", "seed": i, "boxes": [(0, 10, 10, 80, 80), (7, 5, 5, 50, 50),
                                                                         (-1, 5, 5, 50, 50)]} for i in range(30)]
    r = H.check(_coco_dataset(tmp_path / "v1", images, ["a"]), "detection", "images")
    assert r["summary"]["classes"] == {"a": {"train": 25, "val": 5}}


def test_zero_or_missing_image_size_is_skipped_for_tiny_boxes(tmp_path: Path) -> None:
    images = [{"split": "train" if i < 25 else "val", "seed": i, "w": 0 if i % 2 else 320, "h": 0 if i % 3 else 240,
               "boxes": [(0, 10, 10, 2, 2)]} for i in range(30)]
    r = H.check(_coco_dataset(tmp_path / "v1", images, ["a"]), "detection", "images")
    # only images with both sides known count: i even and divisible by 3 → 0, 6, 12, 18, 24 → 5 tiny boxes of 5
    assert r["summary"]["tiny_share"] == 1.0


def test_a_classification_set_with_one_class_has_no_imbalance(tmp_path: Path) -> None:
    ds = tmp_path / "v1"
    rows = []
    for i in range(40):
        split = "train" if i < 32 else "val"
        rel = f"images/{split}/only/c{i}.jpg"
        _save(ds / rel, _picture(900 + i, 96, 96))
        rows.append({"path": rel, "class_index": 0, "split": split})
    with (ds / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class_index", "split"])
        w.writeheader()
        w.writerows(rows)
    (ds / "manifest.json").write_text(json.dumps({"classes": ["only"]}), encoding="utf-8")
    r = H.check(ds, "classification", "images")
    codes = _codes(r)
    assert "imbalance" not in codes and "class_missing_val" not in codes
    assert r["summary"]["classes"] == {"only": {"train": 32, "val": 8}}


def test_every_image_unreadable(tmp_path: Path) -> None:
    images = [{"split": "train" if i < 8 else "val", "seed": i} for i in range(10)]
    ds = _coco_dataset(tmp_path / "v1", images, ["a"], write_files=False)
    r = H.check(ds, "detection", "images")
    assert _codes(r)["unreadable"]["params"] == {"n": 10}
    assert r["summary"]["duplicates"]["images"] == 0 and r["summary"]["duplicates"]["val_images"] == 0


def test_a_damaged_annotation_is_reported_as_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _coco_dataset(tmp_path / "v1", [{"split": "train", "seed": 1}], ["a"])
    coco = json.loads((ds / "annotations.coco.json").read_text(encoding="utf-8"))
    coco["annotations"] = [{"id": 1, "image_id": 1, "category_id": None, "bbox": [0, 0, 5, 5]}]
    (ds / "annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    monkeypatch.setattr(service, "list_datasets", lambda p: [{"id": "d1", "version": 1, "stats": {"task": "detection"}}])
    monkeypatch.setattr(service, "dataset_dir", lambda p, v: ds)
    monkeypatch.setattr(service, "get_project", lambda p: {"media_kind": "images"})
    with pytest.raises(service.Invalid):
        ml_service.health("prj_x")


# ---------- the cache ----------


def test_the_cache_respects_imgsz(tmp_path: Path) -> None:
    images = [{"split": "train" if i < 25 else "val", "seed": i, "boxes": [(0, 10, 10, 8, 8)]} for i in range(30)]
    ds = _coco_dataset(tmp_path / "v1", images, ["a"])
    assert H.check(ds, "detection", "images")["imgsz"] == 640
    assert H.check(ds, "detection", "images", imgsz=1280)["imgsz"] == 1280


def test_a_cache_file_that_is_not_an_object_is_ignored(tmp_path: Path) -> None:
    images = [{"split": "train" if i < 25 else "val", "seed": i} for i in range(30)]
    ds = _coco_dataset(tmp_path / "v1", images, ["a"])
    (ds / "health.json").write_text("[]", encoding="utf-8")
    assert H.check(ds, "detection", "images")["task"] == "detection"


def test_a_stale_cache_from_an_older_health_version_is_recomputed(tmp_path: Path) -> None:
    images = [{"split": "train" if i < 25 else "val", "seed": i} for i in range(30)]
    ds = _coco_dataset(tmp_path / "v1", images, ["a"])
    (ds / "health.json").write_text(json.dumps({"health_version": H.HEALTH_VERSION - 1, "task": "detection",
                                                "media": "images", "findings": ["stale"]}), encoding="utf-8")
    r = H.check(ds, "detection", "images")
    assert r["health_version"] == H.HEALTH_VERSION and "stale" not in r["findings"]


# ---------- grouping ----------


def _pairs(hashes: list[int]) -> list[tuple[int, int]]:
    return [(i, j) for i in range(len(hashes)) for j in range(i + 1, len(hashes))
            if bin(hashes[i] ^ hashes[j]).count("1") <= H.NEAR_DUP_BITS]


def _components(n: int, pairs: list[tuple[int, int]]) -> list[frozenset[int]]:
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for i, j in pairs:
        adj[i].add(j)
        adj[j].add(i)
    seen, out = set(), []
    for s in range(n):
        if s in seen:
            continue
        stack, comp = [s], set()
        while stack:
            v = stack.pop()
            if v in comp:
                continue
            comp.add(v)
            stack.extend(adj[v] - comp)
        seen |= comp
        if len(comp) > 1:
            out.append(frozenset(comp))
    return out


@pytest.mark.parametrize("seed", range(5))
def test_union_find_groups_equal_connected_components(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    rnd = random.Random(seed)
    base = [rnd.getrandbits(64) for _ in range(12)]
    hashes = [b ^ (1 << rnd.randrange(64) if rnd.random() < 0.5 else 0) for b in base for _ in range(rnd.randint(1, 4))]
    rnd.shuffle(hashes)
    keys = [f"k{i}" for i in range(len(hashes))]
    lookup = dict(zip(keys, hashes))
    monkeypatch.setattr(H, "dhash_all", lambda p, crop=None: [lookup[p.name]] * 8)  # no mirrored copies here
    groups = H.duplicate_groups({k: Path(k) for k in keys})
    got = {frozenset(k for k, g in groups.items() if g == root) for root in set(groups.values())}
    want = {frozenset(keys[i] for i in comp) for comp in _components(len(hashes), _pairs(hashes))}
    assert got == want
    assert all(groups[groups[k]] == groups[k] for k in groups)  # the group key is itself a member


def test_a_chain_of_slowly_changing_photos_becomes_one_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transitivity: a time-lapse where each photo is 2 bits from the previous one joins photos 60 bits apart."""
    hashes, h = [], 0
    for i in range(30):
        hashes.append(h)
        h ^= 0b11 << (2 * (i % 32))
    lookup = {f"p{i}": hv for i, hv in enumerate(hashes)}
    monkeypatch.setattr(H, "dhash_all", lambda p, crop=None: [lookup[p.name]] * 8)  # no mirrored copies here
    groups = H.duplicate_groups({k: Path(k) for k in lookup})
    assert len(groups) == 30 and len(set(groups.values())) == 1
    assert bin(hashes[0] ^ hashes[-1]).count("1") > 4 * H.NEAR_DUP_BITS


@pytest.mark.parametrize("seed", range(30))
def test_keep_groups_together_never_straddles_and_never_empties_val(seed: int) -> None:
    rnd = random.Random(seed)
    n = rnd.randint(2, 25)
    frames = [{"id": f"f{i}", "t": float(i)} for i in range(n)]
    split = export.split_by_time(frames)
    groups: dict[str, str] = {}
    ids = [f["id"] for f in frames]
    for _ in range(rnd.randint(0, 5)):
        members = rnd.sample(ids, rnd.randint(2, min(4, n)))
        if any(m in groups for m in members):
            continue
        for m in members:
            groups[m] = members[0]
    out, how = export.keep_groups_together(split, frames, groups)
    assert set(out) == set(split)
    if not groups:
        assert how is None and out == split
        return
    want = list(split.values()).count("val")
    if how == "could_not_separate":
        assert out == split
        return
    assert how == "kept_together"
    for g in set(groups.values()):
        assert len({out[f] for f, k in groups.items() if k == g}) == 1
    have = list(out.values()).count("val")
    assert 1 <= have <= max(2 * want, want + 1) and "train" in out.values()


def test_validation_is_refilled_to_its_size() -> None:
    """100 photos, 20 in val; 19 val photos are copies of train photos: they join training, and the latest 19
    training photos take their place, so validation stays at 20."""
    frames = [{"id": f"f{i}", "t": float(i)} for i in range(100)]
    split = export.split_by_time(frames)
    groups = {f"f{80 + k}": f"f{k}" for k in range(19)} | {f"f{k}": f"f{k}" for k in range(19)}
    out, how = export.keep_groups_together(split, frames, groups)
    assert how == "kept_together" and list(out.values()).count("val") == 20
    assert all(out[f"f{80 + k}"] == "train" for k in range(19)) and out["f61"] == "val" and out["f60"] == "train"


def test_when_every_val_photo_is_a_copy_whole_groups_move(tmp_path: Path) -> None:
    frames = [{"id": f"f{i}", "t": float(i)} for i in range(10)]
    split = export.split_by_time(frames)  # f8, f9 in val
    groups = {"f0": "f0", "f8": "f0", "f1": "f1", "f9": "f1"}
    out, how = export.keep_groups_together(split, frames, groups)
    assert how == "kept_together" and out["f0"] == out["f8"] and out["f1"] == out["f9"]
    assert list(out.values()).count("val") >= 2


def test_classification_groups_compare_the_cropped_region(tmp_path: Path) -> None:
    """Two different photos whose class region is the same picture: the dataset keeps only the region, so they are
    copies there and are grouped (as the check, which hashes the exported crops, sees them)."""
    region = _picture(77, 160, 120)
    a, b = _picture(1), _picture(2)
    a[:120, :160] = region
    b[:120, :160] = region
    pa, pb = _save(tmp_path / "a.jpg", a), _save(tmp_path / "b.jpg", b)
    assert H.duplicate_groups({"a": pa, "b": pb}) == {}
    assert H.duplicate_groups({"a": pa, "b": pb}, crop=lambda img: img[:120, :160]) == {"a": "a", "b": "a"}


# ---------- endpoint ----------


def test_an_unknown_project_is_404_without_stubs(client: TestClient) -> None:  # noqa: F811
    r = client.get("/api/projects/prj_nope/dataset-health")
    assert r.status_code == 404, r.json()


def test_query_validation_of_version(client: TestClient) -> None:  # noqa: F811
    pid = client.post("/api/projects", json={"name": "", "prompt": "Flag forklifts"}).json()["id"]
    for bad in ("0", "-1", "abc", "100001", "1.5"):
        r = client.get(f"/api/projects/{pid}/dataset-health?version={bad}")
        assert r.status_code == 422, (bad, r.status_code)
    r = client.get(f"/api/projects/{pid}/dataset-health?version=3")
    assert r.status_code == 404 and r.json() == {"error": "not_found", "message": "Not found."}
    r = client.get(f"/api/projects/{pid}/dataset-health")
    assert r.status_code == 400 and r.json()["error"] == "invalid" and r.json()["message"]


def test_backend_codes_and_augmentations_have_ui_text() -> None:
    """Every finding code check() can emit and every augmentation name has an EN and RU string in the web app."""
    parts = (Path(__file__).resolve().parents[2] / "web" / "src" / "i18n.parts.ts").read_text(encoding="utf-8")
    src = Path(H.__file__).read_text(encoding="utf-8")
    import re

    codes = set(re.findall(r'_finding\("(?:warn|info)", "([a-z_]+)"', src))
    assert codes >= {"small_train", "val_leak", "duplicates"}
    names = {a["name"] for task in ("detection", "segmentation", "classification") for a in H.augmentations(task)}
    names |= {"ultralytics_defaults", "degrees", "mixup", "copy_paste", "flipud"}
    for key in itertools.chain((f"health.f.{c}" for c in codes), (f"health.aug.{n}" for n in names)):
        assert parts.count(f'"{key}":') == 2, key  # once in en, once in ru

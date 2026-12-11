"""Quality gate: a new package goes to the devices only if it is not worse than the one they run, on the same
validation frames; otherwise it is held until a person releases it (or pins a version)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from cognitix import db, devices, gate, ml_service, service
from cognitix.ml.package import build_package
from test_devices import _model
from test_drift import env  # noqa: F401  (fixture: temp DB, a detection project, UI and gateway clients)


def _dataset(env: dict, version: int, n: int = 6) -> None:
    """Validation frames with one forklift box where the constant test detector puts its box (the centre)."""
    ds = service.dataset_dir(env["pid"], version)
    (ds / "images" / "val").mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for i in range(n):
        name = f"images/val/f{i}.jpg"
        cv2.imwrite(str(ds / name), np.full((64, 64, 3), 90 + i, np.uint8))
        images.append({"id": i, "file_name": name, "width": 64, "height": 64})
        anns.append({"id": i, "image_id": i, "category_id": 0, "bbox": [24, 24, 16, 16]})
    (ds / "annotations.coco.json").write_text(json.dumps({"images": images, "annotations": anns,
                                                          "categories": [{"id": 0, "name": "forklift"}]}))


def _build(env: dict, version: str, conf: float, *, classes: tuple[str, ...] = ("forklift",),
           dataset_version: int = 1) -> dict:
    """A detection package whose constant model finds the centre box with this confidence, checked by the gate
    and stored the way the package job stores it."""
    folder = env["dir"] / "pkgs"
    folder.mkdir(exist_ok=True)
    pkg = build_package(folder / f"p-{version}.zip", version=version, onnx_path=_model(folder / f"m{version}.onnx",
                                                                                         conf),
                        classes=list(classes), imgsz=64, zone=None, rule=None, dataset_version=str(dataset_version),
                        train_meta={})
    verdict = gate.check(env["pid"], Path(pkg["path"]), {"task": "detection", "dataset_version": dataset_version})
    db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
               db.new_id("run"), env["pid"], "package",
               db.dumps({"version": version, "path": pkg["path"], "gate": verdict,
                         "package": {"sha256": pkg["sha256"], "size_bytes": pkg["size_bytes"]}}), db.now())
    time.sleep(0.01)  # packages are ordered by creation time
    return verdict


def _following(env: dict) -> str | None:
    return devices.target_version(env["pid"])


def test_the_first_package_goes_out_and_a_better_one_follows(env: dict) -> None:
    _dataset(env, 1)
    assert _build(env, "1.0.0", 0.6)["status"] == "first"
    assert _following(env) == "1.0.0"
    v2 = _build(env, "2.0.0", 0.9)
    assert v2["status"] == "passed" and v2["against"] == "1.0.0"
    assert v2["candidate"]["recall"] == v2["current"]["recall"] == 1.0 and v2["images"] == 6
    assert _following(env) == "2.0.0"


def test_a_worse_package_is_held_and_devices_stay_until_a_person_releases_it(env: dict) -> None:
    _dataset(env, 1)
    _build(env, "1.0.0", 0.9)
    held = _build(env, "2.0.0", 0.1)  # below conf 0.25: the box is never reported, recall falls to 0
    assert held["status"] == "held" and held["code"] == "worse" and "recall 0.000 < 1.000" in held["reason"]
    assert _following(env) == "1.0.0"
    reg = ml_service.registry(env["pid"])
    assert reg["target"] == "1.0.0"
    assert next(v for v in reg["versions"] if v["version"] == "2.0.0")["gate"]["status"] == "held"
    # A better package built after the held one is compared with what devices run (1.0.0) and goes out.
    assert _build(env, "3.0.0", 0.95)["against"] == "1.0.0"
    assert _following(env) == "3.0.0"
    # Releasing the held one does not move devices back to an older version: they follow the newest allowed one.
    r = env["ui"].post(f"/api/projects/{env['pid']}/packages/2.0.0/release")
    assert r.status_code == 200 and r.json()["gate"]["status"] == "released"
    assert _following(env) == "3.0.0"
    assert env["ui"].post(f"/api/projects/{env['pid']}/packages/2.0.0/release").status_code == 400  # not held now
    assert env["ui"].post(f"/api/projects/{env['pid']}/packages/9.9.9/release").status_code == 404


def test_releasing_the_newest_held_package_sends_it_out(env: dict) -> None:
    _dataset(env, 1)
    _build(env, "1.0.0", 0.9)
    _build(env, "2.0.0", 0.1)
    assert _following(env) == "1.0.0"
    env["ui"].post(f"/api/projects/{env['pid']}/packages/2.0.0/release")
    assert _following(env) == "2.0.0"


def test_a_pin_overrides_the_gate(env: dict) -> None:
    _dataset(env, 1)
    _build(env, "1.0.0", 0.9)
    _build(env, "2.0.0", 0.1)
    devices.set_target(env["pid"], "2.0.0")
    assert _following(env) == "2.0.0"
    devices.set_target(env["pid"], None)
    assert _following(env) == "1.0.0"


def test_changed_classes_or_a_missing_dataset_hold_the_package(env: dict) -> None:
    _dataset(env, 1)
    _build(env, "1.0.0", 0.9)
    v2 = _build(env, "2.0.0", 0.9, classes=("pallet",))
    assert v2["status"] == "held" and v2["code"] == "classes_changed"
    v3 = _build(env, "3.0.0", 0.9, dataset_version=7)  # dataset v7 was never written
    assert v3["status"] == "held" and v3["code"] == "no_dataset"
    assert _following(env) == "1.0.0"


@pytest.mark.parametrize("task, metric", [("classification", "balanced_accuracy"), ("segmentation", "miou")])
def test_classification_and_segmentation_compare_training_scores_on_the_same_dataset(env: dict, task: str,
                                                                                     metric: str) -> None:
    def train(score: float, ds: int) -> str:
        rid = db.new_id("run")
        db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)", rid,
                   env["pid"], "train", db.dumps({"task": task, "dataset_version": ds, "metrics": {metric: score}}),
                   db.now())
        return rid

    def package(version: str, score: float, ds: int) -> dict:
        tr = train(score, ds)
        meta = db.loads(db.one("SELECT meta_json FROM runs WHERE id=?", tr)["meta_json"])
        zpath = env["dir"] / f"{task}-{version}.zip"
        zpath.write_bytes(b"not read for this task")
        verdict = gate.check(env["pid"], zpath, meta)
        db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
                   db.new_id("run"), env["pid"], "package",
                   db.dumps({"version": version, "path": str(zpath), "train_run": tr, "gate": verdict}), db.now())
        time.sleep(0.01)
        return verdict

    assert package("1.0.0", 0.80, 1)["status"] == "first"
    assert package("2.0.0", 0.81, 1)["status"] == "passed"
    worse = package("3.0.0", 0.70, 1)
    assert worse["status"] == "held" and worse["code"] == "worse"
    other = package("4.0.0", 0.99, 2)  # scored on other validation frames: a person decides
    assert other["status"] == "held" and other["code"] == "not_comparable"
    assert _following(env) == "2.0.0"


def test_packages_built_before_the_gate_still_go_out(env: dict) -> None:
    folder = env["dir"]
    for v in ("1.0.0", "2.0.0"):
        (folder / f"{v}.zip").write_bytes(b"x")
        db.execute("INSERT INTO runs(id, project_id, kind, meta_json, created_at) VALUES(?,?,?,?,?)",
                   db.new_id("run"), env["pid"], "package", db.dumps({"version": v, "path": str(folder / f"{v}.zip")}),
                   db.now())
        time.sleep(0.01)
    assert _following(env) == "2.0.0"

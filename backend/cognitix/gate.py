"""Quality gate before a new package goes to the devices.

A new package is compared with the one the devices run now, on the same validation frames. If it is worse, or the
two cannot be compared, it is held: the devices stay on the current version until a person releases the new one
(or pins a version by hand). The first package of a project has nothing to be compared with and goes out.

Detection: both packages' default models (the ones devices actually run, FP32 or INT8) are run on the validation
frames of the new package's dataset, exactly as the package runs them (accel.evaluate_detector).
Classification and segmentation: their training scores are compared, and only when both were trained on the same
dataset version (the same validation frames); otherwise the new package is held as not comparable.
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from . import db, devices, service

MAP50_TOLERANCE = 0.01  # a new detector may score at most 1 point of mAP50 lower and still go out
RATE_TOLERANCE = 0.05  # precision and recall at conf 0.25: at most 5 points lower
SCORE_TOLERANCE = 0.01  # classification balanced accuracy / segmentation mean IoU at training
ALLOWED = ("first", "passed", "released")
TRAIN_METRIC = {"classification": "balanced_accuracy", "segmentation": "miou"}


def allows(gate: dict[str, Any] | None) -> bool:
    """May devices that follow the newest package get this one? Packages built before the gate have none: yes."""
    return gate is None or gate.get("status") in ALLOWED


def check(pid: str, candidate_zip: Path, train_meta: dict[str, Any]) -> dict[str, Any]:
    """The gate verdict for a package just built (before it is stored): {status, code, against, reason, ...}.

    The baseline is the newest package the gate let out (what devices that follow the newest version get), not a
    version pinned by hand: a pin is a person's temporary choice and must not lower the bar for later packages.
    The gate never fails a package build: an error in it holds the package with the error as the reason."""
    try:
        return _check(pid, candidate_zip, train_meta)
    except Exception as exc:  # noqa: BLE001 - any failure holds the package for a person, never passes it
        detail = f"{type(exc).__name__}: {exc}"[:300]
        return _held("gate_error", None, f"the quality check failed: {detail}")


def _check(pid: str, candidate_zip: Path, train_meta: dict[str, Any]) -> dict[str, Any]:
    pkgs = devices._packages(pid)
    base = next((p for p in reversed(pkgs) if allows(p.get("gate"))), None)
    if base is None:
        if pkgs:  # only held packages are left on disk: nothing approved to compare with, a person decides
            return _held("no_baseline", None, "no package the gate let out is left to compare with")
        return {"status": "first", "code": "first", "against": None,
                "reason": "the project's first package: nothing to compare with"}
    task = train_meta.get("task") or "detection"
    if task == "detection":
        return _check_detection(pid, candidate_zip, Path(base["path"]), base["version"], train_meta)
    return _check_score(pid, base, base["version"], train_meta, task)


def is_worse(new: float, cur: float, tolerance: float) -> bool:
    """Lower by more than `tolerance` (a drop of exactly the tolerance is allowed; rounded so that float noise
    such as 0.2 - 0.15 = 0.05000000000000002 does not hold a package)."""
    return round(cur - new, 4) > tolerance


def _held(code: str, against: str | None, reason: str, **extra: Any) -> dict[str, Any]:
    return {"status": "held", "code": code, "against": against, "reason": reason, **extra}


def _check_detection(pid: str, new_zip: Path, cur_zip: Path, current: str, train_meta: dict[str, Any]) -> dict:
    from .ml import accel

    new_man, cur_man = _manifest(new_zip), _manifest(cur_zip)
    if (cur_man.get("task") or "detection") != "detection":
        return _held("not_comparable", current, f"{current} is not a detection package")
    if list(new_man.get("classes") or []) != list(cur_man.get("classes") or []):
        return _held("classes_changed", current,
                     f"the classes changed since {current}: the two models answer different questions")
    if train_meta.get("dataset_version") is None:
        return _held("no_dataset", current, "the new model's dataset version is unknown: nothing to check on")
    ds = service.dataset_dir(pid, int(train_meta["dataset_version"]))
    if not (ds / "annotations.coco.json").is_file():
        return _held("no_dataset", current, "the dataset the new model was trained on is gone: nothing to check on")
    scores: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="cognitix-gate-") as tmp:
        for name, zpath, man in (("candidate", new_zip, new_man), ("current", cur_zip, cur_man)):
            model = _extract_model(zpath, man, Path(tmp) / name)
            s = accel.evaluate_detector(model, list(man["classes"]), ds, int(man["imgsz"]),
                                        tiling=_tiling(zpath))
            scores[name] = {k: s.get(k) for k in ("map50", "precision", "recall", "images", "objects")}
            scores[name]["model"] = man.get("model_file", "model.onnx")
    new, cur = scores["candidate"], scores["current"]
    common = {"against": current, "candidate": new, "current": cur, "dataset_version": train_meta["dataset_version"],
              "images": new.get("images"), "objects": new.get("objects")}
    if new.get("map50") is None or cur.get("map50") is None:
        return _held("no_boxes", **common, reason="the validation frames have no boxes to compare the models on")
    worse = [f"{name} {new[key]:.3f} < {cur[key]:.3f}" for key, name, tol in
             (("map50", "mAP50", MAP50_TOLERANCE), ("precision", "precision", RATE_TOLERANCE),
              ("recall", "recall", RATE_TOLERANCE))
             if new.get(key) is not None and cur.get(key) is not None and is_worse(new[key], cur[key], tol)]
    on = f"on the same {new.get('images')} validation frames ({new.get('objects')} objects)"
    if worse:
        return _held("worse", **common, reason=f"worse than {current} {on}: " + ", ".join(worse))
    return {"status": "passed", "code": "not_worse", **common, "reason": f"not worse than {current} {on}"}


def _check_score(pid: str, cur: dict[str, Any], current: str, train_meta: dict[str, Any], task: str) -> dict:
    metric = TRAIN_METRIC[task]
    cur_meta = db.loads(db.one("SELECT meta_json FROM runs WHERE id=?", cur["run"])["meta_json"]) or {}
    cur_train = db.one("SELECT meta_json FROM runs WHERE id=?", cur_meta.get("train_run"))
    cur_train_meta = (db.loads(cur_train["meta_json"]) or {}) if cur_train else {}
    if (cur_train_meta.get("task") or "detection") != task:
        return _held("not_comparable", current, f"{current} is not a {task} package")
    if str(cur_train_meta.get("dataset_version")) != str(train_meta.get("dataset_version")):
        return _held("not_comparable", current,
                     f"{current} was scored on dataset v{cur_train_meta.get('dataset_version')}, the new model on "
                     f"v{train_meta.get('dataset_version')}: different validation frames, so no fair comparison")
    new_s = (train_meta.get("metrics") or {}).get(metric)
    cur_s = (cur_train_meta.get("metrics") or {}).get(metric)
    common = {"against": current, "candidate": {metric: new_s}, "current": {metric: cur_s},
              "dataset_version": train_meta.get("dataset_version")}
    if new_s is None or cur_s is None:
        return _held("no_score", **common, reason=f"no {metric} to compare")
    if is_worse(new_s, cur_s, SCORE_TOLERANCE):
        return _held("worse", **common, reason=f"worse than {current} on the same validation frames: "
                                                f"{metric} {new_s:.3f} < {cur_s:.3f}")
    return {"status": "passed", "code": "not_worse", **common,
            "reason": f"not worse than {current} on the same validation frames ({metric} {new_s:.3f} vs {cur_s:.3f})"}


def _manifest(zpath: Path) -> dict[str, Any]:
    with zipfile.ZipFile(zpath) as zf:
        return json.loads(zf.read("manifest.json"))


def _tiling(zpath: Path) -> dict[str, Any] | None:
    """The tiling the package runs with (rules.json "inference"), so both models are run as on the device."""
    with zipfile.ZipFile(zpath) as zf:
        if "rules.json" not in zf.namelist():
            return None
        return (json.loads(zf.read("rules.json")).get("inference") or {}).get("tiling")


def _extract_model(zpath: Path, manifest: dict[str, Any], folder: Path) -> Path:
    """The model file the package runs by default, written to `folder`."""
    name = str(manifest.get("model_file") or "model.onnx")
    if name not in ("model.onnx", "model.int8.onnx"):
        raise ValueError(f"unexpected model file in the package: {name}")
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        (folder / name).write_bytes(zf.read(name))
    return folder / name


def release(pid: str, version: str) -> dict[str, Any]:
    """A person lets a held package go to the devices that follow the newest one."""
    for r in db.all_rows("SELECT id, meta_json FROM runs WHERE project_id=? AND kind='package'", pid):
        meta = db.loads(r["meta_json"]) or {}
        if str(meta.get("version")) == version:
            gate = dict(meta.get("gate") or {})
            if gate.get("status") != "held":
                raise service.Invalid(f"{version} is not held")
            gate.update(status="released", released_at=db.now())
            db.execute("UPDATE runs SET meta_json=? WHERE id=?", db.dumps({**meta, "gate": gate}), r["id"])
            return {"version": version, "gate": gate}
    raise service.NotFound(version)

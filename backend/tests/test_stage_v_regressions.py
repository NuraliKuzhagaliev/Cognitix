"""Regressions found in the independent review of stage V (detector comparison). Each test states the failure it
guards against; they exercise scripts/compare_detectors.py and scripts/detect_native.py with fakes only."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_detectors as C  # noqa: E402
import detect_native as N  # noqa: E402


def fake_row(detections: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"dets": "d", "detections": detections or {"model": "m", "model_sha256": "s"}, "runtime": "onnx",
            "boxes": {"person": {"recall": 0.5, "by_size": {}, "precision": 0.9}},
            "events": {"fa_per_hour": 10.0, "fa_per_hour_ci_boot": [5.0, 20.0], "miss_rate": 0.2,
                       "miss_rate_ci_boot": [0.1, 0.3], "reference": 10, "hours": 1.0},
            "rules": {"near": {"reference": 5, "matched": 3, "false_alarms": 4, "missed": 2}}}


def run_table(monkeypatch: pytest.MonkeyPatch, out: Path, set_name: str, cands: list[str]) -> None:
    argv = ["x", "table", "--set", set_name, "--out", str(out)]
    for c in cands:
        argv += ["--cand", c]
    monkeypatch.setattr(sys, "argv", argv)
    C.main()


# --------------------------------------------------------------------------------------------------------------------
# compare_detectors.py table: what is carried over from the previous JSON
# --------------------------------------------------------------------------------------------------------------------


def test_a_sweep_made_under_other_event_rules_is_not_carried_over(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """The sweep's FA/h and misses depend on the zone, rules, tolerances and tracker, not only on the boxes. After a
    rule change the table is rebuilt with new event numbers but kept the old sweep next to them."""
    cfg = {"classes": ["person"], "step": 6, "conf": 0.25, "rules": [{"id": "near", "max_dist": 0.1}]}
    monkeypatch.setattr(C, "row", lambda set_name, dets: fake_row())
    monkeypatch.setattr(C.E, "load_config", lambda kind: cfg)
    out = tmp_path / "t.json"
    run_table(monkeypatch, out, "warehouse-val", ["a=x/a"])
    doc = json.loads(out.read_text())
    doc["candidates"]["a"]["sweep"] = [{"conf": 0.3, "fa_per_hour": 1.0, "miss_rate": 0.1}]  # as `sweep` writes it
    out.write_text(json.dumps(doc))
    cfg["rules"] = [{"id": "near", "max_dist": 0.2}]  # the rules change; the cached boxes do not
    run_table(monkeypatch, out, "warehouse-val", ["a=x/a"])
    assert "sweep" not in json.loads(out.read_text())["candidates"]["a"]


def test_speed_is_not_carried_over_to_the_same_weights_run_by_another_runtime(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """`detections` (model path, sha256, imgsz, device) is the same for yoloe-26l-seg.pt run zero-shot with text
    prompts and run with its own vocabulary; the cache key (meta.json "key") differs, the carried-over speed does not
    notice."""
    for name, meta in (("zs", {"key": "k-prompts", "runtime": "ultralytics", "prompts": {"person": ["person"]}}),
                       ("own", {"key": "k-own", "runtime": "ultralytics", "prompts": None})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "meta.json").write_text(json.dumps(meta))
    out = tmp_path / "t.json"
    old = {**fake_row(), "dets": str(tmp_path / "zs"), "runtime": "ultralytics", "speed": {"gpu_ms": 3.0}}
    out.write_text(json.dumps({"set": "warehouse-val", "candidates": {"a": old}}))
    monkeypatch.setattr(C, "row", lambda set_name, dets: {**fake_row(), "dets": str(dets), "runtime": "ultralytics"})
    monkeypatch.setattr(C.E, "load_config", lambda kind: {"classes": ["person"]})
    run_table(monkeypatch, out, "warehouse-val", [f"a={tmp_path / 'own'}"])
    assert "speed" not in json.loads(out.read_text())["candidates"]["a"]


def test_candidates_of_another_set_are_not_merged_into_the_table(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """--out of a warehouse-val table with --set meva: the old warehouse-val rows were merged in and the file was
    relabelled "set": "meva", so one table mixed numbers of two sets."""
    out = tmp_path / "t.json"
    out.write_text(json.dumps({"set": "warehouse-val", "candidates": {"a": fake_row()}}))
    monkeypatch.setattr(C, "row", lambda set_name, dets: fake_row())
    monkeypatch.setattr(C.E, "load_config", lambda kind: {"classes": ["person"]})
    try:
        run_table(monkeypatch, out, "meva", ["b=x/b"])
    except SystemExit:
        return  # refusing is a fix too
    doc = json.loads(out.read_text())
    assert doc["set"] != "meva" or "a" not in doc["candidates"]


# --------------------------------------------------------------------------------------------------------------------
# compare_detectors.py row: every rule of the config is reported
# --------------------------------------------------------------------------------------------------------------------


def test_the_row_reports_every_rule_the_events_were_counted_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RULES is hard-coded to enter/dwell/near/crowd; benchmarks/events/warehouse.json also has `line`. D-FINE's 217
    line-crossing false alarms on warehouse-val are in its FA/h but in no rule column."""
    (tmp_path / "meta.json").write_text(json.dumps({"runtime": "dfine"}))
    rule = {"reference": 0, "matched": 0, "false_alarms": 217, "missed": 0}
    monkeypatch.setattr(C.E, "boxes", lambda s, d: {"detections": {}, "classes": {}})
    monkeypatch.setattr(C.E, "evaluate", lambda s, d: {
        "overall": {"fa_per_hour": 1.0, "fa_per_hour_ci_boot": [0, 2], "miss_rate": 0.1, "miss_rate_ci_boot": [0, 1],
                    "reference": 1, "hours": 1.0},
        "rules": {r: {**rule, "false_alarms": 217 if r == "line" else 0} for r in
                  ("enter", "dwell", "line", "near", "crowd")}})
    r = C.row("warehouse-val", tmp_path)
    assert r["rules"].get("line", {}).get("false_alarms") == 217


# --------------------------------------------------------------------------------------------------------------------
# compare_detectors.py speed: the runner rebuilt from meta.json is the one the boxes were cached with
# --------------------------------------------------------------------------------------------------------------------


class FakeUltralytics:
    prompted: list[list[str]] = []

    def __init__(self, path: str) -> None:
        self.names = {i: n for i, n in enumerate(["person", "forklift"])}

    def set_classes(self, words: list[str]) -> None:
        FakeUltralytics.prompted.append(words)

    def predict(self, img: Any, **kw: Any) -> list[Any]:
        return [types.SimpleNamespace(boxes=types.SimpleNamespace(xyxyn=np.zeros((0, 4)), conf=np.zeros(0),
                                                                  cls=np.zeros(0)))]


def test_speed_of_a_zero_shot_yoloe_cache_runs_the_prompted_model(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """detect_native --runtime yoloe stores {"runtime": "ultralytics", "prompts": {...}}; `speed` rebuilds the runner
    from meta["runtime"] alone, so it times YOLOE with its own vocabulary instead of the five text prompts."""
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeUltralytics, YOLOE=FakeUltralytics))
    FakeUltralytics.prompted = []
    model = tmp_path / "yoloe.pt"
    model.write_bytes(b"w")
    cached_with = N.make_runner("yoloe", model, 640, "cuda")
    assert FakeUltralytics.prompted, "the cache run itself sets the prompts"
    dets = tmp_path / "dets"
    dets.mkdir()
    (dets / "meta.json").write_text(json.dumps({"model": str(model), "classes": cached_with.classes, "imgsz": 640,
                                                **cached_with.extra}))
    FakeUltralytics.prompted = []
    C.speed(dets, [np.zeros((8, 8, 3), np.uint8)], "cuda", warmup=0)
    assert FakeUltralytics.prompted, "speed() timed the model without the prompts the boxes were made with"


# --------------------------------------------------------------------------------------------------------------------
# detect_native.py: DETR outputs get the same duplicate suppression as the YOLO path
# --------------------------------------------------------------------------------------------------------------------


def test_two_deimv2_queries_on_one_object_give_one_box() -> None:
    """The ONNX/YOLO path runs class-wise NMS at DETECT_IOU (0.45); the DETR runners keep every query. On the cached
    warehouse-val boxes (conf >= 0.25) that NMS would drop 23 073 duplicate person boxes of DEIMv2-M (19 372 of
    31 500 frames) and 4 981 of RF-DETR-M, against 3 of YOLO11s: each duplicate can start a second track."""
    r = N.DEIMv2OnnxRunner.__new__(N.DEIMv2OnnxRunner)
    r.imgsz, r.classes = 640, ["person", "forklift"]

    class Session:
        def run(self, _outputs: Any, feed: Any) -> tuple[np.ndarray, ...]:
            return (np.array([[0, 0]]),
                    np.array([[[100.0, 100.0, 200.0, 400.0], [104.0, 102.0, 204.0, 404.0]]], np.float32),
                    np.array([[0.9, 0.6]], np.float32))

    r.session = Session()
    dets = r(np.zeros((360, 480, 3), np.uint8))
    assert len(dets) == 1

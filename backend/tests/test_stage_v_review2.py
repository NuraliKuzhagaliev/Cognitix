"""Second independent review of stage V (detector comparison). Each test states the failure it guards against; fakes
only (no model, no video, no GPU)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_detectors as C  # noqa: E402


def fake_row() -> dict[str, Any]:
    return {"dets": "d", "cache_key": "k", "detections": {"model": "m"}, "runtime": "onnx",
            "boxes": {"person": {"recall": 0.5, "by_size": {}, "precision": 0.9}},
            "events": {"fa_per_hour": 10.0, "fa_per_hour_ci_boot": [5.0, 20.0], "miss_rate": 0.2,
                       "miss_rate_ci_boot": [0.1, 0.3], "reference": 10, "hours": 1.0},
            "rules": {"near": {"reference": 5, "matched": 3, "false_alarms": 4, "missed": 2}}}


@pytest.mark.parametrize("failure", [
    ValueError("cuda needs onnxruntime-gpu instead of onnxruntime"),  # runtime.set_device without the GPU wheel
    RuntimeError("cuda is not usable here (ONNX Runtime fell back to CPUExecutionProvider)"),  # session fallback
])
def test_speed_of_an_onnx_candidate_survives_a_gpu_the_runtime_cannot_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                         failure: Exception) -> None:
    """`speed` promises that a device the runtime does not run on is recorded as None with the reason and the other
    devices are still measured. It catches only SystemExit; the package runtime signals an unusable GPU with
    ValueError (set_device) or RuntimeError (provider fallback), so the whole command stops and the CPU is never
    measured."""
    from cognitix.ml import runtime as R

    dets = tmp_path / "dets"
    dets.mkdir()
    (dets / "meta.json").write_text(json.dumps({"model": str(tmp_path / "m.onnx"), "classes": ["person"],
                                                "imgsz": 640, "key": "k"}))
    table = tmp_path / "t.json"
    table.write_text(json.dumps({"set": "warehouse-val", "candidates": {"a": {**fake_row(), "dets": str(dets)}}}))

    def set_device(spec: str) -> None:
        if spec == "cuda":
            raise failure

    class FakeDetector:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def detect(self, img: Any) -> list[Any]:
            return []

    monkeypatch.setattr(R, "set_device", set_device)
    monkeypatch.setattr(R, "Detector", FakeDetector)
    monkeypatch.setattr(C, "frames_of", lambda set_name, n: [np.zeros((8, 8, 3), np.uint8)] * 3)
    monkeypatch.setattr(sys, "argv", ["x", "speed", "--table", str(table), "--devices", "cuda", "cpu"])
    try:
        C.main()
    except (ValueError, RuntimeError) as e:
        pytest.fail(f"speed stopped on the GPU failure instead of recording it: {e!r}")
    sp = json.loads(table.read_text())["candidates"]["a"]["speed"]
    assert sp["gpu_ms"] is None and sp["cpu_ms"] is not None


def test_rows_counted_under_other_event_rules_are_not_kept_unmarked(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """`table` merges the candidates already in the JSON with the ones it re-runs. After a rule change, re-running
    only candidate b leaves a's events (counted under the old rules) next to b's (new rules), and no row says which
    rules it was counted under: the sweep has a config_key, the row does not."""
    cfg = {"classes": ["person"], "step": 6, "conf": 0.25, "rules": [{"id": "near", "max_dist": 0.1}]}
    monkeypatch.setattr(C.E, "load_config", lambda kind: cfg)
    monkeypatch.setattr(C, "row", lambda set_name, dets: fake_row())
    out = tmp_path / "t.json"

    def table(cands: list[str]) -> None:
        argv = ["x", "table", "--set", "warehouse-val", "--out", str(out)]
        for c in cands:
            argv += ["--cand", c]
        monkeypatch.setattr(sys, "argv", argv)
        C.main()

    table(["a=x/a"])
    cfg["rules"] = [{"id": "near", "max_dist": 0.2}]
    table(["b=x/b"])
    doc = json.loads(out.read_text())["candidates"]
    assert "a" not in doc or doc["a"].get("config_key") != doc["b"].get("config_key"), \
        "a (old rules) and b (new rules) sit in one table with nothing telling them apart"

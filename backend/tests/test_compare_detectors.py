"""The detector comparison table (scripts/compare_detectors.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_detectors as C  # noqa: E402


def fake_row(recall: float, fa: float, speed: dict[str, Any] | None = None) -> dict[str, Any]:
    by = {"small": {"recall": None}, "medium": {"recall": recall}, "large": {"recall": 1.0}}
    r: dict[str, Any] = {"dets": "d", "detections": {"model": "m"}, "runtime": "onnx",
                         "boxes": {"person": {"recall": recall, "by_size": by, "precision": 0.9}},
                         "events": {"fa_per_hour": fa, "fa_per_hour_ci_boot": [fa / 2, fa * 2], "miss_rate": 0.2,
                                    "miss_rate_ci_boot": [0.1, 0.3], "reference": 10, "hours": 1.0},
                         "rules": {"near": {"reference": 5, "matched": 3, "false_alarms": 4, "missed": 2}}}
    if speed:
        r["speed"] = speed
    return r


def test_markdown_shows_recall_by_size_events_every_rule_and_speed_with_its_engine() -> None:
    a = fake_row(0.5, 10.0, {"gpu_ms": 3.1, "cpu_ms": 40.0, "engine": "ONNX Runtime fp32"})
    b = fake_row(0.25, 7.0)
    b["rules"]["line"] = {"reference": 0, "matched": 0, "false_alarms": 9, "missed": 0}
    md = C.markdown({"a": a, "b": b}, ["person"])
    lines = md.splitlines()
    assert len(lines) == 4 and lines[0].count("|") == lines[2].count("|") == lines[3].count("|")
    assert "line: FA / missed" in lines[0]
    assert lines[2] == "| a | 50% (— / 50% / 100%) | 10.0 (5–20) | 20% | 4 / 2 | — | 3.1 / 40.0 (ONNX Runtime fp32) |"
    assert "| 4 / 2 | 9 / 0 | — / — (?) |" in lines[3]


def run_table(monkeypatch: pytest.MonkeyPatch, out: Path, cands: list[str], cfg: dict[str, Any]) -> None:
    monkeypatch.setattr(C.E, "load_config", lambda kind: cfg)
    argv = ["x", "table", "--set", "warehouse-val", "--out", str(out)]
    for c in cands:
        argv += ["--cand", c]
    monkeypatch.setattr(sys, "argv", argv)
    C.main()


def test_table_keeps_speed_and_sweep_only_for_the_same_cache_key_and_rules(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = {"classes": ["person"], "rules": [{"id": "near"}]}
    key = C.E.config_key(cfg)
    sw = {"cache_key": "k1", "config_key": key, "points": []}
    out = tmp_path / "t.json"
    out.write_text(json.dumps({"set": "warehouse-val", "candidates": {
        "a": {**fake_row(0.5, 10.0, {"gpu_ms": 3.0}), "cache_key": "k1", "sweep": sw},
        "b": {**fake_row(0.5, 10.0, {"gpu_ms": 9.0}), "cache_key": "k2"}}}))
    new = {"a": {**fake_row(0.6, 8.0), "cache_key": "k1"}, "b": {**fake_row(0.6, 8.0), "cache_key": "k3"}}
    monkeypatch.setattr(C, "row", lambda set_name, dets: json.loads(json.dumps(new[Path(dets).name])))
    run_table(monkeypatch, out, ["a=x/a", "b=x/b"], cfg)
    doc = json.loads(out.read_text())["candidates"]
    assert doc["a"]["speed"] == {"gpu_ms": 3.0} and doc["a"]["sweep"] == sw
    assert "speed" not in doc["b"]  # b's cache changed (model, runtime or settings): re-measure
    run_table(monkeypatch, out, ["a=x/a"], {**cfg, "rules": [{"id": "near", "max_dist": 0.2}]})
    doc = json.loads(out.read_text())["candidates"]
    assert "speed" in doc["a"] and "sweep" not in doc["a"]  # same boxes, other rules: the sweep is stale


def test_a_candidate_needs_a_name_and_a_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(C.E, "load_config", lambda kind: {"classes": ["person"]})
    monkeypatch.setattr(sys, "argv", ["x", "table", "--set", "warehouse-val", "--cand", "nofolder",
                                      "--out", str(tmp_path / "t.json")])
    with pytest.raises(SystemExit, match="name=folder"):
        C.main()


def point(conf: float, fa: float, miss: float, cams: dict[str, list[float]] | None = None) -> dict[str, Any]:
    return {"conf": conf, "fa_per_hour": fa, "fa_per_hour_ci_boot": [fa / 2, fa * 2], "miss_rate": miss,
            "miss_rate_ci_boot": [miss / 2, miss * 2], "cameras": cams or {}}


def test_the_operating_point_is_the_fewest_misses_within_the_budget_then_the_fewest_false_alarms() -> None:
    pts = [point(0.25, 80.0, 0.10), point(0.4, 30.0, 0.2), point(0.5, 12.0, 0.2), point(0.6, 5.0, 0.4)]
    assert C.operating_point(pts, 30.0)["conf"] == 0.5  # same misses as 0.4, fewer false alarms
    assert C.operating_point(pts, 15.0)["conf"] == 0.5
    assert C.operating_point(pts, 1.0) is None


def test_the_sweep_stores_intervals_cameras_keys_and_the_chosen_thresholds(monkeypatch: pytest.MonkeyPatch,
                                                                           tmp_path: Path) -> None:
    seen = []

    def fake(set_name, dets, conf):
        seen.append(conf)
        clips = [{"camera": "c1", "seconds": 1800.0, "reference": 10, "false_alarms": 5, "missed": 1},
                 {"camera": "c1", "seconds": 1800.0, "reference": 10, "false_alarms": 5, "missed": 1}]
        return {"overall": {"fa_per_hour": 100 * (1 - conf), "fa_per_hour_ci_boot": (1.0, 2.0), "miss_rate": conf,
                            "miss_rate_ci_boot": (0.1, 0.2)}, "clips": clips}

    (tmp_path / "meta.json").write_text(json.dumps({"key": "k9"}))
    monkeypatch.setattr(C.E, "evaluate", fake)
    monkeypatch.setattr(C.E, "load_config", lambda kind: {"classes": ["person"], "rules": []})
    sw = C.sweep("warehouse-val", tmp_path, (0.3, 0.75))
    assert seen == [0.3, 0.75]
    assert sw["cache_key"] == "k9" and sw["config_key"] == C.E.config_key({"classes": ["person"], "rules": []})
    assert sw["points"][1]["cameras"] == {"c1": [3600.0, 20, 10, 2]}
    assert sw["operating_points"] == {"15": None, "30": 0.75}


def test_the_paired_difference_cancels_camera_difficulty() -> None:
    # b misses exactly 2 more events than a on every camera: the paired interval is tight and above zero
    a = {f"c{i}": [3600.0, 20, 5 + i, 2 + i] for i in range(6)}
    b = {c: [t[0], t[1], t[2], t[3] + 2] for c, t in a.items()}
    d = C.paired_diff(a, b, n_boot=500)
    assert d["miss_diff"] == 0.1 and d["miss_diff_ci"] == [0.1, 0.1] and d["fa_diff"] == 0.0
    with pytest.raises(ValueError, match="same cameras"):
        C.paired_diff(a, {"other": [1.0, 1, 1, 1]})


def test_the_budget_comparison_ranks_each_at_its_own_threshold() -> None:
    cams = {"c1": [3600.0, 10, 3, 1], "c2": [3600.0, 10, 3, 2]}
    worse = {"c1": [3600.0, 10, 3, 2], "c2": [3600.0, 10, 3, 3]}
    cands = {"x": {"sweep": {"points": [point(0.3, 50.0, 0.1, cams), point(0.5, 20.0, 0.15, cams)]}},
             "y": {"sweep": {"points": [point(0.4, 25.0, 0.25, worse)]}},
             "z": {"sweep": {"points": [point(0.4, 90.0, 0.05, cams)]}}}
    rows = C.compare_at_budget(cands, 30.0)
    assert [r["candidate"] for r in rows] == ["x", "y"] and rows[0]["conf"] == 0.5
    assert rows[1]["miss_diff"] == 0.1  # y vs x on the same cameras
    md = C.sweep_markdown(cands)
    assert "| x | 0.5 | 20 (10–40) | 15% (8%–30%) | best | — |" in md
    assert "Never within 30 at any threshold: z (lowest 90)" in md


def test_a_sweep_of_other_boxes_is_not_ranked() -> None:
    cams = {"c1": [3600.0, 10, 3, 1]}
    cands = {"x": {"cache_key": "new", "sweep": {"cache_key": "old", "points": [point(0.3, 10.0, 0.1, cams)]}}}
    assert C.compare_at_budget(cands, 30.0) == []


def test_speed_refuses_a_model_file_that_is_not_the_one_the_boxes_came_from(tmp_path: Path) -> None:
    model = tmp_path / "m.onnx"
    model.write_bytes(b"retrained over the old file")
    (tmp_path / "meta.json").write_text(json.dumps({"model": str(model), "model_sha256": "0" * 64, "imgsz": 640,
                                                    "classes": ["person"]}))
    with pytest.raises(SystemExit, match="SHA-256"):
        C.speed(tmp_path, [], "cpu")

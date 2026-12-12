"""The rule list in the edge package: rules.json, the packaged runner on a video, the camera monitor, older
packages with one zone-entry rule, and the alert texts and pictures of every rule kind."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from cognitix.ml.alerts import event_text, render_snapshot
from cognitix.ml.package import build_package
from cognitix.ml.stream import load_package
from test_ml_runtime import RULE, ZONE, make_constant_onnx, write_video

# The constant model sees one forklift in the middle of every frame: box 0.375..0.625, anchor (0.5, 0.625).
WIDE_ZONE = {"name": "dock", "points": [[0.4, 0.0], [1.0, 0.0], [1.0, 1.0], [0.4, 1.0]]}
RULES = [
    {"id": "stay", "type": "dwell", "object_class": "forklift", "min_seconds": 1, "name": "Parked too long"},
    {"id": "many", "type": "count", "object_class": "forklift", "min_count": 1, "area": "frame", "confirm_s": 0},
    {"id": "ppe", "type": "missing", "object_class": "forklift", "required_class": "helmet", "confirm_s": 0.5},
    {"id": "gate", "type": "line_cross", "object_class": "forklift", "line": [[0.2, 0.0], [0.2, 1.0]]},
]


def _package(tmp_path: Path, zone: dict | None, rules: list[dict]) -> Path:
    model = make_constant_onnx(tmp_path / "m.onnx", 64, 2, (32, 32, 16, 16))
    res = build_package(tmp_path / "pkg.zip", version="9.0.0", onnx_path=model, classes=["forklift", "helmet"],
                        imgsz=64, zone=zone, rule=None, rules=rules, dataset_version="1", train_meta={})
    out = tmp_path / "unzipped"
    with zipfile.ZipFile(res["path"]) as zf:
        zf.extractall(out)
    return out


def test_packaged_runner_fires_every_rule_on_a_video(tmp_path: Path) -> None:
    root = _package(tmp_path, WIDE_ZONE, RULES)
    rules_json = json.loads((root / "rules.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in rules_json["rules"]] == ["stay", "many", "ppe", "gate"]
    assert rules_json["rule"] is None  # no zone-entry rule among them
    video = write_video(tmp_path / "in.mp4", frames=20, size=(64, 64), fps=10.0)
    proc = subprocess.run([sys.executable, "run.py", "--video", str(video), "--out", str(tmp_path / "ev.json")],
                          cwd=root, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    evs = json.loads((tmp_path / "ev.json").read_text(encoding="utf-8"))["events"]
    first = {e["rule_id"]: e for e in reversed(evs)}
    assert set(first) == {"stay", "many", "ppe"}  # the forklift stands still: it never crosses the gate line
    # 5 samples a second on a 10-FPS video: frames 0, 2, 4, ... (the 0.5 s of "ppe" is reached on frame 6)
    assert first["many"]["frame"] == 0 and first["ppe"]["frame"] == 6 and first["stay"]["frame"] == 10
    assert first["stay"]["detail"]["seconds"] == 1.0 and "stay dwell" in proc.stdout


def test_rules_without_a_zone_need_no_zone(tmp_path: Path) -> None:
    no_zone = [r for r in RULES if r["type"] in ("count", "missing", "line_cross")]
    root = _package(tmp_path, None, no_zone)
    pkg = load_package(root)
    assert pkg.zone is None and pkg.lines == {"gate": [[0.2, 0.0], [0.2, 1.0]]}
    mon = pkg.new_monitor()
    frame = np.zeros((64, 64, 3), np.uint8)
    out = [ev for n in range(8) for ev in mon.update(frame, n, n / 10)]
    assert [e["rule_id"] for e in out] == ["many", "ppe"]
    count, ppe = out
    assert count["type"] == "count" and count["count"] == 1 and len(count["boxes"]) == 1 and "track_id" not in count
    assert count["area"] == "frame" and event_text(count, "en") == "1 × forklift at once in the frame"
    assert ppe["required"] == "helmet" and ppe["track_id"] == "t1" and len(ppe["box"]) == 4 and "conf" in ppe
    with pytest.raises(ValueError, match="needs a zone"):
        build_package(tmp_path / "x.zip", version="1", onnx_path=tmp_path / "m.onnx", classes=["forklift"],
                      imgsz=64, zone=None, rule=None, rules=[RULES[0]], dataset_version="1", train_meta={})


def test_an_older_package_with_one_rule_still_runs(tmp_path: Path) -> None:
    root = _package(tmp_path, ZONE, [{"type": "zone_entry", **RULE}])
    data = json.loads((root / "rules.json").read_text(encoding="utf-8"))
    assert data["rule"]["cooldown_s"] == 5.0 and data["rules"][0]["id"] == "r1"
    (root / "rules.json").write_text(json.dumps({"zone": ZONE, "rule": RULE, "inference": data["inference"]}),
                                     encoding="utf-8")  # what packages before rule lists contained
    mon = load_package(root).new_monitor()
    assert mon.update(np.zeros((64, 64, 3), np.uint8), 0, 0.0) == []
    assert mon.rules.rules[0].type == "zone_entry"


@pytest.mark.parametrize("ev, en, ru", [
    ({"type": "dwell", "cls": "person", "seconds": 31.2}, "person in the zone for 31 s", "person: в зоне 31 с"),
    ({"type": "line_cross", "cls": "person", "direction": "forward"}, "person crossed the line (along the arrow)",
     "person: пересёк линию (по стрелке)"),
    ({"type": "count", "cls": "person", "count": 4, "area": "zone"}, "4 × person at once in the zone",
     "person: 4 одновременно в зоне"),
    ({"type": "count", "cls": "person", "count": 2, "area": "frame"}, "2 × person at once in the frame",
     "person: 2 одновременно в кадре"),
    ({"type": "missing", "cls": "person", "required": "helmet"}, "person without helmet", "person без helmet"),
    ({"type": "proximity", "cls": "person", "other_class": "forklift", "distance": 0.031},
     "person near forklift (3% of the frame)", "person рядом с forklift (3% кадра)"),
    ({"type": "missing", "cls": "person", "required": "vest", "rule_name": "PPE"}, "PPE: person without vest",
     "PPE: person без vest"),
])
def test_alert_texts_of_every_rule(ev: dict, en: str, ru: str) -> None:
    assert event_text(ev, "en") == en and event_text(ev, "ru") == ru


def test_alert_picture_draws_the_line_and_the_other_object() -> None:
    frame = np.zeros((100, 200, 3), np.uint8)
    jpeg = render_snapshot(frame, line=[[0.5, 0.0], [0.5, 1.0]], others=[[0.05, 0.1, 0.25, 0.9]],
                           box=[0.7, 0.2, 0.9, 0.8])
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    b, g, r = (int(v) for v in img[50, 100])
    assert b > 180 and g > 180 and r < 80  # the line, cyan in BGR
    b, g, r = (int(v) for v in img[50, 10])
    assert r > 180 and 90 < g < 190 and b < 80  # the other object's box, orange

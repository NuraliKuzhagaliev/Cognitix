"""Manifest of the benchmark datasets and their split by place (plan v4, stage 0: an honest closed test).

Usage (from the repo root): .venv/Scripts/python scripts/dataset_manifest.py [--write]

For every downloaded scene or clip it records the source, licence, place (a warehouse building, a MEVA site, a road
camera), cameras, duration and objects, and the split it belongs to by `benchmarks/splits.json`. The split is checked:
no place is in two splits, scenes that re-render a test scene are never trained on, and the closed test is not used
for training, thresholds or INT8 calibration. Without --write it only prints and checks; with --write it saves
`benchmarks/manifest.json` (small, in git).

A warehouse building is recognised by its map frame in calibration.json (scale factor and translation to global
coordinates): scenes of one building share it, so camera layouts of one building never land in two splits.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "external" / "benchmark"
PAISS = DATA / "paiss" / "MTMC_Tracking_2026"
MEVA = DATA / "meva"
SPLITS = ROOT / "benchmarks" / "splits.json"
OUT = ROOT / "benchmarks" / "manifest.json"
SPLIT_NAMES = ("train", "val", "test")

NVIDIA = {"source": "NVIDIA PhysicalAI-SmartSpaces, MTMC_Tracking_2026 (huggingface.co/datasets/nvidia/"
                    "PhysicalAI-SmartSpaces)", "licence": "CC BY 4.0", "kind": "synthetic warehouse"}
MEVA_INFO = {"source": "MEVA, Kitware / IARPA (mevadata.org; videos s3://mevadata-public-01/drops-123-r13, "
                       "annotations meva-data-repo annotation/DIVA-phase-2/MEVA/kitware)",
             "licence": "CC BY 4.0", "kind": "real fixed cameras, scripted activities"}


def building_key(calibration: dict[str, Any]) -> str:
    """The building's map frame: every camera of a scene shares it, and so do all scenes of one building."""
    keys = {(round(float(s["scaleFactor"]), 3), round(float(s["translationToGlobalCoordinates"]["x"]), 2),
             round(float(s["translationToGlobalCoordinates"]["y"]), 2))
            for s in calibration["sensors"] if s.get("type") == "camera"}
    if not keys:
        raise ValueError("no camera in calibration.json")
    if len(keys) != 1:
        raise ValueError(f"cameras of one scene disagree on the map frame: {sorted(keys)}")
    scale, x, y = keys.pop()
    return f"map-{scale:g}-{x:g}-{y:g}"


WARNINGS: list[str] = []


def nvidia_scene(scene_dir: Path) -> dict[str, Any]:
    cal = json.loads((scene_dir / "calibration.json").read_text(encoding="utf-8"))
    try:
        building_key(cal)
    except ValueError as exc:
        raise ValueError(f"{scene_dir.parent.name}/{scene_dir.name}: {exc}") from None
    cams = sorted(s["id"] for s in cal["sensors"] if s.get("type") == "camera")
    fps = {a["value"] for s in cal["sensors"] if s.get("type") == "camera" for a in s.get("attributes", [])
           if a["name"] == "fps"}
    videos = sorted(p.name for p in (scene_dir / "videos").glob("*.mp4"))
    if len(fps) > 1:
        WARNINGS.append(f"{scene_dir.name}: cameras at different FPS {sorted(fps)}; durations assume 30")
    out: dict[str, Any] = {"id": f"nvidia/{scene_dir.parent.name}/{scene_dir.name}", "dataset": "nvidia-2026",
                           "place": building_key(cal), "cameras": cams, "videos": len(videos),
                           "fps": float(fps.pop()) if len(fps) == 1 else None, **NVIDIA}
    gt = scene_dir / "ground_truth.json"
    if gt.is_file():
        frames = json.loads(gt.read_text(encoding="utf-8"))
        ids: dict[str, set[int]] = defaultdict(set)
        for objs in frames.values():
            for o in objs:
                ids[o["object type"]].add(int(o["object id"]))
        out.update(frames=len(frames), seconds=round(len(frames) / (out["fps"] or 30.0), 1),
                   objects={k: len(v) for k, v in sorted(ids.items())})
        # ids, not counts, are what adds up over scenes: scenes of one building share objects and re-renders share all
        out["_ids"] = {k: sorted(v) for k, v in ids.items()}
    return out


_MEVA_CLIP = re.compile(r"(\d{4}-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.(\w+)\.(G\d+)\.r13\.avi$")


def meva_clips() -> list[dict[str, Any]]:
    out = []
    for v in sorted((MEVA / "videos").glob("*.r13.avi")):
        m = _MEVA_CLIP.match(v.name)
        if not m:
            WARNINGS.append(f"{v.name}: not a MEVA clip name, left out")
            continue
        clip = v.name[: -len(".r13.avi")]
        types = MEVA / "annotations" / f"{clip}.types.yml"
        acts = MEVA / "annotations" / f"{clip}.activities.yml"
        geom = MEVA / "annotations" / f"{clip}.geom.yml"
        h0, m0, s0 = (int(v) for v in m.group(2).split("-"))
        h1, m1, s1 = (int(v) for v in m.group(3).split("-"))
        out.append({"id": f"meva/{clip}", "dataset": "meva", "place": f"{m.group(4)}/{m.group(5)}",
                    "seconds": float((h1 * 3600 + m1 * 60 + s1) - (h0 * 3600 + m0 * 60 + s0)),
                    "site": m.group(4), "cameras": [m.group(5)], "start": f"{m.group(1)} {m.group(2)}",
                    "annotated": types.is_file() and acts.is_file() and geom.is_file(),
                    "activities": sum(1 for line in acts.read_text(encoding="utf-8").splitlines() if "act:" in line)
                    if acts.is_file() else None, **MEVA_INFO})
    return out


def assign(entries: list[dict[str, Any]], splits: dict[str, Any]) -> list[str]:
    """Puts every entry in its split; returns the problems found (empty: the split is clean)."""
    problems = []
    rules = splits["datasets"]
    for e in entries:
        rule = rules.get(e["dataset"])
        if rule is None:
            problems.append(f"{e['id']}: no split rule for dataset {e['dataset']}")
            continue
        if e["id"] in rule.get("excluded", {}):
            e["split"] = "excluded"
            e["why"] = rule["excluded"][e["id"]]
            continue
        e["split"] = next((s for s in SPLIT_NAMES if e["place"] in rule.get(s, [])), rule.get("default"))
        if e["split"] not in SPLIT_NAMES:
            problems.append(f"{e['id']}: place {e['place']} is in no split")
    for dataset, rule in rules.items():
        seen: dict[str, str] = {}
        for s in SPLIT_NAMES:
            for place in rule.get(s, []):
                if place in seen:
                    problems.append(f"{dataset}: place {place} is in both {seen[place]} and {s}")
                seen[place] = s
        for scene, why in rule.get("excluded", {}).items():
            if not why:
                problems.append(f"{scene}: excluded without a reason")
    for e in entries:  # a re-render of a test scene must not be anywhere but excluded
        of = splits["datasets"].get(e["dataset"], {}).get("rerenders", {}).get(e["id"])
        if of and e.get("split") != "excluded":
            problems.append(f"{e['id']} re-renders {of} and must be excluded")
    return problems


def unique_objects(entries: list[dict[str, Any]]) -> dict[str, int]:
    """Distinct objects per class over these entries: an id counts once per place (scenes of one building and its
    re-renders show the same forklift under the same id)."""
    ids: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for e in entries:
        for k, v in (e.get("_ids") or {}).items():
            ids[k] |= {(e["place"], i) for i in v}
    return {k: len(v) for k, v in sorted(ids.items())}


def summary(entries: list[dict[str, Any]]) -> list[str]:
    rows: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        rows[(e["dataset"], e.get("split"))].append(e)
    out = []
    for (dataset, split), es in sorted(rows.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        r = {"places": {e["place"] for e in es}, "items": len(es), "seconds": sum(e.get("seconds") or 0.0 for e in es)}
        objs = ", ".join(f"{k} {v}" for k, v in unique_objects(es).items())
        out.append(f"{dataset:12} {str(split):9} places {len(r['places']):2}  items {r['items']:3}  "
                   f"{r['seconds'] / 60:6.1f} min  {objs}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="save benchmarks/manifest.json")
    a = ap.parse_args()
    entries = [nvidia_scene(d) for split in ("train", "val", "test") for d in sorted((PAISS / split).glob("Warehouse_*"))
               if (d / "calibration.json").is_file()]
    entries += meva_clips()
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    problems = assign(entries, splits)
    places: dict[str, list[str]] = defaultdict(list)
    for e in entries:
        places[e["place"]].append(e["id"].split("/")[-1])
    for place, ids in sorted(places.items()):
        print(f"{place}: {', '.join(ids)}")
    print("\n".join(summary(entries)))
    if WARNINGS:
        print("\n".join(["WARNINGS:", *WARNINGS]))
    if problems:
        print("\n".join(["PROBLEMS:", *problems]))
        sys.exit(1)
    if a.write:
        by_place: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in entries:
            if e.get("split") != "excluded":
                by_place[e["place"]].append(e)
        places = {p: {"dataset": es[0]["dataset"], "split": es[0].get("split"), "items": len(es),
                      "seconds": round(sum(x.get("seconds") or 0.0 for x in es), 1), "objects": unique_objects(es)}
                  for p, es in sorted(by_place.items())}
        clean = [{k: v for k, v in e.items() if not k.startswith("_")} for e in entries]
        OUT.write_text(json.dumps({"splits_file": "benchmarks/splits.json", "places": places, "entries": clean},
                                  indent=1), encoding="utf-8")
        print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

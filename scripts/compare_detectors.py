"""Stage V: one table of detector candidates on a benchmark set, from their cached boxes.

Each candidate is a cache folder made by `bench_events.py detect` (ONNX, the package runtime) or `detect_native.py`
(YOLOE, RF-DETR, D-FINE in their own framework). For each the table gives box recall by class and size and box
precision (`bench_events.py boxes`), and the events through the tracker and rules: false alarms per hour and missed
events overall and per rule (`bench_events.py evaluate`, motion tracker). Speed is measured separately (`speed`) on an
idle machine and merged in when present. `sweep` re-runs the events at several confidence thresholds per candidate:
detectors spread their confidence differently (a DETR's 0.3 is not a YOLO's 0.3), so candidates are also compared at
their own best threshold for a false-alarm budget, chosen on this validation set (the closed test stays untouched).

    python scripts/compare_detectors.py table --set warehouse-val \\
        --cand yolo11n-640=data/bench/dets/warehouse-val-v2-cuda --cand yolo11s-640=data/bench/dets/... \\
        --out benchmarks/detectors/warehouse-val.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
import bench_events as E  # noqa: E402

CONFS = (0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7)
BUDGETS = (15.0, 30.0)  # false alarms per hour
N_BOOT = 2000
# How each runtime runs the network in `speed` (and in the cache run), per device: the milliseconds of different
# engines and precisions are not comparable, so the table says which one it was.
ENGINES = {"onnx": ("ONNX Runtime fp32", "ONNX Runtime fp32"), "deimv2-onnx": ("ONNX Runtime fp32", "ONNX Runtime fp32"),
           "ultralytics": ("PyTorch fp16 (Ultralytics)", "PyTorch fp32 (Ultralytics)"),
           "rfdetr": ("PyTorch fp32 (rfdetr)", None), "dfine": ("PyTorch fp16 (transformers)", None)}
# What a device the runtime cannot use raises: our runners exit, the package runtime raises ValueError (no GPU wheel)
# or RuntimeError (provider fallback).
DEVICE_ERRORS = (SystemExit, ValueError, RuntimeError, ImportError)


def cache_meta(dets: Path) -> dict[str, Any]:
    return json.loads((dets / "meta.json").read_text(encoding="utf-8"))


def row(set_name: str, dets: Path) -> dict[str, Any]:
    """Box and event numbers of one cache folder, stamped with the event rules they were counted under."""
    boxes = E.boxes(set_name, dets)
    ev = E.evaluate(set_name, dets)
    o = ev["overall"]
    meta = cache_meta(dets)
    return {
        "dets": str(dets), "cache_key": meta.get("key"),
        "config_key": E.config_key(E.load_config(E.config_kind(set_name))), "detections": boxes["detections"],
        "runtime": meta.get("runtime", "onnx"),
        "boxes": {c: {k: v[k] for k in ("recall", "by_size", "precision")} for c, v in boxes["classes"].items()},
        "events": {"fa_per_hour": round(o["fa_per_hour"], 1), "fa_per_hour_ci_boot": o["fa_per_hour_ci_boot"],
                   "miss_rate": round(o["miss_rate"], 3), "miss_rate_ci_boot": o["miss_rate_ci_boot"],
                   "reference": o["reference"], "hours": o["hours"]},
        "rules": {r: {k: v[k] for k in ("reference", "matched", "false_alarms", "missed")}
                  for r, v in ev["rules"].items()},
    }


def frames_of(set_name: str, n: int) -> list[Any]:
    """n frames spread over the set's clips (the same ones for every candidate)."""
    clips = E.test_clips(set_name)
    per = max(1, n // len(clips))
    out: list[Any] = []
    for clip, source in clips:
        wanted = set(clip.frames[: per * 25 : 25])  # every 25th sampled frame (5 s apart) from the clip's start
        for f, img in E.clip_frames(clip, source):
            if f in wanted:
                out.append(img)
            if f >= max(wanted):
                break
    return out[:n]


def speed(dets: Path, imgs: list[Any], device: str, warmup: int = 20) -> float:
    """Median ms per frame, batch 1, with the runtime the boxes were cached with (ONNX: the package runtime) and the
    same text prompts. Raises SystemExit when that runtime does not run on `device` here."""
    import statistics
    import time

    meta = cache_meta(dets)
    model = Path(meta["model"])
    model = model if model.is_absolute() else ROOT / model
    if meta.get("model_sha256") and E.file_sha256(model) != meta["model_sha256"]:
        raise SystemExit(f"{model} is not the model these boxes were made with (SHA-256 differs)")
    runtime = meta.get("runtime", "onnx")
    if runtime == "onnx":
        from cognitix.ml import runtime as R

        R.set_device("cuda" if device == "cuda" else "cpu")
        det = R.Detector(model, meta["classes"], imgsz=meta["imgsz"], conf=E.DETECT_CONF, iou=E.DETECT_IOU)
        call = det.detect
    else:
        import detect_native as N

        call = N.make_runner(runtime, model, meta["imgsz"], device, prompts=meta.get("prompts"))
    for img in imgs[:warmup]:
        call(img)
    ms = []
    for img in imgs:
        t0 = time.perf_counter()
        call(img)
        ms.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(ms), 1)


def pct(v: float | None) -> str:
    return "—" if v is None else f"{100 * v:.0f}%"


def rule_ids(rows: dict[str, dict[str, Any]]) -> list[str]:
    """Every rule any candidate was counted for, in first-seen order."""
    return list(dict.fromkeys(r for row_ in rows.values() for r in row_["rules"]))


def markdown(rows: dict[str, dict[str, Any]], classes: list[str]) -> str:
    rules = rule_ids(rows)
    head = ["Candidate", *[f"{c} found (small / medium / large)" for c in classes], "FA / h (camera CI)", "Missed",
            *[f"{r}: FA / missed" for r in rules], "ms/frame GPU / CPU (engine)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, r in rows.items():
        cells = [name]
        for c in classes:
            b = r["boxes"].get(c, {})
            s = b.get("by_size", {})
            sizes = " / ".join(pct(s.get(k, {}).get("recall")) for k in ("small", "medium", "large"))
            cells.append(f"{pct(b.get('recall'))} ({sizes})")
        e = r["events"]
        lo, hi = e["fa_per_hour_ci_boot"]
        cells += [f"{e['fa_per_hour']} ({lo:.0f}–{hi:.0f})", pct(e["miss_rate"])]
        cells += [f"{x['false_alarms']} / {x['missed']}" if (x := r["rules"].get(rule)) else "—" for rule in rules]
        sp = r.get("speed") or {}
        eng = sp.get("engine") or {}
        eng = eng if isinstance(eng, dict) else {"gpu": eng}
        label = " / ".join(dict.fromkeys(e for e in (eng.get("gpu"), eng.get("cpu")) if e)) or "?"
        cells.append(f"{sp.get('gpu_ms') or '—'} / {sp.get('cpu_ms') or '—'} ({label})")
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines)


def per_camera(clips: list[dict[str, Any]]) -> dict[str, list[float]]:
    """[seconds, reference, false alarms, missed] per camera: what a paired bootstrap resamples."""
    cams: dict[str, list[float]] = {}
    for c in clips:
        t = cams.setdefault(c["camera"], [0.0, 0, 0, 0])
        for i, k in enumerate(("seconds", "reference", "false_alarms", "missed")):
            t[i] += c[k]
    return cams


def sweep(set_name: str, dets: Path, confs: tuple[float, ...] = CONFS) -> dict[str, Any]:
    """Events at each confidence threshold, with camera-bootstrap intervals and the per-camera counts; stamped with
    the cache key and the event config key, so it is never shown next to other boxes or other rules."""
    points = []
    for c in confs:
        ev = E.evaluate(set_name, dets, conf=c)
        o = ev["overall"]
        points.append({"conf": c, "fa_per_hour": round(o["fa_per_hour"], 1),
                       "fa_per_hour_ci_boot": [round(v, 1) for v in o["fa_per_hour_ci_boot"]],
                       "miss_rate": round(o["miss_rate"], 3),
                       "miss_rate_ci_boot": [round(v, 3) for v in o["miss_rate_ci_boot"]],
                       "cameras": per_camera(ev["clips"])})
    cfg = E.load_config(E.config_kind(set_name))
    return {"cache_key": cache_meta(dets).get("key"), "config_key": E.config_key(cfg), "points": points,
            "operating_points": {f"{b:g}": (op["conf"] if (op := operating_point(points, b)) else None)
                                 for b in BUDGETS}}


def operating_point(points: list[dict[str, Any]], budget: float) -> dict[str, Any] | None:
    """The threshold missing the fewest events within the false-alarm budget; ties: fewer false alarms, then the
    lower threshold. Chosen on the validation set and stored, so the closed test runs at this threshold."""
    ok = [p for p in points if p["fa_per_hour"] <= budget]
    return min(ok, key=lambda p: (p["miss_rate"], p["fa_per_hour"], p["conf"])) if ok else None


def paired_diff(a: dict[str, list[float]], b: dict[str, list[float]], n_boot: int = N_BOOT,
                seed: int = 0) -> dict[str, Any]:
    """b minus a on the same cameras: missed share and false alarms per hour, with a paired bootstrap over cameras
    (both candidates resampled with the same cameras), so camera difficulty cancels out."""
    import random

    cams = sorted(set(a) & set(b))
    if set(a) != set(b):
        raise ValueError("paired comparison needs the same cameras")

    def rates(pick: list[str], t: dict[str, list[float]]) -> tuple[float, float]:
        sec, ref, fa, miss = (sum(t[c][i] for c in pick) for i in range(4))
        return miss / max(ref, 1), fa / max(sec / 3600, 1e-9)

    ma, fa_a = rates(cams, a)
    mb, fa_b = rates(cams, b)
    rng = random.Random(seed)
    dm, df = [], []
    for _ in range(n_boot):
        pick = [rng.choice(cams) for _ in cams]
        (xa, ya), (xb, yb) = rates(pick, a), rates(pick, b)
        dm.append(xb - xa)
        df.append(yb - ya)
    lo_m, hi_m = E.B._percentiles(dm)
    lo_f, hi_f = E.B._percentiles(df)
    return {"miss_diff": round(mb - ma, 3), "miss_diff_ci": [round(lo_m, 3), round(hi_m, 3)],
            "fa_diff": round(fa_b - fa_a, 1), "fa_diff_ci": [round(lo_f, 1), round(hi_f, 1)]}


def compare_at_budget(candidates: dict[str, dict[str, Any]], budget: float) -> list[dict[str, Any]]:
    """Each candidate at its own operating point for `budget`, against the one missing the fewest events there."""
    at = {}
    for name, r in candidates.items():
        sw = r.get("sweep")
        if sw and sw.get("cache_key") != r.get("cache_key"):  # a sweep of other boxes: not shown as this candidate's
            print(f"{name}: sweep made on other boxes, skipped; run sweep again", file=sys.stderr)
            continue
        if sw and (op := operating_point(sw["points"], budget)):
            at[name] = op
    if not at:
        return []
    best = min(at, key=lambda n: (at[n]["miss_rate"], at[n]["fa_per_hour"]))
    out = []
    for name, op in sorted(at.items(), key=lambda kv: (kv[1]["miss_rate"], kv[1]["fa_per_hour"])):
        item = {"candidate": name, "conf": op["conf"], "fa_per_hour": op["fa_per_hour"],
                "fa_per_hour_ci_boot": op["fa_per_hour_ci_boot"], "miss_rate": op["miss_rate"],
                "miss_rate_ci_boot": op["miss_rate_ci_boot"], "vs": best}
        if name != best:
            item.update(paired_diff(at[best]["cameras"], op["cameras"]))
        out.append(item)
    return out


def sweep_markdown(candidates: dict[str, dict[str, Any]]) -> str:
    lines = []
    for b in BUDGETS:
        rows = compare_at_budget(candidates, b)
        lines += [f"Within {b:g} false alarms per hour (each candidate at its own threshold):", "",
                  "| Candidate | Threshold | FA / h (camera CI) | Missed (camera CI) | Missed vs best, paired (CI) | "
                  "FA / h vs best, paired (CI) |", "|---|---|---|---|---|---|"]
        for it in rows:
            fl, fh = it["fa_per_hour_ci_boot"]
            ml, mh = it["miss_rate_ci_boot"]
            vs = ("best", "—") if it["candidate"] == it["vs"] else (
                f"{it['miss_diff'] * 100:+.1f} pt ({it['miss_diff_ci'][0] * 100:+.1f} to "
                f"{it['miss_diff_ci'][1] * 100:+.1f})",
                f"{it['fa_diff']:+.1f} ({it['fa_diff_ci'][0]:+.1f} to {it['fa_diff_ci'][1]:+.1f})")
            lines.append(f"| {it['candidate']} | {it['conf']:g} | {it['fa_per_hour']:g} ({fl:.0f}–{fh:.0f}) | "
                         f"{pct(it['miss_rate'])} ({pct(ml)}–{pct(mh)}) | {vs[0]} | {vs[1]} |")
        never = [n for n, r in candidates.items() if r.get("sweep") and n not in {it["candidate"] for it in rows}]
        if never:
            lines.append(f"\nNever within {b:g} at any threshold: " + ", ".join(
                f"{n} (lowest {min(p['fa_per_hour'] for p in candidates[n]['sweep']['points']):g})" for n in never))
        lines.append("")
    return "\n".join(lines)


def carry_over(prev: dict[str, Any], new: dict[str, Any], config_key: str) -> None:
    """Keep what was measured separately while it still describes these boxes: speed while the cache key is the same
    (same model, runtime, prompts, settings); the sweep also only while the event rules are the same."""
    if not new.get("cache_key") or prev.get("cache_key") != new["cache_key"]:
        return
    if "speed" in prev:
        new["speed"] = prev["speed"]
    sw = prev.get("sweep")
    if sw and sw.get("cache_key") == new["cache_key"] and sw.get("config_key") == config_key:
        new["sweep"] = sw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("table")
    p.add_argument("--set", required=True, choices=E.SETS)
    p.add_argument("--cand", action="append", required=True, help="name=cache folder; repeat")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("speed", help="ms per frame on an idle machine, merged into the table's JSON")
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--only", nargs="+", help="these candidates (default: all in the table)")
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--devices", nargs="+", default=["cuda", "cpu"], choices=["cuda", "cpu"])
    p = sub.add_parser("sweep", help="events at several confidence thresholds, merged into the table's JSON")
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--only", nargs="+", help="these candidates (default: all in the table)")
    a = ap.parse_args()
    if a.cmd == "sweep":
        doc = json.loads(a.table.read_text(encoding="utf-8"))
        for name, r in doc["candidates"].items():
            if a.only and name not in a.only:
                continue
            r["sweep"] = sweep(doc["set"], Path(r["dets"]))
            print(name, "done", r["sweep"]["operating_points"], flush=True)
            a.table.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(sweep_markdown(doc["candidates"]))
        return
    if a.cmd == "speed":
        doc = json.loads(a.table.read_text(encoding="utf-8"))
        imgs = frames_of(doc["set"], a.frames)
        for name, r in doc["candidates"].items():
            if a.only and name not in a.only:
                continue
            sp = r.setdefault("speed", {})
            gpu_eng, cpu_eng = ENGINES.get(r.get("runtime", "onnx"), (r.get("runtime"), r.get("runtime")))
            sp.update(frames=len(imgs), batch=1, engine={"gpu": gpu_eng, "cpu": cpu_eng})
            for dev in a.devices:
                key = f"{'gpu' if dev == 'cuda' else 'cpu'}_ms"
                try:
                    sp[key] = speed(Path(r["dets"]), imgs, dev)
                    sp.pop(f"{key}_why", None)
                except DEVICE_ERRORS as e:  # this runtime does not run on that device here: say so, keep the rest
                    sp[key] = None
                    sp[f"{key}_why"] = str(e)
                a.table.write_text(json.dumps(doc, indent=1), encoding="utf-8")  # each device as soon as measured
            print(name, sp, flush=True)
        return
    cfg = E.load_config(E.config_kind(a.set))
    old = json.loads(a.out.read_text(encoding="utf-8")) if a.out.is_file() else {"set": a.set, "candidates": {}}
    if old.get("set") != a.set:
        raise SystemExit(f"{a.out} is a table of {old.get('set')}, not {a.set}: use another --out")
    rows: dict[str, dict[str, Any]] = {}
    for spec in a.cand:
        name, _, path = spec.partition("=")
        if not name or not path:
            raise SystemExit(f"--cand needs name=folder, got {spec!r}")
        rows[name] = row(a.set, Path(path))
        carry_over(old["candidates"].get(name, {}), rows[name], E.config_key(cfg))
        print(f"{name}: done", flush=True)
    kept = {}
    for name, r in old["candidates"].items():  # rows not re-run stay only if counted under the same rules
        if name in rows or r.get("config_key") == E.config_key(cfg):
            kept[name] = r
        else:
            print(f"{name}: counted under other event rules, dropped; add it with --cand again", flush=True)
    merged = {**kept, **rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"set": a.set, "candidates": merged}, indent=1), encoding="utf-8")
    print(markdown(merged, cfg["classes"]))


if __name__ == "__main__":
    main()

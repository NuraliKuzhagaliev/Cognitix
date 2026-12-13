"""Camera health benchmark: false alarms on healthy video, and faults put into it from the middle on.

    python scripts/bench_health.py nvidia-train --out data/bench/reports/health/nvidia-train.json
    python scripts/bench_health.py meva --out data/bench/reports/health/meva.json

Each video is read at one frame per second of video (the picture checks look at most once a second) and fed to
`CameraHealth` with the video's own time. Files are not live, so "no frames" and "slow" are not measured here (they
depend on the clock, not the picture: see the unit tests). For each fault the same video is run again with the fault
from its middle to its end; a fault is caught when its issue starts after the fault began, and the delay is counted
from the fault's start. Thresholds are chosen on the NVIDIA training buildings; MEVA is the closed test (splits.json).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from cognitix.ml.health import CameraHealth, HealthConfig  # noqa: E402

DATA = ROOT / "data" / "external" / "benchmark"
FAULTS: dict[str, str] = {  # fault -> the issue that should report it
    "freeze": "frozen", "cover": "blind", "defocus": "blind",
    "shift3": "shifted", "shift5": "shifted", "tilt5": "shifted", "zoom125": "shifted",
}


def _warp(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)


def fault_fn(kind: str, first: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """The picture a faulty camera gives instead of `img`; `first` is the frame the fault started on."""
    h, w = first.shape[:2]
    if kind == "freeze":
        return lambda img: first
    if kind == "cover":  # a dark, nearly even picture with sensor noise
        rng = np.random.default_rng(0)
        return lambda img: np.clip(rng.normal(14, 2, img.shape), 0, 255).astype(np.uint8)
    if kind == "defocus":
        return lambda img: cv2.GaussianBlur(img, (0, 0), 0.03 * w)
    if kind == "shift3":
        m = np.float32([[1, 0, 0.03 * w], [0, 1, 0]])
    elif kind == "shift5":
        m = np.float32([[1, 0, 0.05 * w], [0, 1, 0.02 * h]])
    elif kind == "tilt5":
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 5, 1.0)
    elif kind == "zoom125":
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.25)
    else:
        raise ValueError(kind)
    return lambda img: _warp(img, m)


def frames(path: Path, every_s: float = 1.0) -> Iterator[tuple[float, np.ndarray]]:
    """(video time, frame), one frame per `every_s` of video."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps * every_s))
    idx = 0
    try:
        while True:
            if not cap.grab():
                return
            if idx % step == 0:
                ok, img = cap.retrieve()
                if not ok:
                    return
                yield idx / fps, img
            idx += 1
    finally:
        cap.release()


def run_video(samples: list[tuple[float, np.ndarray]], cfg: HealthConfig, fault: str | None) -> dict[str, Any]:
    """Health changes over one video, with `fault` from its middle on."""
    health = CameraHealth(cfg, live=False, started=samples[0][0])
    mid_t = samples[len(samples) // 2][0] if fault else None
    fn = None
    changes = []
    for t, img in samples:
        if fault and t >= mid_t:
            fn = fn or fault_fn(fault, img)
            img = fn(img)
        for c in health.frame(img, t):
            changes.append({**c, "t": round(t, 1)})
    end = samples[-1][0]
    return {"changes": changes, "seconds": round(end - samples[0][0], 1), "fault_at": mid_t,
            "summary": health.summary(end)}


def videos(name: str) -> list[Path]:
    splits = json.loads((ROOT / "benchmarks" / "splits.json").read_text(encoding="utf-8"))["datasets"]
    if name == "meva":
        out = sorted((DATA / "meva" / "videos").glob("*.avi"))
        return [p for p in out if any(f".{g.split('/')[1]}." in p.name for g in splits["meva"]["test"])]
    if name == "nvidia-train":
        manifest = json.loads((ROOT / "benchmarks" / "manifest.json").read_text(encoding="utf-8"))
        train = set(splits["nvidia-2026"]["train"])
        out = []
        for e in manifest["entries"]:
            if e.get("dataset") == "nvidia-2026" and e.get("place") in train:
                folder = DATA / "paiss" / "MTMC_Tracking_2026" / e["id"].split("/", 1)[1] / "videos"
                out += [folder / f"{c}.mp4" for c in e["cameras"][:4]]  # 4 cameras per scene
        return out
    raise ValueError(name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=["nvidia-train", "meva"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="{}", help="HealthConfig overrides as JSON")
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos")
    args = ap.parse_args()
    cfg = HealthConfig.parse(json.loads(args.config))
    vids = videos(args.set)[: args.limit or None]
    report: dict[str, Any] = {"set": args.set, "config": cfg.__dict__, "videos": []}
    t0 = time.time()
    for k, path in enumerate(vids):
        if not path.is_file():
            raise FileNotFoundError(path)
        samples = list(frames(path))
        if len(samples) < 120:
            print(f"skip {path.name}: {len(samples)} s", flush=True)
            continue
        row: dict[str, Any] = {"video": str(path.relative_to(DATA)), "healthy": run_video(samples, cfg, None)}
        for fault in FAULTS:
            row[fault] = run_video(samples, cfg, fault)
        report["videos"].append(row)
        print(f"{k + 1}/{len(vids)} {path.name}: healthy starts "
              f"{[c['issue'] for c in row['healthy']['changes'] if c['state'] == 'started']} "
              f"({time.time() - t0:.0f} s)", flush=True)
    report["totals"] = totals(report["videos"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report["totals"], indent=1))
    return 0


def totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    hours = sum(r["healthy"]["seconds"] for r in rows) / 3600
    fa: dict[str, int] = {}
    for r in rows:
        for c in r["healthy"]["changes"]:
            if c["state"] == "started":
                fa[c["issue"]] = fa.get(c["issue"], 0) + 1
    out: dict[str, Any] = {"videos": len(rows), "hours": round(hours, 2), "false_alarms": fa,
                           "false_alarms_per_camera_day": round(sum(fa.values()) / max(hours, 1e-9) * 24, 2)
                           if rows else None, "faults": {}}
    for fault, issue in FAULTS.items():
        delays, wrong = [], {}
        for r in rows:
            run = r[fault]
            hits = [c for c in run["changes"] if c["state"] == "started" and c["issue"] == issue
                    and c["t"] >= run["fault_at"]]
            if hits:
                delays.append(hits[0]["t"] - run["fault_at"])
            for c in run["changes"]:
                if c["state"] == "started" and c["issue"] != issue and c["t"] >= run["fault_at"]:
                    wrong[c["issue"]] = wrong.get(c["issue"], 0) + 1
        out["faults"][fault] = {"issue": issue, "caught": len(delays), "of": len(rows),
                                "delay_s_median": round(float(np.median(delays)), 1) if delays else None,
                                "delay_s_max": round(max(delays), 1) if delays else None, "other_issues": wrong}
    return out


if __name__ == "__main__":
    raise SystemExit(main())

"""Render the landing-page hero video from a REAL run: the project's trained ONNX model + tracker + zone rule on a
held-out clip. Boxes, track ids, the zone and the event flash are drawn from actual outputs; nothing is staged.

Usage: .venv/Scripts/python scripts/make_hero_video.py <project_id> <clip.mp4> <out_dir> [--zone x1,y1,x2,y2]
Writes <out_dir>/hero.mp4 (H.264, 1280x720, no audio) and <out_dir>/hero.jpg (poster).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from cognitix.events import ZoneEventMachine  # noqa: E402
from cognitix.ml import runtime  # noqa: E402
from eval_clips import load_project  # noqa: E402

ORANGE = (61, 138, 255)  # BGR of #ff8a3d
GREEN = (138, 195, 76)


def main() -> None:
    args = sys.argv[1:]
    zone_override = None
    if "--zone" in args:
        i = args.index("--zone")
        x1, y1, x2, y2 = (float(v) for v in args[i + 1].split(","))
        zone_override = {"name": "zone", "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]}
        del args[i:i + 2]
    pid, clip, out_dir = args[0], Path(args[1]), Path(args[2])
    meta, zone, rule = load_project(pid)
    zone = zone_override or zone
    detector = runtime.Detector(meta["onnx"], meta["classes"], imgsz=int(meta["imgsz"]))
    tracker = runtime.IouTracker()
    machine = ZoneEventMachine(runtime.zone_from_dict(zone), runtime.rule_from_dict(rule))
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "hero_raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    flash, i, poster_written = 0, 0, False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = tracker.update(detector.detect(frame))
        event = None
        for d in dets:
            ev = machine.update(d["track_id"], d["cls"], i, i / fps, tuple(d["box"]))
            event = event or ev
        if event:
            flash = int(fps * 1.2)
        img = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        overlay = img.copy()
        pts = np.array([(int(x * w), int(y * h)) for x, y in zone["points"]], np.int32)
        cv2.fillPoly(overlay, [pts], ORANGE)
        img = cv2.addWeighted(overlay, 0.18 if flash else 0.08, img, 0.82 if flash else 0.92, 0)
        cv2.polylines(img, [pts], True, ORANGE, 3, cv2.LINE_AA)
        for d in dets:
            x1, y1, x2, y2 = (int(v * s) for v, s in zip(d["box"], (w, h, w, h)))
            color = ORANGE if flash else GREEN
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
            label = f"forklift {d['conf']:.2f}  {d['track_id']}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), color, -1)
            cv2.putText(img, label, (x1 + 5, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 18, 16), 2, cv2.LINE_AA)
            cv2.circle(img, ((x1 + x2) // 2, y2), 6, color, -1, cv2.LINE_AA)
        if flash:
            cv2.putText(img, "ZONE ENTRY", (pts[0][0] + 12, pts[0][1] + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, ORANGE, 3,
                        cv2.LINE_AA)
            flash -= 1
            if not poster_written:
                cv2.imwrite(str(out_dir / "hero.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
                poster_written = True
        writer.write(img)
        i += 1
    cap.release()
    writer.release()
    ffmpeg = shutil.which("ffmpeg")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(raw), "-an", "-c:v", "libx264", "-preset", "slow",
                    "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_dir / "hero.mp4")], check=True)
    raw.unlink()
    print("frames", i, "poster", poster_written, (out_dir / "hero.mp4").stat().st_size)


if __name__ == "__main__":
    main()

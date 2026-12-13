"""Build a versioned, self-contained CPU deploy package (zip) for edge machines."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runtime import MIN_ZONE_AREA, parse_rules, polygon_area, zone_from_dict

_ML_DIR = Path(__file__).resolve().parent
_RUNTIME_SRC = _ML_DIR / "runtime.py"
_EVENTS_SRC = _ML_DIR.parent / "events.py"
_STREAM_SRC = _ML_DIR / "stream.py"
_ALERTS_SRC = _ML_DIR / "alerts.py"
_FEEDBACK_SRC = _ML_DIR / "feedback.py"
_HEALTH_SRC = _ML_DIR / "health.py"
_DEVICE_SRC = _ML_DIR / "device.py"

RUNTIME_REQUIREMENTS = "numpy>=1.26\nopencv-python-headless>=4.8\nonnxruntime>=1.17\n"

PREPROCESSING = {
    "resize": "letterbox (keep aspect ratio) to imgsz x imgsz",
    "pad_value": 114,
    "color": "BGR frame -> RGB",
    "scale": "pixel / 255.0",
    "layout": "NCHW float32, batch 1",
}
POSTPROCESSING = {
    "output": "[1, 4 + num_classes, N]; rows cx, cy, w, h in input pixels, then per-class scores",
    "nms": "per-class, OpenCV NMSBoxes",
    "boxes": "x1, y1, x2, y2 normalised 0..1 in the original frame",
}

CLS_PREPROCESSING = {
    "crop": "rules.json region (normalised x1, y1, x2, y2) of the frame",
    "mask": "pixels outside the rules.json zone polygon painted grey (114, 114, 114) before resizing",
    "resize": "imgsz x imgsz (no letterbox)",
    "color": "BGR frame -> RGB",
    "scale": "(pixel / 255 - mean) / std, ImageNet mean 0.485 0.456 0.406, std 0.229 0.224 0.225",
    "layout": "NCHW float32, batch 1",
}
CLS_POSTPROCESSING = {
    "output": "[1, num_classes] probabilities (softmax inside the model)",
    "video": "10 samples per second; a new state counts after 3 samples in a row",
}

SEG_PREPROCESSING = {
    "resize": "letterbox (keep aspect ratio) to imgsz x imgsz",
    "pad_value": 114,
    "color": "BGR frame -> RGB",
    "scale": "(pixel / 255 - mean) / std, ImageNet mean 0.485 0.456 0.406, std 0.229 0.224 0.225",
    "layout": "NCHW float32, batch 1",
}
SEG_POSTPROCESSING = {
    "output": "[1, 1 + num_classes, imgsz, imgsz] per-pixel probabilities (softmax inside the model), channel 0 = "
              "background",
    "labels": "argmax per pixel, letterbox padding cut off; patches under rules.json min_part of the frame dropped",
    "area": "share of the frame (and of the rules.json zone polygon, if any) each class covers",
    "video": "rules.json per_second samples per second; a class is present once its area reaches min_area for "
             "confirm samples in a row, cleared after confirm samples below it",
}
# Samples a second a detection package runs at, on a camera and on a file alike: the rate the event benchmark measures
# the tracker and rules at (docs/BENCHMARK_EVENTS.md). Rules that depend on fast motion need more (stage В measures it).
DETECTION_PER_SECOND = 5.0
SEG_INFERENCE = {"per_second": 2.0, "min_area": 0.01, "confirm": 3, "min_part": 0.0005}

RUN_PY = '''"""CPU runner of the package: on live cameras, on a video file, or on a folder of images.

Usage: python run.py --stream rtsp://user:pass@192.168.1.10/stream1 [--stream gate=1] [--events events.jsonl]
                     [--alerts alerts.json]   (webhook / Telegram / e-mail with the event frame, and event clips)
       python run.py --test-alerts alerts.json [--stream URL]   (one test message per channel)
       python run.py --video in.mp4 [--out events.json] [--max-frames N]
       python run.py --images photos/ [--out detections.json]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # no OpenCV warning per reconnect attempt; errors still show
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cognitix_runtime.runtime import device_label, run_package_dir, set_device, set_model  # noqa: E402


def load_alerts(path: str):
    from cognitix_runtime.alerts import load_config

    config = load_config(path)
    for ch in config.channels:
        where = getattr(ch, "url", "") or getattr(ch, "host", "") or ""
        if where.startswith("http://") and not any(h in where for h in ("//127.0.0.1", "//localhost", "//[::1]")):
            print(f"warning: {ch.name} sends over plain http://; use https:// outside a closed network",
                  file=sys.stderr)
        if getattr(ch, "security", "") == "none" and ch.host not in ("127.0.0.1", "localhost", "::1"):
            print(f"warning: {ch.name} sends e-mail without encryption", file=sys.stderr)
    return config


def test_alerts(args: argparse.Namespace) -> int:
    import time

    import cv2
    import numpy as np

    from cognitix_runtime.alerts import render_snapshot, send_test
    from cognitix_runtime.stream import FrameSource, parse_source

    try:
        config = load_alerts(args.test_alerts)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    frame = None
    if args.stream:
        src = FrameSource(parse_source(args.stream[0])).start()
        deadline = time.monotonic() + 15
        while frame is None and time.monotonic() < deadline and src.status != "ended":
            frame = src.read(timeout=1.0)
        src.stop(2.0)
        if frame is None:
            print(f"warning: no frame from {src.spec.shown} ({src.last_error or 'timeout'}); sending a plain picture",
                  file=sys.stderr)
    if frame is None:
        frame = np.full((720, 1280, 3), 60, np.uint8)
        cv2.putText(frame, "Cognitix test alert", (60, 380), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 4)
    jpeg = render_snapshot(frame, max_width=config.snapshot_width)
    ok = True
    for r in send_test(config, jpeg):
        ok &= r["ok"]
        state = f"sent in {r['seconds']:.2f} s" if r["ok"] else f"FAILED after {r['seconds']:.2f} s: {r['error']}"
        print(f"{r['channel']} ({r['type']}): {state}")
    return 0 if ok else 1


def unsure_band(args: argparse.Namespace) -> tuple[float, float]:
    """--uncertain: the band counted as unsure in the stats (and picked for review with --outbox)."""
    from cognitix_runtime.feedback import parse_band

    low, high = parse_band(args.uncertain)
    if not 0.0 <= low < high <= 1.0:
        raise ValueError("--uncertain must be low:high with 0 <= low < high <= 1, e.g. 0.25:0.5")
    return low, high


def feedback_config(args: argparse.Namespace):
    """--outbox / --feedback-server -> FeedbackConfig, or None when neither is given."""
    from cognitix_runtime.feedback import TOKEN_ENV, FeedbackConfig, parse_band

    if not (args.outbox or args.feedback_server):
        return None
    low, high = parse_band(args.uncertain)
    return FeedbackConfig(outbox=Path(args.outbox or "outbox"), server=args.feedback_server or None,
                          token=os.environ.get(TOKEN_ENV) or None, low=low, high=high,
                          min_gap_s=args.feedback_every, max_per_hour=args.feedback_per_hour)


def run_cameras(args: argparse.Namespace) -> int:
    from cognitix_runtime.stream import parse_source, run_streams

    try:
        specs = [parse_source(s, i) for i, s in enumerate(args.stream)]
        alerts = load_alerts(args.alerts) if args.alerts else None
        feedback = feedback_config(args)
        band = unsure_band(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for ch in alerts.channels if alerts else []:
        unknown = sorted((ch.cameras or set()) - {s.name for s in specs})
        if unknown:
            print(f"warning: {ch.name} lists camera(s) {unknown} that are not among --stream; name cameras with "
                  f"name=URL", file=sys.stderr)
    stop = threading.Event()

    def on_signal(*_: object) -> None:
        if stop.is_set():  # a second Ctrl+C: leave now, even if a camera is stuck connecting
            os._exit(130)
        print("stopping (Ctrl+C again to quit at once)", file=sys.stderr, flush=True)
        stop.set()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):  # SIGBREAK: Ctrl+Break and closing the console on Windows
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), on_signal)
    events_file = open(args.events, "a", encoding="utf-8") if args.events else None
    stats_file = open(args.stats, "a", encoding="utf-8") if args.stats else None
    alerts_file = open(args.alerts_log, "a", encoding="utf-8") if args.alerts_log else None
    st_task = str(json.loads((HERE / "manifest.json").read_text(encoding="utf-8")).get("task") or "detection")

    def on_alert_result(rec: dict) -> None:
        state = f"sent in {rec['latency_s']:.2f} s" if rec["ok"] else f"FAILED: {rec['error']}"
        print(f"{rec['time']}  {rec['camera']:<10} alert {rec['kind']} -> {rec['channel']}: {state}", flush=True)
        if alerts_file:
            alerts_file.write(json.dumps(rec) + "\\n")
            alerts_file.flush()

    def on_event(ev: dict) -> None:
        detail = {k: v for k, v in ev.items() if k not in ("camera", "time", "t", "sample", "type")}
        print(f"{ev['time']}  {ev['camera']:<10} {ev['type']:<10} {json.dumps(detail)}", flush=True)
        if events_file:
            events_file.write(json.dumps(ev) + "\\n")
            events_file.flush()

    def unsure_text(c: dict) -> str:
        """Detection packages: the share of frames the model was unsure of (see the drift chart in Cognitix)."""
        if st_task != "detection" or not c.get("samples"):
            return ""
        return f", unsure {100.0 * c.get('unsure', 0) / c['samples']:.1f}%"

    def health_text(c: dict) -> str:
        issues = (c.get("health") or {}).get("issues") or []
        return f", PROBLEM: {', '.join(issues)}" if issues else ""

    def on_stats(st: dict) -> None:
        cams = "; ".join(f"{c['camera']} {c['status']} {c['fps']} FPS {c['mean_ms']} ms, dropped {c['dropped']}, "
                         f"reconnects {c['reconnects']}, events {c['events']}" + unsure_text(c) + health_text(c)
                         for c in st["cameras"])
        print(f"{st['time']}  up {st['uptime_s']:.0f} s, memory {st['rss_mb']} MB  |  {cams}", flush=True)
        for ch in st.get("alerts", {}).get("channels", []):
            print(f"    alerts {ch['channel']}: sent {ch['sent']}, lost {ch.get('lost', 0)}, queued {ch['queued']}, "
                  f"p95 {ch['latency_p95_s']} s" + (f", last error: {ch['last_error']}" if ch["last_error"] else ""),
                  flush=True)
        fb = st.get("feedback")
        if fb:
            print(f"    uncertain frames: kept {fb['saved']}, queued {fb['queued']}"
                  + (f", sent {fb['sent']}, rejected {fb['rejected']}" if "sent" in fb else "")
                  + (f", last error: {fb['last_error']}" if fb["last_error"] else ""), flush=True)
        if stats_file:
            stats_file.write(json.dumps(st) + "\\n")
            stats_file.flush()

    print("cameras: " + ", ".join(f"{s.name} = {s.shown}" for s in specs) + "  (Ctrl+C stops)", flush=True)
    try:
        result = run_streams(HERE, specs, duration_s=args.duration, max_fps=args.max_fps,
                             stats_every_s=args.stats_every, on_event=on_event, on_stats=on_stats, stop=stop,
                             source_options={"decode_threads": args.decode_threads}, alerts=alerts,
                             on_alert_result=on_alert_result, feedback=feedback, loop_files=args.loop,
                             unsure_band=band)
    except (ValueError, RuntimeError, OSError) as exc:  # bad settings, a device or model that cannot load
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        for f in (events_file, stats_file, alerts_file):
            if f:
                f.close()
    for c in result["cameras"]:
        print(f"{c['camera']}: {c['samples']} frames processed, {c['events']} event(s), {c['dropped']} dropped, "
              f"{c['reconnects']} reconnect(s), {c['errors']} error(s)" + unsure_text(c))
        spent = {k: v for k, v in (c.get("health") or {}).get("issue_s", {}).items() if v}
        if spent:
            print("  camera problems (seconds): " + ", ".join(f"{k} {v:g}" for k, v in spent.items()))
        if c["last_error"]:
            print(f"  last error: {c['last_error']}")
    for ch in result.get("alerts", {}).get("channels", []):
        print(f"alerts {ch['channel']}: {ch['sent']} sent, {ch.get('lost', 0)} lost ({ch['dropped']} dropped: queue full, "
              f"{ch.get('expired', 0)} too old, {ch.get('stopped', 0)} at the stop, the rest failed); latency "
              f"p50 {ch['latency_p50_s']} s, p95 {ch['latency_p95_s']} s, max {ch['latency_max_s']} s")
    fb = result.get("feedback")
    if fb:
        print(f"uncertain frames: {fb['saved']} kept, {fb['queued']} still in the outbox"
              + (f", {fb['sent']} sent to Cognitix, {fb['rejected']} rejected" if "sent" in fb else "")
              + (f" (last error: {fb['last_error']})" if fb["last_error"] else ""))
    if "clips" in result.get("alerts", {}):
        c = result["alerts"]["clips"]
        print(f"clips: {c['written']} written, {c['failed']} failed" + (f" ({c['last_error']})" if c["failed"] else ""))
    print(f"ran {result['uptime_s']:.0f} s; memory {result['rss_start_mb']} -> {result['rss_end_mb']} MB "
          f"(peak {result['rss_peak_mb']})")
    if not any(c["samples"] for c in result["cameras"]):
        print("error: no camera delivered a frame", file=sys.stderr)
        return 1
    return 0


def _run(*args, **kwargs):
    """run_package_dir, with a device or model that cannot load reported as one line instead of a traceback."""
    try:
        return run_package_dir(HERE, *args, **kwargs)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None


def self_check() -> int:
    """Load the package for cameras and run it on one frame: what device.py checks before switching versions."""
    import numpy as np
    from cognitix_runtime.stream import load_package

    try:
        pkg = load_package(HERE)
        monitor = pkg.new_monitor()
        for n in range(2):
            monitor.update(np.full((480, 640, 3), 114, np.uint8), n, float(n))
    except Exception as exc:  # noqa: BLE001 - any failure means "do not switch to this version"
        print(f"error: self-check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"self-check ok: package {pkg.version}, {pkg.task}, model on {device_label()}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the Cognitix model package on cameras, a video or images (CPU, NVIDIA or Intel: --device).")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--test-alerts", metavar="ALERTS_JSON",
                     help="send one test message to every channel of this alerts config and exit "
                          "(with --stream: a frame from that camera)")
    parser.add_argument("--stream", action="append",
                     help="camera: rtsp:// or http:// URL, or a USB camera number (0 = first); name=SOURCE names it; "
                          "repeat for several cameras")
    src.add_argument("--video", help="input video file")
    src.add_argument("--images", help="folder with .jpg / .png images (detection only)")
    parser.add_argument("--out", help="write the full result as JSON to this file (--video, --images)")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after N frames (--video)")
    parser.add_argument("--events", help="append every camera event to this file, one JSON per line (--stream)")
    parser.add_argument("--stats", help="append the periodic stats to this file, one JSON per line (--stream)")
    parser.add_argument("--duration", type=float, default=None, help="stop after N seconds (--stream)")
    parser.add_argument("--max-fps", type=float, default=None, help="process at most N frames per second per camera")
    parser.add_argument("--stats-every", type=float, default=60.0, help="print stats every N seconds (default 60)")
    parser.add_argument("--decode-threads", type=int, default=2,
                        help="video decoding threads per network camera (default 2; 0 = one per CPU core)")
    parser.add_argument("--alerts", help="alerts config (JSON): send every camera event to a webhook, Telegram or "
                                         "e-mail with its frame, and save event clips (--stream)")
    parser.add_argument("--alerts-log", help="append every alert sent or failed to this file, one JSON per line")
    parser.add_argument("--loop", action="store_true",
                        help="replay video files given to --stream from the start when they end (tests, demos)")
    parser.add_argument("--self-check", action="store_true",
                        help="load the package for cameras, run it on one frame and exit (used by device.py)")
    parser.add_argument("--outbox", help="keep uncertain frames (the model was not sure) in this folder (--stream)")
    parser.add_argument("--feedback-server", metavar="URL",
                        help="send uncertain frames to this Cognitix device gateway for review, e.g. "
                             "http://192.168.1.10:8010; the token goes in COGNITIX_DEVICE_TOKEN (--stream)")
    parser.add_argument("--uncertain", default="0.25:0.5",
                        help="confidence band of an uncertain detection, low:high (default 0.25:0.5); the "
                             "detector keeps boxes from 0.25 up, so a lower low changes nothing")
    parser.add_argument("--feedback-every", type=float, default=30.0,
                        help="at most one uncertain frame per camera every N seconds (default 30)")
    parser.add_argument("--feedback-per-hour", type=int, default=60,
                        help="at most N uncertain frames per camera per hour (default 60)")
    parser.add_argument("--device", default="cpu",
                        help="where the model runs: cpu (default), cuda or tensorrt (NVIDIA, needs onnxruntime-gpu), "
                             "openvino, openvino:GPU (Intel CPU / graphics, needs openvino); see README.txt")
    parser.add_argument("--model", choices=("fp32", "int8"), default=None,
                        help="which model of the package to run (default: the one the package chose, see "
                             "manifest.json default_model)")
    args = parser.parse_args()
    try:
        set_device(args.device)
        set_model(args.model)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.self_check:
        return self_check()
    if args.test_alerts:
        return test_alerts(args)
    if args.stream and (args.video or args.images):
        parser.error("--stream cannot be combined with --video or --images")
    if not (args.stream or args.video or args.images):
        parser.error("one of --stream, --video, --images or --test-alerts is required")
    if args.alerts and not args.stream:
        parser.error("--alerts works with --stream")
    if args.alerts_log and not args.alerts:
        parser.error("--alerts-log needs --alerts")
    if (args.outbox or args.feedback_server) and not args.stream:
        parser.error("--outbox and --feedback-server work with --stream")
    if args.stream:
        return run_cameras(args)

    if args.images:
        if not Path(args.images).is_dir():
            print(f"error: folder not found: {args.images}", file=sys.stderr)
            return 2
        result = _run(images_dir=args.images)
        if result is None:
            return 2
        for r in result["results"]:
            if result.get("task") == "classification":
                print(f"{r['image']}: {r['cls']} {r['conf']:.2f}")
                continue
            if result.get("task") == "segmentation":
                area = ", ".join(f"{c} {v * 100:.2f}%" for c, v in r["area"].items())
                print(f"{r['image']}: {area} of the image, {len(r['regions'])} region(s)")
                continue
            found = ", ".join(f"{d['cls']} {d['conf']:.2f}" for d in r["detections"]) or "nothing"
            print(f"{r['image']}: {found}")
        lat = result["latency"]
        print(f"{result['images']} image(s), {result['counts']}; latency mean {lat['mean_ms']} ms on {lat['provider']}, {lat['cpu_name']}")
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0
    if not Path(args.video).is_file():
        print(f"error: video not found: {args.video}", file=sys.stderr)
        return 2
    result = _run(args.video, max_frames=args.max_frames)
    if result is None:
        return 2
    if result.get("task") == "segmentation":
        for ev in result["events"]:
            print(f"[{ev['t']:8.2f}s] frame {ev['frame']:>6}  {ev['cls']} {ev['type']} ({ev['area'] * 100:.2f}% "
                  f"of the {result['measure']})")
        peak = {c: f"{p['area'] * 100:.2f}%" for c, p in result["peak_area"].items()}
        lat = result["latency"]
        print(f"{len(result['events'])} event(s), {result['frames']} frames; peak area {peak}; seconds present "
              f"{result['seconds_present']}; latency mean {lat['mean_ms']} ms, {lat['fps']} FPS on {lat['provider']}, {lat['cpu_name']}")
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0
    if result.get("task") == "classification":
        for ch in result["changes"]:
            print(f"[{ch['t']:8.2f}s] frame {ch['frame']:>6}  {ch['from']} -> {ch['to']}")
        lat = result["latency"]
        print(f"{len(result['changes'])} change(s), {result['frames']} frames; time per state {result['seconds_per_class']}; "
              f"latency mean {lat['mean_ms']} ms, {lat['fps']} FPS on {lat['provider']}, {lat['cpu_name']}")
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0
    for ev in result["events"]:
        who = f"track {ev['track_id']}" if ev.get("track_id") else ""
        print(f"[{ev['t']:8.2f}s] frame {ev['frame']:>6}  {ev.get('rule_id', '')} {ev['type']}  {ev['object_class']}  "
              f"{who}  {json.dumps(ev.get('detail') or {})}")
    lat = result["latency"]
    print(
        f"{len(result['events'])} event(s), {result['frames']} frames, {result['tracks']} track(s); "
        f"latency mean {lat['mean_ms']} ms, p95 {lat['p95_ms']} ms, {lat['fps']} FPS on {lat['provider']}, {lat['cpu_name']}"
    )
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"result written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

README_TXT = """Cognitix model package {version}

Contents
  model.onnx                 detector ({classes}), input {imgsz}x{imgsz}, FP32
  model.int8.onnx            the same detector in INT8, if the package has one (manifest.json "models": both
                             models' mAP50 on the validation frames and latency; "default_model": the one run.py uses)
  manifest.json              version, classes, preprocessing, dataset version, training metrics, model sha256
  rules.json                 zone polygon (normalised 0..1) and the event rules (zone entry, dwell, line, count,
                             missing object, proximity)
  cognitix_runtime/          runtime (ONNX Runtime or OpenVINO + OpenCV), the event rule engine and the camera reader
  run.py                     runner
  device.py                  device agent: updates with roll back (see below)

Run (Python 3.10+, on the CPU unless --device says otherwise)
  pip install -r requirements.txt
  python run.py --video in.mp4 --out events.json      (events of the rules; video projects)
  python run.py --images photos/ --out detections.json (detections per image)
  python run.py --stream rtsp://user:pass@CAMERA_IP/stream --events events.jsonl
      (live cameras: repeat --stream for several, name=URL names one, a number is a USB camera;
       reconnects on its own, prints stats and memory every minute; Ctrl+C stops)
  python run.py --stream rtsp://... --alerts alerts.json --alerts-log alerts.jsonl
      (every event to a webhook, Telegram or e-mail with its frame, plus a clip; see alerts.example.json.
       Secrets go in environment variables: COGNITIX_TELEGRAM_TOKEN, COGNITIX_SMTP_PASSWORD, ...)
  python run.py --test-alerts alerts.json             (one test message per channel)

Uncertain frames back to Cognitix, updates with roll back (--stream, detection)
  python run.py --stream dock=rtsp://... --outbox outbox
      (frames where the model was unsure - a detection with confidence 0.25-0.5 - are kept in outbox/, at most one
       per camera every 30 s and 60 per hour: --uncertain 0.25:0.5, --feedback-every 30, --feedback-per-hour 60)
  python run.py --stream dock=rtsp://... --feedback-server http://COGNITIX_PC:8010
      (and sent to Cognitix for review; the device token goes in COGNITIX_DEVICE_TOKEN; frames wait in outbox/
       while the server is unreachable)
  python device.py --root /opt/cognitix --server http://COGNITIX_PC:8010 -- --stream dock=rtsp://...
      (keeps the device on the version Cognitix says: downloads a new package, checks its SHA-256 and runs its
       self-check, switches, and goes back to the previous version if the new one exits or processes no camera
       frame in its first 2 minutes; checks every 5 minutes; everything after -- goes to run.py. With each check
       it reports how many frames were processed and how many the model was unsure of: Deploy > Model versions
       draws that share per day and version, the first sign the scene has drifted from what the model learned.
       Cognitix side: python -m cognitix.device_api, port 8010)

Faster (--device and --model work with --video, --images and --stream)
  --model fp32 | int8          which model to run (default: manifest.json "default_model" on a CPU, FP32 on a
                               GPU; the INT8 copy is made for CPUs, TensorRT takes FP32 only)
  --device cpu                 ONNX Runtime on the CPU (default)
  --device openvino            Intel CPU through OpenVINO:          pip install openvino
  --device openvino:GPU        Intel graphics (GPU.0, GPU.1 ... pick one when there are several)
  --device cuda                NVIDIA GPU:  pip uninstall onnxruntime; pip install "onnxruntime-gpu[cuda,cudnn]"
  --device tensorrt            NVIDIA TensorRT, FP16: as cuda, plus pip install "tensorrt-cu13<11"; the first start
                               builds the engine (minutes) and keeps it in .tensorrt_cache next to the model
                               (read-only folder: ~/.cache/cognitix/tensorrt, or set COGNITIX_TENSORRT_CACHE)
  A device that cannot be used stops the runner with the reason; it never falls back to the CPU silently.
  Jetson and Raspberry Pi were not measured.

The runner prints every zone-entry event and the measured per-frame latency on this machine.
On cameras an event is a JSON line with the camera name, UTC time, track and anchor point.
"""


CLS_README_TXT = """Cognitix model package {version}

Contents
  model.onnx                 image classifier ({classes}), input {imgsz}x{imgsz}
  manifest.json              version, classes, preprocessing, dataset version, training metrics, model sha256
  rules.json                 the classified area of the frame (normalised 0..1) and the video smoothing
  cognitix_runtime/          runtime (ONNX Runtime or OpenVINO + OpenCV) and the camera reader
  run.py                     runner

Run (Python 3.10+, on the CPU unless --device says otherwise)
  pip install -r requirements.txt
  python run.py --video in.mp4 --out states.json      (state timeline: every change and time per state)
  python run.py --images photos/ --out classes.json   (one class per image)
  python run.py --stream rtsp://user:pass@CAMERA_IP/stream --events events.jsonl
      (live cameras: repeat --stream for several, name=URL names one, a number is a USB camera;
       reconnects on its own, prints stats and memory every minute; Ctrl+C stops)
  python run.py --stream rtsp://... --alerts alerts.json --alerts-log alerts.jsonl
      (every event to a webhook, Telegram or e-mail with its frame, plus a clip; see alerts.example.json.
       Secrets go in environment variables: COGNITIX_TELEGRAM_TOKEN, COGNITIX_SMTP_PASSWORD, ...)
  python run.py --test-alerts alerts.json             (one test message per channel)

Faster (--device works with --video, --images and --stream)
  --device cpu                 ONNX Runtime on the CPU (default)
  --device openvino            Intel CPU through OpenVINO:          pip install openvino
  --device openvino:GPU        Intel graphics (GPU.0, GPU.1 ... pick one when there are several)
  --device cuda                NVIDIA GPU:  pip uninstall onnxruntime; pip install "onnxruntime-gpu[cuda,cudnn]"
  --device tensorrt            NVIDIA TensorRT, FP16: as cuda, plus pip install "tensorrt-cu13<11"; the first start
                               builds the engine (minutes) and keeps it in .tensorrt_cache next to the model
                               (read-only folder: ~/.cache/cognitix/tensorrt, or set COGNITIX_TENSORRT_CACHE)
  A device that cannot be used stops the runner with the reason; it never falls back to the CPU silently.
  Jetson and Raspberry Pi were not measured.
"""


SEG_README_TXT = """Cognitix model package {version}

Contents
  model.onnx                 semantic segmentation, U-Net ({classes}), input {imgsz}x{imgsz}
  manifest.json              version, classes, preprocessing, dataset version, training metrics, model sha256
  rules.json                 the zone the area is measured in (if any) and the video thresholds
  cognitix_runtime/          runtime (ONNX Runtime or OpenVINO + OpenCV) and the camera reader
  run.py                     runner

Run (Python 3.10+, on the CPU unless --device says otherwise)
  pip install -r requirements.txt
  python run.py --video in.mp4 --out area.json        (area timeline: when a class appeared and cleared, peak area)
  python run.py --images photos/ --out area.json      (area per class and outlined regions per image)
  python run.py --stream rtsp://user:pass@CAMERA_IP/stream --events events.jsonl
      (live cameras: repeat --stream for several, name=URL names one, a number is a USB camera;
       reconnects on its own, prints stats and memory every minute; Ctrl+C stops)
  python run.py --stream rtsp://... --alerts alerts.json --alerts-log alerts.jsonl
      (every event to a webhook, Telegram or e-mail with its frame, plus a clip; see alerts.example.json.
       Secrets go in environment variables: COGNITIX_TELEGRAM_TOKEN, COGNITIX_SMTP_PASSWORD, ...)
  python run.py --test-alerts alerts.json             (one test message per channel)

Faster (--device works with --video, --images and --stream)
  --device cpu                 ONNX Runtime on the CPU (default)
  --device openvino            Intel CPU through OpenVINO:          pip install openvino
  --device openvino:GPU        Intel graphics (GPU.0, GPU.1 ... pick one when there are several)
  --device cuda                NVIDIA GPU:  pip uninstall onnxruntime; pip install "onnxruntime-gpu[cuda,cudnn]"
  --device tensorrt            NVIDIA TensorRT, FP16: as cuda, plus pip install "tensorrt-cu13<11"; the first start
                               builds the engine (minutes) and keeps it in .tensorrt_cache next to the model
                               (read-only folder: ~/.cache/cognitix/tensorrt, or set COGNITIX_TENSORRT_CACHE)
  A device that cannot be used stops the runner with the reason; it never falls back to the CPU silently.
  Jetson and Raspberry Pi were not measured.

Area is a share of the frame (or of the zone), not square metres: the package has no camera calibration.
"""


ALERTS_EXAMPLE = {
    "title": "Cognitix",
    "language": "en",
    "clip": {"dir": "clips", "before_s": 5, "after_s": 5, "fps": 10, "keep": 200},
    "channels": [
        {"type": "telegram", "chat_id": "123456789", "token_env": "COGNITIX_TELEGRAM_TOKEN", "send_clip": True},
        {"type": "webhook", "url": "https://example.com/cognitix-events", "secret_env": "COGNITIX_WEBHOOK_SECRET"},
        {"type": "email", "host": "smtp.example.com", "port": 587, "security": "starttls",
         "user": "alerts@example.com", "password_env": "COGNITIX_SMTP_PASSWORD", "from": "alerts@example.com",
         "to": ["guard@example.com"]},
    ],
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest(
    version: str, onnx_path: Path, classes: list[str], imgsz: int, dataset_version: str, train_meta: dict[str, Any]
) -> dict[str, Any]:
    return {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_file": "model.onnx",
        "model_sha256": _sha256(onnx_path),
        "model_size_bytes": onnx_path.stat().st_size,
        "classes": classes,
        "imgsz": imgsz,
        "preprocessing": PREPROCESSING,
        "postprocessing": POSTPROCESSING,
        "runtime": {"engine": "onnxruntime", "provider": "CPUExecutionProvider",
                    "devices": ["cpu", "cuda", "tensorrt", "openvino"]},
        "dataset_version": dataset_version,
        "train": train_meta,
    }


def build_package(
    out_zip: Path,
    *,
    version: str,
    onnx_path: Path,
    classes: list[str],
    imgsz: int,
    zone: dict[str, Any] | None,
    rule: dict[str, Any] | None,
    dataset_version: str,
    train_meta: dict[str, Any],
    tiling: dict[str, Any] | None = None,
    task: str = "detection",
    region: list[float] | None = None,
    rules: list[dict[str, Any]] | None = None,
    int8: dict[str, Any] | None = None,
    per_second: float = DETECTION_PER_SECOND,
) -> dict[str, Any]:
    """Write the deploy zip and return {"path", "size_bytes", "sha256", "files"}.
    `tiling` (the model was trained on tiles) makes the package run tiled inference too. task="classification":
    the model is an image classifier applied to `region` (normalised crop of the frame); no zone rule.
    task="segmentation": a U-Net whose area is measured over the frame, or over `zone` when given.
    `int8` (detection): {"path": INT8 copy, "default": bool, "fp32": {...}, "int8": {...}, "reason": str} adds
    model.int8.onnx next to model.onnx with both models' measured accuracy and speed; "default" makes it the model
    the runner uses unless told otherwise (--model)."""
    onnx_path, out_zip = Path(onnx_path), Path(out_zip)
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if not version.strip():
        raise ValueError("version must not be empty")
    if not classes:
        raise ValueError("classes must not be empty")
    if task not in ("detection", "classification", "segmentation"):
        raise ValueError(f"unknown task: {task}")
    classify = task == "classification"
    segment = task == "segmentation"
    if rules is None and zone and rule is not None:  # older callers: the one zone-entry rule
        rules = [{"id": "r1", "type": "zone_entry", **rule}]
    if task == "detection" and rules:  # photo projects ship detection only, without rules
        if zone:
            zone_from_dict(zone)  # validate before shipping
        rules = parse_rules(rules, has_zone=bool(zone))

    manifest = _manifest(version, onnx_path, list(classes), imgsz, dataset_version, train_meta)
    if int8 is not None:
        if task != "detection":
            raise ValueError("an INT8 model is packaged for detection only")
        int8_path = Path(int8["path"])
        if not int8_path.is_file():
            raise FileNotFoundError(f"INT8 model not found: {int8_path}")
        manifest["models"] = {
            "fp32": {"file": "model.onnx", "sha256": manifest["model_sha256"],
                     "size_bytes": manifest["model_size_bytes"], **(int8.get("fp32") or {})},
            "int8": {"file": "model.int8.onnx", "sha256": _sha256(int8_path), "size_bytes": int8_path.stat().st_size,
                     "quantization": "ONNX Runtime static, QDQ, weights per channel, min/max calibration",
                     **(int8.get("int8") or {})},
        }
        manifest["default_model"] = "int8" if int8.get("default") else "fp32"
        manifest["default_model_reason"] = str(int8.get("reason") or "")
        if int8.get("default"):  # model_file, model_sha256 and model_size_bytes always describe the same file
            manifest.update(model_file="model.int8.onnx", model_sha256=manifest["models"]["int8"]["sha256"],
                            model_size_bytes=manifest["models"]["int8"]["size_bytes"])
    if classify:
        r = [float(v) for v in (region or [0.0, 0.0, 1.0, 1.0])]
        if len(r) != 4 or not (0 <= r[0] < r[2] <= 1 and 0 <= r[1] < r[3] <= 1):
            raise ValueError("region must be [x1, y1, x2, y2] inside 0..1")
        manifest.update(task="classification", preprocessing=CLS_PREPROCESSING, postprocessing=CLS_POSTPROCESSING)
        rules_json: dict[str, Any] = {"task": "classification", "region": r, "zone": zone or None,
                                 "inference": {"per_second": 10, "confirm": 3}}
    elif segment:
        if zone and polygon_area(zone.get("points") or []) < MIN_ZONE_AREA:
            raise ValueError("the zone needs at least 3 points around an area")
        manifest.update(task="segmentation", preprocessing=SEG_PREPROCESSING, postprocessing=SEG_POSTPROCESSING)
        rules_json = {"task": "segmentation", "zone": zone or None, "inference": dict(SEG_INFERENCE)}
    else:
        if not 0 < per_second <= 60:
            raise ValueError("per_second must be in (0, 60]")
        inference: dict[str, Any] = {"conf": 0.25, "iou": 0.45, "per_second": float(per_second)}
        if tiling:
            inference["tiling"] = {"tile": int(tiling["tile"]), "overlap": float(tiling["overlap"])}
        first = next(({k: v for k, v in r.items() if k not in ("id", "type", "name")} for r in rules or []
                      if r["type"] == "zone_entry"), None)
        rules_json = {"zone": zone or None, "rules": rules or [], "rule": first, "inference": inference}
    text_files = {
        "manifest.json": json.dumps(manifest, indent=2),
        "rules.json": json.dumps(rules_json, indent=2),
        "run.py": RUN_PY,
        "README.txt": (CLS_README_TXT if classify else SEG_README_TXT if segment else README_TXT).format(
            version=version, classes=", ".join(classes), imgsz=imgsz),
        "requirements.txt": RUNTIME_REQUIREMENTS,
        "cognitix_runtime/__init__.py": '"""Cognitix edge runtime."""\n',
        "cognitix_runtime/runtime.py": _RUNTIME_SRC.read_text(encoding="utf-8"),
        "cognitix_runtime/events.py": _EVENTS_SRC.read_text(encoding="utf-8"),
        "cognitix_runtime/stream.py": _STREAM_SRC.read_text(encoding="utf-8"),
        "cognitix_runtime/alerts.py": _ALERTS_SRC.read_text(encoding="utf-8"),
        "cognitix_runtime/feedback.py": _FEEDBACK_SRC.read_text(encoding="utf-8"),
        "cognitix_runtime/health.py": _HEALTH_SRC.read_text(encoding="utf-8"),
        "device.py": _DEVICE_SRC.read_text(encoding="utf-8"),
        "alerts.example.json": json.dumps(ALERTS_EXAMPLE, indent=2),
    }

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_suffix(out_zip.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(onnx_path, "model.onnx")
        if int8 is not None:
            zf.write(Path(int8["path"]), "model.int8.onnx")
        for name, content in text_files.items():
            zf.writestr(name, content)
    tmp.replace(out_zip)

    return {
        "path": str(out_zip.resolve()),
        "size_bytes": out_zip.stat().st_size,
        "sha256": _sha256(out_zip),
        "files": ["model.onnx", *(["model.int8.onnx"] if int8 is not None else []), *text_files],
    }

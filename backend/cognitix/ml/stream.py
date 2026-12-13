"""Live sources for the edge package: RTSP / HTTP IP cameras, USB cameras and video files, one or several at once.

Each camera has a reader thread that keeps only the newest frame (a slow model skips frames instead of falling
behind the live picture) and reconnects with back-off when the stream drops. A worker thread per camera runs the
package's model on it and turns the results into events. All state is bounded, so the process can run for days.

This module ships inside the edge package (cognitix_runtime/stream.py), so it may import only numpy, cv2,
onnxruntime and the standard library (plus the sibling modules).
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import sys
import statistics
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .alerts import Alert, Alerter, AlertsConfig, ClipRecorder, ClipWriter, caption, event_text, render_snapshot
from .feedback import Feedback, FeedbackConfig
from .health import CameraHealth, HealthConfig
from .runtime import (SEG_MIN_PART, AreaHysteresis, Classifier, Detector, MotionTracker, Segmenter, StateSmoother,
                      cpu_name, device_label, package_model, rules_of, sample_step, zone_from_dict)

try:  # inside the repo: cognitix.ml.stream -> cognitix.events
    from ..events import Obj, RuleSet, parse_rules
except ImportError:  # inside the edge package: cognitix_runtime.stream -> cognitix_runtime.events
    from .events import Obj, RuleSet, parse_rules  # type: ignore[no-redef]

# OpenCV's FFmpeg backend reads RTSP over UDP by default, which drops packets on Wi-Fi and busy networks and smears
# the picture. TCP is what IP camera vendors recommend for recording; the user's own setting wins.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

_NAME = re.compile(r"[A-Za-z0-9_.-]{1,40}")
LATENCY_WINDOW = 2000  # latency samples kept per camera for the p95 of a stats interval
# FFmpeg decodes with one thread per core by default: on a 16-thread laptop that is ~140 MB per 1080p camera.
# Two threads decode 1080p at 25 FPS in real time on it with ~50 MB; 0 keeps FFmpeg's default.
DECODE_THREADS = 2
UNSURE_BAND = (0.25, 0.5)  # a detection this sure counts the frame as uncertain (see feedback.py)
STOP_GRACE_S = 3.0  # how long a stop waits for the camera threads; a reader stuck in OpenCV is left behind
STALL_S = 5.0  # a live frame arriving this long after the previous one (and STALL_FACTOR times its usual pace)
STALL_FACTOR = 4.0  # starts a new stretch of time (see `gap`); a slow but steady camera is not stalled
STALL_PACE = 9  # recent frame intervals the usual pace is the median of
MIN_RATE_SHARE = 0.8  # a camera processing below this share of its target rate is reported as slow


@dataclass(frozen=True)
class SourceSpec:
    name: str
    source: str | int  # URL or file path, or the index of a USB camera

    @property
    def shown(self) -> str:
        return f"USB camera {self.source}" if isinstance(self.source, int) else redact(self.source)


def parse_source(text: str, index: int = 0) -> SourceSpec:
    """'rtsp://...' or 'name=rtsp://...'; a bare number is a USB camera index ('0' = the first camera)."""
    text = text.strip()
    name: str | None = None
    head, sep, rest = text.partition("=")
    if sep and "://" not in head and _NAME.fullmatch(head) and not Path(text).exists():  # 'clip=1.mp4' may be a file
        name, text = head, rest.strip()
    if not text:
        raise ValueError("empty camera source")
    if text.isdigit():
        return SourceSpec(name or f"usb{text}", int(text))
    return SourceSpec(name or f"cam{index + 1}", text)


_URL = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)(.*)", re.S)
_SECRET_PARAM = re.compile(r"(?i)([?&;](?:pass|passwd|password|pwd|pw|token|key|secret|auth|sig|signature)=)[^&#;\s]*")


def redact(url: str) -> str:
    """The URL without its password, for logs and event files: rtsp://user:***@host/..., and ?pwd=*** for cameras
    that take credentials in the query. FFmpeg splits user info at the last '@', so everything before it goes."""
    m = _URL.match(url)
    if not m:
        return url
    scheme, rest = m.groups()
    at = rest.rfind("@")
    if at != -1:
        userinfo = rest[:at]
        # An '@' in a path (rtsp://h/cam@2, http://h:8080/a@b) is not user info; anything else before the last '@' is.
        if ("/" not in userinfo or ":" in userinfo) and not re.fullmatch(r"[^@:/]+:\d{1,5}/.*", userinfo, re.S):
            user = userinfo.split(":", 1)[0]
            rest = (f"{user}:***" if ":" in userinfo else user) + rest[at:]
    return _SECRET_PARAM.sub(r"\1***", scheme + rest)


def is_live(source: str | int) -> bool:
    return isinstance(source, int) or "://" in source


class FrameSource:
    """Reads one camera or file. Live sources (USB, URLs) are read by a background thread that keeps only the newest
    frame and reconnects with back-off (1 s doubling up to `reconnect_max_s`) after the stream drops or stalls for
    `read_timeout_s`; a stream that drops soon after it opened backs off the same way. A file is read frame by
    frame on demand and ends at its last frame, unless `loop` is set.

    Time of the frame `read` returned (`last_t`, seconds): for a file its position in the video (frame number / FPS,
    as the offline run counts it; a loop continues the count), for a live source when it reached the reader, counted
    from when the source was made (a camera of `run_streams` counts from the start of the run instead, the same for
    every camera). `gap` is set when the frame does not continue the previous one: the first frame after a reconnect,
    of a file's next loop, or after a stall — at least `STALL_S` and `STALL_FACTOR` times the stream's usual interval
    between frames, so a camera that sends a frame every few seconds is not stalled. Rules must not count the missing
    stretch as time an object stayed.

    OpenCV opens FFmpeg sources one at a time per process, so a camera that does not answer holds up the
    (re)connection of the others for `open_timeout_s`: hence a short open timeout and a long back-off."""

    def __init__(self, spec: SourceSpec, *, live: bool | None = None, loop: bool = False,
                 open_timeout_s: float = 5.0, read_timeout_s: float = 10.0, reconnect_max_s: float = 60.0,
                 decode_threads: int = DECODE_THREADS,
                 on_frame: Callable[[np.ndarray], None] | None = None, per_second: float | None = None) -> None:
        self.spec = spec
        self.on_frame = on_frame  # sees every incoming frame on the reader thread (event clips); must be quick
        self.decode_threads = decode_threads
        self.live = is_live(spec.source) if live is None else live
        self.loop = loop
        self.per_second = per_second  # a file: samples a second of video it takes, as the offline run does
        self._step = 1
        self._pass_idx = 0  # frames read in the current pass over the file
        self.open_timeout_s, self.read_timeout_s, self.reconnect_max_s = open_timeout_s, read_timeout_s, reconnect_max_s
        self.status = "starting"  # starting | live | reconnecting | ended
        self.frames_in = 0
        self.dropped = 0  # live frames replaced by a newer one before the model took them
        self.reconnects = 0
        self.last_error = ""
        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._frame_at = 0.0
        self.last_frame_at = 0.0  # monotonic time the frame `read` returned last reached the reader
        self.last_t = 0.0  # time of that frame (see the class docstring)
        self.gap = False  # that frame does not continue the previous one
        self._origin = time.monotonic()  # live: last_t counts from here
        self._frame_gap = False
        self._pending_gap = False  # a reconnect or a file loop: the next frame starts a new stretch
        self._intervals: deque[float] = deque(maxlen=STALL_PACE)  # live: recent intervals between frames
        self._file_idx = 0  # frames of the file read so far, over every loop
        self._seq = 0
        self._taken = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.fps = 0.0

    def start(self) -> "FrameSource":
        if self.live:
            self._thread = threading.Thread(target=self._read_loop, name=f"read-{self.spec.name}", daemon=True)
            self._thread.start()
        return self

    def request_stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def join(self, timeout: float) -> None:
        """Waits for the reader, which releases its own capture. A reader stuck inside an OpenCV open or read is a
        daemon thread and is left behind rather than holding up the exit."""
        if self._thread is not None:
            self._thread.join(timeout=max(0.0, timeout))
        else:
            self._release()
            self.status = "ended"

    def stop(self, timeout: float = 5.0) -> None:
        self.request_stop()
        self.join(timeout)

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        """The next frame to process: for a live source the newest one not taken yet (waits up to `timeout`), for a
        file the next frame. None when nothing came in time or the source ended (see `status`)."""
        if not self.live:
            return self._read_file()
        with self._cond:
            if self._seq == self._taken and not self._stop.is_set():
                self._cond.wait(timeout)
            if self._seq == self._taken or self._frame is None:
                return None
            self._taken = self._seq
            self.last_frame_at = self._frame_at
            self.last_t = self._frame_at - self._origin
            self.gap, self._frame_gap = self._frame_gap, False
            return self._frame

    def _open(self) -> cv2.VideoCapture | None:
        src = self.spec.source
        if isinstance(src, int):
            cap = cv2.VideoCapture(src)
        else:
            params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(self.open_timeout_s * 1000),
                      cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(self.read_timeout_s * 1000)]
            if self.decode_threads > 0:
                params += [cv2.CAP_PROP_N_THREADS, self.decode_threads]
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG, params) if self.live else cv2.VideoCapture(src)
        if not cap.isOpened():
            cap.release()
            self.last_error = f"cannot open {self.spec.shown}"
            return None
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return cap

    def _release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _read_file(self) -> np.ndarray | None:
        if self.status == "ended":
            return None
        while not self._stop.is_set():
            if self._cap is None:
                self._cap = self._open()
                if self._cap is None:
                    self.status = "ended"
                    return None
                self.status = "live"
                self._step = sample_step(self.fps, self.per_second)
                self._pass_idx = 0
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._release()
                if self.loop and self.frames_in and self._pass_idx:
                    self._pending_gap = True
                    continue
                if self.loop and self.frames_in:  # opened again but gave nothing: do not reopen it forever
                    self.last_error = f"{self.spec.shown}: no frames when read again"
                self.status = "ended"
                return None
            self.frames_in += 1
            self._hook(frame)  # event clips see every frame, not only the sampled ones
            take = self._pass_idx % self._step == 0
            self._pass_idx += 1
            self._file_idx += 1
            if take:
                self.last_frame_at = time.monotonic()
                self.last_t = (self._file_idx - 1) / (self.fps or 25.0)
                self.gap, self._pending_gap = self._pending_gap, False
                return frame
        self._release()
        self.status = "ended"
        return None

    def _hook(self, frame: np.ndarray) -> None:
        if self.on_frame is not None:
            try:
                self.on_frame(frame)
            except Exception as exc:  # a clip problem must not stop the camera
                self.last_error = f"clip buffer: {type(exc).__name__}: {exc}"

    def _read_loop(self) -> None:
        backoff = 1.0
        opened_at = 0.0
        try:
            while not self._stop.is_set():
                if self._cap is None:
                    self._cap = self._open()
                    if self._cap is None:
                        self.status = "reconnecting"
                        self._stop.wait(backoff)
                        backoff = min(backoff * 2, self.reconnect_max_s)
                        continue
                    self.status, opened_at = "live", time.monotonic()
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    self._release()
                    self.status = "reconnecting"
                    self.reconnects += 1
                    self.last_error = f"{self.spec.shown}: stream dropped or stalled"
                    self._pending_gap = True
                    if time.monotonic() - opened_at >= 60:  # it ran a while: retry at once, back-off starts over
                        backoff = 1.0
                    self._stop.wait(backoff)
                    backoff = min(backoff * 2, self.reconnect_max_s)
                    continue
                self._publish(frame)
                self._hook(frame)
        finally:
            self._release()
            self.status = "ended"

    def _publish(self, frame: np.ndarray) -> None:
        with self._cond:
            if self._seq != self._taken:
                self.dropped += 1
            now = time.monotonic()
            stalled = False
            if self._frame_at and not self._pending_gap:
                dt = now - self._frame_at
                pace = statistics.median(self._intervals) if self._intervals else None
                stalled = pace is not None and dt >= max(STALL_S, STALL_FACTOR * pace)
                if not stalled:
                    self._intervals.append(dt)
            # Kept until the worker takes a frame: it may skip the one that started the gap (it takes the newest).
            if self._pending_gap or stalled:
                self._frame_gap, self._pending_gap = True, False
            self._frame = frame
            self._frame_at = now
            self._seq += 1
            self.frames_in += 1
            self._cond.notify_all()


class _Monitor:
    """Turns one camera's frames into events. Subclasses keep only bounded state. `last_detections` is what the model
    saw on the last frame (detection packages), for the uncertain-frame feedback."""

    last_detections: list[dict[str, Any]] = []

    def update(self, frame: np.ndarray, n: int, t: float) -> list[dict[str, Any]]:
        raise NotImplementedError

    def gap(self) -> None:
        """The next frame does not continue the last one (reconnect, stall, file loop): drop what spans time."""


class RulesMonitor(_Monitor):
    """Detector -> tracker -> the package's rules (zone entry, dwell, line, count, missing, proximity); the state of
    tracks that left is dropped."""

    def __init__(self, detector: Detector, zone: dict[str, Any] | None, rules: list[dict[str, Any]]) -> None:
        self.detector = detector
        self.tracker = MotionTracker()  # follows fast objects at a few samples per second (event benchmark)
        self.rules = RuleSet(zone_from_dict(zone) if zone else None, rules)
        self.names = {r["id"]: r.get("name") or "" for r in parse_rules(rules, has_zone=zone is not None)}

    def gap(self) -> None:
        """Tracks do not carry over a gap (objects moved meanwhile) and no visit lasts through it: an object seen in
        the zone before a 10-minute outage has not stayed there 10 minutes."""
        self.tracker.restart()
        self.rules.gap()

    def update(self, frame: np.ndarray, n: int, t: float) -> list[dict[str, Any]]:
        found = self.detector.detect(frame)
        self.last_detections = found
        tracked = self.tracker.update(found)
        conf = {d["track_id"]: float(d["conf"]) for d in tracked}
        objs = [Obj(d["track_id"], d["cls"], tuple(float(v) for v in d["box"])) for d in tracked]
        out = []
        for ev in self.rules.step(n, t, objs):
            detail = dict(ev.detail)
            item: dict[str, Any] = {"type": ev.type, "rule_id": ev.rule_id, "cls": ev.object_class}
            if self.names.get(ev.rule_id):
                item["rule_name"] = self.names[ev.rule_id]
            if ev.track_id is not None:
                item["track_id"] = ev.track_id
                if ev.track_id in conf:
                    item["conf"] = round(conf[ev.track_id], 3)
            if ev.anchor is not None:
                item["anchor"] = [round(v, 4) for v in ev.anchor]
            for key in ("box", "other_box"):
                if key in detail:
                    item[key] = [round(float(v), 4) for v in detail.pop(key)]
            if "boxes" in detail:
                item["boxes"] = [[round(float(v), 4) for v in b] for b in detail.pop("boxes")]
            item.update(detail)
            out.append(item)
        self.rules.forget_except(self.tracker.live_ids())
        return out


class _Recent:
    """Times of the last few samples, to date a change that is confirmed a few samples after it started."""

    def __init__(self, size: int) -> None:
        self._items: deque[tuple[int, float]] = deque(maxlen=size)

    def add(self, n: int, t: float) -> None:
        self._items.append((n, t))

    def t_of(self, n: int, default: float) -> float:
        return next((t for i, t in self._items if i == n), default)


class StateMonitor(_Monitor):
    """Classifier -> smoothed state; an event when the state changes (and one for the first state)."""

    def __init__(self, classifier: Classifier, confirm: int) -> None:
        self.classifier = classifier
        self.smoother = StateSmoother(confirm)
        self.recent = _Recent(confirm + 2)

    def update(self, frame: np.ndarray, n: int, t: float) -> list[dict[str, Any]]:
        self.recent.add(n, t)
        pred = self.classifier.predict(frame)
        change = self.smoother.update(pred["cls"], n)
        if change is None:
            return []
        before, cls, at = change
        return [{"type": "state", "from": before, "to": cls, "started_t": round(self.recent.t_of(at, t), 3)}]


class AreaMonitor(_Monitor):
    """Segmenter -> area per class -> appeared / cleared events."""

    def __init__(self, segmenter: Segmenter, classes: list[str], min_area: float, confirm: int) -> None:
        self.segmenter = segmenter
        self.key = "zone_area" if segmenter.polygon else "area"
        self.hysteresis = AreaHysteresis(classes, min_area=min_area, confirm=confirm)
        self.recent = _Recent(confirm + 2)

    def update(self, frame: np.ndarray, n: int, t: float) -> list[dict[str, Any]]:
        self.recent.add(n, t)
        area = self.segmenter.predict(frame)[self.key]
        return [{"type": kind, "cls": c, "area": round(a, 5), "measure": "zone" if self.key == "zone_area" else "frame",
                 "started_t": round(self.recent.t_of(at, t), 3)}
                for c, kind, at, a in self.hysteresis.update(area, n)]


@dataclass
class Package:
    """A loaded package: one model shared by every camera (ONNX Runtime sessions are thread-safe) and a factory of
    per-camera monitors."""

    task: str
    classes: list[str]
    per_second: float | None  # the package's own sampling rate (classification, segmentation); None = every frame
    new_monitor: Callable[[], _Monitor]
    zone: list[list[float]] | None = None  # normalised polygon, drawn on alert pictures
    lines: dict[str, list[list[float]]] | None = None  # rule id -> its line, drawn on that rule's alert pictures
    version: str = ""  # manifest.json "version", sent with uncertain frames
    health: Any = None  # rules.json "health" (checked; HealthConfig.parse), None = the defaults


def load_package(package_dir: str | Path) -> Package:
    root = Path(package_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rules = json.loads((root / "rules.json").read_text(encoding="utf-8"))
    infer = rules.get("inference", {})
    model_path = package_model(root, manifest)
    classes, imgsz = list(manifest["classes"]), int(manifest["imgsz"])
    version = str(manifest.get("version", ""))
    task = rules.get("task") or "detection"
    zone_pts = (rules.get("zone") or {}).get("points") or None
    health = rules.get("health")
    HealthConfig.parse(health)  # fail on a bad health section before any camera starts
    if task == "segmentation":
        seg = Segmenter(model_path, classes, imgsz=imgsz, polygon=(rules.get("zone") or {}).get("points"),
                        min_part=float(infer.get("min_part", SEG_MIN_PART)))
        min_area, confirm = float(infer.get("min_area", 0.01)), int(infer.get("confirm", 3))
        AreaHysteresis(classes, min_area=min_area, confirm=confirm)  # fail on bad thresholds before any camera starts
        return Package(task, classes, float(infer.get("per_second", 2.0)),
                       lambda: AreaMonitor(seg, classes, min_area, confirm), zone_pts, version=version, health=health)
    if task == "classification":
        clf = Classifier(model_path, classes, imgsz=imgsz, region=rules.get("region"),
                         polygon=(rules.get("zone") or {}).get("points"))
        confirm = int(infer.get("confirm", 3))
        return Package(task, classes, float(infer.get("per_second", 10.0)),
                       lambda: StateMonitor(clf, confirm), zone_pts, version=version, health=health)
    rule_list = rules_of(rules)
    if not rule_list:
        raise ValueError("This package has no event rules (photo project): a camera needs a video project's package.")
    zone = rules.get("zone") or None
    parsed = parse_rules(rule_list, has_zone=zone is not None)  # validate before any camera starts
    if zone:
        zone_from_dict(zone)
    det = Detector(model_path, classes, imgsz=imgsz, conf=float(infer.get("conf", 0.25)),
                   iou=float(infer.get("iou", 0.45)), tiling=infer.get("tiling"))
    lines = {r["id"]: r["line"] for r in parsed if r["type"] == "line_cross"}
    rate = float(infer["per_second"]) if infer.get("per_second") else None  # older packages: as fast as it goes
    return Package("detection", classes, rate, lambda: RulesMonitor(det, zone, rule_list), zone_pts,
                   lines or None, version=version, health=health)


def rss_mb() -> float | None:
    """Resident memory of this process in MB (Windows and Linux; None elsewhere)."""
    try:
        if sys.platform == "win32":
            class Counters(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            c = Counters()
            c.cb = ctypes.sizeof(c)
            psapi, kernel32 = ctypes.WinDLL("psapi"), ctypes.WinDLL("kernel32")
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
            if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return round(c.WorkingSetSize / 2**20, 1)
            return None
        if sys.platform.startswith("linux"):
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            return round(pages * os.sysconf("SC_PAGE_SIZE") / 2**20, 1)
    except (OSError, ValueError, AttributeError):
        return None
    return None


class _Camera:
    """One camera's reader and worker, and the numbers of the current stats interval."""

    def __init__(self, spec: SourceSpec, package: Package, *, max_fps: float | None, loop: bool,
                 emit: Callable[[dict[str, Any]], None], started: float, source_options: dict[str, Any],
                 alerter: Alerter | None = None, clips: ClipWriter | None = None,
                 feedback: Feedback | None = None, band: tuple[float, float] = UNSURE_BAND) -> None:
        self.spec = spec
        self.feedback = feedback
        self.package = package
        self.alerter = alerter
        self.recorder = ClipRecorder(spec.name, clips.cfg, clips) if alerter and clips else None
        rates = [r for r in (max_fps, package.per_second) if r]
        self.interval = 1.0 / min(rates) if rates else 0.0
        self.source = FrameSource(spec, loop=loop, on_frame=self.recorder.offer if self.recorder else None,
                                  per_second=min(rates) if rates else None, **source_options)
        self.monitor = package.new_monitor()
        # Rules were measured at the target rate: by default the health check's floor is the share of it that the
        # stats call slow (MIN_RATE_SHARE). Packages without a rate run as fast as they can: no floor.
        target = min(rates) if rates else None
        self.health = CameraHealth(HealthConfig.parse(package.health,
                                                      min_fps=MIN_RATE_SHARE * target if target else None),
                                   live=self.source.live, started=time.monotonic())
        self.health_changes = 0
        self.slow_s = 0.0  # stats intervals spent below MIN_RATE_SHARE of the target rate
        self._reconnects_seen = 0
        self.emit, self.started = emit, started
        self.samples = 0
        self.events = 0
        self.errors = 0
        # Detection packages: frames with any detection, and with one the model was unsure of (the feedback band,
        # 0.25-0.5 by default). Counted on every processed frame, before any sending limit: the drift signal.
        self.detected = 0
        self.unsure = 0
        self.band = band
        self.latencies: deque[float] = deque(maxlen=LATENCY_WINDOW)
        self._window_samples = 0
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._work, name=f"work-{spec.name}", daemon=True)
        self._stop = threading.Event()

    def start(self) -> None:
        self.source.start()
        self._thread.start()

    def request_stop(self) -> None:
        self._stop.set()
        self.source.request_stop()

    def join(self, deadline: float) -> None:
        """The worker first (it may be reading a file), then the reader; both within `deadline` (monotonic)."""
        self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
        self.source.join(deadline - time.monotonic())

    @property
    def ended(self) -> bool:
        """The source ran out, or the worker died: either way this camera will not process another frame."""
        return self._thread.ident is not None and not self._thread.is_alive()

    def _work(self) -> None:
        try:
            self._work_loop()
        except Exception as exc:  # noqa: BLE001 - a dead camera is reported and ends; it must not hang the run
            self.errors += 1
            self.source.last_error = f"camera stopped: {type(exc).__name__}: {exc}"

    def _work_loop(self) -> None:
        next_at = 0.0
        while not self._stop.is_set():
            if self.interval:
                wait = next_at - time.monotonic()
                if wait > 0 and self._stop.wait(wait):
                    break
                # On schedule, not "interval after the last read": decoding a file's skipped frames would add up.
                next_at = max(next_at, time.monotonic()) + self.interval
            frame = self.source.read(timeout=1.0)
            if self.recorder is not None:
                self.recorder.poll()  # finishes clips of a stream that stalled
            if frame is None:
                if self.source.status == "ended":
                    break
                self._check_health(None)
                continue
            frame_at = self.source.last_frame_at
            # Time of the frame, not of its processing: a file's position in the video, a live frame's arrival.
            t = self.source.last_t if not self.source.live else frame_at - self.started
            if self.source.gap and self.samples:
                self.monitor.gap()
                with self._lock:
                    self.health.gap(time.monotonic())
            self._check_health(frame)
            start = time.perf_counter()
            try:
                events = self.monitor.update(frame, self.samples, t)
            except Exception as exc:  # a bad frame or model error must not stop the other cameras
                self.errors += 1
                self.source.last_error = f"model error: {type(exc).__name__}: {exc}"
                self._stop.wait(1.0)
                continue
            ms = (time.perf_counter() - start) * 1000.0
            with self._lock:
                self.latencies.append(ms)
                self.samples += 1
                self._window_samples += 1
            dets = getattr(self.monitor, "last_detections", None) or []
            if dets:
                low, high = self.band
                unsure = any(isinstance(d, dict) and low <= float(d.get("conf", 1.0)) < high for d in dets)
                with self._lock:
                    self.detected += 1
                    self.unsure += unsure
            if self.feedback is not None and dets:
                self.feedback.offer(self.spec.name, frame, dets, time.monotonic())
            issues = sorted(self.health.active)
            for ev in events:
                self.events += 1
                full = {"id": uuid.uuid4().hex[:12], "camera": self.spec.name,
                        "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "t": round(t, 3),
                        "sample": self.samples - 1, **ev}
                if issues:  # found while the camera was unwell: its reports can tell these apart
                    full["health"] = issues
                self.emit(full)
                if self.alerter is not None:
                    try:
                        self._alert(full, frame, frame_at)
                    except Exception as exc:  # alerts must never stop the camera
                        self.source.last_error = f"alert: {type(exc).__name__}: {exc}"

    def _check_health(self, frame: np.ndarray | None) -> None:
        """Feeds the health check; each start or end of an issue becomes an event and, with alerts, a message."""
        now = time.monotonic()
        try:
            with self._lock:
                changes = self.health.tick(now) if frame is None else self.health.frame(frame, now)
        except Exception as exc:  # noqa: BLE001 - the health check must never stop the camera
            self.source.last_error = f"health check: {type(exc).__name__}: {exc}"
            return
        if self.health.last_error:
            self.source.last_error, self.health.last_error = f"health check: {self.health.last_error}", ""
        for change in changes:
            self.health_changes += 1
            # The time base of the camera's rule events: a file's position, a live camera's run time.
            t = self.source.last_t if not self.source.live else now - self.started
            ev = {"id": uuid.uuid4().hex[:12], "camera": self.spec.name,
                  "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                  "t": round(t, 3), "type": "camera_health", **change}
            self.emit(ev)
            if self.alerter is None:
                continue
            try:
                cfg = self.alerter.config
                text = caption(cfg.title, self.spec.name, ev, event_text(ev, cfg.language))
                jpeg = None
                if frame is not None and change["state"] == "started" and change["issue"] in ("frozen", "blind",
                                                                                            "shifted"):
                    jpeg = render_snapshot(frame, zone=self.package.zone, max_width=cfg.snapshot_width)
                self.alerter.submit(Alert("health", self.spec.name, ev, text, jpeg=jpeg, frame_at=now))
            except Exception as exc:  # noqa: BLE001 - alerts must never stop the camera
                self.source.last_error = f"health alert: {type(exc).__name__}: {exc}"

    def health_summary(self) -> dict[str, Any]:
        with self._lock:
            return self.health.summary(time.monotonic())

    def _alert(self, ev: dict[str, Any], frame: np.ndarray, frame_at: float) -> None:
        cfg = self.alerter.config  # type: ignore[union-attr]
        text = caption(cfg.title, self.spec.name, ev, event_text(ev, cfg.language))
        try:
            label = f"{ev.get('cls', '')} {float(ev['conf']):.2f}" if "conf" in ev else str(ev.get("cls", ""))
            others = [ev["other_box"]] if ev.get("other_box") else list(ev.get("boxes") or [])
            jpeg = render_snapshot(frame, zone=self.package.zone, box=ev.get("box"), label=label,
                                   max_width=cfg.snapshot_width, others=others,
                                   line=(self.package.lines or {}).get(str(ev.get("rule_id"))))
        except (cv2.error, ValueError) as exc:
            jpeg = None
            self.source.last_error = f"alert picture: {exc}"
        self.alerter.submit(Alert("event", self.spec.name, ev, text, jpeg=jpeg, frame_at=frame_at))  # type: ignore[union-attr]
        if self.recorder is not None:
            self.recorder.start(ev, text, frame_at)

    def snapshot(self, seconds: float) -> dict[str, Any]:
        """This interval's numbers; resets the interval."""
        with self._lock:
            lat = sorted(self.latencies)
            n = self._window_samples
            self.latencies.clear()
            self._window_samples = 0
        mean = sum(lat) / len(lat) if lat else 0.0
        p95 = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))] if lat else 0.0
        src = self.source
        fps = n / seconds if seconds > 0 else 0.0
        target = 1.0 / self.interval if self.interval else None
        # Rules were measured at the target rate; below it (slow CPU, too many cameras, a camera sending fewer frames)
        # they miss and misfire more. A file is timed by its own frames, so its pace changes nothing; an interval
        # with a reconnect is down time, not slowness.
        reconnected = src.reconnects != self._reconnects_seen
        self._reconnects_seen = src.reconnects
        slow = bool(target and src.live and not reconnected and src.status == "live" and fps < MIN_RATE_SHARE * target)
        if slow:
            self.slow_s += seconds
        with self._lock:
            health = self.health.summary(time.monotonic())
        return {"camera": self.spec.name, "source": self.spec.shown, "status": src.status,
                "fps": round(fps, 2), "target_fps": target, "slow": slow, "slow_s": round(self.slow_s, 1),
                "mean_ms": round(mean, 2), "p95_ms": round(p95, 2),
                "samples": self.samples, "frames_in": src.frames_in, "dropped": src.dropped,
                "reconnects": src.reconnects, "events": self.events, "errors": self.errors,
                "detected": self.detected, "unsure": self.unsure, "health": health, "last_error": src.last_error}


def run_streams(
    package_dir: str | Path,
    specs: list[SourceSpec],
    *,
    duration_s: float | None = None,
    max_fps: float | None = None,
    stats_every_s: float = 60.0,
    loop_files: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_stats: Callable[[dict[str, Any]], None] | None = None,
    stop: threading.Event | None = None,
    source_options: dict[str, Any] | None = None,
    alerts: AlertsConfig | None = None,
    on_alert_result: Callable[[dict[str, Any]], None] | None = None,
    alerts_drain_s: float = 10.0,
    feedback: FeedbackConfig | None = None,
    unsure_band: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Run the package on every camera until `duration_s` passes, `stop` is set, or every source is a file that
    ended. Events go to `on_event` as they happen; every `stats_every_s` the per-camera numbers and the process memory
    go to `on_stats`. With `alerts`, every event is also sent to the configured channels with its frame (and its
    clip, if the config asks for clips); each send or failure goes to `on_alert_result`. On stop, queued alerts and
    clips get `alerts_drain_s` to go out. With `feedback` (detection packages), uncertain frames go to its outbox
    and, if it has a server, to Cognitix for review (feedback.py). Returns the totals."""
    if not specs:
        raise ValueError("at least one camera is required")
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"camera names must be unique: {names}")
    if max_fps is not None and max_fps <= 0:
        raise ValueError("max_fps must be > 0")
    package = load_package(package_dir)
    if feedback is not None and package.task != "detection":
        raise ValueError("uncertain-frame feedback works with detection packages only")
    fb = Feedback(feedback, package.version) if feedback is not None else None
    band = (feedback.low, feedback.high) if feedback is not None else unsure_band or UNSURE_BAND
    stop = stop or threading.Event()
    emit_lock = threading.Lock()

    def emit(ev: dict[str, Any]) -> None:
        if on_event is not None:
            with emit_lock:
                on_event(ev)

    alerter = Alerter(alerts, on_alert_result) if alerts is not None else None
    clips: ClipWriter | None = None
    if alerter is not None and alerts is not None and alerts.clip is not None:
        clip_word = {"ru": "Клип события"}.get(alerts.language, "Clip of the event")

        def clip_written(clip: Any, path: str) -> None:
            alerter.submit(Alert("clip", clip.camera, {**clip.event, "event_ids": clip.event_ids},
                                 f"{clip_word}\n{clip.text}", clip_path=path))

        clips = ClipWriter(alerts.clip, clip_written)
    started = time.monotonic()
    cams = [_Camera(s, package, max_fps=max_fps, loop=loop_files, emit=emit, started=started,
                    source_options=source_options or {}, alerter=alerter, clips=clips, feedback=fb,
                    band=band) for s in specs]

    def alert_stats() -> dict[str, Any]:
        chans = alerter.stats() if alerter else []
        out: dict[str, Any] = {"channels": chans, "lost": sum(int(c.get("lost", 0)) for c in chans)}
        if clips is not None:
            out["clips"] = {"written": clips.written, "failed": clips.failed, "last_error": clips.last_error}
        return out
    if fb is not None:
        fb.start()
    for cam in cams:
        cam.start()
    rss_start = rss_mb()
    rss_peak = rss_start or 0.0
    last = started

    def send_stats(now: float) -> None:
        if on_stats is None:
            return
        st = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "uptime_s": round(now - started, 1), "rss_mb": rss_mb(), "threads": threading.active_count(),
              "cameras": [c.snapshot(now - last) for c in cams]}
        if package.task == "detection":
            st["band"] = list(band)
        if alerter is not None:
            st["alerts"] = alert_stats()
        if fb is not None:
            st["feedback"] = fb.stats()
        on_stats(st)

    try:
        while not stop.is_set():
            now = time.monotonic()
            if duration_s is not None and now - started >= duration_s:
                break
            if all(c.ended for c in cams):
                break
            wait = min(last + stats_every_s, started + duration_s if duration_s is not None else float("inf")) - now
            if stop.wait(max(0.05, min(wait, 0.5))):
                break
            now = time.monotonic()
            if now - last >= stats_every_s:
                rss_peak = max(rss_peak, rss_mb() or 0.0)
                send_stats(now)
                last = now
    finally:
        for cam in cams:  # every camera is told at once, then all get one shared grace period
            cam.request_stop()
        deadline = time.monotonic() + STOP_GRACE_S
        for cam in cams:
            cam.join(deadline)
        try:  # a last stats line, so the frames counted since the previous one are not lost
            send_stats(time.monotonic())
        except Exception:  # noqa: BLE001 - a stats writer failing must not keep alerts and clips from draining
            pass
        drain_until = time.monotonic() + alerts_drain_s
        if clips is not None:  # clips cut short by the stop are written with what they have, then sent
            for cam in cams:
                if cam.recorder is not None:
                    cam.recorder.poll(flush=True)
            clips.close(max(0.0, drain_until - time.monotonic()))
        if alerter is not None:
            alerter.close(max(0.0, drain_until - time.monotonic()))
        if fb is not None:
            fb.close(max(0.5, drain_until - time.monotonic()))
    result = {"task": package.task, "package_version": package.version, "uptime_s": round(time.monotonic() - started, 1), "cpu_name": cpu_name(),
              "device": device_label(),
              "rss_start_mb": rss_start, "rss_peak_mb": rss_peak or None, "rss_end_mb": rss_mb(),
              "cameras": [{"camera": c.spec.name, "source": c.spec.shown, "samples": c.samples, "events": c.events,
                           "frames_in": c.source.frames_in, "dropped": c.source.dropped,
                           "reconnects": c.source.reconnects, "errors": c.errors, "detected": c.detected,
                           "unsure": c.unsure, "health": c.health_summary(),
                           "health_changes": c.health_changes, "last_error": c.source.last_error}
                          for c in cams]}
    if alerter is not None:
        result["alerts"] = alert_stats()
    if fb is not None:
        result["feedback"] = fb.stats()
    return result

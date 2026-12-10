"""Uncertain frames from the edge package back to Cognitix, for review and the next model version.

A camera's frame is "uncertain" when the detector saw an object it is not sure of: a detection whose confidence is
in [low, high) (0.25-0.5 by default; below `low` the package does not report a detection at all). Such frames are
where the model is most often wrong, so they are the ones worth a human look. A few are enough: at most one per
camera every `min_gap_s` seconds and `max_per_hour` per camera.

Frames go to an outbox folder first (a JPEG and a JSON per frame, the JSON written last), so nothing is lost while
the server is unreachable; an uploader thread sends the oldest first and deletes what the server took. The outbox
is capped: when it is full the oldest frames go. With no server the outbox simply fills, and can be sent later.

This module ships inside the edge package (cognitix_runtime/feedback.py): numpy, cv2 and the standard library only.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TOKEN_ENV = "COGNITIX_DEVICE_TOKEN"
API_PREFIX = "/device/v1"
MAX_SIDE = 1920  # frames are sent at most this wide / tall: enough to label, a fraction of a 4K frame's bytes
JPEG_QUALITY = 90
MAX_REJECTED = 200  # frames the server refused, kept in outbox/rejected for a look


@dataclass(frozen=True)
class FeedbackConfig:
    outbox: Path
    server: str | None = None  # http(s)://host:port of the Cognitix device gateway; None = keep frames in the outbox
    token: str | None = None
    low: float = 0.25
    high: float = 0.5
    min_gap_s: float = 30.0
    max_per_hour: int = 60
    max_outbox: int = 500  # frames kept while the server is unreachable

    def __post_init__(self) -> None:
        if not 0.0 <= self.low < self.high <= 1.0:
            raise ValueError("uncertain band must be 0 <= low < high <= 1, e.g. 0.25:0.5")
        if self.min_gap_s < 0 or self.max_per_hour < 1 or self.max_outbox < 1:
            raise ValueError("feedback limits must be positive")
        if self.server is not None:
            url = urllib.parse.urlsplit(self.server)
            if url.scheme not in ("http", "https") or not url.hostname:
                raise ValueError(f"feedback server must be an http:// or https:// address, not '{self.server}'")
            if not self.token:
                raise ValueError(f"the feedback server needs the device token in the {TOKEN_ENV} environment variable")


def parse_band(text: str) -> tuple[float, float]:
    """'0.25:0.5' -> (0.25, 0.5)."""
    try:
        low, high = (float(v) for v in text.split(":"))
    except ValueError:
        raise ValueError(f"uncertain band must look like 0.25:0.5, not '{text}'") from None
    return low, high


class UncertainPicker:
    """Per camera: is this frame worth sending? Keeps only the times of the last hour's picks."""

    def __init__(self, cfg: FeedbackConfig) -> None:
        self.cfg = cfg
        self._picked: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def consider(self, camera: str, detections: list[dict[str, Any]], now: float) -> dict[str, Any] | None:
        """The reason to send the frame (the least sure detection), or None. `now` is a monotonic time."""
        unsure = [d for d in detections if self.cfg.low <= float(d.get("conf", 1.0)) < self.cfg.high]
        if not unsure:
            return None
        with self._lock:
            times = self._picked.setdefault(camera, deque())
            while times and now - times[0] > 3600.0:
                times.popleft()
            if times and now - times[-1] < self.cfg.min_gap_s:
                return None
            if len(times) >= self.cfg.max_per_hour:
                return None
            times.append(now)
        worst = min(unsure, key=lambda d: float(d["conf"]))
        return {"kind": "uncertain", "cls": worst.get("cls"), "conf": round(float(worst["conf"]), 3),
                "band": [self.cfg.low, self.cfg.high], "unsure": len(unsure)}


def encode_frame(frame: np.ndarray) -> bytes:
    h, w = frame.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        frame = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("could not encode the frame as JPEG")
    return buf.tobytes()


class Outbox:
    """<id>.jpg + <id>.json per frame; a frame counts only once its JSON exists. Oldest frames go when full."""

    def __init__(self, folder: Path, max_frames: int) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.max_frames = max_frames
        self.dropped = 0
        self._lock = threading.Lock()
        self._sweep()

    def _sweep(self) -> None:
        """Leftovers of a write that failed or was cut short (full disk, power loss): a JPEG without its JSON, a
        half-written JSON."""
        for p in self.folder.glob("*.json.tmp"):
            p.unlink(missing_ok=True)
        for p in self.folder.glob("*.jpg"):
            if not p.with_suffix(".json").exists():
                p.unlink(missing_ok=True)

    def put(self, frame: np.ndarray, meta: dict[str, Any]) -> str:
        fid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + "-" + uuid.uuid4().hex[:6]
        jpeg = encode_frame(frame)
        jpg, tmp = self.folder / f"{fid}.jpg", self.folder / f"{fid}.json.tmp"
        with self._lock:
            try:
                jpg.write_bytes(jpeg)
                tmp.write_text(json.dumps({"id": fid, **meta}), encoding="utf-8")
                os.replace(tmp, self.folder / f"{fid}.json")
            except OSError:
                jpg.unlink(missing_ok=True)
                tmp.unlink(missing_ok=True)
                raise
            self._trim()
        return fid

    def _trim(self) -> None:
        items = self.pending()
        for meta_path in items[: max(0, len(items) - self.max_frames)]:
            self.remove(meta_path)
            self.dropped += 1

    def pending(self) -> list[Path]:
        return sorted(self.folder.glob("*.json"))

    def remove(self, meta_path: Path) -> None:
        meta_path.unlink(missing_ok=True)
        meta_path.with_suffix(".jpg").unlink(missing_ok=True)

    def reject(self, meta_path: Path, why: str) -> None:
        """A frame the server will never take (bad request): kept aside for a look, not retried."""
        bad = self.folder / "rejected"
        bad.mkdir(exist_ok=True)
        for p in (meta_path, meta_path.with_suffix(".jpg")):
            if p.exists():
                os.replace(p, bad / p.name)
        (bad / (meta_path.stem + ".why.txt")).write_text(why[:500], encoding="utf-8")
        kept = sorted(bad.glob("*.json"))  # the newest MAX_REJECTED are kept for a look
        for old in kept[: max(0, len(kept) - MAX_REJECTED)]:
            for p in (old, old.with_suffix(".jpg"), bad / (old.stem + ".why.txt")):
                p.unlink(missing_ok=True)


def post_json(url: str, token: str, body: dict[str, Any], timeout: float = 30.0) -> tuple[int, dict[str, Any]]:
    """POST JSON with the device token; (HTTP status, JSON reply). Network failures raise OSError."""
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - the user's own server
            return resp.status, _json(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, _json(exc.read())


def _json(raw: bytes) -> dict[str, Any]:
    try:
        out = json.loads(raw.decode("utf-8") or "{}")
        return out if isinstance(out, dict) else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}


class Uploader:
    """Sends the outbox to the device gateway, oldest first, with back-off while the server is down."""

    def __init__(self, cfg: FeedbackConfig, outbox: Outbox) -> None:
        assert cfg.server and cfg.token
        self.cfg, self.outbox = cfg, outbox
        self.url = cfg.server.rstrip("/") + API_PREFIX + "/frames"
        self.sent = 0
        self.rejected = 0
        self.failures = 0
        self.last_error = ""
        self.refused = False  # the server refused the token: nothing more is sent until restart
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="feedback-upload", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def poke(self) -> None:
        self._wake.set()

    def close(self, timeout: float) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._send_pending()
            except Exception as exc:  # noqa: BLE001 - the uploader must outlive any one bad frame or reply
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                print(f"feedback: upload error {self.last_error}", file=sys.stderr, flush=True)
                self._stop.wait(30.0)

    def _send_pending(self) -> None:
        backoff = 0.0
        while not self._stop.is_set():
            if backoff:
                self._stop.wait(backoff)
            else:
                self._wake.wait(5.0)
            self._wake.clear()
            if self._stop.is_set() or self.refused:
                continue
            backoff = 0.0
            for meta_path in self.outbox.pending():
                if self._stop.is_set():
                    break
                outcome = self.send_one(meta_path)
                if outcome == "retry":
                    self.failures += 1
                    backoff = min(300.0, 5.0 * 2 ** min(6, self.failures)) * random.uniform(0.8, 1.2)
                    break
                if outcome == "refused":
                    break
                self.failures = 0

    def send_one(self, meta_path: Path) -> str:
        """'sent' | 'rejected' | 'refused' | 'retry' | 'gone'."""
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            jpeg = meta_path.with_suffix(".jpg").read_bytes()
        except FileNotFoundError:
            return "gone"  # trimmed meanwhile
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self.outbox.reject(meta_path, f"unreadable: {exc}")
            self.rejected += 1
            return "rejected"
        body = {**meta, "image_b64": base64.b64encode(jpeg).decode("ascii")}
        try:
            status, reply = post_json(self.url, self.cfg.token or "", body)
        except (OSError, ValueError, http.client.HTTPException) as exc:  # URLError, timeouts, cut replies
            self.last_error = f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}"
            return "retry"
        if 200 <= status < 300:
            self.outbox.remove(meta_path)
            self.sent += 1
            return "sent"
        why = str(reply.get("detail") or f"HTTP {status}")[:300]
        self.last_error = f"HTTP {status}: {why}"
        if status in (401, 403):
            self.refused = True
            self.last_error = f"HTTP {status}: the server refused the device token ({why}); frames stay in the outbox"
            return "refused"
        if status in (408, 425, 429) or status >= 500:
            return "retry"
        self.outbox.reject(meta_path, self.last_error)
        self.rejected += 1
        return "rejected"

    def stats(self) -> dict[str, Any]:
        return {"sent": self.sent, "rejected": self.rejected, "queued": len(self.outbox.pending()),
                "dropped": self.outbox.dropped, "last_error": self.last_error, "refused": self.refused}


class Feedback:
    """The picker, the outbox and (with a server) the uploader, shared by all cameras of one run."""

    def __init__(self, cfg: FeedbackConfig, package_version: str) -> None:
        self.cfg = cfg
        self.package_version = package_version
        self.picker = UncertainPicker(cfg)
        self.outbox = Outbox(cfg.outbox, cfg.max_outbox)
        self.uploader = Uploader(cfg, self.outbox) if cfg.server else None
        self.saved = 0
        self.errors = 0
        self.last_error = ""

    def start(self) -> None:
        if self.uploader is not None:
            self.uploader.start()

    def offer(self, camera: str, frame: np.ndarray, detections: list[dict[str, Any]], now: float) -> bool:
        """Called by a camera worker after the model ran on `frame`; True if the frame was kept."""
        reason = self.picker.consider(camera, detections, now)
        if reason is None:
            return False
        h, w = frame.shape[:2]
        meta = {"camera": camera, "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "package_version": self.package_version, "reason": reason, "width": w, "height": h,
                "detections": [{"cls": d["cls"], "conf": round(float(d["conf"]), 4),
                                "box": [round(float(v), 5) for v in d["box"]]} for d in detections[:100]]}
        try:
            self.outbox.put(frame, meta)
        except (OSError, ValueError, cv2.error) as exc:  # a full disk must not stop the camera
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False
        self.saved += 1
        if self.uploader is not None:
            self.uploader.poke()
        return True

    def close(self, timeout: float) -> None:
        if self.uploader is not None:
            self.uploader.close(timeout)

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {"saved": self.saved, "errors": self.errors, "last_error": self.last_error,
                               "queued": len(self.outbox.pending()), "dropped": self.outbox.dropped}
        if self.uploader is not None:
            out.update(self.uploader.stats())
            out["last_error"] = self.uploader.last_error or self.last_error
        return out

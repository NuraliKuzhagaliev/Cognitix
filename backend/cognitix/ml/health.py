"""Camera health for the edge package: is this camera still giving pictures the rules can use?

Five issues, each confirmed only after it lasted a while, and each reported once when it starts and once when it ends:

- ``no_frames``: a live camera sent no frame for ``no_frames_s`` (disconnected, reconnecting, or silent).
- ``frozen``: frames keep coming but the picture does not change at all for ``frozen_s``. A real camera always has
  some sensor noise and compression change; a hung camera or encoder repeats the same picture.
- ``blind``: the picture lost most of its detail: the lens is covered, the camera looks at a wall, is out of focus,
  or it is too dark to see.
- ``shifted``: the background moved against the view the run started with: the camera was turned, knocked or
  zoomed, and its zone and lines no longer sit where they were drawn.
- ``slow``: a live camera is processed below the minimum rate the rules were measured at (``min_fps``) for ``slow_s``.

The view checks compare the background, not the frame: the median of the last ``background_looks`` looks (one per
``every_s``), in which people and vehicles passing through drop out. Points of the background are matched with the
reference view (ORB features); a camera that moved shows up as the matched points all moving the same way (a shift,
turn or zoom), people and vehicles as matches that do not fit (RANSAC); the move is how far that motion carries points
spread over the frame. The reference is taken after ``warmup_s`` and renewed every
``reference_every_s`` while the view is the same, so daylight changes do not wear the matching out; it is never
renewed while the view looks moved, so a camera that was turned stays "shifted" until it is turned back or the run
restarts (after re-aiming a camera on purpose, restart the package and redraw its zone). When too few points match
(night, rain, a crowd), the view check says nothing either way.

This module ships inside the edge package (cognitix_runtime/health.py), so it may import only numpy, cv2 and the
standard library. Times are seconds on any clock that does not jump (the camera uses time.monotonic).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, fields, replace
from typing import Any

import cv2
import numpy as np

ISSUES = ("no_frames", "frozen", "blind", "shifted", "slow")
VIEW_WIDTH = 320  # the background is compared on a grey copy this wide
NOISE_WIDTH = 240  # the frozen check keeps every pixel's noise: a copy this wide, sampled without averaging
ORB_FEATURES = 500
MATCH_RATIO = 0.8  # Lowe's ratio test for a background point's match
RANSAC_PX = 3.0
SHIFT_END = 0.6  # "shifted" ends once the move is below this share of shift_share  # a match that moves this many pixels (of VIEW_WIDTH) off the common motion does not fit it


@dataclass(frozen=True)
class HealthConfig:
    every_s: float = 1.0  # picture checks at most this often
    no_frames_s: float = 30.0
    frozen_s: float = 60.0
    frozen_diff: float = 0.5  # mean grey change (0-255) below which a look is "the same picture"
    background_looks: int = 9  # the background is the median of this many recent looks
    warmup_s: float = 15.0  # the reference view is taken this long after the start (a full background)
    reference_every_s: float = 600.0  # the reference follows a view that stayed the same (daylight)
    view_s: float = 30.0  # blind / shifted must hold this long
    blind_std: float = 6.0  # grey spread below this: nothing to see
    blind_detail: float = 0.4  # detail below this share of the reference's: covered, defocused or dark
    shift_share: float = 0.015  # the background moved by this share of the frame width or more: shifted
    min_matches: int = 15  # fewer fitting background points: the view check says nothing for that look
    slow_s: float = 60.0
    rate_window_s: float = 10.0  # the processing rate is counted over this window
    min_fps: float | None = None  # None: no rate check

    @staticmethod
    def parse(data: Any, *, min_fps: float | None = None) -> "HealthConfig":
        """From a package's rules.json "health" (all keys optional); `min_fps` is the default rate floor."""
        cfg = HealthConfig(min_fps=min_fps)
        if data is None:
            return cfg
        if not isinstance(data, dict):
            raise ValueError("health: must be an object")
        known = {f.name for f in fields(HealthConfig)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"health: unknown setting(s) {sorted(unknown)}")
        out: dict[str, Any] = {}
        for key, value in data.items():
            if key == "min_fps" and value is None:
                out[key] = None
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"health.{key}: must be a number")
            if value <= 0 or value > 86400:
                raise ValueError(f"health.{key}: out of range (0, 86400]")
            out[key] = float(value)
        for key in ("background_looks", "min_matches"):
            if key in out:
                if out[key] != int(out[key]) or not 1 <= out[key] <= 100:
                    raise ValueError(f"health.{key}: a whole number 1-100")
                out[key] = int(out[key])
        if out.get("slow_s", cfg.slow_s) < out.get("no_frames_s", cfg.no_frames_s):
            raise ValueError("health: slow_s must be at least no_frames_s (an outage is \"no frames\", not slowness)")
        if out.get("blind_detail", cfg.blind_detail) >= 1 or out.get("shift_share", cfg.shift_share) >= 1:
            raise ValueError("health: blind_detail and shift_share must be below 1")
        return replace(cfg, **out)


@dataclass
class Look:
    """What the picture checks need of one frame."""

    noise: np.ndarray  # grey, sampled without averaging (float32): the frozen check
    small: np.ndarray  # grey copy VIEW_WIDTH wide (uint8): the view checks, through the background


@dataclass
class View:
    """What the background shows: its points and how much detail it has."""

    points: np.ndarray  # (n, 2) float32, pixels of the VIEW_WIDTH copy
    descriptors: np.ndarray | None
    detail: float  # mean edge strength
    std: float  # grey spread
    width: int
    height: int


_orb: Any = None


def look(frame: np.ndarray) -> Look:
    """A frame (BGR or grey) -> its Look."""
    h, w = frame.shape[:2]
    step = max(1, w // NOISE_WIDTH)
    sub = frame[::step, ::step]
    noise = (cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else np.ascontiguousarray(sub)).astype(np.float32)
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    vh = max(16, round(VIEW_WIDTH * h / max(1, w)))
    return Look(noise=noise, small=cv2.resize(grey, (VIEW_WIDTH, vh), interpolation=cv2.INTER_AREA))


def background(smalls: list[np.ndarray]) -> np.ndarray:
    """The median of recent looks: objects that move through the picture drop out."""
    return smalls[-1] if len(smalls) == 1 else np.median(np.stack(smalls), axis=0).astype(np.uint8)


def view(bg: np.ndarray) -> View:
    """The points and detail of a background picture."""
    global _orb
    if _orb is None:
        _orb = cv2.ORB_create(nfeatures=ORB_FEATURES, fastThreshold=10)
    kp, des = _orb.detectAndCompute(bg, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    blurred = cv2.GaussianBlur(bg, (3, 3), 0).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3))
    return View(points=pts, descriptors=des, detail=float(mag.mean()), std=float(blurred.std()),
                width=bg.shape[1], height=bg.shape[0])


def picture_change(a: Look, b: Look) -> float:
    """Mean grey change between two looks of one camera (0 = the very same picture)."""
    if a.noise.shape != b.noise.shape:
        return 255.0
    return float(np.abs(a.noise - b.noise).mean())


def view_shift(ref: View, cur: View, min_matches: int) -> float | None:
    """How far the picture moved from the reference, as a share of the frame width: the background points that fit
    one common motion (shift, turn, zoom) give that motion, and this is how far it carries a 3 x 3 grid spread over
    the frame, on average (where the zone and lines are). None: too few points fit to tell."""
    if ref.descriptors is None or cur.descriptors is None or len(ref.points) < min_matches or len(cur.points) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(ref.descriptors, cur.descriptors, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < MATCH_RATIO * p[1].distance]
    if len(good) < min_matches:
        return None
    a = ref.points[[m.queryIdx for m in good]]
    b = cur.points[[m.trainIdx for m in good]]
    model, fit = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX)
    if model is None or fit is None or int(fit.sum()) < min_matches:
        return None
    w, h = ref.width, ref.height
    grid = np.float32([[x * w, y * h] for x in (1 / 6, 0.5, 5 / 6) for y in (1 / 6, 0.5, 5 / 6)])
    moved = grid @ model[:, :2].T + model[:, 2]
    return float(np.linalg.norm(moved - grid, axis=1).mean() / max(1, w))


class CameraHealth:
    """One camera's health. `frame` for every processed frame, `tick` about once a second (also when no frame
    comes), `gap` after a reconnect. Each returns the changes: [{"issue", "state": "started"|"ended", "seconds", ...}]
    where "seconds" is how long the issue had lasted. Bounded state; not thread-safe (one worker per camera)."""

    def __init__(self, config: HealthConfig, *, live: bool, started: float) -> None:
        self.cfg = config
        self.live = live
        self.started = started
        self.active: dict[str, float] = {}  # issue -> since when
        self.total_s: dict[str, float] = {i: 0.0 for i in ISSUES}  # ended issues' durations
        self.last_frame: float | None = None
        self.last_shift: float | None = None  # the latest look's background move (share of the width)
        self.fps: float | None = None  # processing rate over the last full window (live, with min_fps)
        self._last_look_at: float | None = None
        self._anchor: Look | None = None  # frozen: the picture the frames have equalled since _anchor_at
        self._anchor_at = 0.0
        self._smalls: deque[np.ndarray] = deque(maxlen=config.background_looks)
        self._ref: View | None = None
        self._ref_at = 0.0
        self._blind_since: float | None = None
        self._shifts: deque[tuple[float, float | None]] = deque()  # (time, move or None) of looks within view_s
        self._times: deque[float] = deque()  # processed frames within the rate window
        self._rate_from = started  # the rate window is full once it lies after this
        self._slow_since: float | None = None
        self._rate_on = live and bool(config.min_fps)
        self.last_error = ""  # the last frame the picture checks could not read

    # -- public
    def frame(self, frame: np.ndarray, now: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        self.last_frame = now
        if self._rate_on:
            self._times.append(now)
        out += self._end("no_frames", now)
        if self._last_look_at is None or now - self._last_look_at >= self.cfg.every_s:
            self._last_look_at = now
            try:
                out += self._picture(look(frame), now)
            except (cv2.error, ValueError) as exc:  # an odd frame must not lose the changes found so far
                self.last_error = f"{type(exc).__name__}: {exc}"
        return out + self._rate(now)

    def tick(self, now: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if self.live:
            last = self.last_frame if self.last_frame is not None else self.started
            if now - last >= self.cfg.no_frames_s:
                out += self._start("no_frames", last, now)
        return out + self._rate(now)

    def gap(self, now: float) -> None:
        """The next frame does not continue the last one: the frozen comparison and the rate window start over."""
        self._anchor = None
        self._times.clear()
        self._rate_from = now
        self._slow_since = None

    def summary(self, now: float) -> dict[str, Any]:
        """Active issues with how long they have lasted, and every issue's total time (ended + ongoing)."""
        active = {i: round(now - s, 1) for i, s in self.active.items()}
        total = {i: round(self.total_s[i] + active.get(i, 0.0), 1) for i in ISSUES}
        return {"issues": sorted(self.active), "active_s": active, "issue_s": total}

    # -- changes
    def _start(self, issue: str, since: float, now: float, **detail: Any) -> list[dict[str, Any]]:
        if issue in self.active:
            return []
        self.active[issue] = since
        return [{"issue": issue, "state": "started", "seconds": round(now - since, 1), **detail}]

    def _end(self, issue: str, now: float, **detail: Any) -> list[dict[str, Any]]:
        since = self.active.pop(issue, None)
        if since is None:
            return []
        self.total_s[issue] += now - since
        return [{"issue": issue, "state": "ended", "seconds": round(now - since, 1), **detail}]

    # -- picture
    def _picture(self, lk: Look, now: float) -> list[dict[str, Any]]:
        cfg = self.cfg
        out: list[dict[str, Any]] = []
        if self._anchor is None or picture_change(lk, self._anchor) >= cfg.frozen_diff:
            out += self._end("frozen", now)
            self._anchor, self._anchor_at = lk, now
        elif now - self._anchor_at >= cfg.frozen_s:
            out += self._start("frozen", self._anchor_at, now)
        if self._smalls and self._smalls[-1].shape != lk.small.shape:
            self._smalls.clear()  # the camera's resolution changed: a new background
            self._ref = None
        self._smalls.append(lk.small)
        if len(self._smalls) < self._smalls.maxlen and self._ref is None:
            return out  # no full background yet
        v = view(background(list(self._smalls)))
        if self._ref is None:
            if now - self.started >= cfg.warmup_s and v.std >= cfg.blind_std:
                self._ref, self._ref_at = v, now
            return out + self._blind(v.std < cfg.blind_std, now)
        blind = v.std < cfg.blind_std or v.detail < cfg.blind_detail * self._ref.detail
        out += self._blind(blind, now)
        move = None if blind else view_shift(self._ref, v, cfg.min_matches)
        self.last_shift = None if move is None else round(move, 4)
        out += self._shifted(move, now)
        if (move is not None and move < cfg.shift_share / 3 and "shifted" not in self.active
                and now - self._ref_at >= cfg.reference_every_s):
            self._ref, self._ref_at = v, now  # the same view in today's light
        return out

    def _blind(self, seen: bool, now: float) -> list[dict[str, Any]]:
        if not seen:
            self._blind_since = None
            return self._end("blind", now)
        if self._blind_since is None:
            self._blind_since = now
        if now - self._blind_since >= self.cfg.view_s:
            return self._start("blind", self._blind_since, now)
        return []

    def _shifted(self, move: float | None, now: float) -> list[dict[str, Any]]:
        """Decided on the looks of the last view_s: at least half must be readable, and their median move counts."""
        cfg = self.cfg
        self._shifts.append((now, move))
        while self._shifts and self._shifts[0][0] < now - cfg.view_s:
            self._shifts.popleft()
        if now - self._shifts[0][0] < cfg.view_s * 0.9:
            return []  # not a full window yet
        readable = [m for _, m in self._shifts if m is not None]
        if len(readable) * 2 < len(self._shifts):
            return []  # too little to tell: keep what was decided
        median = float(np.median(readable))
        if "shifted" in self.active and median >= SHIFT_END * cfg.shift_share:
            return []  # still moved: it ends only well below the start threshold (no flapping at the edge)
        if median >= cfg.shift_share:
            since = next(t for t, m in self._shifts if m is not None and m >= cfg.shift_share)
            return self._start("shifted", since, now, move=round(median, 4))
        return self._end("shifted", now, move=round(median, 4))

    # -- rate
    def _rate(self, now: float) -> list[dict[str, Any]]:
        cfg = self.cfg
        if not self._rate_on:
            return []
        window = cfg.rate_window_s
        while self._times and self._times[0] <= now - window:
            self._times.popleft()
        if now - self._rate_from < window or "no_frames" in self.active:
            self._slow_since = None  # not a full window, or the camera is down (that is no_frames, not slow)
            self.fps = None
            return self._end("slow", now)
        self.fps = round(len(self._times) / window, 2)
        if self.fps >= cfg.min_fps:
            self._slow_since = None
            return self._end("slow", now, fps=self.fps, min_fps=cfg.min_fps)
        if self._slow_since is None:
            self._slow_since = now  # the first full window below the floor
        if now - self._slow_since >= cfg.slow_s:
            return self._start("slow", self._slow_since, now, fps=self.fps, min_fps=cfg.min_fps)
        return []

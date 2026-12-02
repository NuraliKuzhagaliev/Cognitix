"""Synthetic DEMO video (rendered, not real footage). The UI labels projects that use it as demo data.

Scene: warehouse floor seen from a fixed camera, a hatched pedestrian zone, forklift A drives in, waits
inside, backs out and drives in again (2 expected entries); forklift B stays parked next to the zone
the whole time (0 expected entries).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, SECONDS = 1280, 720, 25, 20
ZONE = [(0.46, 0.58), (0.74, 0.58), (0.78, 0.96), (0.44, 0.96)]


def _background() -> np.ndarray:
    img = np.full((H, W, 3), (88, 92, 96), np.uint8)
    img[: int(H * 0.45)] = (60, 58, 54)  # back wall
    for x in range(0, W, 160):  # racks on the wall
        cv2.rectangle(img, (x + 10, 40), (x + 140, int(H * 0.43)), (40, 70, 120), 3)
        for y in range(90, int(H * 0.43), 70):
            cv2.line(img, (x + 10, y), (x + 140, y), (40, 70, 120), 3)
            cv2.rectangle(img, (x + 25, y - 40), (x + 70, y - 4), (60, 120, 170), -1)
    cv2.line(img, (0, int(H * 0.45)), (W, int(H * 0.45)), (30, 30, 30), 2)
    pts = np.array([(int(x * W), int(y * H)) for x, y in ZONE], np.int32)
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], (60, 170, 200))
    img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    stripes = img.copy()
    for k in range(-H, W, 40):
        cv2.line(stripes, (k, H), (k + H, 0), (20, 200, 240), 10)
    img[mask > 0] = cv2.addWeighted(stripes, 0.5, img, 0.5, 0)[mask > 0]
    cv2.polylines(img, [pts], True, (20, 210, 250), 6)
    cv2.putText(img, "PEDESTRIANS", (int(0.52 * W), int(0.78 * H)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (240, 240, 240), 3)
    return img


def _forklift(img: np.ndarray, cx: float, bottom: float, scale: float, facing: int) -> list[float]:
    """Side view: counterweight body, cab with overhead guard, mast, forks, two wheels. Returns its box (0..1)."""
    s = scale
    x0, yb = int(cx * W), int(bottom * H)
    body_w, body_h = int(170 * s), int(80 * s)
    left = x0 - body_w // 2
    top = yb - int(38 * s) - body_h
    cv2.rectangle(img, (left, top), (left + body_w, top + body_h), (0, 150, 245), -1)  # orange body
    cv2.rectangle(img, (left, top), (left + body_w, top + body_h), (0, 80, 140), 2)
    cab_l = left + int(30 * s) if facing > 0 else left + int(60 * s)
    cab_top = top - int(95 * s)
    for dx in (0, int(80 * s)):
        cv2.line(img, (cab_l + dx, top), (cab_l + dx, cab_top), (30, 30, 30), max(2, int(6 * s)))
    cv2.line(img, (cab_l - int(5 * s), cab_top), (cab_l + int(85 * s), cab_top), (30, 30, 30), max(2, int(8 * s)))
    cv2.circle(img, (cab_l + int(40 * s), top - int(25 * s)), int(14 * s), (70, 60, 60), -1)  # driver
    mast_x = left + body_w + int(6 * s) if facing > 0 else left - int(6 * s)
    cv2.line(img, (mast_x, yb - int(8 * s)), (mast_x, top - int(130 * s)), (40, 40, 40), max(3, int(10 * s)))
    fork_end = mast_x + facing * int(110 * s)
    cv2.line(img, (mast_x, yb - int(12 * s)), (fork_end, yb - int(12 * s)), (50, 50, 50), max(2, int(7 * s)))
    for wx in (left + int(35 * s), left + body_w - int(35 * s)):
        cv2.circle(img, (wx, yb - int(24 * s)), int(24 * s), (20, 20, 20), -1)
        cv2.circle(img, (wx, yb - int(24 * s)), int(10 * s), (120, 120, 120), -1)
    xs = (left, left + body_w, mast_x, fork_end)
    return [min(xs) / W, (top - int(130 * s)) / H, max(xs) / W, yb / H]


def _forklift_a(t: float) -> float:
    """x position of the moving forklift over time (bottom at 0.86)."""
    keys = [(0, 0.08), (5, 0.58), (9, 0.58), (12, 0.25), (14, 0.25), (17.5, 0.62), (20, 0.62)]
    for (t0, x0), (t1, x1) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            return x0 + (x1 - x0) * (t - t0) / (t1 - t0)
    return keys[-1][1]


def render(path: Path) -> Path:
    """Writes the mp4 and a ground-truth sidecar (<name>.gt.json, used only by tests)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    truth: list[dict] = []
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    bg = _background()
    rng = np.random.default_rng(7)
    prev_x = _forklift_a(0)
    for i in range(FPS * SECONDS):
        t = i / FPS
        frame = bg.copy()
        box_b = _forklift(frame, 0.885, 0.70, 0.75, -1)  # parked forklift B next to the zone
        x = _forklift_a(t)
        facing = 1 if x >= prev_x else -1
        box_a = _forklift(frame, x, 0.86, 1.0, 1 if abs(x - prev_x) < 1e-6 else facing)
        truth.append({"frame": i, "t": t, "boxes": {"A": box_a, "B": box_b}})
        prev_x = x
        noise = rng.normal(0, 4, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()
    path.with_suffix(".gt.json").write_text(json.dumps(truth), encoding="utf-8")
    return path


def ensure_demo_video(path: Path) -> Path:
    return path if path.exists() else render(path)

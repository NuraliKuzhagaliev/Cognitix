"""Video probing, browser-playable preview, diverse keyframe selection and frame access."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# Weight of temporal distance vs. visual distance in keyframe selection: keeps frames spread over the clip.
TIME_WEIGHT = 2.0


class VideoError(ValueError):
    """The file is not a readable video (corrupted, empty, unsupported codec)."""

    code = "corrupt_video"


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "duration_s": self.duration_s,
        }


def probe(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError("Cannot open the video: the file is corrupted or the codec is not supported.")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise VideoError("The video has no readable frames.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or fps > 240:
            fps = 25.0
        if count <= 0:
            count = _count_frames(path)
        h, w = frame.shape[:2]
        return VideoInfo(width=w, height=h, fps=float(fps), frame_count=count, duration_s=count / fps)
    finally:
        cap.release()


def _count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def make_preview(src: Path, dst: Path) -> bool:
    """Transcode to H.264 MP4 so the browser can play event clips. Returns False if ffmpeg is missing."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-protocol_whitelist", "file", "-i", str(src),
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-vf", "scale='min(1280,iw)':-2", str(dst),
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=600)
    return result.returncode == 0 and dst.exists()


def _signature(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-6)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32).flatten() / 255.0
    return np.concatenate([hist * 2.0, gray])


def select_keyframes(path: Path, info: VideoInfo, count: int, sample_fps: float = 2.0) -> list[int]:
    """Greedy farthest-point selection over sampled frames: diverse frames, spread over time."""
    step = max(1, int(round(info.fps / sample_fps)))
    cap = cv2.VideoCapture(str(path))
    candidates: list[tuple[int, np.ndarray]] = []
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                candidates.append((idx, _signature(frame)))
        idx += 1
    cap.release()
    if not candidates:
        raise VideoError("Could not extract frames from the video.")
    count = min(count, len(candidates))
    feats = np.stack([c[1] for c in candidates])
    times = np.array([c[0] for c in candidates], dtype=np.float32) / max(1, idx)
    chosen = [0]
    dist = np.full(len(candidates), np.inf)
    while len(chosen) < count:
        last = chosen[-1]
        d = np.linalg.norm(feats - feats[last], axis=1) + TIME_WEIGHT * np.abs(times - times[last])
        dist = np.minimum(dist, d)
        dist[chosen] = -1
        chosen.append(int(np.argmax(dist)))
    return sorted(candidates[i][0] for i in chosen)


def read_frame(path: Path, frame_no: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise VideoError(f"Frame {frame_no} cannot be read.")
        return frame
    finally:
        cap.release()


def save_jpeg(frame: np.ndarray, dst: Path, quality: int = 90) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise VideoError("Could not save the frame.")
    data = buf.tobytes()
    dst.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def jpeg_for_model(path: Path, max_side: int = 1024) -> bytes:
    """Downscaled JPEG sent to Claude: keeps image tokens (and cost) predictable."""
    img = cv2.imread(str(path))
    if img is None:
        raise VideoError(f"Frame {path.name} cannot be read.")
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise VideoError("JPEG encode failed")
    return buf.tobytes()


def model_image_size(width: int, height: int, max_side: int = 1024) -> tuple[int, int]:
    scale = min(1.0, max_side / max(width, height))
    return int(width * scale), int(height * scale)

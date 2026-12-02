"""Build object tracks for a video.

Before a detector is trained, tracks come from the *verified annotations*: each confirmed box on a keyframe
seeds an OpenCV MIL tracker that follows the object to the next keyframe, where it is re-anchored to the
user's box (matched by IoU). Tracks are cached in the DB, so a new zone or rule is re-checked without
re-running tracking or retraining anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2

Box = tuple[float, float, float, float]


@dataclass
class _Active:
    track_id: str
    cls: str
    tracker: cv2.Tracker
    box: Box
    points: list[dict] = field(default_factory=list)


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _to_px(box: Box, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return int(x1 * w), int(y1 * h), max(2, int((x2 - x1) * w)), max(2, int((y2 - y1) * h))


def _from_px(r: tuple, w: int, h: int) -> Box:
    x, y, bw, bh = r
    return (max(0.0, x / w), max(0.0, y / h), min(1.0, (x + bw) / w), min(1.0, (y + bh) / h))


def _new_tracker(frame, box: Box, w: int, h: int) -> cv2.Tracker:
    tr = cv2.TrackerMIL_create()
    tr.init(frame, _to_px(box, w, h))
    return tr


def build_tracks(
    video_path: Path,
    fps: float,
    keyframes: dict[int, list[dict]],
    *,
    sample_fps: float = 6.0,
    work_width: int = 640,
    progress: Callable[[int, int], None] | None = None,
    cut_frames: set[int] | None = None,
) -> list[dict]:
    """keyframes: frame_no -> [{"cls": str, "box": [x1,y1,x2,y2] normalised}] for *verified* frames only."""
    step = max(1, int(round(fps / sample_fps)))
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    active: list[_Active] = []
    finished: list[_Active] = []
    next_id = 1
    frame_no = -1
    while True:
        ok = cap.grab()
        if not ok:
            break
        frame_no += 1
        if cut_frames and frame_no in cut_frames:  # glued clips: never carry a track across a cut
            finished.extend(active)
            active = []
        is_key = frame_no in keyframes
        if frame_no % step and not is_key:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        h0, w0 = frame.shape[:2]
        scale = work_width / w0 if w0 > work_width else 1.0
        if scale != 1.0:
            frame = cv2.resize(frame, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
        t = frame_no / fps

        if is_key:
            active, finished, next_id = _reanchor(frame, w, h, frame_no, t, keyframes[frame_no], active, finished, next_id)
        else:
            still: list[_Active] = []
            for a in active:
                ok_t, rect = a.tracker.update(frame)
                if ok_t:
                    a.box = _from_px(rect, w, h)
                    a.points.append({"frame": frame_no, "t": t, "box": list(a.box)})
                    still.append(a)
                else:
                    finished.append(a)
            active = still
        if progress and total:
            progress(frame_no, total)
    cap.release()
    finished.extend(active)
    return [
        {"id": a.track_id, "cls": a.cls, "points": a.points}
        for a in finished
        if len(a.points) >= 2
    ]


def _reanchor(frame, w, h, frame_no, t, annotations, active, finished, next_id):
    """At a verified keyframe the user's boxes are ground truth: match, re-seed, start or end tracks."""
    used: set[int] = set()
    kept: list[_Active] = []
    for ann in annotations:
        box = tuple(ann["box"])
        best, best_iou = None, 0.3
        for i, a in enumerate(active):
            if i in used or a.cls != ann["cls"]:
                continue
            score = iou(a.box, box)
            if score > best_iou:
                best, best_iou = i, score
        if best is not None:
            used.add(best)
            a = active[best]
        else:
            a = _Active(track_id=f"t{next_id}", cls=ann["cls"], tracker=None, box=box)  # type: ignore[arg-type]
            next_id += 1
        a.tracker = _new_tracker(frame, box, w, h)
        a.box = box
        a.points.append({"frame": frame_no, "t": t, "box": list(box), "verified": True})
        kept.append(a)
    for i, a in enumerate(active):
        if i not in used:
            finished.append(a)
    return kept, finished, next_id

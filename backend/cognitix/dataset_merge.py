"""Merging detection datasets that label different classes, without teaching the model that an unlabelled object is
background.

Every source says, for every class of the shared taxonomy, one of three label states:
- labeled: every instance on its images is boxed (by a person, or by the generator for synthetic data);
- absent: the class cannot appear on its images (no robots in a 2020 photo of a building site), so "no box" is right;
- unknown: instances may be on the images without a box (LOCO boxes forklifts but not the people next to them).

An unknown class is resolved per image with a teacher detector whose thresholds were calibrated on images where that
class is labeled: a box the teacher is sure of becomes a pseudo label (its provenance says so), a box it is unsure of
is painted grey, except where it lies on a labeled object (a driver on a forklift: the part outside the forklift's box
is painted, the forklift stays intact), and below the lower threshold nothing is done. Grey is the letterbox fill of
YOLO training, so painted areas train as plain background rather than as "person". The share of real objects below
the lower threshold stays background: calibration measures it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

STATES = ("labeled", "absent", "unknown")
GREY = 114  # the letterbox grey of YOLO training: painted areas look like padding, not like a scene
Box = tuple[float, float, float, float]  # normalised x1, y1, x2, y2


@dataclass(frozen=True)
class Source:
    name: str
    mapping: dict[str, str]  # the source's own class name -> taxonomy class
    states: dict[str, str]  # taxonomy class -> labeled | absent | unknown


@dataclass(frozen=True)
class Taxonomy:
    classes: list[str]
    sources: dict[str, Source]
    teacher_prompts: dict[str, list[str]] = field(default_factory=dict)
    overrides: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)  # source -> class -> low/high

    def index(self, cls: str) -> int:
        return self.classes.index(cls)

    def unknown(self, source: str) -> list[str]:
        return [c for c in self.classes if self.sources[source].states[c] == "unknown"]

    def thresholds(self, source: str, calibrated: dict[str, "Thresholds"]) -> dict[str, "Thresholds"]:
        """The calibrated thresholds of a source's unknown classes, with its overrides applied."""
        out = {}
        for c in self.unknown(source):
            o = self.overrides.get(source, {}).get(c, {})
            low, high = o.get("low", calibrated[c].low), o.get("high", calibrated[c].high)
            if low > high:
                raise ValueError(f"{source}/{c}: override gives low {low} above high {high} (calibrated "
                                 f"{calibrated[c].low}-{calibrated[c].high})")
            out[c] = Thresholds(low, high)
        return out


def load_taxonomy(path: Path) -> Taxonomy:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_taxonomy(raw)


def parse_taxonomy(raw: dict[str, Any]) -> Taxonomy:
    """Checked: every source gives every class exactly one state, maps only to taxonomy classes, and labels every
    class it maps to; every unknown class has teacher prompts."""
    classes = list(raw["classes"])
    if len(set(classes)) != len(classes) or not classes:
        raise ValueError("taxonomy classes must be a non-empty list without repeats")
    sources = {}
    for name, s in raw["sources"].items():
        states = {}
        for state in STATES:
            for c in s.get(state, []):
                if c not in classes:
                    raise ValueError(f"{name}: '{c}' is not a taxonomy class")
                if c in states:
                    raise ValueError(f"{name}: '{c}' has two states ({states[c]}, {state})")
                states[c] = state
        missing = [c for c in classes if c not in states]
        if missing:
            raise ValueError(f"{name}: no state for {missing}")
        mapping = dict(s.get("map", {}))
        for src_cls, c in mapping.items():
            if c not in classes:
                raise ValueError(f"{name}: '{src_cls}' maps to '{c}', not a taxonomy class")
            if states[c] != "labeled":
                raise ValueError(f"{name}: '{src_cls}' maps to '{c}', which is {states[c]} in this source")
        sources[name] = Source(name, mapping, states)
    prompts = {c: list(p) for c, p in raw.get("teacher", {}).get("prompts", {}).items()}
    overrides = raw.get("teacher", {}).get("overrides", {})
    for src, per_cls in overrides.items():
        if src not in sources:
            raise ValueError(f"teacher override for unknown source '{src}'")
        for c, o in per_cls.items():
            if sources[src].states.get(c) != "unknown":
                raise ValueError(f"teacher override for {src}/{c}: the class is not unknown there")
            if not set(o) <= {"low", "high", "why"} or not o.get("why"):
                raise ValueError(f"teacher override for {src}/{c}: give low and/or high and a why")
            if "low" in o and "high" in o and not 0 < o["low"] <= o["high"] <= 1:
                raise ValueError(f"teacher override for {src}/{c}: need 0 < low <= high <= 1")
    for s in sources.values():
        for c, state in s.states.items():
            if state == "unknown" and not prompts.get(c):
                raise ValueError(f"{s.name}: '{c}' is unknown but the teacher has no prompt for it")
    return Taxonomy(classes, sources, prompts, {s: {c: {k: v for k, v in o.items() if k != "why"}
                                                     for c, o in per.items()} for s, per in overrides.items()})


# --------------------------------------------------------------------------------------------------------------------
# Resolving unknown classes on one image
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Label:
    cls: str
    box: Box
    provenance: str  # "source" (the dataset's own label) or "pseudo:<teacher>"


@dataclass(frozen=True)
class Thresholds:
    low: float  # below: nothing is done (the object, if real, stays background; calibration says how often)
    high: float  # at or above: a pseudo label

    def __post_init__(self) -> None:
        if not 0.0 < self.low <= self.high <= 1.0:
            raise ValueError(f"need 0 < low <= high <= 1, got {self.low}, {self.high}")


@dataclass
class Resolved:
    labels: list[Label]
    grey: list[Box]  # unsure boxes, painted grey outside the labeled objects
    partial: list[Box] = field(default_factory=list)  # those of them that lie partly on a labeled object


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def overlap_of(a: Box, b: Box) -> float:
    """Share of b covered by a."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (b[2] - b[0]) * (b[3] - b[1])
    return ix * iy / area if area > 0 else 0.0


SAME_OBJECT_IOU = 0.5


def resolve(labels: list[Label], teacher: list[tuple[str, float, Box]], unknown: list[str],
            thresholds: dict[str, Thresholds], teacher_name: str) -> Resolved:
    """The labels of one image after its unknown classes are resolved. `teacher`: (class, confidence, box) for the
    unknown classes only; detections of other classes are ignored, so the source's own labels are never changed."""
    out = list(labels)
    grey: list[Box] = []
    partial: list[Box] = []
    for cls, conf, box in sorted(teacher, key=lambda d: -d[1]):
        if cls not in unknown:
            continue
        th = thresholds[cls]
        if conf < th.low:
            continue
        if any(lab.cls == cls and iou(lab.box, box) >= SAME_OBJECT_IOU for lab in out):
            continue  # a box on an object already labeled (or pseudo-labeled by a surer detection)
        if conf >= th.high:
            out.append(Label(cls, box, f"pseudo:{teacher_name}"))
        else:
            grey.append(box)
            if any(overlap_of(lab.box, box) > 0 for lab in out):
                partial.append(box)
    return Resolved(out, grey, partial)


def _px(box: Box, w: int, h: int) -> tuple[int, int, int, int]:
    """Pixel rows and columns of a box, rounded outward."""
    x1, y1, x2, y2 = box
    return max(0, int(y1 * h)), min(h, int(np.ceil(y2 * h))), max(0, int(x1 * w)), min(w, int(np.ceil(x2 * w)))


def paint(img: np.ndarray, boxes: list[Box], protect: list[Box] | None = None) -> np.ndarray:
    """A copy with the boxes filled with the training grey; pixels inside a `protect` box (labeled objects) keep
    their colour."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), bool)
    for b in boxes:
        r0, r1, c0, c1 = _px(b, w, h)
        mask[r0:r1, c0:c1] = True
    for b in protect or []:
        x1, y1, x2, y2 = b  # rounded inward: an object's own pixels are never painted, its border may be
        mask[min(h, int(np.ceil(y1 * h))):max(0, int(y2 * h)), min(w, int(np.ceil(x1 * w))):max(0, int(x2 * w))] = False
    out = img.copy()
    out[mask] = GREY
    return out


def yolo_lines(labels: list[Label], tax: Taxonomy) -> list[str]:
    lines = []
    for lab in labels:
        x1, y1, x2, y2 = lab.box
        if x2 > x1 and y2 > y1:
            lines.append(f"{tax.index(lab.cls)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    return lines


# --------------------------------------------------------------------------------------------------------------------
# Calibrating the teacher on images where the class is labeled
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Calibration:
    thresholds: Thresholds
    precision_at_high: float | None  # share of teacher boxes at or above high that are real objects (None: no box)
    recall_at_low: float  # share of real objects with a teacher box at or above low
    objects: int
    boxes: int
    precision_reached: bool = True  # False: no grid value reached the precision; high is the top of the grid


def matched(dets: list[tuple[float, Box]], gt: list[Box], min_conf: float) -> tuple[int, int]:
    """(teacher boxes >= min_conf that match a real object, real objects matched), greedy by confidence."""
    used: set[int] = set()
    hits = 0
    for conf, box in sorted(dets, key=lambda d: -d[0]):
        if conf < min_conf:
            break
        best, k = 0.0, -1
        for j, g in enumerate(gt):
            if j not in used:
                v = iou(box, g)
                if v > best:
                    best, k = v, j
        if best >= SAME_OBJECT_IOU:
            used.add(k)
            hits += 1
    return hits, len(used)


def calibrate(images: list[tuple[list[tuple[float, Box]], list[Box]]], *, precision: float = 0.95,
              recall: float = 0.95, grid: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(1, 20))
              ) -> Calibration:
    """Thresholds for one class from images where it is labeled: (teacher boxes as (confidence, box), real boxes).
    high: the lowest grid value whose boxes reach the precision; low: the highest grid value whose boxes still find
    the recall share of real objects (if none does, the lowest value, and the reported recall says how far off)."""
    n_obj = sum(len(gt) for _, gt in images)
    if n_obj == 0:
        raise ValueError("no labeled objects to calibrate on")

    def stats(t: float) -> tuple[float, float, int]:
        hits = found = boxes = 0
        for dets, gt in images:
            h, f = matched(dets, gt, t)
            hits += h
            found += f
            boxes += sum(1 for c, _ in dets if c >= t)
        return (hits / boxes if boxes else 1.0), found / n_obj, boxes

    table = {t: stats(t) for t in grid}
    reached = [t for t in grid if table[t][0] >= precision and table[t][2] > 0]
    high = reached[0] if reached else grid[-1]
    low = max((t for t in grid if table[t][1] >= recall), default=grid[0])
    low = min(low, high)
    prec = round(table[high][0], 3) if table[high][2] > 0 else None
    return Calibration(Thresholds(low, high), prec, round(table[low][1], 3), n_obj, table[low][2], bool(reached))

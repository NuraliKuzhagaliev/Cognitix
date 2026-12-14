"""The warehouse detector's training set (plan stage G): NVIDIA synthetic warehouses + LOCO + Construction-PPE in one
taxonomy (benchmarks/taxonomy.json), with no unlabeled person or pallet truck taught as background.

    python scripts/build_warehouse_data.py calibrate     # teacher thresholds on images where the class is labeled
    python scripts/build_warehouse_data.py build         # images, labels, manifest-<source>.jsonl, report.json
    python scripts/build_warehouse_data.py build --only loco   # rebuild one source, keep the others

Splits: NVIDIA by building (benchmarks/splits.json: training buildings -> train, validation building B -> val; the
closed-test building and re-renders never enter), LOCO by its authors' split (subsets 1 and 4 val, 2, 3, 5 train:
annotation files rgb/loco-subN-v1-{train,val}.json of github.com/tum-fml/loco, in data/external/loco/annotations),
Construction-PPE by its own train/val. Unknown classes of a source are resolved by the teacher (YOLOE-26L, text prompts) with thresholds
calibrated on labeled images: sure boxes become pseudo labels, unsure ones are painted grey (dataset_merge.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_events as E  # noqa: E402
from cognitix import dataset_merge as D  # noqa: E402

TAXONOMY = ROOT / "benchmarks" / "taxonomy.json"
OUT = ROOT / "data" / "bench" / "warehouse_v2"
PPE = ROOT / "data" / "external" / "construction-ppe" / "construction-ppe"
LOCO = ROOT / "data" / "external" / "loco"
WEIGHTS = ROOT / "data" / "weights"
EVERY = 150  # NVIDIA: one frame in 150 (5 s at 30 fps)
NVIDIA_SIZE = (1280, 720)
MIN_PX = (4, 8)  # boxes smaller than this (w, h in source pixels) are dropped, as in bench_events
PPE_CLASSES = ["helmet", "gloves", "vest", "boots", "goggles", "Person", "no_helmet", "no_goggle", "no_gloves",
               "no_boots", "forklift", "no_vest"]


# --------------------------------------------------------------------------------------------------------------------
# Sources: each yields (stem, split, place, image, labels)
# --------------------------------------------------------------------------------------------------------------------


Item = tuple[str, str, str, np.ndarray, list[D.Label]]


def _ok(box: D.Box, w: int, h: int) -> bool:
    return (box[2] - box[0]) * w >= MIN_PX[0] and (box[3] - box[1]) * h >= MIN_PX[1]


def seek_frames(video: Path, every: int) -> Iterator[tuple[int, np.ndarray]]:
    """Every n-th frame by seeking (exact on these H.264 files: same pixels as reading in order, checked on frames
    0-8850 of a camera), so a sparse sample does not decode the whole video."""
    cap = cv2.VideoCapture(str(video))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for f in range(0, n, every):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if ok:
                yield f, img
    finally:
        cap.release()


def nvidia_scenes() -> dict[str, str]:
    """scene -> train | val, from benchmarks/splits.json; test, excluded and re-rendered scenes are left out."""
    out = {}
    for split_dir in ("train", "val"):
        for sc in sorted((E.PAISS / split_dir).iterdir()):
            scene = f"{split_dir}/{sc.name}"
            split = E.scene_split(scene)
            if split in ("train", "val"):
                out[scene] = split
    return out


def nvidia_items(tax: D.Taxonomy, every: int, report: Counter) -> Iterator[Item]:
    mapping = tax.sources["nvidia-2026"].mapping
    for scene, split in nvidia_scenes().items():
        if E.scene_split(scene) not in ("train", "val"):  # checked again: the test building must never get in
            raise SystemExit(f"{scene} is not a training or validation building")
        with open(E.PAISS / scene / "ground_truth.json", encoding="utf-8") as fh:
            gt = json.load(fh)
        for video in sorted((E.PAISS / scene / "videos").glob("Camera_*.mp4")):
            cam = video.stem
            for f, img in seek_frames(video, every):
                h, w = img.shape[:2]
                labels = []
                for o in gt.get(str(f), []):
                    bb = (o.get("2d bounding box visible") or {}).get(cam)
                    if not bb:
                        continue
                    kind = o.get("object type", "")
                    if kind not in mapping:
                        report[f"nvidia unmapped type {kind}"] += 1
                        continue
                    box = (max(0.0, bb[0] / w), max(0.0, bb[1] / h), min(1.0, bb[2] / w), min(1.0, bb[3] / h))
                    if box[2] > box[0] and box[3] > box[1] and _ok(box, w, h):
                        labels.append(D.Label(mapping[kind], box, "source"))
                small = cv2.resize(img, NVIDIA_SIZE, interpolation=cv2.INTER_AREA)
                yield f"nv_{scene.split('/')[-1]}_{cam}_{f:05d}", split, f"nvidia/{scene}", small, labels
        del gt


def ppe_items(tax: D.Taxonomy) -> Iterator[Item]:
    mapping = tax.sources["construction-ppe"].mapping
    for split in ("train", "val"):
        for img_path in sorted((PPE / "images" / split).glob("*")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            labels = []
            lab = PPE / "labels" / split / f"{img_path.stem}.txt"
            for line in (lab.read_text().splitlines() if lab.is_file() else []):
                parts = line.split()
                if len(parts) != 5:
                    continue
                name = PPE_CLASSES[int(parts[0])]
                if name not in mapping:
                    continue
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                box = (max(0.0, cx - bw / 2), max(0.0, cy - bh / 2), min(1.0, cx + bw / 2), min(1.0, cy + bh / 2))
                if _ok(box, w, h):
                    labels.append(D.Label(mapping[name], box, "source"))
            yield f"ppe_{img_path.stem}", split, "construction-ppe", img, labels


def loco_annotations() -> list[tuple[str, str, dict[str, Any]]]:
    """(subset, train | val, COCO dict) per subset file of LOCO, split as its authors named the files."""
    files = sorted((LOCO / "annotations").glob("loco-sub*-v1-*.json"))
    if len(files) != 5:
        raise SystemExit(f"expected the 5 LOCO subset annotation files in {LOCO / 'annotations'}, found {len(files)}")
    out = []
    for p in files:
        subset, split = p.stem.split("-")[1], p.stem.rsplit("-", 1)[-1]
        if split not in ("train", "val"):
            raise SystemExit(f"{p.name}: no train/val in the name")
        out.append((subset, split, json.loads(p.read_text(encoding="utf-8"))))
    return out


def loco_items(tax: D.Taxonomy) -> Iterator[Item]:
    mapping = tax.sources["loco"].mapping
    for subset, split, coco in loco_annotations():
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        anns: dict[int, list[dict[str, Any]]] = {}
        for a in coco["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            path = LOCO / im["path"].lstrip("/")
            if not path.is_file():
                raise FileNotFoundError(f"LOCO image missing: {path}")
            img = cv2.imread(str(path))
            if img is None:
                continue
            h, w = img.shape[:2]
            labels = []
            for a in anns.get(im["id"], []):
                name = cats[a["category_id"]]
                if name not in mapping:
                    continue
                x, y, bw, bh = a["bbox"]
                box = (max(0.0, x / w), max(0.0, y / h), min(1.0, (x + bw) / w), min(1.0, (y + bh) / h))
                if _ok(box, w, h):
                    labels.append(D.Label(mapping[name], box, "source"))
            yield f"loco_{subset}_{path.stem}", split, f"loco/{subset}", img, labels


# --------------------------------------------------------------------------------------------------------------------
# Teacher
# --------------------------------------------------------------------------------------------------------------------


class Teacher:
    """YOLOE with text prompts, run on the GPU when there is one. detect() -> (class, confidence, box) per object;
    synonyms of one class keep only the surest box per object."""

    def __init__(self, tax: D.Taxonomy, model: str, classes: list[str]) -> None:
        from ultralytics import YOLOE

        self.name = Path(model).stem
        self.words = [(c, w) for c in classes for w in tax.teacher_prompts[c]]
        self.model = YOLOE(str(WEIGHTS / model))
        self.model.set_classes([w for _, w in self.words])

    def detect(self, img: np.ndarray, min_conf: float = 0.05) -> list[tuple[str, float, D.Box]]:
        r = self.model.predict(img, conf=min_conf, verbose=False)[0]
        dets = [(self.words[int(k)][0], float(c), tuple(float(v) for v in b))
                for b, c, k in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
        out: list[tuple[str, float, D.Box]] = []
        for d in sorted(dets, key=lambda x: -x[1]):
            if not any(o[0] == d[0] and D.iou(o[2], d[2]) >= D.SAME_OBJECT_IOU for o in out):
                out.append(d)  # type: ignore[arg-type]
        return out


# --------------------------------------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------------------------------------


def _real_ppe(item: Item) -> bool:
    """Construction-PPE mixes photos (source-*) with generated images (ultralytics-ppe-*: large posed people); the
    teacher is calibrated on the photos only."""
    return item[0].startswith("ppe_source-")


def _rows(teacher: Teacher, items: Iterator[Item], cls: str, limit: int) -> list[tuple[list[tuple[float, D.Box]],
                                                                                       list[D.Box], list[D.Box]]]:
    """(teacher boxes, labeled boxes of cls, labeled boxes of other classes) for up to `limit` images."""
    rows = []
    for k, (_, _, _, img, labels) in enumerate(items):
        if k >= limit:
            break
        rows.append(([(c, b) for _, c, b in teacher.detect(img)], [lab.box for lab in labels if lab.cls == cls],
                     [lab.box for lab in labels if lab.cls != cls]))
    return rows


def _check(rows: list[tuple[list[tuple[float, D.Box]], list[D.Box], list[D.Box]]], th: D.Thresholds
           ) -> dict[str, Any]:
    """How the thresholds behave on other labeled images: boxes at or above high that are the class, that are another
    labeled class (e.g. a humanoid robot taken for a person), or nothing labeled; objects found at or above low."""
    right = other = nothing = found = 0
    for dets, gt, rest in rows:
        hits, _ = D.matched(dets, gt, th.high)
        right += hits
        sure = [b for c, b in dets if c >= th.high]
        unmatched = len(sure) - hits
        on_other = sum(1 for b in sure if any(D.iou(b, r) >= D.SAME_OBJECT_IOU for r in rest))
        other += min(on_other, unmatched)
        nothing += unmatched - min(on_other, unmatched)
        found += D.matched(dets, gt, th.low)[1]
    n_obj = sum(len(g) for _, g, _ in rows)
    boxes = right + other + nothing
    return {"images": len(rows), "objects": n_obj, "sure_boxes": boxes,
            "sure_on_class": round(right / boxes, 3) if boxes else None,
            "sure_on_other_labeled_class": round(other / boxes, 3) if boxes else None,
            "sure_on_nothing_labeled": round(nothing / boxes, 3) if boxes else None,
            "recall_at_low": round(found / n_obj, 3) if n_obj else None}


def cmd_calibrate(tax: D.Taxonomy, limit: int) -> dict[str, Any]:
    """Thresholds per unknown class on held-out labeled images: people on Construction-PPE's photos (train and val:
    the teacher never saw them). Checks, reported only: the generated PPE images, and the NVIDIA validation building
    (synthetic; humanoid robots there are labeled as robots, so a teacher "person" on one is counted apart)."""
    model = json.loads(TAXONOMY.read_text(encoding="utf-8"))["teacher"]["model"]
    plan = {"person": ("construction-ppe photos", lambda: (it for it in ppe_items(tax) if _real_ppe(it)))}
    checks = {"person": [("construction-ppe generated", lambda: (it for it in ppe_items(tax) if not _real_ppe(it))),
                         ("nvidia-2026 building B", lambda: (it for it in nvidia_items(tax, EVERY * 4, Counter())
                                                              if it[1] == "val"))]}
    need = sorted({c for s in tax.sources for c in tax.unknown(s)})
    out: dict[str, Any] = {"teacher": model, "classes": {}}
    for cls in need:
        if cls not in plan:
            raise SystemExit(f"no labeled images to calibrate the teacher for '{cls}' on")
        teacher = Teacher(tax, model, [cls])
        name, items = plan[cls]
        rows = _rows(teacher, items(), cls, limit)
        cal = D.calibrate([(d, g) for d, g, _ in rows])
        entry = {"calibrated_on": name, "images": len(rows), "low": cal.thresholds.low, "high": cal.thresholds.high,
                 "precision_at_high": cal.precision_at_high, "precision_reached": cal.precision_reached,
                 "recall_at_low": cal.recall_at_low, "objects": cal.objects,
                 "checks": {n: _check(_rows(teacher, it(), cls, limit), cal.thresholds) for n, it in checks.get(cls, [])}}
        out["classes"][cls] = entry
        print(json.dumps({cls: entry}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "teacher.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


PREFIX = {"construction-ppe": "ppe_", "loco": "loco_", "nvidia-2026": "nv_"}


def cmd_build(tax: D.Taxonomy, every: int, only: list[str] | None = None) -> dict[str, Any]:
    """Builds every source, or only the named ones (their old images, labels and manifest are replaced; the other
    sources stay as they are). One manifest and one count file per source; report.json sums them."""
    cal = json.loads((OUT / "teacher.json").read_text(encoding="utf-8"))
    calibrated = {c: D.Thresholds(v["low"], v["high"]) for c, v in cal["classes"].items()}
    sources = only or list(PREFIX)
    need = sorted({c for s in sources for c in tax.unknown(s)})
    missing = [c for c in need if c not in calibrated]
    if missing:
        raise SystemExit(f"no calibrated thresholds for {missing}: run calibrate first")
    teacher = Teacher(tax, cal["teacher"], need) if need else None
    for sub in ("images", "labels"):
        for split in ("train", "val"):
            d = OUT / sub / split
            d.mkdir(parents=True, exist_ok=True)
            for old in d.iterdir():
                if any(old.name.startswith(PREFIX[src]) for src in sources):
                    old.unlink()
    started = time.perf_counter()
    makers = {"construction-ppe": lambda r: ppe_items(tax), "loco": lambda r: loco_items(tax),
              "nvidia-2026": lambda r: nvidia_items(tax, every, r)}
    for source in sources:
        report: Counter = Counter()
        unknown = tax.unknown(source)
        th = tax.thresholds(source, calibrated)
        with open(OUT / f"manifest-{source}.jsonl", "w", encoding="utf-8") as man:
            for k, (stem, split, place, img, labels) in enumerate(makers[source](report)):
                res = D.Resolved(labels, [])
                if unknown and teacher is not None:
                    res = D.resolve(labels, teacher.detect(img, min(t.low for t in th.values())), unknown, th,
                                    teacher.name)
                    img = D.paint(img, res.grey, protect=[lab.box for lab in res.labels])
                cv2.imwrite(str(OUT / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(D.yolo_lines(res.labels, tax)))
                man.write(json.dumps({
                    "stem": stem, "source": source, "place": place, "split": split,
                    "states": tax.sources[source].states,
                    "thresholds": {c: [t.low, t.high] for c, t in th.items()},
                    "labels": [{"cls": lab.cls, "box": [round(v, 5) for v in lab.box], "provenance": lab.provenance}
                               for lab in res.labels],
                    "grey": [[round(v, 5) for v in b] for b in res.grey],
                    "grey_partial": [[round(v, 5) for v in b] for b in res.partial]}) + "\n")
                report[f"{split} images"] += 1
                for lab in res.labels:
                    report[f"{split} {lab.cls} {lab.provenance.split(':')[0]}"] += 1
                report[f"{split} grey boxes"] += len(res.grey)
                report[f"{split} grey boxes partly on a labeled object"] += len(res.partial)
                report[f"{split} grey area x1000"] += round(1000 * sum((b[2] - b[0]) * (b[3] - b[1]) for b in res.grey))
                if k % 500 == 0:
                    print(f"{source}: {k} images, {time.perf_counter() - started:.0f} s", flush=True)
        (OUT / f"counts-{source}.json").write_text(json.dumps({"every": every if source == "nvidia-2026" else None,
                                                               "thresholds": {c: [t.low, t.high] for c, t in th.items()},
                                                               "counts": dict(sorted(report.items()))}, indent=1),
                                                   encoding="utf-8")
    E._write_yaml(OUT, tax.classes)
    rep = {"taxonomy": tax.classes, "teacher": cal,
           "sources": {src: json.loads((OUT / f"counts-{src}.json").read_text(encoding="utf-8"))
                       for src in PREFIX if (OUT / f"counts-{src}.json").is_file()}}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["calibrate", "build"])
    ap.add_argument("--every", type=int, default=EVERY)
    ap.add_argument("--limit", type=int, default=400, help="calibrate: images per class at most")
    ap.add_argument("--only", nargs="+", choices=list(PREFIX), help="build: these sources only")
    a = ap.parse_args()
    tax = D.load_taxonomy(TAXONOMY)
    if a.cmd == "calibrate":
        cmd_calibrate(tax, a.limit)
    else:
        cmd_build(tax, a.every, a.only)


if __name__ == "__main__":
    main()

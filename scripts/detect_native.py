"""Cache boxes on a benchmark set with a detector that is not a YOLO-format ONNX model (stage V, detector comparison).

`bench_events.py detect` runs the package's ONNX runtime, which reads YOLO-format output only. Candidates with other
heads (YOLOE with text prompts, RF-DETR, D-FINE) run here in their own framework instead and write the same cache:
one JSON line per sampled frame with [class, confidence, x1, y1, x2, y2] (normalised), and a meta.json whose key also
records the runtime and prompts, so `boxes`, `evaluate` and `causes` read them like any other cache.

DETR-style heads (RF-DETR, D-FINE, DEIMv2) have no NMS of their own and can put two queries on one object. Their boxes
get the package's ONNX path's class-wise NMS at DETECT_IOU and are clipped to the frame (`postprocess`). One difference:
here boxes are clipped before NMS, the ONNX path clips after it, so two boxes crossing the frame edge that only overlap
once clipped are merged here and kept there. `--refine-from` applies that to a cache written before it existed:
the result is the cache a fresh run would write, with the same key.

    python scripts/detect_native.py --set warehouse-val --runtime yoloe --model data/weights/yoloe-26l-seg.pt \\
        --out data/bench/dets/warehouse-val-yoloe26l-zs-cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
import bench_events as E  # noqa: E402

Det = tuple[str, float, tuple[float, float, float, float]]

# Text prompts for the zero-shot YOLOE run: the five classes of benchmarks/taxonomy.json, so a robot can be named a
# robot rather than a person. Several prompts of one class keep the surest box per object.
PROMPTS = {"person": ["person"], "forklift": ["forklift"], "pallet_truck": ["pallet jack", "hand pallet truck"],
           "humanoid_robot": ["humanoid robot"], "mobile_robot": ["mobile robot", "autonomous mobile robot"]}
SAME_OBJECT_IOU = 0.5
DETR_RUNTIMES = ("rfdetr", "dfine", "deimv2-onnx")
# What the DETR runners add to the cache key: their boxes went through `postprocess`.
POSTPROCESS = {"nms_iou": E.DETECT_IOU, "clipped": True}


class Runner(Protocol):
    classes: list[str]
    extra: dict[str, Any]

    def __call__(self, img: np.ndarray) -> list[Det]: ...


def merge_synonyms(dets: list[Det]) -> list[Det]:
    """Boxes of one class that overlap by IoU >= 0.5 (two prompts on one object): the surest one stays."""
    out: list[Det] = []
    for d in sorted(dets, key=lambda x: -x[1]):
        if not any(o[0] == d[0] and E.B.iou(o[2], d[2]) >= SAME_OBJECT_IOU for o in out):
            out.append(d)
    return out


def postprocess(dets: list[Det], iou: float = E.DETECT_IOU) -> list[Det]:
    """Clip boxes to the frame, then class-wise NMS (OpenCV's NMSBoxes as in the package's ONNX path, which clips after
    NMS instead; one class never suppresses another). IoU does not change when the axes are scaled, so normalised boxes give the same
    result as pixels."""
    import cv2

    clipped = []
    for c, p, b in dets:
        x1, y1, x2, y2 = (min(1.0, max(0.0, float(v))) for v in b)
        if x2 > x1 and y2 > y1:
            clipped.append((c, float(p), (x1, y1, x2, y2)))
    out: list[Det] = []
    for cls in dict.fromkeys(c for c, _, _ in clipped):
        mine = [d for d in clipped if d[0] == cls]
        rects = [[b[0] * 1000, b[1] * 1000, (b[2] - b[0]) * 1000, (b[3] - b[1]) * 1000] for _, _, b in mine]
        keep = np.asarray(cv2.dnn.NMSBoxes(rects, [p for _, p, _ in mine], 0.0, iou), np.int64).reshape(-1)
        out += [mine[i] for i in sorted(keep.tolist())]
    return out


class UltralyticsRunner:
    """A YOLO or YOLOE checkpoint through Ultralytics' own predictor, fp16 on the GPU. With `prompts`, a YOLOE model's
    vocabulary is set to them (zero-shot); without, the checkpoint's own class names are used."""

    def __init__(self, model: Path, imgsz: int, device: str, prompts: dict[str, list[str]] | None) -> None:
        from ultralytics import YOLO, YOLOE

        self.imgsz, self.device = imgsz, device
        if prompts:
            self.model = YOLOE(str(model))
            self.words = [(c, w) for c, ws in prompts.items() for w in ws]
            self.model.set_classes([w for _, w in self.words])
            self.classes = list(prompts)
        else:
            self.model = YOLO(str(model))
            names = self.model.names
            self.words = [(names[k], names[k]) for k in sorted(names)]
            self.classes = [names[k] for k in sorted(names)]
        self.extra = {"runtime": "ultralytics", "prompts": prompts}  # zero-shot or not: the prompts say

    def __call__(self, img: np.ndarray) -> list[Det]:
        r = self.model.predict(img, imgsz=self.imgsz, conf=E.DETECT_CONF, iou=E.DETECT_IOU, half=self.device != "cpu",
                               device=0 if self.device != "cpu" else "cpu", verbose=False)[0]
        dets = [(self.words[int(k)][0], float(c), tuple(float(v) for v in b))
                for b, c, k in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
        return merge_synonyms(dets)  # type: ignore[arg-type]


class RFDETRRunner:
    """A fine-tuned RF-DETR checkpoint through the rfdetr package (its own venv: torch + rfdetr), at the resolution it
    was trained at. RF-DETR has no NMS: one query per object."""

    def __init__(self, model: Path, imgsz: int, device: str) -> None:
        from rfdetr import RFDETR

        self.model = RFDETR.from_checkpoint(str(model), trust_checkpoint=True)  # our own training output
        self.classes = list(self.model.class_names)
        self.imgsz = imgsz
        self.extra = {"runtime": "rfdetr", "prompts": None, **POSTPROCESS}
        if device == "cpu":
            raise SystemExit("rfdetr runs on the GPU here")

    def __call__(self, img: np.ndarray) -> list[Det]:
        h, w = img.shape[:2]
        r = self.model.predict(img[:, :, ::-1].copy(), threshold=E.DETECT_CONF, include_source_image=False)
        return postprocess([(self.classes[int(k)], float(c), (x1 / w, y1 / h, x2 / w, y2 / h))
                            for (x1, y1, x2, y2), c, k in zip(r.xyxy.tolist(), r.confidence.tolist(),
                                                              r.class_id.tolist())])


class DFineRunner:
    """A fine-tuned D-FINE model saved by scripts/train_dfine.py (a from_pretrained folder with its processor), fp16
    on the GPU. Its processor resizes to the size it was trained at; like RF-DETR it has no NMS."""

    def __init__(self, model: Path, imgsz: int, device: str) -> None:
        import torch
        from transformers import AutoImageProcessor, DFineForObjectDetection

        if device == "cpu":
            raise SystemExit("D-FINE runs on the GPU here")
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(str(model))
        self.model = DFineForObjectDetection.from_pretrained(str(model)).to("cuda").half().eval()
        labels = self.model.config.id2label
        self.classes = [labels[k] for k in sorted(labels)]
        self.extra = {"runtime": "dfine", "prompts": None, **POSTPROCESS}

    def __call__(self, img: np.ndarray) -> list[Det]:
        h, w = img.shape[:2]
        enc = self.processor(images=np.ascontiguousarray(img[:, :, ::-1]), return_tensors="pt")
        with self.torch.inference_mode():
            out = self.model(pixel_values=enc["pixel_values"].to("cuda").half())
        r = self.processor.post_process_object_detection(out, threshold=E.DETECT_CONF, target_sizes=[(h, w)])[0]
        return postprocess([(self.classes[int(k)], float(c), (x1 / w, y1 / h, x2 / w, y2 / h))
                            for (x1, y1, x2, y2), c, k in zip(r["boxes"].float().tolist(),
                                                              r["scores"].float().tolist(), r["labels"].tolist())])


class DEIMv2OnnxRunner:
    """DEIMv2 exported to ONNX by its own tools/deployment/export_onnx.py (on Modal: its code never runs here); only
    onnxruntime runs the graph. Preprocessing is the training config's validation transform: a plain resize to
    imgsz x imgsz, scale to 0-1, ImageNet mean/std. The graph's post-processor returns xyxy boxes scaled by
    orig_target_sizes; it gets the network's own size, so the boxes are normalised by imgsz here. Labels are our class
    indices (no COCO remapping); the class names come from <model>.classes.json."""

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, model: Path, imgsz: int, device: str) -> None:
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        if device == "cuda" and hasattr(ort, "preload_dlls"):  # CUDA / cuDNN from the nvidia-* wheels, as the app does
            ort.preload_dlls()
        self.session = ort.InferenceSession(str(model), providers=providers)
        if self.session.get_providers()[0] != providers[0]:
            raise SystemExit(f"ONNX Runtime fell back to {self.session.get_providers()[0]}")
        self.classes = json.loads(model.with_suffix(".classes.json").read_text(encoding="utf-8"))
        self.imgsz = imgsz
        self.extra = {"runtime": "deimv2-onnx", "prompts": None, **POSTPROCESS}

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        import cv2

        rgb = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        x = (rgb.astype(np.float32) / 255.0 - self.MEAN) / self.STD
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def __call__(self, img: np.ndarray) -> list[Det]:
        size = np.array([[self.imgsz, self.imgsz]], np.int64)
        labels, boxes, scores = self.session.run(None, {"images": self.preprocess(img), "orig_target_sizes": size})
        s = float(self.imgsz)
        return postprocess([(self.classes[int(k)], float(c), (float(x1) / s, float(y1) / s, float(x2) / s,
                                                              float(y2) / s))
                            for k, (x1, y1, x2, y2), c in zip(labels[0], boxes[0], scores[0]) if c >= E.DETECT_CONF])


def make_runner(runtime: str, model: Path, imgsz: int, device: str,
                prompts: dict[str, list[str]] | None = None) -> Runner:
    """`prompts`: the text prompts a cache was made with (meta.json), so a rebuilt runner is the same model."""
    if runtime == "yoloe":
        return UltralyticsRunner(model, imgsz, device, prompts or PROMPTS)
    if runtime == "ultralytics":
        return UltralyticsRunner(model, imgsz, device, prompts)
    if runtime == "rfdetr":
        return RFDETRRunner(model, imgsz, device)
    if runtime == "dfine":
        return DFineRunner(model, imgsz, device)
    if runtime == "deimv2-onnx":
        return DEIMv2OnnxRunner(model, imgsz, device)
    raise SystemExit(f"unknown runtime {runtime}")


def run(set_name: str, runner: Runner, model: Path, imgsz: int, out: Path, device: str) -> None:
    cfg = E.load_config(E.config_kind(set_name))
    missing = [c for c in cfg["classes"] if c not in runner.classes]
    if missing:
        raise SystemExit(f"{model.name} has no class {missing} that {set_name} needs (it has {runner.classes})")
    E.claim_cache(out, E.cache_meta(set_name, model, runner.classes, imgsz, device, extra=runner.extra))
    clips = E.test_clips(set_name)
    total, done, started = sum(len(c.frames) for c, _ in clips), 0, time.perf_counter()
    for k, (clip, source) in enumerate(clips, 1):
        path = out / E._cache_name(clip)
        if path.is_file() and sum(1 for _ in path.open()) == len(clip.frames):
            done += len(clip.frames)
            continue
        ms = []
        with open(path.with_suffix(".part"), "w") as fh:
            for f, img in E.clip_frames(clip, source):
                t0 = time.perf_counter()
                dets = runner(img)
                ms.append((time.perf_counter() - t0) * 1000)
                fh.write(json.dumps({"f": f, "d": [[c, p, *b] for c, p, b in dets]}) + "\n")
        if len(ms) != len(clip.frames):
            raise RuntimeError(f"{clip.name}: read {len(ms)} of {len(clip.frames)} frames")
        path.with_suffix(".part").replace(path)
        done += len(clip.frames)
        el = time.perf_counter() - started
        print(f"[{k}/{len(clips)}] {clip.name}: {np.mean(ms):.1f} ms/frame; {done}/{total} frames, "
              f"eta {el / max(done, 1) * (total - done) / 60:.1f} min", flush=True)


def refine(src: Path, out: Path) -> None:
    """Write `out` as a fresh run would: the boxes of a DETR cache made before `postprocess`, post-processed now."""
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    if meta.get("runtime") not in DETR_RUNTIMES:
        raise SystemExit(f"{src} is a {meta.get('runtime')} cache: only {DETR_RUNTIMES} caches need refining")
    if "nms_iou" in meta:
        raise SystemExit(f"{src} is post-processed already")
    meta = {**{k: v for k, v in meta.items() if k != "key"}, **POSTPROCESS}
    meta["key"] = E.cache_key(meta)
    E.claim_cache(out, meta)
    for path in sorted(src.glob("*.jsonl")):
        with open(path, encoding="utf-8") as fh, open(out / (path.stem + ".part"), "w") as dst:
            for line in fh:
                row = json.loads(line)
                dets = postprocess([(d[0], d[1], tuple(d[2:6])) for d in row["d"]])
                dst.write(json.dumps({"f": row["f"], "d": [[c, p, *b] for c, p, b in dets]}) + "\n")
        (out / (path.stem + ".part")).replace(out / path.name)
    print(f"{out}: {len(list(out.glob('*.jsonl')))} clips post-processed", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=E.SETS)
    ap.add_argument("--runtime", choices=["yoloe", "ultralytics", "rfdetr", "dfine", "deimv2-onnx"])
    ap.add_argument("--model", type=Path)
    ap.add_argument("--refine-from", type=Path, help="a DETR cache made before post-processing; writes --out")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = ap.parse_args()
    if a.refine_from:
        refine(a.refine_from, a.out)
        return
    if not a.runtime or not a.model:
        ap.error("--runtime and --model are needed unless --refine-from is given")
    run(a.set, make_runner(a.runtime, a.model, a.imgsz, a.device), a.model, a.imgsz, a.out, a.device)


if __name__ == "__main__":
    main()

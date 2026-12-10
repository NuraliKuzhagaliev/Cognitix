"""QA (independent review): edge cases of the INT8 copy, the mAP50 check, the default-model rule, the package job's
failure paths, the manifest and the runner flags. Some tests pin bugs found in review and fixed:
they fail today and will turn into XPASS (and fail the suite) once fixed, so the marker must be removed then."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from cognitix.ml import accel, runtime
from cognitix.ml.package import _sha256, build_package
from test_accel import _unzip, frames
from test_ml_runtime import RULE, ZONE, make_constant_onnx, write_video
from test_route import client  # noqa: F401  (fixture: temp DB)
from test_runs_compare_qa import proj  # noqa: F401  (fixture: a photo detection project)


# ------------------------------------------------------------------------------------------------- helpers

def boxes_onnx(path: Path, imgsz: int, n_classes: int, dets: list[tuple[tuple[float, float, float, float], int, float]]
               ) -> Path:
    """Constant detector: every frame gives `dets` = [((cx, cy, w, h) in input px, class, score)]."""
    n = max(4, len(dets))
    const = np.zeros((1, 4 + n_classes, n), np.float32)
    for i, (box, cls, score) in enumerate(dets):
        const[0, :4, i] = box
        const[0, 4 + cls, i] = score
    graph = helper.make_graph(
        [helper.make_node("ReduceSum", ["images"], ["s"], keepdims=0),
         helper.make_node("Mul", ["s", "zero"], ["z"]),
         helper.make_node("Add", ["z", "const"], ["output0"])],
        "boxes", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, imgsz, imgsz])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + n_classes, n])],
        [numpy_helper.from_array(np.zeros((), np.float32), "zero"), numpy_helper.from_array(const, "const")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def coco(root: Path, per_image: list[list[tuple[int, list[float]]]], classes: list[str], split: str = "val",
         prefix: str = "images/") -> Path:
    """One 64 x 64 image per entry of `per_image` (a list of (class, [x1, y1, x2, y2] px), may be empty)."""
    (root / prefix / split).mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for i, boxes in enumerate(per_image):
        name = f"{prefix}{split}/v{i}.jpg" if split else f"v{i}.jpg"
        cv2.imwrite(str(root / name), np.full((64, 64, 3), 90, np.uint8))
        images.append({"id": i, "file_name": name, "width": 64, "height": 64})
        for cat, b in boxes:
            anns.append({"id": len(anns), "image_id": i, "category_id": cat,
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
    data = {"images": images, "annotations": anns, "categories": [{"id": k, "name": c} for k, c in enumerate(classes)]}
    (root / "annotations.coco.json").write_text(json.dumps(data), encoding="utf-8")
    return root


def graph_named(names: list[str], output_producer: str) -> onnx.ModelProto:
    """A graph that only carries node names (enough for the head finder); the last node writes the output."""
    nodes = [helper.make_node("Identity", [f"t{i}"], [f"t{i + 1}"], name=n) for i, n in enumerate(names)]
    nodes.append(helper.make_node("Identity", [f"t{len(names)}"], ["output0"], name=output_producer))
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("t0", TensorProto.FLOAT, [1])],
                              [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1])])
    return helper.make_model(graph)


# ------------------------------------------------------------------------------------------------- head finder

def test_head_found_whatever_its_index_and_backbone_prefixes_do_not_collide() -> None:
    m = graph_named(["/model.2/cv1/conv/Conv", "/model.22/cv2.0/cv2.0.0/conv/Conv", "/model.22/cv3.1/Conv",
                     "/model.22/dfl/conv/Conv", "/model.22/Sigmoid", "/model.22/one2one_cv2.0/Conv"],
                    "/model.22/Concat_5")
    kept = accel.nodes_kept_in_float(m)
    assert kept == ["/model.22/dfl/conv/Conv", "/model.22/Sigmoid", "/model.22/Concat_5"]


def test_non_yolo_graphs_keep_nothing_in_float() -> None:
    assert accel.nodes_kept_in_float(graph_named(["Conv_0", "Relu_1"], "Concat_9")) == []
    assert accel.nodes_kept_in_float(graph_named(["Conv_0"], "")) == []  # unnamed nodes (some exporters)
    assert accel.nodes_kept_in_float(graph_named(["/Conv"], "/Concat")) == []


def test_nested_module_names_put_the_whole_model_in_float() -> None:
    """A model wrapped one level deeper (/model/backbone/..., /model/head/...) gets prefix "/model/": every node is
    then 'head' and nothing is quantized. Harmless (the speed rule keeps FP32) but the job spends minutes on it."""
    m = graph_named(["/model/backbone/conv1/Conv", "/model/backbone/Relu", "/model/head/cls/Conv"],
                    "/model/head/Concat")
    assert accel._head_prefix(m) == "/model/"
    assert len(accel.nodes_kept_in_float(m)) == 4  # all nodes, backbone included


# ------------------------------------------------------------------------------------------------- AP / mAP50

def test_ap_duplicate_is_a_false_positive_between_two_hits() -> None:
    assert accel._ap([(0.9, True), (0.8, False), (0.7, True)], 2) == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert accel._ap([(0.9, False)], 1) == 0.0
    assert accel._ap([], 3) == 0.0


def test_map_counts_a_duplicate_as_fp_and_ignores_classes_without_gt(tmp_path: Path) -> None:
    # Two boxes of class 0, each IoU 0.5 with the GT (top half, bottom half), mutual IoU 0: NMS keeps both.
    # One box of class 1, which has no GT in the dataset.
    model = boxes_onnx(tmp_path / "m.onnx", 64, 2, [((32, 24, 32, 16), 0, 0.9), ((32, 40, 32, 16), 0, 0.8),
                                                    ((10, 10, 8, 8), 1, 0.7)])
    ds = coco(tmp_path / "d", [[(0, [16, 16, 48, 48])]], ["a", "b"])
    ev = accel.evaluate_detector(model, ["a", "b"], ds, 64)
    assert ev["ap50_per_class"] == {"a": 1.0}  # TP first, then FP: AP stays 1, class b (no GT) is left out
    assert ev["map50"] == 1.0
    assert ev["precision"] == pytest.approx(1 / 3, abs=1e-3)  # the duplicate and the class-b box are FPs at 0.25
    assert ev["recall"] == 1.0


def test_images_without_boxes_count_their_detections_as_fp(tmp_path: Path) -> None:
    model = boxes_onnx(tmp_path / "m.onnx", 64, 1, [((32, 32, 16, 16), 0, 0.9)])
    ds = coco(tmp_path / "d", [[(0, [24, 24, 40, 40])], [], []], ["a"])
    ev = accel.evaluate_detector(model, ["a"], ds, 64)
    assert ev["images"] == 3 and ev["objects"] == 1
    assert ev["map50"] == 1.0  # equal scores keep image order: the TP comes first, the 2 FPs add no lost recall
    assert ev["precision"] == pytest.approx(1 / 3, abs=1e-3) and ev["recall"] == 1.0


def test_no_val_split_gives_no_map_and_the_fp32_default(tmp_path: Path) -> None:
    model = boxes_onnx(tmp_path / "m.onnx", 64, 1, [((32, 32, 16, 16), 0, 0.9)])
    ds = coco(tmp_path / "d", [[(0, [24, 24, 40, 40])]], ["a"], split="train")
    ev = accel.evaluate_detector(model, ["a"], ds, 64)
    assert ev["images"] == 0 and ev["map50"] is None
    lat = {"latency": {"mean_ms": 10.0}}
    assert accel.choose_default({**ev, **lat}, {**ev, "latency": {"mean_ms": 5.0}})[0] == "fp32"
    assert accel.train_images(ds) == [ds / "images/train/v0.jpg"]


def test_val_images_without_any_box_give_no_map(tmp_path: Path) -> None:
    """Val frames exist but have no boxes: map50 None -> reason says 'no validation frames', which is not true."""
    model = boxes_onnx(tmp_path / "m.onnx", 64, 1, [((32, 32, 16, 16), 0, 0.9)])
    ds = coco(tmp_path / "d", [[], []], ["a"])
    ev = accel.evaluate_detector(model, ["a"], ds, 64)
    assert ev["images"] == 2 and ev["objects"] == 0 and ev["map50"] is None
    _, why = accel.choose_default({**ev, "latency": {"mean_ms": 10.0}}, {**ev, "latency": {"mean_ms": 5.0}})
    assert "have no boxes" in why


def test_flat_dataset_layout_has_no_val_split_instead_of_crashing(tmp_path: Path) -> None:
    """A COCO file whose file_name has no split folder ('v0.jpg') used to break the split filter with IndexError;
    now such images belong to no split."""
    model = boxes_onnx(tmp_path / "m.onnx", 64, 1, [((32, 32, 16, 16), 0, 0.9)])
    ds = coco(tmp_path / "d", [[(0, [24, 24, 40, 40])]], ["a"], split="", prefix="")
    ev = accel.evaluate_detector(model, ["a"], ds, 64)
    assert ev["images"] == 0 and ev["map50"] is None
    assert accel.train_images(ds) == []


# ------------------------------------------------------------------------------------------------- default rule

def test_default_rule_on_clear_cases() -> None:
    slow, fast = {"latency": {"mean_ms": 30.0}}, {"latency": {"mean_ms": 20.0}}
    assert accel.choose_default({"map50": 0.5, **slow}, {"map50": 0.52, **fast})[0] == "int8"  # INT8 better
    assert accel.choose_default({"map50": 0.5, **slow}, {"map50": 0.5, "latency": {"mean_ms": 0.0}})[0] == "fp32"


def test_default_rule_accepts_a_drop_of_exactly_one_point() -> None:
    slow, fast = {"latency": {"mean_ms": 30.0}}, {"latency": {"mean_ms": 20.0}}
    assert accel.choose_default({"map50": 0.80, **slow}, {"map50": 0.79, **fast})[0] == "int8"


def test_default_rule_accepts_a_speedup_of_exactly_1_1() -> None:
    assert accel.choose_default({"map50": 0.8, "latency": {"mean_ms": 33.0}},
                                {"map50": 0.8, "latency": {"mean_ms": 30.0}})[0] == "int8"


# ------------------------------------------------------------------------------------------------- package job

class _Ctx:
    def __init__(self) -> None:
        self.steps: list[str] = []

    def progress(self, i: int, n: int, msg: str) -> None:
        self.steps.append(msg)


def _job_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_dataset: bool = True) -> tuple[dict, Path]:
    from cognitix import ml_service, service

    ds = tmp_path / "ds"
    if with_dataset:
        coco(ds, [[(0, [24, 24, 40, 40])]], ["a"])
    else:
        ds.mkdir()
    monkeypatch.setattr(service, "dataset_dir", lambda pid, v: ds)
    model = boxes_onnx(tmp_path / "m.onnx", 64, 1, [((32, 32, 16, 16), 0, 0.9)])
    meta = {"onnx": str(model), "classes": ["a"], "imgsz": 64, "dataset_version": 1}
    assert ml_service  # imported for the monkeypatch target
    return meta, tmp_path / "packages" / "p-1.0.0.zip"


def test_int8_copy_without_dataset_ships_fp32_with_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cognitix import ml_service

    meta, out = _job_setup(tmp_path, monkeypatch, with_dataset=False)
    res, why = ml_service._int8_copy("p", _Ctx(), meta, out, None, [], "x")  # type: ignore[arg-type]
    assert res is None and why["code"] == "no_dataset" and "dataset" in why["reason"]


@pytest.mark.parametrize("stage", ["quantize", "evaluate", "benchmark"])
def test_int8_copy_failure_leaves_no_file_and_gives_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           stage: str) -> None:
    from cognitix import ml_service

    meta, out = _job_setup(tmp_path, monkeypatch)
    dst = out.parent / (out.stem + ".int8.onnx")

    def fake_quant(src: Path, d: Path, *a: object, **k: object) -> dict:
        if stage == "quantize":
            d.parent.mkdir(parents=True, exist_ok=True)
            d.write_bytes(b"half")
            raise RuntimeError("calibration broke")
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_bytes(Path(src).read_bytes())
        return {}

    def boom(*a: object, **k: object) -> dict:
        raise ValueError(f"{stage} broke")

    monkeypatch.setattr(accel, "quantize_detector", fake_quant)
    if stage == "evaluate":
        monkeypatch.setattr(accel, "evaluate_detector", boom)
    if stage == "benchmark":
        monkeypatch.setattr(runtime, "benchmark", boom)
    res, why = ml_service._int8_copy("p", _Ctx(), meta, out, None, [frames(tmp_path / "f", n=1)[0]], "x")
    assert res is None and why["code"] == "failed" and why["reason"].startswith("INT8 copy failed")
    assert "broke" in why["detail"] and not why["detail"].endswith(".")
    assert not dst.exists()


def test_int8_copy_end_to_end_on_a_constant_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real quantize + evaluate + benchmark on a trivial graph: the job returns both scores and a default."""
    from cognitix import ml_service

    meta, out = _job_setup(tmp_path, monkeypatch)
    (tmp_path / "ds" / "images" / "train").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "ds" / "images" / "train" / "t0.jpg"), np.full((64, 64, 3), 50, np.uint8))
    data = json.loads((tmp_path / "ds" / "annotations.coco.json").read_text())
    data["images"].append({"id": 99, "file_name": "images/train/t0.jpg", "width": 64, "height": 64})
    (tmp_path / "ds" / "annotations.coco.json").write_text(json.dumps(data))
    imgs = frames(tmp_path / "f", n=3, size=64)
    res, why = ml_service._int8_copy("p", _Ctx(), meta, out, None, imgs, "x")
    assert res is not None, why
    assert Path(res["path"]).is_file() and res["fp32"]["map50"] == 1.0 and res["int8"]["map50"] == 1.0
    assert isinstance(res["default"], bool) and res["reason"]


def test_package_job_failure_after_int8_leaves_no_orphan(client: object, proj: str, tmp_path: Path,  # noqa: F811
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from cognitix import ml_service
    from cognitix.ml import package
    from test_runs_compare_qa import _train

    chosen = _train(proj, tmp_path, metrics={"map50_95": 0.3}, classes=["a"], imgsz=64)
    made: list[Path] = []

    def fake_copy(pid: str, ctx: object, meta: dict, out_zip: Path, *a: object) -> tuple[dict, str]:
        dst = out_zip.parent / (out_zip.stem + ".int8.onnx")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"int8")
        made.append(dst)
        lat = {"latency": {"mean_ms": 1.0}}
        return {"path": str(dst), "default": True, "reason": "r", "quantization": {}, "fp32": lat, "int8": lat}, ""

    def broken_build(*a: object, **k: object) -> dict:
        raise OSError("disk full")

    monkeypatch.setattr(ml_service, "_int8_copy", fake_copy)
    monkeypatch.setattr(package, "build_package", broken_build)
    with pytest.raises(OSError):
        ml_service._job_package(proj, {"train_run": chosen}, _Ctx())  # type: ignore[arg-type]
    assert made and not made[0].exists()


# ------------------------------------------------------------------------------------------------- manifest

def _pkg(tmp_path: Path, default: bool, task: str = "detection") -> Path:
    fp32 = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    int8 = make_constant_onnx(tmp_path / "m8.onnx", 64, 1, (48, 48, 16, 16))
    s = {"map50": 0.9, "latency": {"mean_ms": 10.0}}
    res = build_package(tmp_path / f"p{default}.zip", version="1", onnx_path=fp32, classes=["forklift"], imgsz=64,
                        zone=ZONE, rule=RULE, dataset_version="1", train_meta={},
                        int8={"path": str(int8), "default": default, "reason": "why", "fp32": s, "int8": s})
    return _unzip(Path(res["path"]), tmp_path / f"pkg{default}")


def test_manifest_sha256_describes_model_file(tmp_path: Path) -> None:
    root = _pkg(tmp_path, default=True)
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert man["model_sha256"] == _sha256(root / man["model_file"])


def test_manifest_models_hashes_match_files(tmp_path: Path) -> None:
    root = _pkg(tmp_path, default=False)
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert man["model_file"] == "model.onnx" and man["default_model"] == "fp32"
    for m in man["models"].values():
        assert m["sha256"] == _sha256(root / m["file"]) and m["size_bytes"] == (root / m["file"]).stat().st_size


def test_old_manifest_back_compat_on_every_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "model.onnx").write_bytes(b"x")
    old = {"model_file": "model.onnx"}
    try:
        for dev in ("cpu", "cuda", "tensorrt", "openvino:GPU", "openvino"):
            monkeypatch.setattr(runtime, "_device", dev)
            runtime.set_model(None)
            assert runtime.package_model(tmp_path, old).name == "model.onnx"
            runtime.set_model("fp32")
            assert runtime.package_model(tmp_path, old).name == "model.onnx"
            runtime.set_model("int8")
            with pytest.raises(ValueError):
                runtime.package_model(tmp_path, old)
        monkeypatch.setattr(runtime, "_device", "cpu")
        runtime.set_model(None)
        assert runtime.package_model(tmp_path, {}).name == "model.onnx"  # no model_file at all
    finally:
        runtime.set_model(None)


def test_readme_faster_section_once_per_template() -> None:
    from cognitix.ml import package

    assert package.README_TXT.count("\nFaster (") == 1


def test_classifier_readme_faster_section_once() -> None:
    from cognitix.ml import package

    assert package.CLS_README_TXT.count("\nFaster (") == 1


def test_segmentation_readme_documents_device() -> None:
    from cognitix.ml import package

    assert "\nFaster (" in package.SEG_README_TXT


# ------------------------------------------------------------------------------------------------- runner flags

def _run(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "run.py", *args], cwd=root, capture_output=True, text=True, timeout=120)


def test_runner_rejects_bad_flags_cleanly(tmp_path: Path) -> None:
    root = _pkg(tmp_path, default=True)
    imgs = tmp_path / "imgs"
    frames(imgs, n=1, size=64)
    p = _run(root, "--images", str(imgs), "--model", "int4")
    assert p.returncode == 2 and "invalid choice" in p.stderr
    for dev in ("CPU", "cuda:0", "openvino:", "gpu"):
        p = _run(root, "--images", str(imgs), "--device", dev)
        if dev == "openvino:":
            continue  # same as openvino: depends on the venv
        assert p.returncode == 2 and "unknown device" in p.stderr, (dev, p.stderr)
    try:
        import openvino  # noqa: F401
    except ImportError:
        p = _run(root, "--images", str(imgs), "--device", "openvino")
        assert p.returncode == 2 and "pip install openvino" in p.stderr and "Traceback" not in p.stderr
    if "CUDAExecutionProvider" not in __import__("onnxruntime").get_available_providers():
        for dev in ("cuda", "tensorrt"):
            p = _run(root, "--images", str(imgs), "--device", dev, "--model", "int8")
            assert p.returncode == 2 and "onnxruntime-gpu" in p.stderr and "Traceback" not in p.stderr


def test_runner_reports_missing_int8_without_traceback(tmp_path: Path) -> None:
    fp32 = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    res = build_package(tmp_path / "old.zip", version="1", onnx_path=fp32, classes=["forklift"], imgsz=64, zone=ZONE,
                        rule=RULE, dataset_version="1", train_meta={})
    root = _unzip(Path(res["path"]), tmp_path / "old")
    video = write_video(tmp_path / "in.mp4", frames=4, size=(64, 64))
    p = _run(root, "--video", str(video), "--model", "int8")
    assert p.returncode == 2 and "Traceback" not in p.stderr, p.stderr


def test_stream_reports_missing_int8_cleanly(tmp_path: Path) -> None:
    fp32 = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    res = build_package(tmp_path / "old.zip", version="1", onnx_path=fp32, classes=["forklift"], imgsz=64, zone=ZONE,
                        rule=RULE, dataset_version="1", train_meta={})
    root = _unzip(Path(res["path"]), tmp_path / "old")
    video = write_video(tmp_path / "in.mp4", frames=4, size=(64, 64))
    p = _run(root, "--stream", str(video), "--model", "int8", "--duration", "2")
    assert p.returncode == 2 and "no INT8 model" in p.stderr and "Traceback" not in p.stderr, p.stderr


def test_tensorrt_cache_falls_back_when_the_package_dir_is_read_only(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """A package unpacked into a read-only folder (e.g. /opt as root, run as a service user): the engine cache moves
    to the user's cache folder, or to COGNITIX_TENSORRT_CACHE; with nothing writable the error says what to set."""
    model = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    real_mkdir = Path.mkdir
    blocked: set[str] = {".tensorrt_cache"}

    def ro_mkdir(self: Path, *a: object, **k: object) -> None:
        if self.name in blocked or self.parent.name in blocked:
            raise PermissionError(13, "Permission denied", str(self))
        real_mkdir(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "mkdir", ro_mkdir)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.delenv("COGNITIX_TENSORRT_CACHE", raising=False)
    got = runtime._tensorrt_cache(model)
    assert got.parent == tmp_path / "home" / ".cache" / "cognitix" / "tensorrt" and got.is_dir()
    monkeypatch.setenv("COGNITIX_TENSORRT_CACHE", str(tmp_path / "mine"))
    assert runtime._tensorrt_cache(model).parent == tmp_path / "mine"
    blocked.add("mine")
    with pytest.raises(RuntimeError, match="COGNITIX_TENSORRT_CACHE"):
        runtime._tensorrt_cache(model)

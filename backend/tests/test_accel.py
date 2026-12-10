"""INT8 copy of the detector (what is quantized, how close it stays to FP32), the accuracy check (AP, mAP50 on a
dataset), the choice of the package's default model, the runner's --model / --device flags, and the device layer
(CPU always; OpenVINO and CUDA when installed)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from cognitix.ml import accel, runtime
from cognitix.ml.package import build_package
from test_ml_runtime import RULE, ZONE, make_constant_onnx, write_video


def tiny_yolo(path: Path, imgsz: int = 64, nc: int = 2, seed: int = 0) -> Path:
    """A tiny graph shaped like an exported YOLO: a conv + SiLU backbone (/model.0/), then a head (/model.1/) with a
    conv branch (cv2) and decoding nodes (Sigmoid, Concat) that must stay in float. Output (1, 4 + nc, N)."""
    rng = np.random.default_rng(seed)
    w0 = rng.normal(0, 0.3, (8, 3, 3, 3)).astype(np.float32)
    w1 = rng.normal(0, 0.3, (4 + nc, 8, 1, 1)).astype(np.float32)
    n = (imgsz // 2) ** 2
    nodes = [
        helper.make_node("Conv", ["images", "w0"], ["c0"], name="/model.0/conv/Conv", strides=[2, 2], pads=[1, 1, 1, 1]),
        helper.make_node("Sigmoid", ["c0"], ["s0"], name="/model.0/act/Sigmoid"),
        helper.make_node("Mul", ["c0", "s0"], ["a0"], name="/model.0/act/Mul"),
        helper.make_node("Conv", ["a0", "w1"], ["c1"], name="/model.1/cv2.0/Conv"),
        helper.make_node("Reshape", ["c1", "shape"], ["r1"], name="/model.1/Reshape"),
        helper.make_node("Split", ["r1", "split"], ["box", "cls"], name="/model.1/Split", axis=1),
        helper.make_node("Sigmoid", ["cls"], ["p"], name="/model.1/Sigmoid"),
        helper.make_node("Concat", ["box", "p"], ["output0"], name="/model.1/Concat", axis=1),
    ]
    graph = helper.make_graph(
        nodes, "tiny_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, imgsz, imgsz])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + nc, n])],
        [numpy_helper.from_array(w0, "w0"), numpy_helper.from_array(w1, "w1"),
         numpy_helper.from_array(np.array([1, 4 + nc, n], np.int64), "shape"),
         numpy_helper.from_array(np.array([4, nc], np.int64), "split")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def frames(folder: Path, n: int = 12, size: int = 96) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    out = []
    for i in range(n):
        img = (rng.random((size, size, 3)) * 255).astype(np.uint8)
        cv2.rectangle(img, (10 + i, 20), (50 + i, 70), (40, 200, 90), -1)
        p = folder / f"f{i:02d}.jpg"
        cv2.imwrite(str(p), img)
        out.append(p)
    return out


def test_int8_copy_quantizes_the_backbone_keeps_the_head_decoding_and_stays_close(tmp_path: Path) -> None:
    src = tiny_yolo(tmp_path / "m.onnx")
    imgs = frames(tmp_path / "calib")
    info = accel.quantize_detector(src, tmp_path / "m.int8.onnx", imgs, 64)
    assert info["calibration_images"] == 12 and info["kept_in_float"] == 4  # Reshape, Split, Sigmoid, Concat
    q = onnx.load(str(tmp_path / "m.int8.onnx"))
    ops = [n.op_type for n in q.graph.node]
    assert ops.count("QuantizeLinear") >= 2 and ops.count("DequantizeLinear") >= 2
    # Nothing quantized feeds the head's decoding: the Sigmoid / Concat of /model.1/ read float tensors only.
    produced_by = {o: n for n in q.graph.node for o in n.output}
    for n in q.graph.node:
        if n.name in ("/model.1/Sigmoid", "/model.1/Concat"):
            assert all(produced_by.get(i) is None or produced_by[i].op_type != "QuantizeLinear" for i in n.input)
    fp = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    i8 = ort.InferenceSession(str(tmp_path / "m.int8.onnx"), providers=["CPUExecutionProvider"])
    for p in imgs[:4]:
        x = runtime.to_input_tensor(runtime.letterbox(cv2.imread(str(p)), 64)[0])
        a, b = fp.run(None, {"images": x})[0], i8.run(None, {"images": x})[0]
        assert np.abs(a - b).max() < 0.05 * (np.abs(a).max() + 1e-6) + 0.02
    with pytest.raises(ValueError, match="calibration"):
        accel.quantize_detector(src, tmp_path / "x.onnx", [], 64)


def test_average_precision_and_the_default_model_choice() -> None:
    assert accel._ap([(0.9, True), (0.8, True)], 2) == pytest.approx(1.0)
    assert accel._ap([(0.9, False), (0.8, True)], 1) == pytest.approx(0.5)
    assert accel._ap([(0.9, True)], 2) == pytest.approx(0.5)
    assert np.isnan(accel._ap([], 0))
    fast = {"latency": {"mean_ms": 20.0}}
    slow = {"latency": {"mean_ms": 30.0}}
    assert accel.choose_default({"map50": 0.80, **slow}, {"map50": 0.795, **fast})[0] == "int8"
    assert accel.choose_default({"map50": 0.80, **slow}, {"map50": 0.78, **fast}) == (
        "fp32", "INT8 loses 2.0 points of mAP50 (more than 1)")
    assert accel.choose_default({"map50": 0.80, **slow}, {"map50": 0.80, "latency": {"mean_ms": 29.0}})[0] == "fp32"
    assert accel.choose_default({"map50": None, **slow}, {"map50": None, **fast})[0] == "fp32"


def _coco_dataset(root: Path, boxes_px: list[tuple[int, list[float]]], classes: list[str]) -> Path:
    """One val image per box, 64 x 64, in the dataset layout the exporter writes (train/ val/ + COCO file)."""
    (root / "images" / "val").mkdir(parents=True)
    images, anns = [], []
    for i, (cat, b) in enumerate(boxes_px):
        name = f"images/val/v{i}.jpg"
        cv2.imwrite(str(root / name), np.full((64, 64, 3), 90, np.uint8))
        images.append({"id": i, "file_name": name, "width": 64, "height": 64})
        anns.append({"id": i, "image_id": i, "category_id": cat, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
    coco = {"images": images, "annotations": anns, "categories": [{"id": k, "name": c} for k, c in enumerate(classes)]}
    (root / "annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    return root


def test_map50_on_a_dataset_runs_the_model_like_the_package(tmp_path: Path) -> None:
    model = make_constant_onnx(tmp_path / "m.onnx", 64, 2, (32, 32, 16, 16))  # always "forklift" at 24..40
    right = _coco_dataset(tmp_path / "a", [(0, [24, 24, 40, 40])] * 3, ["forklift", "person"])
    ev = accel.evaluate_detector(model, ["forklift", "person"], right, 64)
    assert ev["images"] == 3 and ev["map50"] == 1.0 and ev["precision"] == 1.0 and ev["recall"] == 1.0
    wrong = _coco_dataset(tmp_path / "b", [(1, [24, 24, 40, 40]), (0, [0, 0, 10, 10])], ["forklift", "person"])
    ev = accel.evaluate_detector(model, ["forklift", "person"], wrong, 64)
    assert ev["map50"] == 0.0 and ev["ap50_per_class"] == {"forklift": 0.0, "person": 0.0} and ev["recall"] == 0.0


def _unzip(zip_path: Path, out: Path) -> Path:
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out)
    return out


def test_package_with_an_int8_model_and_the_runner_flags(tmp_path: Path) -> None:
    fp32 = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    int8 = make_constant_onnx(tmp_path / "m8.onnx", 64, 1, (48, 48, 16, 16))  # stands in for the INT8 copy
    scores = {"map50": 0.9, "latency": {"mean_ms": 10.0}}
    res = build_package(tmp_path / "p.zip", version="1", onnx_path=fp32, classes=["forklift"], imgsz=64, zone=ZONE,
                        rule=RULE, dataset_version="1", train_meta={},
                        int8={"path": str(int8), "default": True, "reason": "faster", "fp32": scores, "int8": scores})
    assert "model.int8.onnx" in res["files"]
    root = _unzip(Path(res["path"]), tmp_path / "pkg")
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert man["default_model"] == "int8" and man["model_file"] == "model.int8.onnx"
    assert man["models"]["fp32"]["file"] == "model.onnx" and man["models"]["int8"]["map50"] == 0.9
    video = write_video(tmp_path / "in.mp4", frames=4, size=(64, 64))

    def run(*flags: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "run.py", "--images", str(tmp_path / "imgs"), *flags], cwd=root,
                              capture_output=True, text=True, timeout=120)

    frames(tmp_path / "imgs", n=2, size=64)
    default, forced = run(), run("--model", "fp32")
    assert default.returncode == forced.returncode == 0, default.stderr + forced.stderr
    out8, out32 = tmp_path / "o8.json", tmp_path / "o32.json"
    run("--out", str(out8))
    run("--model", "fp32", "--out", str(out32))
    box8 = json.loads(out8.read_text())["results"][0]["detections"][0]["box"]
    box32 = json.loads(out32.read_text())["results"][0]["detections"][0]["box"]
    assert box8[0] > box32[0]  # the INT8 stand-in puts its box further right: the default really is model.int8
    bad = run("--device", "teapot")
    assert bad.returncode == 2 and "unknown device" in bad.stderr
    # A package from before INT8 has no int8 model: a clear error, and --model fp32 still works.
    old = build_package(tmp_path / "old.zip", version="1", onnx_path=fp32, classes=["forklift"], imgsz=64, zone=ZONE,
                        rule=RULE, dataset_version="1", train_meta={})
    old_root = _unzip(Path(old["path"]), tmp_path / "old")
    p = subprocess.run([sys.executable, "run.py", "--video", str(video), "--model", "int8"], cwd=old_root,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "no INT8 model" in p.stderr
    p = subprocess.run([sys.executable, "run.py", "--video", str(video), "--model", "fp32"], cwd=old_root,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    with pytest.raises(ValueError, match="detection only"):
        build_package(tmp_path / "c.zip", version="1", onnx_path=fp32, classes=["a", "b"], imgsz=64, zone=None,
                      rule=None, dataset_version="1", train_meta={}, task="classification",
                      int8={"path": str(int8), "default": False})


def test_device_choice_checks_what_is_installed() -> None:
    try:
        with pytest.raises(ValueError, match="unknown device"):
            runtime.set_device("gpu")
        with pytest.raises(ValueError, match="unknown device"):
            runtime.set_device("cuda:1")
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            with pytest.raises(ValueError, match="onnxruntime-gpu"):
                runtime.set_device("cuda")
        try:
            import openvino  # noqa: F401
        except ImportError:
            with pytest.raises(ValueError, match="pip install openvino"):
                runtime.set_device("openvino")
        with pytest.raises(ValueError, match="fp32 or int8"):
            runtime.set_model("int4")
    finally:
        runtime.set_device("cpu")
        runtime.set_model(None)


@pytest.mark.parametrize("device", ["openvino", "cuda", "tensorrt"])
def test_other_devices_give_the_same_detections(tmp_path: Path, device: str) -> None:
    if device == "openvino":
        pytest.importorskip("openvino")
    elif "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("onnxruntime-gpu is not installed")
    elif device == "tensorrt" and __import__("importlib").util.find_spec("tensorrt_libs") is None:
        pytest.skip("TensorRT is not installed")
    model = tiny_yolo(tmp_path / "m.onnx")
    img = cv2.imread(str(frames(tmp_path / "f", n=1)[0]))
    cpu = runtime.Detector(model, ["a", "b"], imgsz=64, conf=0.3).detect(img)
    try:
        runtime.set_device(device)
        other = runtime.Detector(model, ["a", "b"], imgsz=64, conf=0.3)
        assert runtime.device_label() != runtime.PROVIDER
        got = other.detect(img)
    finally:
        runtime.set_device("cpu")
    tol = 1e-2 if device == "tensorrt" else 2e-3  # TensorRT builds FP16
    assert len(got) == len(cpu) and all(np.allclose(a["box"], b["box"], atol=tol) for a, b in zip(got, cpu))


def test_edge_runtime_still_imports_only_allowed_packages(tmp_path: Path) -> None:
    """The packaged runtime may not need openvino or onnxruntime-gpu unless asked for that device."""
    fp32 = make_constant_onnx(tmp_path / "m.onnx", 64, 1, (32, 32, 16, 16))
    res = build_package(tmp_path / "p.zip", version="1", onnx_path=fp32, classes=["forklift"], imgsz=64, zone=ZONE,
                        rule=RULE, dataset_version="1", train_meta={})
    root = _unzip(Path(res["path"]), tmp_path / "pkg")
    code = ("import sys; sys.path.insert(0, '.'); import cognitix_runtime.runtime, cognitix_runtime.stream; "
            "print('openvino' in sys.modules, 'torch' in sys.modules)")
    p = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and p.stdout.strip() == "False False", p.stderr
    shutil.rmtree(root)


def test_gpus_run_the_fp32_model_unless_told_and_tensorrt_refuses_int8(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "model.onnx").write_bytes(b"x")
    (tmp_path / "model.int8.onnx").write_bytes(b"x")
    man = {"model_file": "model.int8.onnx", "default_model": "int8",
           "models": {"fp32": {"file": "model.onnx"}, "int8": {"file": "model.int8.onnx"}}}
    try:
        assert runtime.package_model(tmp_path, man).name == "model.int8.onnx"  # CPU: the package's choice
        for dev in ("cuda", "tensorrt", "openvino:GPU", "openvino:GPU.1"):
            monkeypatch.setattr(runtime, "_device", dev)
            assert runtime.package_model(tmp_path, man).name == "model.onnx", dev
        monkeypatch.setattr(runtime, "_device", "openvino:CPU")
        assert runtime.package_model(tmp_path, man).name == "model.int8.onnx"
        runtime.set_model("int8")
        monkeypatch.setattr(runtime, "_device", "cuda")
        assert runtime.package_model(tmp_path, man).name == "model.int8.onnx"  # asked for: allowed
        monkeypatch.setattr(runtime, "_device", "tensorrt")
        with pytest.raises(ValueError, match="TensorRT runs the FP32 model"):
            runtime.package_model(tmp_path, man)
        (tmp_path / "model.int8.onnx").unlink()
        monkeypatch.setattr(runtime, "_device", "cpu")
        with pytest.raises(FileNotFoundError, match="missing from the package"):
            runtime.package_model(tmp_path, man)
    finally:
        runtime.set_model(None)


def test_one_openvino_model_serves_several_camera_threads(tmp_path: Path) -> None:
    """Cameras share one model: every thread must get its own answers (an OpenVINO infer request is not
    thread-safe, so each thread has its own)."""
    pytest.importorskip("openvino")
    import threading

    model = tiny_yolo(tmp_path / "m.onnx")
    imgs = [cv2.imread(str(p)) for p in frames(tmp_path / "f", n=4)]
    expected = [runtime.Detector(model, ["a", "b"], imgsz=64, conf=0.3).detect(im) for im in imgs]
    try:
        runtime.set_device("openvino")
        shared = runtime.Detector(model, ["a", "b"], imgsz=64, conf=0.3)
    finally:
        runtime.set_device("cpu")
    errors: list[str] = []

    def worker(k: int) -> None:
        for _ in range(30):
            got = shared.detect(imgs[k])
            if len(got) != len(expected[k]) or not all(
                    np.allclose(a["box"], b["box"], atol=2e-3) for a, b in zip(got, expected[k])):
                errors.append(f"thread {k}")
                return

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []


def test_openvino_device_names_are_checked_up_front() -> None:
    ov = pytest.importorskip("openvino")
    have = list(ov.Core().available_devices)
    try:
        runtime.set_device("openvino:cpu")  # any case
        assert runtime._device == "openvino:CPU"
        with pytest.raises(ValueError, match="has no device 'GPU.7'.*" + have[0]):
            runtime.set_device("openvino:GPU.7")
    finally:
        runtime.set_device("cpu")

"""QA edge cases for the segmentation feature (independent review). No torch needed.

The bugs it found (each pinned here) are fixed: thin frames, absurd RLE sizes, COCO sizes below 1 px, a file name
shared by two archive images, images no label file lists, flat zones.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from cognitix import masks, media_import
from cognitix.ml import package, runtime, segment


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


# ---------------------------------------------------------------- letterbox parity (train vs package)


@pytest.mark.parametrize("w,h", [(128, 96), (97, 31), (31, 97), (640, 480), (1920, 1080), (513, 511), (3, 1000),
                                 (1000, 3), (511, 512), (100, 100), (2000, 7)])
@pytest.mark.parametrize("size", [512])
def test_training_and_runtime_letterbox_place_the_image_identically_512(w: int, h: int, size: int) -> None:
    test_training_and_runtime_letterbox_place_the_image_identically(w, h, size)


@pytest.mark.parametrize("w,h", [(128, 96), (97, 31), (31, 97), (640, 480), (1920, 1080), (513, 511), (511, 512),
                                 (100, 100)])
@pytest.mark.parametrize("size", [64])
def test_training_and_runtime_letterbox_place_the_image_identically(w: int, h: int, size: int) -> None:
    rng = np.random.default_rng(w * 7 + h)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    seg_img, seg_mask = segment.letterbox_pair(img, np.ones((h, w), np.uint8), size)
    rt_img, lb = runtime.letterbox(img, size)
    assert rt_img.shape == seg_img.shape == (size, size, 3)
    assert np.array_equal(rt_img, seg_img), "the package must see the frame exactly as training did"
    # The crop label_map takes back out of the padded output is exactly the non-ignored part of the training mask.
    nw, nh = max(1, int(round(lb.orig_w * lb.ratio))), max(1, int(round(lb.orig_h * lb.ratio)))
    top, left = int(lb.pad_y), int(lb.pad_x)
    assert seg_mask is not None
    ys, xs = np.nonzero(seg_mask != segment.IGNORE)
    assert (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) == (top, top + nh, left, left + nw)


def test_runtime_letterbox_survives_a_one_pixel_wide_frame() -> None:
    img = np.zeros((2000, 1, 3), np.uint8)  # 512 / 2000 * 1 rounds to 0
    padded, _ = runtime.letterbox(img, 512)
    assert padded.shape == (512, 512, 3)


# ---------------------------------------------------------------- untrusted COCO segmentation


def test_rle_with_an_absurd_size_is_junk_not_a_crash() -> None:
    seg = {"size": [10 ** 6, 10 ** 6], "counts": [0]}  # 1 TB: numpy refuses at once, nothing is touched
    assert masks.coco_segmentation_to_rings(seg, 10, 10, 10, 10) == []


def test_polygon_with_zero_coco_size_is_junk_not_a_crash() -> None:
    assert masks.coco_segmentation_to_rings([[0, 0, 5, 0, 5, 5]], 0, 0, 10, 10) == []


def test_fractional_coco_width_drops_the_annotation(tmp_path: Path) -> None:
    """The read_zip half of the scenario above: an image size under 1 px is junk, the annotation is skipped."""
    doc = {"images": [{"id": 1, "file_name": "a.jpg", "width": 0.5, "height": 0.5}],
           "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0.0, 0.0, 0.25, 0.25],
                            "segmentation": [[0, 0, 0.25, 0, 0.25, 0.25]]}],
           "categories": [{"id": 1, "name": "spill"}]}
    path = tmp_path / "z.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("a.json", json.dumps(doc))
        zf.writestr("a.jpg", _jpeg(np.zeros((8, 8, 3), np.uint8)))
    (im,) = media_import.read_zip(path).images
    assert im.boxes == [] and im.segs == []


def test_coco_file_name_with_dot_dot_does_not_escape_or_crash(tmp_path: Path) -> None:
    doc = {"images": [{"id": 1, "file_name": "../../../etc/a.jpg", "width": 10, "height": 10}],
           "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5]}],
           "categories": [{"id": 1, "name": "spill"}]}
    path = tmp_path / "dd.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("train/_annotations.coco.json", json.dumps(doc))
        zf.writestr("train/a.jpg", _jpeg(np.zeros((10, 10, 3), np.uint8)))
    (im,) = media_import.read_zip(path).images
    assert im.member == "train/a.jpg"  # bytes only ever come from a real archive member


def test_a_bare_file_name_shared_by_two_archive_images_is_not_guessed(tmp_path: Path) -> None:
    doc = {"images": [{"id": 1, "file_name": "a.jpg", "width": 64, "height": 48}],
           "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}],
           "categories": [{"id": 1, "name": "spill"}]}
    path = tmp_path / "amb.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("annotations.json", json.dumps(doc))
        zf.writestr("train/a.jpg", _jpeg(np.full((48, 64, 3), 50, np.uint8)))
        zf.writestr("valid/a.jpg", _jpeg(np.full((48, 64, 3), 200, np.uint8)))
    boxes = {im.name: len(im.boxes) for im in media_import.read_zip(path).images}
    assert sum(boxes.values()) <= 1, boxes


# ---------------------------------------------------------------- runtime zone edge cases


def _red_segmenter(path: Path, imgsz: int = 64) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    w = np.array([[[[0.0]], [[0.0]], [[0.0]]], [[[5.0]], [[0.0]], [[-5.0]]]], np.float32)
    b = np.array([0.0, -2.5], np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["images", "w", "b"], ["logits"]),
         helper.make_node("Softmax", ["logits"], ["probs"], axis=1)],
        "red",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, imgsz, imgsz])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, 2, imgsz, imgsz])],
        [helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.flatten().tolist()),
         helper.make_tensor("b", TensorProto.FLOAT, b.shape, b.tolist())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def _floor_with_spill() -> np.ndarray:
    img = np.full((96, 128, 3), 170, np.uint8)
    cv2.ellipse(img, (40, 48), (20, 12), 0, 0, 360, (40, 60, 150), -1)
    return img


def test_degenerate_zone_is_refused_not_measured(tmp_path: Path) -> None:
    """A zone of 3 collinear points would rasterise as a 1-px line and turn a small spill into a huge share."""
    onnx = tmp_path / "m.onnx"
    _red_segmenter(onnx)
    with pytest.raises(ValueError, match="too small or flat"):
        runtime.Segmenter(onnx, ["spill"], imgsz=64, polygon=[[0, 0.5], [0.5, 0.5], [1, 0.5]])
    with pytest.raises(ValueError, match="around an area"):
        package.build_package(tmp_path / "p.zip", version="1", onnx_path=onnx, classes=["spill"], imgsz=64,
                              zone={"points": [[0, 0.5], [0.5, 0.5], [1, 0.5]]}, rule=None, dataset_version="1",
                              train_meta={}, task="segmentation")
    assert runtime.polygon_area([[0, 0], [1, 0], [1, 1], [0, 1]]) == 1.0


def test_images_no_coco_file_lists_are_not_reviewed_negatives(tmp_path: Path) -> None:
    """A photo the label files never mention has no labels at all: it must not become a "clean floor" mask."""
    doc = {"images": [{"id": 1, "file_name": "a.jpg", "width": 64, "height": 48},
                      {"id": 2, "file_name": "clean.jpg", "width": 64, "height": 48}],
           "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}],
           "categories": [{"id": 1, "name": "spill"}]}
    path = tmp_path / "extra.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("train/_annotations.coco.json", json.dumps(doc))
        for name in ("train/a.jpg", "train/clean.jpg", "extra/b.jpg"):
            zf.writestr(name, _jpeg(np.full((48, 64, 3), 120, np.uint8)))
    listed = {im.name: im.listed for im in media_import.read_zip(path).images}
    assert listed == {"train/a.jpg": True, "train/clean.jpg": True, "extra/b.jpg": False}


def test_odd_and_tall_frames_measure_the_same_share(tmp_path: Path) -> None:
    """Area is a share: it should not depend on the frame's aspect ratio padding."""
    onnx = tmp_path / "m.onnx"
    _red_segmenter(onnx)
    seg = runtime.Segmenter(onnx, ["spill"], imgsz=64)
    for w, h in ((128, 96), (97, 301), (301, 97), (33, 33)):
        img = np.full((h, w, 3), 170, np.uint8)
        img[:, : w // 2] = (40, 60, 150)  # left half is spill
        share = seg.predict(img)["area"]["spill"]
        assert share == pytest.approx(0.5, abs=0.06), (w, h, share)
        assert seg.predict(np.full((h, w, 3), 170, np.uint8))["regions"] == []


def test_iou_metrics_with_no_object_pixels_anywhere() -> None:
    conf = np.zeros((3, 3), np.int64)
    conf[0, 0] = 100
    m = segment.iou_metrics(conf, ["spill", "oil"])
    assert m["miou"] == 0.0 and m["pixel_accuracy"] == 1.0
    assert m["per_class"]["spill"]["iou"] is None


def test_semantic_png_for_overlapping_classes_keeps_the_smaller_on_top(tmp_path: Path) -> None:
    from cognitix import export

    big = [[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]]
    small = [[0.4, 0.4, 0.6, 0.4, 0.6, 0.6, 0.4, 0.6]]
    rel = Path("masks") / "train" / "f000000.png"
    written = export._write_semantic_masks(tmp_path, [(rel, 50, 40, [(2, small), (1, big)]), None,
                                                      (Path("masks") / "val" / "f000001.png", 7, 5, [])])
    assert written == {"train": 1, "val": 1}
    png = cv2.imread(str(tmp_path / rel), cv2.IMREAD_UNCHANGED)
    assert png.shape == (40, 50) and png[20, 25] == 2 and png[2, 2] == 1
    empty = cv2.imread(str(tmp_path / "masks" / "val" / "f000001.png"), cv2.IMREAD_UNCHANGED)
    assert empty.shape == (5, 7) and not empty.any(), "an empty reviewed frame is an all-background PNG of its size"


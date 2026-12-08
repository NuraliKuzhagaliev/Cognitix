"""Photo projects: read images (single files or a .zip) and, if present, their labels in YOLO, COCO or Pascal VOC format.

Archives are treated as untrusted: members are never extracted by name; each image is decoded in memory and
re-encoded as JPEG into the project, so a member's path or content cannot write outside the project or smuggle
anything but pixels. Size, count and decompression ratio are capped (zip bombs).
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_IMAGES = 2000
MAX_IMAGE_BYTES = 40 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024
MAX_RATIO = 200  # uncompressed / compressed per member: higher means a crafted archive
MAX_LABEL_BYTES = 200 * 1024 * 1024
_CLASS_ID = re.compile(r"[^a-z0-9_]+")


class ImportError_(ValueError):
    """A readable reason the archive cannot be imported."""


@dataclass
class ImportedImage:
    name: str  # path inside the archive (display only, never used as a file path)
    member: str  # zip member to read the bytes from
    boxes: list[tuple[str, list[float]]] = field(default_factory=list)  # (class name as in the dataset, xyxy 0..1)
    # COCO only, parallel to `boxes`: (segmentation as in the file, COCO image width, height) or None for a box only
    segs: list[tuple[object, int, int] | None] = field(default_factory=list)
    # False for an image no COCO file names: it has no labels at all, so it must not count as a reviewed empty frame.
    listed: bool = True


@dataclass
class ImportPlan:
    images: list[ImportedImage]
    label_format: str | None  # "yolo" | "coco" | "voc" | None
    class_names: list[str]  # dataset class names in dataset order, only those that occur or are declared


def class_id(name: str) -> str:
    """Dataset class name -> Cognitix class id (a-z, 0-9, _), e.g. 'Hard Hat' -> 'hard_hat'."""
    cid = _CLASS_ID.sub("_", name.strip().lower()).strip("_")[:40]
    return cid or "object"


def decode_image(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None or arr.size == 0:
        raise ImportError_("not a readable image")
    return arr


def _safe_members(zf: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members, total = [], 0
    for m in zf.infolist():
        if m.is_dir():
            continue
        if m.flag_bits & 0x1:
            raise ImportError_("Encrypted archives are not supported.")
        total += m.file_size
        if total > MAX_UNCOMPRESSED_BYTES:
            raise ImportError_("The archive unpacks to more than 4 GB.")
        if m.compress_size and m.file_size / m.compress_size > MAX_RATIO and m.file_size > 10 * 1024 * 1024:
            raise ImportError_(f"Suspicious compression ratio in {PurePosixPath(m.filename).name}.")
        members.append(m)
    return members


def _read(zf: zipfile.ZipFile, m: zipfile.ZipInfo, limit: int) -> bytes:
    if m.file_size > limit:
        raise ImportError_(f"{PurePosixPath(m.filename).name} is too large.")
    with zf.open(m) as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ImportError_(f"{PurePosixPath(m.filename).name} is too large.")
    return data


def _yolo_names(zf: zipfile.ZipFile, members: list[zipfile.ZipInfo]) -> list[str] | None:
    import yaml

    for m in members:
        p = PurePosixPath(m.filename)
        if p.name in ("data.yaml", "data.yml", "dataset.yaml"):
            doc = yaml.safe_load(_read(zf, m, 1024 * 1024).decode("utf-8", "replace")) or {}
            names = doc.get("names") if isinstance(doc, dict) else None
            if isinstance(names, dict):
                return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
            if isinstance(names, list):
                return [str(n) for n in names]
    for m in members:
        if PurePosixPath(m.filename).name in ("classes.txt", "obj.names"):
            return [ln.strip() for ln in _read(zf, m, 1024 * 1024).decode("utf-8", "replace").splitlines() if ln.strip()]
    return None


def _label_key(path: PurePosixPath) -> str:
    """images/train/a.jpg and labels/train/a.txt share the key train/a."""
    parts = [p for p in path.parts[:-1] if p.lower() not in ("images", "labels", "img", "imgs")]
    return "/".join([*parts, path.stem]).lower()


def _parse_yolo(text: str, names: list[str]) -> list[tuple[str, list[float]]]:
    boxes = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        try:
            c, x, y, w, h = int(p[0]), *map(float, p[1:5])
        except ValueError:
            continue
        if not 0 <= c < len(names) or w <= 0 or h <= 0:
            continue
        box = [max(0.0, x - w / 2), max(0.0, y - h / 2), min(1.0, x + w / 2), min(1.0, y + h / 2)]
        if box[2] - box[0] > 0.002 and box[3] - box[1] > 0.002:
            boxes.append((names[c], [round(v, 5) for v in box]))
    return boxes


def _coco(zf: zipfile.ZipFile, members: list[zipfile.ZipInfo]) -> list[tuple[PurePosixPath, dict]]:
    """Every COCO annotation file in the archive with its folder: Roboflow writes one per split (train/, valid/,
    test/), each naming its images relative to itself."""
    docs = []
    for m in members:
        if PurePosixPath(m.filename).suffix.lower() != ".json":
            continue
        try:
            doc = json.loads(_read(zf, m, MAX_LABEL_BYTES))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(doc, dict) and {"images", "annotations", "categories"} <= doc.keys():
            docs.append((PurePosixPath(m.filename).parent, doc))
    return docs


def _norm(path: str) -> str:
    return posixpath.normpath(path).lower()


_XML_DECL = re.compile(rb"<!(DOCTYPE|ENTITY)", re.IGNORECASE)


def _voc_boxes(data: bytes) -> tuple[str, list[tuple[str, list[float]]]] | None:
    """One Pascal VOC annotation -> (image stem, boxes). None if the file is not a VOC annotation.

    DTDs and entities are refused before parsing (entity expansion, external entities): VOC files never need them.
    """
    if _XML_DECL.search(data):
        raise ImportError_("XML annotations with DOCTYPE or ENTITY declarations are not accepted.")
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return None
    if root.tag != "annotation":
        return None
    try:
        w = float(root.findtext("size/width") or 0)
        h = float(root.findtext("size/height") or 0)
    except ValueError:
        return None
    stem = PurePosixPath((root.findtext("filename") or "").strip()).stem.lower()
    boxes = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if not name or bb is None or w <= 0 or h <= 0:
            continue
        try:
            x1, y1, x2, y2 = (float(bb.findtext(k) or "nan") for k in ("xmin", "ymin", "xmax", "ymax"))
        except ValueError:
            continue
        # VOC pixel coordinates are 1-based and inclusive.
        box = [max(0.0, (x1 - 1) / w), max(0.0, (y1 - 1) / h), min(1.0, x2 / w), min(1.0, y2 / h)]
        if box[2] - box[0] > 0.002 and box[3] - box[1] > 0.002:
            boxes.append((name[:60], [round(v, 5) for v in box]))
    return stem, boxes


def _voc(zf: zipfile.ZipFile, members: list[zipfile.ZipInfo]) -> tuple[dict[str, list], list[str]] | None:
    labels: dict[str, list[tuple[str, list[float]]]] = {}
    names: list[str] = []
    for m in members:
        p = PurePosixPath(m.filename)
        if p.suffix.lower() != ".xml" or "__MACOSX" in m.filename:
            continue
        parsed = _voc_boxes(_read(zf, m, 10 * 1024 * 1024))
        if parsed is None:
            continue
        stem, boxes = parsed
        labels[stem or p.stem.lower()] = boxes
        labels.setdefault(p.stem.lower(), boxes)  # the file name usually matches the image even if <filename> differs
        for n, _ in boxes:
            if n not in names:
                names.append(n)
    return (labels, names) if labels else None


def read_zip(path: Path) -> ImportPlan:
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise ImportError_("The file is not a valid .zip archive.") from e
    with zf:
        members = _safe_members(zf)
        image_members = [m for m in members if PurePosixPath(m.filename).suffix.lower() in IMAGE_EXT
                         and not PurePosixPath(m.filename).name.startswith(".")
                         and "__MACOSX" not in m.filename]
        if not image_members:
            raise ImportError_("No images (.jpg, .png, .bmp, .webp) found in the archive.")
        if len(image_members) > MAX_IMAGES:
            raise ImportError_(f"The archive has {len(image_members)} images; the limit is {MAX_IMAGES} per project.")

        names = _yolo_names(zf, members)
        coco_docs = [] if names else _coco(zf, members)
        voc = None if names or coco_docs else _voc(zf, members)
        fmt = "yolo" if names else "coco" if coco_docs else "voc" if voc else None
        labels: dict[str, list[tuple[str, list[float]]]] = {}
        segs: dict[str, list[tuple[object, int, int] | None]] = {}
        if fmt == "yolo":
            assert names is not None
            for m in members:
                p = PurePosixPath(m.filename)
                if p.suffix.lower() == ".txt" and p.name not in ("classes.txt",):
                    labels[_label_key(p)] = _parse_yolo(_read(zf, m, 10 * 1024 * 1024).decode("utf-8", "replace"), names)
        elif fmt == "coco":
            names = []
            listed: set[str] = set()  # every image path the COCO files name, labelled or not
            for folder, doc in coco_docs:
                cats = {c["id"]: str(c["name"]) for c in doc["categories"] if isinstance(c, dict) and "id" in c}
                names += [n for n in cats.values() if n not in names]
                size = {}
                for im in doc["images"]:
                    if isinstance(im, dict) and "id" in im and "file_name" in im:
                        size[im["id"]] = (_norm((folder / str(im["file_name"])).as_posix()), im.get("width"),
                                          im.get("height"))
                        listed.add(size[im["id"]][0])
                for a in doc["annotations"]:
                    if not isinstance(a, dict) or a.get("image_id") not in size or a.get("category_id") not in cats:
                        continue
                    key, w, h = size[a["image_id"]]
                    bx = a.get("bbox") or []
                    try:
                        w, h = int(w), int(h)
                    except (TypeError, ValueError):
                        continue
                    if len(bx) != 4 or w < 1 or h < 1:
                        continue
                    x, y, bw, bh = map(float, bx)
                    box = [max(0.0, x / w), max(0.0, y / h), min(1.0, (x + bw) / w), min(1.0, (y + bh) / h)]
                    if box[2] - box[0] > 0.002 and box[3] - box[1] > 0.002:
                        labels.setdefault(key, []).append((cats[a["category_id"]], [round(v, 5) for v in box]))
                        seg = a.get("segmentation")
                        segs.setdefault(key, []).append((seg, w, h) if seg else None)

        elif fmt == "voc":
            assert voc is not None
            labels, names = voc

        # File name -> its labelled path, for COCO files that name images without the folder they sit in. Not for a
        # path another image of the archive has exactly, and None when two labelled folders share the name.
        image_paths = {_norm(PurePosixPath(m.filename).as_posix()) for m in image_members}
        name_count: dict[str, int] = {}
        for ip in image_paths:
            name_count[PurePosixPath(ip).name] = name_count.get(PurePosixPath(ip).name, 0) + 1
        by_name: dict[str, str | None] = {}
        for k in labels if fmt == "coco" else ():
            n = PurePosixPath(k).name
            if k in image_paths or name_count.get(n, 0) != 1:  # exact match, or two photos share the name: no guess
                continue
            by_name[n] = None if n in by_name else k
        listed_names = {PurePosixPath(k).name for k in listed} if fmt == "coco" else set()
        images = []
        for m in image_members:
            p = PurePosixPath(m.filename)
            in_coco = True
            if fmt == "coco":  # by path relative to the annotation file; by file name if the layout differs
                key = _norm(p.as_posix())
                key = key if key in listed else by_name.get(p.name.lower()) or key
                in_coco = key in listed or (name_count.get(p.name.lower(), 0) == 1 and p.name.lower() in listed_names)
            else:
                key = _label_key(p) if fmt == "yolo" else p.stem.lower()
            found = labels.get(key, [])
            images.append(ImportedImage(name=str(p), member=m.filename, boxes=found,
                                        segs=segs.get(key, []) if fmt == "coco" else [None] * len(found),
                                        listed=in_coco))
    used = [n for n in (names or []) if any(c == n for im in images for c, _ in im.boxes)]
    return ImportPlan(images=_stable_order(images), label_format=fmt, class_names=used)


def iter_image_bytes(path: Path, plan: ImportPlan):
    """Yield (image, bytes) with one open archive."""
    with zipfile.ZipFile(path) as zf:
        for im in plan.images:
            yield im, _read(zf, zf.getinfo(im.member), MAX_IMAGE_BYTES)


def _stable_order(images: list[ImportedImage]) -> list[ImportedImage]:
    """A deterministic shuffle by name, so the time-block train/val split of photo sets is not biased by naming."""
    return sorted(images, key=lambda im: hashlib.sha1(im.name.encode()).hexdigest())

"""Annotation extraction and dependency-free symmetric bounding-box crops."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET
import zipfile

BBOXES_SCHEMA_VERSION = 1
DEFAULT_SCALE_RANGE = (1.5, 6.0)
DEFAULT_RATIO_RANGE = (0.85, 1.18)
DEFAULT_MIN_CROP_PX = 64
DEFAULT_ROAD_Y_RANGE = (0.35, 0.95)


def compute_symmetric_crop_box(img_w: int, img_h: int, norm_box: Sequence[float], *,
                               scale_range: tuple[float, float] = DEFAULT_SCALE_RANGE,
                               ratio_range: tuple[float, float] = DEFAULT_RATIO_RANGE,
                               min_crop_px: int = DEFAULT_MIN_CROP_PX,
                               rng: random.Random | None = None) -> tuple[int, int, int, int]:
    if img_w <= 0 or img_h <= 0 or len(norm_box) != 4:
        raise ValueError("Invalid image dimensions or bounding box")
    x1, y1, x2, y2 = map(float, norm_box)
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("Bounding box must be normalized and non-empty")
    if not (1 <= scale_range[0] <= scale_range[1] and 0 < ratio_range[0] <= ratio_range[1] and min_crop_px > 0):
        raise ValueError("Invalid crop parameters")
    rng = rng or random
    bx1, by1 = math.floor(x1 * img_w), math.floor(y1 * img_h)
    bx2, by2 = math.ceil(x2 * img_w), math.ceil(y2 * img_h)
    bw, bh = bx2 - bx1, by2 - by1
    base = max(min(min_crop_px, img_w, img_h), rng.uniform(*scale_range) * max(bw, bh))
    aspect = rng.uniform(*ratio_range)
    minimum = min(min_crop_px, img_w, img_h)
    height = max(base / math.sqrt(aspect), bh, bw / aspect, minimum, minimum / aspect)
    width = height * aspect
    crop_w = min(img_w, max(bw, math.ceil(width)))
    crop_h = min(img_h, max(bh, math.ceil(height)))
    left = rng.randint(max(0, bx2 - crop_w), min(img_w - crop_w, bx1))
    top = rng.randint(max(0, by2 - crop_h), min(img_h - crop_h, by1))
    return left, top, left + crop_w, top + crop_h


def _interpolate(values: Sequence[float], position: float) -> float:
    pos = position * (len(values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return float(values[lo]) * (hi - pos) + float(values[hi]) * (pos - lo) if lo != hi else float(values[lo])


class SymmetricBBoxCropper:
    def __init__(self, bboxes_index: Mapping[str, Any], *, prob: float = 0.5,
                 scale_range: tuple[float, float] = DEFAULT_SCALE_RANGE,
                 ratio_range: tuple[float, float] = DEFAULT_RATIO_RANGE,
                 min_crop_px: int = DEFAULT_MIN_CROP_PX,
                 road_y_range: tuple[float, float] = DEFAULT_ROAD_Y_RANGE,
                 seed: int | None = None):
        if not (0 <= prob <= 1 and 1 <= scale_range[0] <= scale_range[1] and
                0 < ratio_range[0] <= ratio_range[1] and min_crop_px > 0 and
                0 <= road_y_range[0] < road_y_range[1] <= 1):
            raise ValueError("Invalid cropper parameters")
        self.index, self.prob, self.scale_range, self.ratio_range = bboxes_index, prob, scale_range, ratio_range
        self.min_crop_px, self.road_y_range, self.rng = min_crop_px, road_y_range, random.Random(seed)

    def sample_crop_box(self, rel_path: str, img_w: int, img_h: int, *, label: int | None = None,
                        source: str | None = None, rng: random.Random | None = None) -> tuple[tuple[int, int, int, int], str] | None:
        rng = rng or self.rng
        sample = self.index.get("samples", {}).get(rel_path.replace("\\", "/"), {})
        label = sample.get("label") if label is None else label
        if label == 1:
            boxes, mode = sample.get("pothole_boxes", []), "pothole_bbox"
            if not boxes:
                return None
            box = rng.choice(boxes)
        elif label == 0:
            boxes = sample.get("normal_boxes", [])
            if boxes:
                box, mode = rng.choice(boxes), "normal_object_bbox"
            else:
                quantiles = self.index.get("train_pothole_side_quantiles") or [0.04 + 0.31 * i / 100 for i in range(101)]
                side = min(float(_interpolate(quantiles, rng.random())), 0.9, self.road_y_range[1] - self.road_y_range[0])
                side = max(side, 1e-9)
                x = rng.uniform(0.05, 0.95 - side)
                y = rng.uniform(self.road_y_range[0], self.road_y_range[1] - side)
                box, mode = (x, y, x + side, y + side), "normal_road_pseudo"
        else:
            return None
        self.last_sample_box = tuple(box)
        return compute_symmetric_crop_box(img_w, img_h, box, scale_range=self.scale_range,
                                          ratio_range=self.ratio_range, min_crop_px=self.min_crop_px, rng=rng), mode

    def __call__(self, img: Any, record: Any, *, force: bool = False) -> tuple[Any, bool]:
        if not force and self.rng.random() >= self.prob:
            return img, False
        result = self.sample_crop_box(record.path, img.width, img.height, label=record.label, source=record.source)
        return (img.crop(result[0]), True) if result else (img, False)


def load_bboxes_index(bboxes_path: Path) -> dict[str, Any]:
    payload = json.loads(Path(bboxes_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != BBOXES_SCHEMA_VERSION or not isinstance(payload.get("samples"), dict):
        raise ValueError("Invalid bbox index schema or samples")
    q = payload.get("train_pothole_side_quantiles")
    if not isinstance(q, list) or len(q) != 101 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < v <= 1 for v in q) or any(a > b for a, b in zip(q, q[1:])):
        raise ValueError("Invalid train pothole side quantiles")
    return payload


def _box(x: float, y: float, w: float, h: float, width: float, height: float) -> list[float] | None:
    if not all(math.isfinite(v) for v in (x, y, w, h, width, height)) or min(w, h, width, height) <= 0:
        return None
    x1, y1 = max(0., min(width, x)) / width, max(0., min(height, y)) / height
    x2, y2 = max(0., min(width, x + w)) / width, max(0., min(height, y + h)) / height
    return [x1, y1, x2, y2] if x1 < x2 and y1 < y2 else None


def _basename(value: str) -> str:
    return PurePosixPath(value.replace("\\", "/")).name


def extract_manifest_bboxes(manifest_path: Path, data_dir: Path, *, aihub_labels_dir: Path | None = None,
                            rdd_raw_dir: Path | None = None, output_path: Path | None = None) -> dict[str, Any]:
    from roadcls.data import compute_dataset_id, load_manifest
    from roadcls.config import atomic_write_json
    records = load_manifest(Path(manifest_path))
    samples = {r.path: {"label": int(r.label), "source": r.source, "split": r.split,
                        "pothole_boxes": [], "normal_boxes": [], "normal_box_types": []} for r in records}
    by_name: dict[str, list[Any]] = {}
    for rec in records:
        if rec.orig_file:
            by_name.setdefault(_basename(rec.orig_file), []).append(rec)
    matched: dict[str, set[str]] = {"aihub": set(), "rdd2022": set()}

    def add(rec: Any, kind: str, box: list[float] | None) -> None:
        if box is None:
            return
        sample = samples[rec.path]
        if kind in ("Pothole", "D40"):
            if box not in sample["pothole_boxes"]:
                sample["pothole_boxes"].append(box)
        elif kind in ("Manhole", "Filled pothole", "D00", "D10", "D20"):
            if (box, kind) not in list(zip(sample["normal_boxes"], sample["normal_box_types"])):
                sample["normal_boxes"].append(box)
                sample["normal_box_types"].append(kind)

    def parse_aihub(data: Any) -> None:
        if not isinstance(data, dict) or not isinstance(data.get("images"), dict):
            return
        info = data["images"]
        try:
            width, height = float(info["width"]), float(info["height"])
            name = _basename(info["file_name"])
        except (KeyError, TypeError, ValueError):
            return
        categories = {c.get("id"): c.get("name") for c in data.get("categories", []) if isinstance(c, dict)}
        annotations = data.get("annotations", [])
        if not isinstance(annotations, list):
            return
        candidates = [r for r in by_name.get(name, []) if r.source == "aihub"]
        for ann in annotations:
            if not isinstance(ann, dict) or categories.get(ann.get("category_id")) not in ("Pothole", "Manhole", "Filled pothole"):
                continue
            try:
                box = _box(*map(float, ann["bbox"]), width, height)
            except (KeyError, TypeError, ValueError):
                continue
            for rec in candidates:
                matched["aihub"].add(rec.path)
                add(rec, categories[ann["category_id"]], box)

    aihub = Path(aihub_labels_dir) if aihub_labels_dir is not None else Path(data_dir) / "aihub"
    if aihub.is_dir():
        for path in sorted(aihub.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() == ".json":
                try:
                    parse_aihub(json.loads(path.read_text(encoding="utf-8-sig")))
                except (OSError, ValueError):
                    continue
            elif path.suffix.lower() == ".zip":
                try:
                    with zipfile.ZipFile(path) as archive:
                        for name in sorted(archive.namelist()):
                            if name.lower().endswith(".json"):
                                try:
                                    parse_aihub(json.loads(archive.read(name).decode("utf-8-sig")))
                                except (ValueError, UnicodeError, KeyError):
                                    continue
                except (OSError, zipfile.BadZipFile):
                    continue

    rdd = Path(rdd_raw_dir) if rdd_raw_dir is not None else Path(data_dir) / "rdd2022_raw"
    if rdd.is_dir():
        from roadcls.rdd2022 import _load_yolo_class_names, RDD_DEFAULT_YOLO_CLASSES
        class_names = _load_yolo_class_names(rdd, RDD_DEFAULT_YOLO_CLASSES)
        stems: dict[str, list[Any]] = {}
        for rec in records:
            if rec.source == "rdd2022" and rec.orig_file:
                stems.setdefault(Path(_basename(rec.orig_file)).stem, []).append(rec)
        for path in sorted(rdd.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in (".xml", ".txt") or path.stem not in stems:
                continue
            candidates = stems[path.stem]
            # Country disambiguates repeated RDD filenames when available.
            path_parts = {p.casefold() for p in path.parts}
            country_matches = [r for r in candidates if r.country and r.country.casefold() in path_parts]
            if country_matches:
                candidates = country_matches
            try:
                if path.suffix.lower() == ".xml":
                    root = ET.parse(path).getroot()
                    width, height = float(root.findtext("size/width", "0")), float(root.findtext("size/height", "0"))
                    entries = []
                    for obj in root.findall("object"):
                        b = obj.find("bndbox")
                        if b is None:
                            continue
                        x1, y1, x2, y2 = (float(b.findtext(k, "nan")) for k in ("xmin", "ymin", "xmax", "ymax"))
                        entries.append((obj.findtext("name", ""), _box(x1, y1, x2-x1, y2-y1, width, height)))
                else:
                    entries = []
                    for line in path.read_text(encoding="utf-8-sig").splitlines():
                        fields = line.split()
                        if len(fields) != 5:
                            continue
                        cls = int(fields[0]); xc, yc, w, h = map(float, fields[1:])
                        if 0 <= cls < len(class_names):
                            entries.append((class_names[cls], _box(xc-w/2, yc-h/2, w, h, 1., 1.)))
                for rec in candidates:
                    matched["rdd2022"].add(rec.path)
                    for kind, box in entries:
                        add(rec, kind, box)
            except (OSError, ValueError, ET.ParseError):
                continue
    sizes = sorted(max(b[2]-b[0], b[3]-b[1]) for r in records if r.split == "train" and r.label == 1 for b in samples[r.path]["pothole_boxes"])
    quantiles = [_interpolate(sizes, i / 100) for i in range(101)] if sizes else [0.04 + 0.31 * i / 100 for i in range(101)]
    stats = {"total_records": len(records), "matched_aihub": len(matched["aihub"]), "matched_rdd2022": len(matched["rdd2022"]),
             "pothole_samples_with_boxes": sum(r.label == 1 and bool(samples[r.path]["pothole_boxes"]) for r in records),
             "normal_samples_with_boxes": sum(r.label == 0 and bool(samples[r.path]["normal_boxes"]) for r in records),
             "normal_samples_pseudo_only": sum(r.label == 0 and not samples[r.path]["normal_boxes"] for r in records),
             "train_pothole_box_count": len(sizes)}
    payload = {"schema_version": BBOXES_SCHEMA_VERSION, "dataset_id": compute_dataset_id(records),
               "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(), "stats": stats,
               "train_pothole_side_quantiles": quantiles, "samples": samples}
    if output_path is not None:
        atomic_write_json(Path(output_path), payload)
    return payload

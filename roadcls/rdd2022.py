"""RDD2022 dataset discovery, label validation, and Kaggle download adapter."""

from __future__ import annotations

import base64
import json
import math
import ntpath
import os
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image, ImageOps, UnidentifiedImageError

from roadcls.acquisition import ordered_map
from roadcls.aihub_client import check_disk_space, human_bytes, safe_extract_zip
from roadcls.config import ROOT, atomic_write_json
from roadcls.progress import ProgressReporter, ensure_progress

RDD_DATASET_SLUG = "aliabdelmenam/rdd-2022"
RDD_POTHOLE_CLASSES = {"D40"}
RDD_CRACK_CLASSES = {"D00", "D10", "D20"}
RDD_DEFAULT_YOLO_CLASSES: tuple[str, ...] = ("D00", "D10", "D20", "D40")
RDD_LICENSE_NOTICE = (
    "RDD2022 (Kaggle dataset: aliabdelmenam/rdd-2022; Crowdsensing-based Road Damage Detection "
    "Challenge / Arya et al.). Verify dataset license terms and attribution requirements before "
    "external redistribution; unlabeled test images are excluded."
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_COUNTRY_ALIASES = {
    "japan": "Japan",
    "india": "India",
    "czech": "Czech",
    "norway": "Norway",
    "united_states": "United_States",
    "united states": "United_States",
    "usa": "United_States",
    "us": "United_States",
    "china_motorbike": "China_MotorBike",
    "china motorbike": "China_MotorBike",
    "china_drone": "China_Drone",
    "china drone": "China_Drone",
}
_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "test1": "test",
    "test2": "test",
    "testing": "test",
}


def _extract_country_and_split(rel_path: Path) -> tuple[str | None, str | None]:
    """Infer RDD2022 country and original split from relative path segments and filename."""
    parts = rel_path.parts[:-1]
    stem = rel_path.stem
    country: str | None = None
    orig_split: str | None = None

    for part in parts:
        norm = part.strip().lower().replace("-", "_")
        if norm in _COUNTRY_ALIASES and country is None:
            country = _COUNTRY_ALIASES[norm]
        elif norm.replace("_", " ") in _COUNTRY_ALIASES and country is None:
            country = _COUNTRY_ALIASES[norm.replace("_", " ")]
        if norm in _SPLIT_ALIASES and orig_split is None:
            orig_split = _SPLIT_ALIASES[norm]

    if country is None:
        stem_lower = stem.lower()
        for key, canonical in sorted(_COUNTRY_ALIASES.items(), key=lambda kv: -len(kv[0])):
            prefix = key.replace(" ", "_") + "_"
            if stem_lower.startswith(prefix):
                country = canonical
                break

    return country, orig_split


def _load_yolo_class_names(rdd_dir: Path, default_names: Sequence[str]) -> tuple[str, ...]:
    """Read class mapping from classes.txt or data.yaml when available, else return default_names."""
    classes_txt = rdd_dir / "classes.txt"
    if classes_txt.is_file():
        lines = [line.strip() for line in classes_txt.read_text(encoding="utf-8", errors="replace").splitlines()]
        names = tuple(line for line in lines if line and not line.startswith("#"))
        if names:
            return names

    for yaml_name in ("data.yaml", "dataset.yaml", "rdd.yaml"):
        yaml_path = rdd_dir / yaml_name
        if not yaml_path.is_file():
            continue
        text = yaml_path.read_text(encoding="utf-8", errors="replace")
        # Support inline list: names: ['D00', 'D10', 'D20', 'D40']
        inline_match = re.search(r"(?m)^\s*names\s*:\s*\[([^\]]+)\]", text)
        if inline_match:
            items = [tok.strip().strip("'\"") for tok in inline_match.group(1).split(",")]
            cleaned = tuple(tok for tok in items if tok)
            if cleaned:
                return cleaned
        # Support block list or indexed map under names:
        lines = text.splitlines()
        in_names = False
        collected: list[tuple[int, str]] = []
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if re.match(r"^names\s*:\s*$", stripped):
                in_names = True
                continue
            if in_names:
                if not line.startswith((" ", "\t", "-")):
                    break
                list_item = re.match(r"^-\s*(.+)$", stripped)
                if list_item:
                    collected.append((len(collected), list_item.group(1).strip().strip("'\"")))
                    continue
                map_item = re.match(r"^(\d+)\s*:\s*(.+)$", stripped)
                if map_item:
                    collected.append((int(map_item.group(1)), map_item.group(2).strip().strip("'\"")))
        if collected:
            max_idx = max(idx for idx, _ in collected)
            arr = [""] * (max_idx + 1)
            for idx, name in collected:
                arr[idx] = name
            if all(arr):
                return tuple(arr)

    return tuple(default_names)


def _find_annotation_files(img_path: Path, rdd_dir: Path) -> tuple[Path | None, Path | None]:
    """Locate matching Pascal VOC XML and/or YOLO TXT annotation files for an image."""
    rel = img_path.relative_to(rdd_dir)
    parts = list(rel.parts)
    stem = img_path.stem

    xml_candidates: list[Path] = []
    txt_candidates: list[Path] = []

    image_indices = [i for i, p in enumerate(parts[:-1]) if p.lower() == "images"]
    if image_indices:
        idx = image_indices[-1]
        prefix = rdd_dir.joinpath(*parts[:idx]) if idx > 0 else rdd_dir
        tail = parts[idx + 1 : -1]
        xml_candidates.extend(
            [
                prefix / "annotations" / "xmls" / Path(*tail, f"{stem}.xml"),
                prefix / "annotations" / Path(*tail, f"{stem}.xml"),
                prefix / "xmls" / Path(*tail, f"{stem}.xml"),
            ]
        )
        txt_candidates.append(prefix / "labels" / Path(*tail, f"{stem}.txt"))

    xml_candidates.extend(
        [
            img_path.parent.parent / "annotations" / "xmls" / f"{stem}.xml",
            img_path.parent.parent / "annotations" / f"{stem}.xml",
            img_path.parent.parent / "xmls" / f"{stem}.xml",
            img_path.with_suffix(".xml"),
        ]
    )
    txt_candidates.extend(
        [
            img_path.parent.parent / "labels" / f"{stem}.txt",
            img_path.with_suffix(".txt"),
        ]
    )

    xml_path = next((p for p in xml_candidates if p.is_file()), None)
    txt_path = next((p for p in txt_candidates if p.is_file()), None)
    return xml_path, txt_path


def _read_image_dimensions(img_path: Path) -> tuple[int, int] | None:
    """Verify image is readable and non-empty; return oriented (width, height) or None."""
    try:
        with Image.open(img_path) as im:
            im.load()
            raw_w, raw_h = im.size
            if raw_w <= 0 or raw_h <= 0:
                return None
            im = ImageOps.exif_transpose(im)
            width, height = im.size
        if width <= 0 or height <= 0:
            return None
        return int(width), int(height)
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def _parse_voc_xml_structure(xml_path: Path) -> tuple[list[tuple[str, tuple[float, float, float, float] | None]], bool]:
    """Parse XML structure before reading image dimensions; returns (objects, valid)."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except (ET.ParseError, OSError, UnicodeDecodeError):
        return [], False

    if root.tag.lower() != "annotation":
        return [], False

    objects: list[tuple[str, tuple[float, float, float, float] | None]] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        if name_el is None or not (name_el.text and name_el.text.strip()):
            return [], False
        cls_name = name_el.text.strip()
        box_el = obj.find("bndbox")
        if box_el is None:
            if cls_name in RDD_POTHOLE_CLASSES:
                return [], False
            objects.append((cls_name, None))
            continue
        coords: list[float] = []
        for tag in ("xmin", "ymin", "xmax", "ymax"):
            val_el = box_el.find(tag)
            if val_el is None or val_el.text is None:
                return [], False
            try:
                val = float(val_el.text.strip())
            except ValueError:
                return [], False
            if not math.isfinite(val):
                return [], False
            coords.append(val)
        xmin, ymin, xmax, ymax = coords
        if xmax <= xmin or ymax <= ymin:
            return [], False
        objects.append((cls_name, (xmin, ymin, xmax, ymax)))
    return objects, True


def _eval_voc_objects(
    objects: Sequence[tuple[str, tuple[float, float, float, float] | None]],
    width: int,
    height: int,
) -> tuple[int, list[float], bool, bool]:
    """Compute pothole ratios and crack presence against image dimensions."""
    pothole_ratios: list[float] = []
    has_crack = False
    img_area = float(width * height)
    if img_area <= 0:
        return 0, [], False, False

    for cls_name, box in objects:
        if cls_name in RDD_CRACK_CLASSES:
            has_crack = True
        if box is not None:
            xmin, ymin, xmax, ymax = box
            cx1 = max(0.0, min(float(width), xmin))
            cy1 = max(0.0, min(float(height), ymin))
            cx2 = max(0.0, min(float(width), xmax))
            cy2 = max(0.0, min(float(height), ymax))
            clipped_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
            if clipped_area <= 0.0 and cls_name in RDD_POTHOLE_CLASSES:
                return 0, [], False, False
            if cls_name in RDD_POTHOLE_CLASSES:
                ratio = min(1.0, max(0.0, clipped_area / img_area))
                pothole_ratios.append(ratio)
        elif cls_name in RDD_POTHOLE_CLASSES:
            return 0, [], False, False

    label = 1 if pothole_ratios else 0
    return label, pothole_ratios, has_crack, True


def _parse_yolo_txt(
    txt_path: Path,
    class_names: Sequence[str],
) -> tuple[int, list[float], bool, bool]:
    """Parse YOLO TXT annotations; empty file is valid label=0."""
    try:
        raw = txt_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return 0, [], False, False

    pothole_ratios: list[float] = []
    has_crack = False
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if len(tokens) < 5:
            return 0, [], False, False
        try:
            cls_id = int(tokens[0])
            xc, yc, bw, bh = (float(tok) for tok in tokens[1:5])
        except ValueError:
            return 0, [], False, False
        if not all(math.isfinite(v) for v in (xc, yc, bw, bh)):
            return 0, [], False, False
        if cls_id < 0 or cls_id >= len(class_names):
            return 0, [], False, False
        if bw <= 0.0 or bh <= 0.0 or bw > 1.05 or bh > 1.05 or xc < -0.05 or xc > 1.05 or yc < -0.05 or yc > 1.05:
            return 0, [], False, False

        x1 = max(0.0, min(1.0, xc - bw / 2.0))
        y1 = max(0.0, min(1.0, yc - bh / 2.0))
        x2 = max(0.0, min(1.0, xc + bw / 2.0))
        y2 = max(0.0, min(1.0, yc + bh / 2.0))
        area_ratio = min(1.0, max(0.0, max(0.0, x2 - x1) * max(0.0, y2 - y1)))
        if area_ratio <= 0.0:
            return 0, [], False, False

        cls_name = class_names[cls_id]
        if cls_name in RDD_POTHOLE_CLASSES:
            pothole_ratios.append(area_ratio)
        elif cls_name in RDD_CRACK_CLASSES:
            has_crack = True

    label = 1 if pothole_ratios else 0
    return label, pothole_ratios, has_crack, True


def _scan_rdd_files_fast(root: Path) -> dict[str, int]:
    """Fast single-pass os.scandir inventory returning {rel_posix: size_bytes}."""
    inventory: dict[str, int] = {}
    stack: list[tuple[str, str]] = [(str(root), "")]
    while stack:
        cur_dir, rel_prefix = stack.pop()
        try:
            with os.scandir(cur_dir) as entries:
                for entry in entries:
                    name = entry.name
                    if name in (".kaggle_download", ".rdd2022_source_meta.json", "__MACOSX") or name.startswith(".kaggle_tmp_"):
                        continue
                    rel = f"{rel_prefix}/{name}" if rel_prefix else name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append((entry.path, rel))
                        elif entry.is_file(follow_symlinks=False):
                            inventory[rel] = int(entry.stat(follow_symlinks=False).st_size)
                    except OSError:
                        continue
        except OSError:
            continue
    return inventory


def _inspect_rdd2022_image(
    img_path: Path,
    rdd_root: Path,
    effective_classes: tuple[str, ...],
) -> tuple[str, dict[str, Any] | None]:
    """Validate annotation + image dimensions for a single RDD2022 image."""
    xml_path, txt_path = _find_annotation_files(img_path, rdd_root)
    if xml_path is None and txt_path is None:
        return "excluded_missing_label", None

    xml_objects: list[tuple[str, tuple[float, float, float, float] | None]] | None = None
    if xml_path is not None:
        xml_objects, xml_ok = _parse_voc_xml_structure(xml_path)
        if not xml_ok:
            return "excluded_invalid_label", None

    txt_parsed: tuple[int, list[float], bool, bool] | None = None
    if txt_path is not None:
        txt_parsed = _parse_yolo_txt(txt_path, effective_classes)
        if not txt_parsed[3]:
            return "excluded_invalid_label", None

    dims = _read_image_dimensions(img_path)
    if dims is None:
        return "excluded_unreadable_image", None
    orig_width, orig_height = dims

    xml_parsed: tuple[int, list[float], bool, bool] | None = None
    if xml_objects is not None:
        xml_parsed = _eval_voc_objects(xml_objects, orig_width, orig_height)
        if not xml_parsed[3]:
            return "excluded_invalid_label", None

    if xml_parsed is not None and txt_parsed is not None:
        if xml_parsed[0] != txt_parsed[0]:
            return "excluded_invalid_label", None
        chosen_label, pothole_ratios, has_crack, _ = xml_parsed
        has_crack = has_crack or txt_parsed[2]
        ann_path = xml_path
        ann_fmt = "xml"
    elif xml_parsed is not None:
        chosen_label, pothole_ratios, has_crack, _ = xml_parsed
        ann_path = xml_path
        ann_fmt = "xml"
    else:
        assert txt_parsed is not None
        chosen_label, pothole_ratios, has_crack, _ = txt_parsed
        ann_path = txt_path
        ann_fmt = "txt"

    rel = img_path.relative_to(rdd_root)
    country, orig_split = _extract_country_and_split(rel)
    group = f"rdd2022:{country or 'unknown'}:{orig_split or 'unknown'}:{img_path.stem}"
    pothole_count = len(pothole_ratios)
    max_ratio = float(max(pothole_ratios)) if pothole_ratios else 0.0

    return "kept", {
        "source": "rdd2022",
        "image_path": img_path,
        "orig_file": rel.as_posix(),
        "orig_zip": None,
        "orig_filekey": None,
        "orig_split": orig_split,
        "country": country,
        "drive": None,
        "group": group,
        "label": int(chosen_label),
        "orig_width": orig_width,
        "orig_height": orig_height,
        "weather": None,
        "daytime": None,
        "road_type": None,
        "has_manhole": None,
        "has_filled": None,
        "has_crack": bool(has_crack),
        "pothole_count": pothole_count,
        "max_pothole_area_ratio": max_ratio,
        "annotation_path": ann_path.relative_to(rdd_root).as_posix() if ann_path else None,
        "annotation_format": ann_fmt,
    }


def discover_rdd2022_samples(
    rdd_dir: Path,
    *,
    yolo_class_names: Sequence[str] = RDD_DEFAULT_YOLO_CLASSES,
    progress: ProgressReporter | None = None,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Discover RDD2022 samples (VOC XML or YOLO TXT), excluding missing/invalid labels and bad images."""
    rdd_root = Path(rdd_dir)
    if not rdd_root.is_dir():
        raise FileNotFoundError(f"RDD2022 directory does not exist: {rdd_root}")

    effective_classes = tuple(yolo_class_names)
    if effective_classes == RDD_DEFAULT_YOLO_CLASSES:
        effective_classes = _load_yolo_class_names(rdd_root, effective_classes)

    stats: dict[str, int] = {
        "total_images": 0,
        "kept": 0,
        "positive": 0,
        "normal": 0,
        "excluded_missing_label": 0,
        "excluded_invalid_label": 0,
        "excluded_unreadable_image": 0,
    }
    samples: list[dict[str, Any]] = []

    image_paths: list[Path] = []
    stack: list[Path] = [rdd_root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as entries:
                for entry in entries:
                    name = entry.name
                    if name.startswith(".") or name == "__MACOSX":
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False) and Path(name).suffix.lower() in IMAGE_EXTS:
                            image_paths.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    image_paths.sort()

    reporter = ensure_progress(progress)
    if workers > 1 and len(image_paths) > 1:
        inspected = ordered_map(
            lambda p: _inspect_rdd2022_image(p, rdd_root, effective_classes),
            image_paths,
            workers,
        )
        iterable = reporter.track(inspected, total=len(image_paths), desc="RDD2022 scan", unit="images")
    else:
        inspected = None
        iterable = (
            _inspect_rdd2022_image(img_path, rdd_root, effective_classes)
            for img_path in reporter.track(image_paths, desc="RDD2022 scan", unit="images")
        )

    try:
        for outcome, sample in iterable:
            stats["total_images"] += 1
            if outcome != "kept" or sample is None:
                stats[outcome] += 1
                continue
            samples.append(sample)
            stats["kept"] += 1
            if sample["label"] == 1:
                stats["positive"] += 1
            else:
                stats["normal"] += 1
    finally:
        if inspected is not None:
            inspected.close()

    return samples, stats


def _load_dotenv_values(project_root: Path = ROOT) -> dict[str, str]:
    """Parse KEY=VALUE pairs strictly from project_root/.env without exposing secret values."""
    env_file = Path(project_root) / ".env"
    if not env_file.is_file():
        return {}
    values: dict[str, str] = {}
    try:
        content = env_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        name, sep, value = line.partition("=")
        if not sep:
            continue
        key = name.strip()
        val = value.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key and val:
            values[key] = val
    return values


def _resolve_kaggle_credentials(project_root: Path = ROOT) -> dict[str, str]:
    """Resolve Kaggle credentials from os.environ, project_root/.env, or kaggle.json."""
    dotenv = _load_dotenv_values(project_root)

    def _get_var(name: str) -> str:
        env_val = os.environ.get(name, "").strip()
        if env_val:
            return env_val
        return dotenv.get(name, "").strip()

    creds: dict[str, str] = {}
    config_dir_val = _get_var("KAGGLE_CONFIG_DIR")
    if config_dir_val:
        creds["KAGGLE_CONFIG_DIR"] = config_dir_val

    api_token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    env_username = os.environ.get("KAGGLE_USERNAME", "").strip()
    env_key = os.environ.get("KAGGLE_KEY", "").strip()
    if api_token:
        creds["KAGGLE_API_TOKEN"] = api_token
        return creds
    if env_username and env_key:
        creds["KAGGLE_USERNAME"] = env_username
        creds["KAGGLE_KEY"] = env_key
        return creds

    dotenv_token = dotenv.get("KAGGLE_API_TOKEN", "").strip()
    dotenv_username = dotenv.get("KAGGLE_USERNAME", "").strip()
    dotenv_key = dotenv.get("KAGGLE_KEY", "").strip()
    if dotenv_token:
        creds["KAGGLE_API_TOKEN"] = dotenv_token
        return creds
    if dotenv_username and dotenv_key:
        creds["KAGGLE_USERNAME"] = dotenv_username
        creds["KAGGLE_KEY"] = dotenv_key
        return creds

    config_dir = Path(config_dir_val) if config_dir_val else (Path.home() / ".kaggle")
    kaggle_json = config_dir / "kaggle.json"
    if kaggle_json.is_file():
        try:
            payload = json.loads(kaggle_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("Invalid Kaggle configuration file (~/.kaggle/kaggle.json).") from exc
        if isinstance(payload, dict):
            tok = str(payload.get("token", "") or "").strip()
            if tok:
                creds["KAGGLE_API_TOKEN"] = tok
                return creds
            user = str(payload.get("username", "") or "").strip()
            kval = str(payload.get("key", "") or "").strip()
            if user and kval:
                creds["KAGGLE_USERNAME"] = user
                creds["KAGGLE_KEY"] = kval
                return creds

    raise RuntimeError(
        "Kaggle credentials not found. Set KAGGLE_API_TOKEN or KAGGLE_USERNAME+KAGGLE_KEY "
        "in the environment or project .env file, or configure ~/.kaggle/kaggle.json."
    )


def _resolve_kaggle_auth_header(project_root: Path = ROOT) -> dict[str, str]:
    """Build Kaggle HTTP Authorization header from resolved credentials without exposing secrets."""
    creds = _resolve_kaggle_credentials(project_root)
    if creds.get("KAGGLE_API_TOKEN"):
        return {"Authorization": f"Bearer {creds['KAGGLE_API_TOKEN']}"}
    username = creds.get("KAGGLE_USERNAME", "")
    key = creds.get("KAGGLE_KEY", "")
    if username and key:
        raw = f"{username}:{key}".encode("utf-8")
        return {"Authorization": f"Basic {base64.b64encode(raw).decode('ascii')}"}
    raise RuntimeError(
        "Kaggle credentials not found. Set KAGGLE_API_TOKEN or KAGGLE_USERNAME+KAGGLE_KEY "
        "in the environment or project .env file, or configure ~/.kaggle/kaggle.json."
    )


def _fetch_kaggle_dataset_metadata(dataset_slug: str, auth_headers: dict[str, str]) -> dict[str, Any]:
    """Query Kaggle API metadata for availability and license information."""
    owner, _, name = dataset_slug.partition("/")
    if not owner or not name:
        raise ValueError(f"Invalid Kaggle dataset slug: {dataset_slug!r}")
    meta_url = f"https://www.kaggle.com/api/v1/datasets/view/{owner}/{name}"
    req = Request(meta_url, headers={**auth_headers, "User-Agent": "roadcls/1.0"})
    try:
        with urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return data if isinstance(data, dict) else {}
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise RuntimeError(
                f"Kaggle authentication or dataset terms acceptance failed for {dataset_slug} (HTTP {exc.code})."
            ) from exc
        if exc.code == 404:
            raise RuntimeError(f"Kaggle dataset not found: {dataset_slug} (HTTP 404).") from exc
        return {}
    except (OSError, json.JSONDecodeError):
        return {}


def _download_via_rest_v1(
    dataset_slug: str,
    auth_headers: dict[str, str],
    tmp_zip: Path,
    out_dir: Path,
    *,
    progress: ProgressReporter | None = None,
) -> None:
    owner, _, name = dataset_slug.partition("/")
    if not owner or not name:
        raise ValueError(f"Invalid Kaggle dataset slug: {dataset_slug!r}")
    download_url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{name}"
    req = Request(download_url, headers={**auth_headers, "User-Agent": "roadcls/1.0"})
    reporter = ensure_progress(progress)
    try:
        with urlopen(req, timeout=300) as resp:
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in content_type or "application/json" in content_type:
                raise RuntimeError(
                    f"Kaggle returned {content_type!r} instead of a zip archive for {dataset_slug}."
                )
            content_len = resp.headers.get("Content-Length")
            total_bytes = int(content_len) if (content_len and content_len.isdigit()) else None
            if total_bytes is not None:
                ok, free = check_disk_space(out_dir, int(total_bytes * 2.2))
                if not ok:
                    raise OSError(
                        f"Insufficient disk space for {dataset_slug}: available {human_bytes(free)}"
                    )
            with reporter.bar(
                total=total_bytes,
                unit="B",
                unit_scale=True,
                desc=f"Kaggle {name}.zip",
                position=0,
                leave=False,
            ) as bar:
                with open(tmp_zip, "wb") as fh:
                    while chunk := resp.read(1 << 20):
                        fh.write(chunk)
                        bar.update(len(chunk))
    except HTTPError as exc:
        raise RuntimeError(f"Failed to download {dataset_slug} from Kaggle (HTTP {exc.code}).") from exc


def download_rdd2022_kaggle(
    out_dir: Path,
    dataset_slug: str = RDD_DATASET_SLUG,
    *,
    project_root: Path = ROOT,
    progress: ProgressReporter | None = None,
) -> Path:
    """Download RDD2022 via the official Kaggle API (with REST fallback) and safely extract."""
    reporter = ensure_progress(progress)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    owner, _, name = dataset_slug.partition("/")
    if not owner or not name:
        raise ValueError(f"Invalid Kaggle dataset slug: {dataset_slug!r}")

    from roadcls.acquisition import _valid_zip
    reporter.stage(f"RDD2022 acquisition ({dataset_slug} -> {out_dir})")
    cache = out_dir / ".kaggle_download"
    cache.mkdir(exist_ok=True)
    cached_zip = cache / f"{name}.zip"
    if cached_zip.is_file() and _valid_zip(cached_zip):
        reporter.info(f"Reusing completed Kaggle ZIP: {cached_zip.name}")
        outputs = safe_extract_zip(cached_zip, out_dir, progress=reporter)
        atomic_write_json(out_dir / ".rdd2022_source_meta.json", {
            "dataset_slug": dataset_slug, "download_backend": "cached_zip",
            "license": "verify on Kaggle", "notice": RDD_LICENSE_NOTICE,
            "files": {p.relative_to(out_dir).as_posix(): p.stat().st_size for p in outputs},
        })
        shutil.rmtree(cache)
        return out_dir
    if cached_zip.is_file():
        reporter.warn("Incomplete Kaggle ZIP; restarting archive download")
        cached_zip.unlink()
    creds = _resolve_kaggle_credentials(project_root)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore[import-not-found]
    except ImportError:
        KaggleApi = None

    license_name = "verify on Kaggle"
    backend_used = "kaggle_rest_v1"
    # Retain completed/partial archives if download or extraction is interrupted.
    tmp_path = cache
    archive_path: Path | None = None

    if KaggleApi is not None:
        saved_env = {k: os.environ.get(k) for k in creds}
        try:
            for k, v in creds.items():
                os.environ[k] = v
            reporter.info(f"Downloading {dataset_slug} via Kaggle API...")
            api = KaggleApi()
            api.authenticate()
            api.dataset_download_files(
                dataset_slug,
                path=str(tmp_path),
                unzip=False,
                quiet=not reporter.enabled,
            )
            zips = sorted(p for p in tmp_path.glob("*.zip") if p.is_file())
            if not zips:
                raise RuntimeError(
                    f"Kaggle API finished without producing a zip archive for {dataset_slug}."
                )
            archive_path = zips[0]
            backend_used = "kaggle_api"
        except Exception as exc:
            token_only = bool(creds.get("KAGGLE_API_TOKEN")) and not (
                creds.get("KAGGLE_USERNAME") and creds.get("KAGGLE_KEY")
            )
            if not token_only:
                raise RuntimeError(
                    f"Kaggle API download failed for {dataset_slug}: {type(exc).__name__}: {exc}"
                ) from exc
            # Older kaggle SDK versions may lack KAGGLE_API_TOKEN Bearer support; fall back cleanly.
            archive_path = None
        finally:
            for k, orig in saved_env.items():
                if orig is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = orig

    if archive_path is None:
        reporter.info(f"Downloading {dataset_slug} via Kaggle REST v1...")
        auth_headers = _resolve_kaggle_auth_header(project_root)
        meta = _fetch_kaggle_dataset_metadata(dataset_slug, auth_headers)
        license_name = meta.get("licenseName") or meta.get("licenseNameNullable") or "verify on Kaggle"
        total_bytes = meta.get("totalBytes")
        if isinstance(total_bytes, (int, float)) and total_bytes > 0:
            needed = int(total_bytes * 2.2)
            ok, free = check_disk_space(out_dir, needed)
            if not ok:
                raise OSError(
                    f"Insufficient disk space for {dataset_slug}: "
                    f"need ~{human_bytes(needed)}, available {human_bytes(free)}"
                )
        archive_path = tmp_path / f"{name}.zip"
        _download_via_rest_v1(dataset_slug, auth_headers, archive_path, out_dir, progress=reporter)
        backend_used = "kaggle_rest_v1"

    reporter.info(f"Extracting {archive_path.name} -> {out_dir}...")
    outputs = safe_extract_zip(archive_path, out_dir, progress=reporter)

    atomic_write_json(
        out_dir / ".rdd2022_source_meta.json",
        {
            "files": {p.relative_to(out_dir).as_posix(): p.stat().st_size for p in outputs},
            "download_backend": backend_used,
            "dataset_slug": dataset_slug,
            "license": str(license_name),
            "notice": RDD_LICENSE_NOTICE,
        },
    )
    shutil.rmtree(cache)
    return out_dir


def _is_safe_rel_key(rel: str) -> bool:
    if not rel or "\x00" in rel or rel.startswith(("/", "\\")) or ntpath.splitdrive(rel)[0]:
        return False
    parts = [p for p in re.split(r"[/\\]+", rel) if p]
    return bool(parts) and all(p != ".." for p in parts)


def rdd_cache_complete(root: Path, *, progress: ProgressReporter | None = None) -> bool:
    """Verify managed Kaggle cache quickly via os.scandir, upgrading legacy metadata when intact."""
    root = Path(root)
    meta_path = root / ".rdd2022_source_meta.json"
    if not root.is_dir() or not meta_path.is_file():
        return False
    reporter = ensure_progress(progress) if progress is not None else None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return False
    except (OSError, ValueError):
        return False

    with os.scandir(root) as root_entries:
        has_incomplete_tmp = (root / ".kaggle_download").exists() or any(
            entry.name.startswith(".kaggle_tmp_") for entry in root_entries
        )
    if has_incomplete_tmp:
        return False

    if reporter is not None:
        reporter.info(f"Checking cached RDD2022 directory: {root}")
    disk_files = _scan_rdd_files_fast(root)

    files = meta.get("files")
    if isinstance(files, dict):
        if not files:
            return False
        for rel, expected_size in files.items():
            if not isinstance(rel, str) or not _is_safe_rel_key(rel):
                return False
            actual_size = disk_files.get(rel)
            if actual_size is None or actual_size != expected_size:
                return False
        if reporter is not None:
            reporter.info(f"RDD2022 cache verified ({len(files)} files); skipping download")
        return True

    # Legacy pilot metadata created before per-file inventory tracking: if intact images exist
    # and no partial temp directory remains, backfill the inventory and skip re-downloading.
    has_images = any(Path(rel).suffix.lower() in IMAGE_EXTS for rel in disk_files)
    if not has_images:
        return False
    upgraded = dict(meta)
    upgraded["files"] = disk_files
    try:
        atomic_write_json(meta_path, upgraded)
    except OSError:
        pass
    if reporter is not None:
        reporter.info(f"Upgraded legacy RDD2022 cache inventory ({len(disk_files)} files); skipping download")
    return True

"""Dataset selection, label normalization, image conversion, splitting, and manifest preparation."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import io
import json
import math
import ntpath
import os
import random
import re
import shutil
import tempfile
import threading
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any, Mapping, Sequence

from PIL import Image, ImageOps, UnidentifiedImageError

from roadcls.aihub_client import (
    DATASET_KEY,
    DEFAULT_TREE_CACHE,
    RemoteFile,
    check_disk_space,
    download_tar,
    extract_and_merge,
    fetch_tree,
    human_bytes,
    load_api_key,
    parse_tree,
    select_files,
)
from roadcls.config import CLASSES, CONFIG, ROOT, atomic_write_json, atomic_write_text
from roadcls.data import (
    ManifestRecord,
    assign_group_splits,
    compute_dataset_id,
    load_manifest,
    safe_rel_path,
    validate_manifest,
    write_manifest,
)
from roadcls.acquisition import ensure_annotations, ordered_map, pipeline, _valid_zip
from roadcls.progress import ProgressReporter, default_worker_count
from roadcls.rdd2022 import rdd_cache_complete, RDD_LICENSE_NOTICE, discover_rdd2022_samples, download_rdd2022_kaggle

TOA_POTHOLE = "Pothole on road"
TOA_FILLED = "Filled pothole"
TOA_MANHOLE = "Manhole"
TOA_CLEAN_MARKERS = {TOA_FILLED, TOA_MANHOLE}
CRACK_CATEGORY = "Crack"

STAGE_ZIP_COUNTS = {1: 15, 2: 30, 3: 52, 4: 95}
AIHUB_LICENSE_NOTICE = (
    "AIHub Dataset 179 (도로장애물/표면 인지 영상(수도권)): requires approved AIHub account key "
    "(AIHUB_APIKEY); raw AIHub files must not be redistributed outside approved terms."
)

# Example: V2F_HY_1237_20210128_075105_E_CH2_Seoul_Sun_Highway_Day_42436
NAME_RE = re.compile(
    r"^(?P<vehicle>[^_]+)_(?P<device>[A-Za-z]+_\d+)_(?P<date>\d{8})_(?P<time>\d{6})_(?P<deid>[A-Za-z])_"
    r"(?P<camera>CH\w+?)_(?P<region>[A-Za-z]+)_(?P<weather>[A-Za-z]+)_(?P<road>[A-Za-z]+)_"
    r"(?P<daytime>[A-Za-z]+)_(?P<frame>\d+)$"
)
FALLBACK_DRIVE_RE = re.compile(
    r"^(?P<vehicle>[A-Za-z0-9]+)_(?:[A-Za-z0-9]+_\d+_)?(?P<date>\d{8})_(?P<time>\d{6})(?:_|$)"
)


@dataclasses.dataclass
class PrepareConfig:
    """Configuration controlling dataset acquisition, filtering, conversion, and splitting."""

    data_dir: Path = ROOT / "data"
    aihub_labels_dir: Path | None = None
    aihub_zips_dir: Path | None = None
    aihub_filekeys: tuple[int, ...] = ()
    aihub_stage: int | None = None
    download_aihub: bool = False
    rdd_dir: Path | None = None
    rdd_download: bool = False
    seed: int = 123
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)
    min_pothole_area: float = 0.0
    max_per_drive: int | None = None
    aihub_max_samples: int | None = None
    rdd_max_samples: int | None = None
    short_side: int = 448
    jpeg_quality: int = 92
    upscale_small: bool = False
    force_stage: bool = False
    cleanup_temp_downloads: bool = True
    allow_pothole_with_normal_markers: bool = False
    allow_obstacles: bool = False
    workers: int = 0
    verbosity: int = 1
    prefetch: bool = True

    def __post_init__(self) -> None:
        if self.workers < 0:
            raise ValueError("workers must be >= 0")
        self.data_dir = Path(self.data_dir)
        if self.aihub_labels_dir is not None:
            self.aihub_labels_dir = Path(self.aihub_labels_dir)
        if self.aihub_zips_dir is not None:
            self.aihub_zips_dir = Path(self.aihub_zips_dir)
        if self.rdd_dir is not None:
            self.rdd_dir = Path(self.rdd_dir)
        self.aihub_filekeys = tuple(int(k) for k in self.aihub_filekeys)
        self.ratios = tuple(float(r) for r in self.ratios)  # type: ignore[assignment]
        if len(self.ratios) != 3 or any(r < 0 for r in self.ratios) or sum(self.ratios) <= 0:
            raise ValueError(f"ratios must be three non-negative numbers with positive sum: {self.ratios}")
        if self.aihub_stage is not None and self.aihub_stage not in STAGE_ZIP_COUNTS:
            raise ValueError(f"aihub_stage must be one of {sorted(STAGE_ZIP_COUNTS)} or None")
        if not (0.0 <= self.min_pothole_area <= 1.0):
            raise ValueError("min_pothole_area must be in [0.0, 1.0]")
        if self.short_side < 1:
            raise ValueError("short_side must be >= 1")
        if not (1 <= self.jpeg_quality <= 100):
            raise ValueError("jpeg_quality must be in [1, 100]")
        for name in ("max_per_drive", "aihub_max_samples", "rdd_max_samples"):
            val = getattr(self, name)
            if val is not None and val < 1:
                raise ValueError(f"{name} must be >= 1 when specified")

    def conversion_hash(self) -> str:
        """Hash of image conversion settings affecting output JPEG bytes."""
        payload = {
            "short_side": self.short_side,
            "jpeg_quality": self.jpeg_quality,
            "upscale_small": self.upscale_small,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def policy_dict(self) -> dict[str, Any]:
        """Return JSON-safe representation of preparation policy (excluding force flags and secrets)."""
        return {
            "classes": list(CLASSES),
            "aihub_filekeys": list(self.aihub_filekeys),
            "aihub_stage": self.aihub_stage,
            "download_aihub": self.download_aihub,
            "rdd_download": self.rdd_download,
            "seed": self.seed,
            "ratios": list(self.ratios),
            "min_pothole_area": self.min_pothole_area,
            "max_per_drive": self.max_per_drive,
            "aihub_max_samples": self.aihub_max_samples,
            "rdd_max_samples": self.rdd_max_samples,
            "short_side": self.short_side,
            "jpeg_quality": self.jpeg_quality,
            "upscale_small": self.upscale_small,
            "allow_pothole_with_normal_markers": self.allow_pothole_with_normal_markers,
            "allow_obstacles": self.allow_obstacles,
            "default_config_seed": CONFIG.seed,
        }

    def config_hash(self) -> str:
        """Deterministic SHA-256 hash over preparation policy and input configuration."""
        payload = {
            **self.policy_dict(),
            "data_dir": str(self.data_dir.resolve()),
            "aihub_labels_dir": str(self.aihub_labels_dir.resolve()) if self.aihub_labels_dir else None,
            "aihub_zips_dir": str(self.aihub_zips_dir.resolve()) if self.aihub_zips_dir else None,
            "rdd_dir": str(self.rdd_dir.resolve()) if self.rdd_dir else None,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Shared roadcls.data / roadcls.config contract adapters
# ---------------------------------------------------------------------------

_RECORD_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "orig_width": ("orig_width", "width"),
    "orig_height": ("orig_height", "height"),
    "image_sha256": ("image_sha256", "sha256"),
    "road_type": ("road_type", "road"),
    "orig_filekey": ("orig_filekey", "filekey"),
    "orig_file": ("orig_file", "source_file"),
    "orig_archive": ("orig_archive", "orig_zip"),
}


def call_safe_rel_path(rel_path: str | Path, data_dir: Path) -> str:
    """Validate relative path stays inside data_dir via local guard and roadcls.data.safe_rel_path."""
    raw = str(rel_path).strip()
    if not raw or "\x00" in raw or raw.startswith(("/", "\\")) or ntpath.splitdrive(raw)[0]:
        raise ValueError(f"Unsafe or non-relative path: {rel_path!r}")
    parts = [p for p in re.split(r"[/\\]+", raw) if p]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Path traversal rejected: {rel_path!r}")
    posix = "/".join(p for p in parts if p != ".")
    root_resolved = Path(data_dir).resolve()
    target_resolved = (root_resolved / posix).resolve()
    if target_resolved == root_resolved or not target_resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes data_dir: {rel_path!r}")

    sig = inspect.signature(safe_rel_path)
    params = list(sig.parameters.values())
    if len(params) >= 2 and params[1].name in ("root", "base_dir", "data_dir", "base"):
        res = safe_rel_path(posix, data_dir)
    else:
        res = safe_rel_path(posix)
    if isinstance(res, Path):
        return res.resolve().relative_to(root_resolved).as_posix() if res.is_absolute() else res.as_posix()
    if isinstance(res, str):
        p = Path(res)
        return p.resolve().relative_to(root_resolved).as_posix() if p.is_absolute() else p.as_posix()
    return posix


def make_manifest_record(row: Mapping[str, Any]) -> ManifestRecord:
    """Construct ManifestRecord cleanly while adapting field aliases/extra dicts if present."""
    if dataclasses.is_dataclass(ManifestRecord):
        field_names = [f.name for f in dataclasses.fields(ManifestRecord)]
    else:
        field_names = [
            name
            for name, param in inspect.signature(ManifestRecord).parameters.items()
            if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]

    field_set = set(field_names)
    kwargs: dict[str, Any] = {}
    used_keys: set[str] = set()

    for fname in field_names:
        if fname in row:
            kwargs[fname] = row[fname]
            used_keys.add(fname)
            continue
        for canonical, aliases in _RECORD_FIELD_ALIASES.items():
            if fname in aliases:
                for cand in (canonical, *aliases):
                    if cand in row:
                        kwargs[fname] = row[cand]
                        used_keys.add(cand)
                        break
                if fname in kwargs:
                    break

    for extra_field in ("extra", "meta", "metadata"):
        if extra_field in field_set and extra_field not in kwargs:
            kwargs[extra_field] = {k: v for k, v in row.items() if k not in used_keys}

    return ManifestRecord(**kwargs)


def record_to_dict(rec: ManifestRecord | Mapping[str, Any]) -> dict[str, Any]:
    """Convert ManifestRecord or mapping into a normalized dictionary."""
    if isinstance(rec, Mapping):
        data = dict(rec)
    elif hasattr(rec, "to_dict") and callable(rec.to_dict):
        data = dict(rec.to_dict())
    elif dataclasses.is_dataclass(rec):
        data = dataclasses.asdict(rec)
    else:
        data = dict(vars(rec))

    for extra_field in ("extra", "meta", "metadata"):
        extra = data.get(extra_field)
        if isinstance(extra, Mapping):
            for k, v in extra.items():
                data.setdefault(k, v)

    for canonical, aliases in _RECORD_FIELD_ALIASES.items():
        if canonical not in data or data[canonical] in (None, ""):
            for alias in aliases:
                if alias in data and data[alias] not in (None, ""):
                    data[canonical] = data[alias]
                    break
    return data


def _set_record_split(rec: ManifestRecord | dict[str, Any], split: str) -> ManifestRecord:
    if isinstance(rec, Mapping):
        updated = dict(rec)
        updated["split"] = split
        return make_manifest_record(updated)
    if dataclasses.is_dataclass(rec):
        return dataclasses.replace(rec, split=split)
    setattr(rec, "split", split)
    return rec


def call_assign_group_splits(
    records: Sequence[ManifestRecord],
    *,
    ratios: tuple[float, float, float],
    seed: int,
) -> tuple[list[ManifestRecord], dict[str, str]]:
    """Call roadcls.data.assign_group_splits and normalize returned records and group mapping."""
    res = assign_group_splits(list(records), ratios=ratios, seed=seed)
    updated_records: list[ManifestRecord]
    assignments: dict[str, str] = {}

    if isinstance(res, tuple) and len(res) == 2:
        first, second = res
        if isinstance(first, Mapping):
            assignments = {str(k): str(v) for k, v in first.items()}
            updated_records = list(second)
        elif isinstance(second, Mapping):
            updated_records = list(first)
            assignments = {str(k): str(v) for k, v in second.items()}
        else:
            updated_records = list(first)
    elif isinstance(res, Mapping):
        assignments = {str(k): str(v) for k, v in res.items()}
        updated_records = []
        for rec in records:
            d = record_to_dict(rec)
            grp = str(d["group"])
            pth = str(d["path"])
            assigned_split = assignments.get(grp) or assignments.get(pth)
            if not assigned_split:
                raise RuntimeError(f"Group {grp!r} missing from assign_group_splits output.")
            updated_records.append(_set_record_split(rec, assigned_split))
    else:
        updated_records = [
            rec if isinstance(rec, ManifestRecord) else make_manifest_record(rec)
            for rec in res
        ]

    if not assignments:
        for rec in updated_records:
            d = record_to_dict(rec)
            grp = str(d["group"])
            sp = str(d["split"])
            if grp in assignments and assignments[grp] != sp:
                raise RuntimeError(f"Group leakage detected in split assignment for {grp!r}")
            assignments[grp] = sp

    return updated_records, dict(sorted(assignments.items()))


def call_write_manifest(manifest_path: Path, records: Sequence[ManifestRecord]) -> None:
    """Invoke roadcls.data.write_manifest handling either (path, records) or (records, path)."""
    sig = inspect.signature(write_manifest)
    params = list(sig.parameters.values())
    if params and params[0].name in ("records", "rows", "items"):
        write_manifest(list(records), manifest_path)
    else:
        write_manifest(manifest_path, list(records))


def call_validate_manifest(
    manifest_path: Path,
    records: Sequence[ManifestRecord],
    data_dir: Path,
    meta_path: Path | None = None,
) -> list[str]:
    """Invoke roadcls.data.validate_manifest and normalize any validation failures into error strings."""
    sig = inspect.signature(validate_manifest)
    params = list(sig.parameters.values())
    kwargs: dict[str, Any] = {}
    pos_args: list[Any] = []

    if params:
        p0 = params[0]
        if p0.name in ("records", "rows", "items"):
            pos_args.append(list(records))
        elif p0.name in ("data_dir", "root", "base_dir"):
            pos_args.append(data_dir)
        else:
            pos_args.append(manifest_path)

        for p in params[1:]:
            if p.name in ("data_dir", "root", "base_dir"):
                kwargs[p.name] = data_dir
            elif p.name in ("manifest_path", "path", "csv_path"):
                kwargs[p.name] = manifest_path
            elif p.name in ("records", "rows", "items"):
                kwargs[p.name] = list(records)
            elif p.name == "meta_path" and meta_path is not None and meta_path.is_file():
                kwargs[p.name] = meta_path

    try:
        res = validate_manifest(*pos_args, **kwargs)
    except Exception as exc:
        return [str(exc)]

    if res is None or res is True:
        return []
    if res is False:
        return ["validate_manifest returned False"]
    if hasattr(res, "valid") and hasattr(res, "errors"):
        err_list = [str(e) for e in (getattr(res, "errors") or [])]
        if not getattr(res, "valid"):
            return err_list or ["validate_manifest reported invalid manifest"]
        return err_list
    if isinstance(res, Mapping):
        errs = res.get("errors") or []
        err_list = [str(e) for e in errs]
        if res.get("ok") is False or res.get("valid") is False or res.get("is_valid") is False:
            return err_list or ["validate_manifest reported invalid manifest"]
        return err_list
    if isinstance(res, (list, tuple, set)):
        return [str(e) for e in res]
    return []


def call_compute_dataset_id(
    manifest_path: Path,
    records: Sequence[ManifestRecord],
    data_dir: Path,
    manifest_sha256: str,
    policy: Mapping[str, Any] | None = None,
) -> str:
    """Invoke roadcls.data.compute_dataset_id matching its parameter signature."""
    sig = inspect.signature(compute_dataset_id)
    params = list(sig.parameters.values())
    args: list[Any] = []
    kwargs: dict[str, Any] = {}

    def _value_for(name: str) -> tuple[bool, Any]:
        if name in ("manifest_path", "path", "csv_path"):
            return True, manifest_path
        if name in ("data_dir", "root", "base_dir"):
            return True, data_dir
        if name in ("records", "rows", "items"):
            return True, list(records)
        if name in ("manifest_sha256", "sha256"):
            return True, manifest_sha256
        if name in ("text", "content", "manifest_text"):
            return True, manifest_path.read_text(encoding="utf-8")
        if name == "policy":
            return True, policy
        return False, None

    for idx, p in enumerate(params):
        ok, val = _value_for(p.name)
        if ok:
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and idx == len(args):
                args.append(val)
            else:
                kwargs[p.name] = val
        elif p.default is inspect.Parameter.empty and idx == 0:
            args.append(list(records))

    return str(compute_dataset_id(*args, **kwargs))


# ---------------------------------------------------------------------------
# Image conversion
# ---------------------------------------------------------------------------


def _expected_resized_size(
    orig_w: int,
    orig_h: int,
    short_side: int,
    upscale_small: bool,
) -> tuple[int, int]:
    """Compute exact output JPEG dimensions produced by convert_image_to_jpeg."""
    cur_short = min(orig_w, orig_h)
    if cur_short > short_side or (upscale_small and cur_short < short_side):
        if orig_w <= orig_h:
            return short_side, max(1, int(round(orig_h * short_side / orig_w)))
        return max(1, int(round(orig_w * short_side / orig_h))), short_side
    return orig_w, orig_h


def _try_recover_disk_jpeg(
    disk_path: Path,
    orig_w: Any,
    orig_h: Any,
    *,
    short_side: int,
    upscale_small: bool,
) -> tuple[int, int, str] | None:
    """Verify an already-written JPEG on disk satisfies resize policy and return its hash."""
    if not disk_path.is_file():
        return None
    try:
        ow = int(orig_w)
        oh = int(orig_h)
        if ow <= 0 or oh <= 0:
            return None
        with Image.open(disk_path) as im:
            im.load()
            if im.format != "JPEG":
                return None
            w, h = im.size
        if w <= 0 or h <= 0:
            return None
        actual_short = min(w, h)
        if upscale_small:
            if actual_short != short_side:
                return None
        else:
            # Either resized down so short side == short_side (even if annotation metadata
            # width/height differed slightly from decoded pixels), or smaller than short_side
            # and left unscaled.
            if actual_short > short_side:
                return None
            if actual_short < short_side:
                exp_w, exp_h = _expected_resized_size(ow, oh, short_side, False)
                if (w, h) not in {(exp_w, exp_h), (exp_h, exp_w)}:
                    return None
        sha = hashlib.sha256(disk_path.read_bytes()).hexdigest()
        return ow, oh, sha
    except (UnidentifiedImageError, OSError, ValueError, TypeError):
        return None


def _bootstrap_converted_cache_from_manifest(
    data_dir: Path,
    *,
    short_side: int,
    jpeg_quality: int,
    upscale_small: bool,
) -> dict[str, dict[str, Any]]:
    """Recover converted-image cache entries from an existing manifest.csv when conversion policy matches."""
    manifest_path = data_dir / "manifest.csv"
    meta_path = data_dir / "dataset_meta.json"
    if not (manifest_path.is_file() and meta_path.is_file()):
        return {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        policy = meta.get("policy") if isinstance(meta, dict) else None
        if not isinstance(policy, dict):
            return {}
        if (
            int(policy.get("short_side", -1)) != int(short_side)
            or int(policy.get("jpeg_quality", -1)) != int(jpeg_quality)
            or bool(policy.get("upscale_small", False)) != bool(upscale_small)
        ):
            return {}
        records = load_manifest(manifest_path)
    except Exception:
        return {}
    recovered: dict[str, dict[str, Any]] = {}
    for rec in records:
        d = record_to_dict(rec)
        src = str(d.get("source") or "")
        orig_file = str(d.get("orig_file") or "")
        rel = str(d.get("path") or "")
        sha = str(d.get("image_sha256") or "")
        ow = d.get("orig_width")
        oh = d.get("orig_height")
        if src and orig_file and rel and sha and ow and oh:
            recovered[f"{src}:{orig_file}"] = {
                "path": rel,
                "orig_width": int(ow),
                "orig_height": int(oh),
                "image_sha256": sha,
            }
    return recovered


def convert_image_to_jpeg(
    src: Path | bytes | IO[bytes],
    dst: Path,
    *,
    short_side: int = 448,
    quality: int = 92,
    upscale_small: bool = False,
) -> tuple[int, int, str]:
    """Decode image, apply EXIF orientation, resize keeping aspect ratio, write atomic JPEG, verify, hash."""
    if short_side < 1:
        raise ValueError("short_side must be >= 1")
    if not (1 <= quality <= 100):
        raise ValueError("quality must be in [1, 100]")

    src_arg: Any
    if isinstance(src, (bytes, bytearray, memoryview)):
        src_arg = io.BytesIO(bytes(src))
    elif isinstance(src, (str, Path)):
        src_arg = Path(src)
    else:
        src_arg = src

    try:
        with Image.open(src_arg) as raw_im:
            raw_im.load()
            oriented = ImageOps.exif_transpose(raw_im)
            orig_w, orig_h = oriented.size
            if orig_w <= 0 or orig_h <= 0:
                raise ValueError(f"Image has invalid 0x0 dimensions: {(orig_w, orig_h)}")

            rgb = oriented.convert("RGB")
            cur_short = min(orig_w, orig_h)
            if cur_short > short_side or (upscale_small and cur_short < short_side):
                if orig_w <= orig_h:
                    new_w = short_side
                    new_h = max(1, int(round(orig_h * short_side / orig_w)))
                else:
                    new_h = short_side
                    new_w = max(1, int(round(orig_w * short_side / orig_h)))
                resample = getattr(Image, "Resampling", Image).LANCZOS
                rgb = rgb.resize((new_w, new_h), resample=resample)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Unreadable or invalid image: {exc}") from exc

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dst.parent,
            prefix=f".{dst.stem}_",
            suffix=".jpg.tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            rgb.save(tmp_fh, format="JPEG", quality=quality, optimize=True)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    # Verify written JPEG can be reopened and decoded cleanly.
    try:
        with Image.open(dst) as check_im:
            check_im.load()
            vw, vh = check_im.size
            if vw <= 0 or vh <= 0:
                raise ValueError(f"Converted JPEG has invalid dimensions: {(vw, vh)}")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        dst.unlink(missing_ok=True)
        raise RuntimeError(f"Converted JPEG failed verification ({dst}): {exc}") from exc

    sha256_hex = hashlib.sha256(dst.read_bytes()).hexdigest()
    return int(orig_w), int(orig_h), sha256_hex


# ---------------------------------------------------------------------------
# AIHub annotation parsing
# ---------------------------------------------------------------------------


def _infer_aihub_zip_hints(zip_path: Path) -> tuple[str | None, str | None]:
    """Infer (kind: TOA|CRACK|None, orig_split: train|val|test|None) from annotation zip path."""
    parts_lower = [p.lower() for p in zip_path.parts]
    kind: str | None = None
    split: str | None = None
    for part in parts_lower:
        if "toa" in part and kind is None:
            kind = "TOA"
        elif "crack" in part and kind is None:
            kind = "CRACK"
        if part.startswith("1.train") or part in ("train", "training"):
            split = "train"
        elif part.startswith("2.val") or part in ("val", "valid", "validation"):
            split = "val"
        elif part.startswith("3.test") or part in ("test", "testing"):
            split = "test"
    return kind, split


def _parse_aihub_filename(file_name: str) -> dict[str, str | None]:
    """Extract drive ID and optional environmental attributes from AIHub frame filename."""
    stem = Path(file_name).stem
    match = NAME_RE.match(stem)
    if match:
        gd = match.groupdict()
        return {
            "drive": f"{gd['vehicle']}_{gd['date']}_{gd['time']}",
            "weather": gd["weather"] or None,
            "road_type": gd["road"] or None,
            "daytime": gd["daytime"] or None,
        }
    fb = FALLBACK_DRIVE_RE.match(stem)
    if fb:
        gd = fb.groupdict()
        return {
            "drive": f"{gd['vehicle']}_{gd['date']}_{gd['time']}",
            "weather": None,
            "road_type": None,
            "daytime": None,
        }
    return {
        "drive": stem,
        "weather": None,
        "road_type": None,
        "daytime": None,
    }


def _validate_coco_bbox(bbox: Any, width: float, height: float) -> tuple[tuple[float, float, float, float], float] | None:
    """Validate COCO [x, y, w, h] bbox and return (canonical_tuple, area_ratio) or None if invalid."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x, y, w, h = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        return None
    if w <= 0.0 or h <= 0.0:
        return None

    cx1 = max(0.0, min(float(width), x))
    cy1 = max(0.0, min(float(height), y))
    cx2 = max(0.0, min(float(width), x + w))
    cy2 = max(0.0, min(float(height), y + h))
    clipped_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    if clipped_area <= 0.0:
        return None

    area_ratio = min(1.0, max(0.0, clipped_area / (float(width) * float(height))))
    canon = (round(x, 2), round(y, 2), round(w, 2), round(h, 2))
    return canon, area_ratio


def _has_valid_crack_geometry(ann: Mapping[str, Any]) -> bool:
    """Return True if a CRACK annotation contains valid polyline points or area."""
    polylines = ann.get("polyline")
    if isinstance(polylines, list):
        for line in polylines:
            if not isinstance(line, (list, tuple)):
                continue
            pts = [(x, y) for x, y in zip(line[0::2], line[1::2]) if x is not None and y is not None]
            if len(pts) >= 2:
                return True
    area = ann.get("area")
    if isinstance(area, (int, float)) and not isinstance(area, bool) and math.isfinite(area) and area > 0:
        return True
    bbox = ann.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return True
    return False


@dataclasses.dataclass(frozen=True)
class _ParsedToaEntry:
    status: str
    orig_split: str | None
    width: int | None
    height: int | None
    zip_name: str
    pothole_bboxes: tuple[tuple[float, float, float, float], ...]
    pothole_ratios: tuple[float, ...]
    has_manhole: bool
    has_filled: bool
    has_obstacle: bool


def parse_aihub_annotations(
    annotation_zips: Sequence[Path],
    *,
    allow_pothole_with_normal_markers: bool = False,
    allow_obstacles: bool = False,
    min_pothole_area: float = 0.0,
    progress: ProgressReporter | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse AIHub TOA and CRACK annotation ZIPs into normalized candidate frames and exclusion stats."""
    excluded: dict[str, int] = {
        "crack_only": 0,
        "obstacle_present": 0,
        "label_conflict": 0,
        "empty_annotation": 0,
        "invalid_bbox": 0,
        "invalid_dimensions": 0,
        "small_pothole_area": 0,
        "pothole_mixed_markers": 0,
        "invalid_annotation": 0,
    }

    toa_entries: dict[str, _ParsedToaEntry | list[_ParsedToaEntry]] = {}
    crack_seen: dict[str, bool] = {}

    for zip_path in (progress or ProgressReporter()).track(sorted((Path(p) for p in annotation_zips), key=lambda p: p.as_posix()), desc="Parse annotation ZIPs"):
        if not zip_path.is_file():
            raise FileNotFoundError(f"AIHub annotation zip not found: {zip_path}")
        zip_kind, zip_split = _infer_aihub_zip_hints(zip_path)

        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in sorted(zf.namelist()):
                if not member.lower().endswith(".json"):
                    continue
                try:
                    data = json.loads(zf.read(member).decode("utf-8", errors="replace"))
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError, zipfile.BadZipFile):
                    excluded["invalid_annotation"] += 1
                    continue

                if not isinstance(data, dict) or not isinstance(data.get("images"), dict):
                    excluded["invalid_annotation"] += 1
                    continue

                image_info = data["images"]
                file_name = image_info.get("file_name")
                if not isinstance(file_name, str) or not file_name.strip():
                    excluded["invalid_annotation"] += 1
                    continue
                file_name = Path(file_name).name

                categories = {
                    c["id"]: c["name"]
                    for c in data.get("categories", [])
                    if isinstance(c, dict) and "id" in c and "name" in c
                }
                annotations = data.get("annotations", [])
                if not isinstance(annotations, list):
                    excluded["invalid_annotation"] += 1
                    continue

                # Infer TOA vs CRACK if zip path didn't disambiguate.
                kind = zip_kind
                if kind is None:
                    cat_values = set(categories.values())
                    desc = str((data.get("info") or {}).get("description", ""))
                    if cat_values & {TOA_POTHOLE, TOA_MANHOLE, TOA_FILLED} or "_BBOX" in desc:
                        kind = "TOA"
                    elif CRACK_CATEGORY in cat_values or "_PLINE" in desc:
                        kind = "CRACK"
                    elif any(isinstance(a, dict) and a.get("polyline") for a in annotations):
                        kind = "CRACK"
                    else:
                        kind = "TOA"

                if kind == "CRACK":
                    has_crack_here = any(
                        isinstance(ann, dict)
                        and categories.get(ann.get("category_id"), CRACK_CATEGORY) == CRACK_CATEGORY
                        and _has_valid_crack_geometry(ann)
                        for ann in annotations
                    )
                    crack_seen[file_name] = crack_seen.get(file_name, False) or has_crack_here
                    continue

                width = image_info.get("width")
                height = image_info.get("height")
                dims_valid = (
                    isinstance(width, (int, float))
                    and isinstance(height, (int, float))
                    and not isinstance(width, bool)
                    and not isinstance(height, bool)
                    and math.isfinite(width)
                    and math.isfinite(height)
                    and width > 0
                    and height > 0
                )

                if not dims_valid:
                    entry = _ParsedToaEntry(
                        status="invalid_dimensions",
                        orig_split=zip_split,
                        width=None,
                        height=None,
                        zip_name=zip_path.name,
                        pothole_bboxes=(),
                        pothole_ratios=(),
                        has_manhole=False,
                        has_filled=False,
                        has_obstacle=False,
                    )
                else:
                    w_int = int(width)
                    h_int = int(height)
                    pothole_bboxes: list[tuple[float, float, float, float]] = []
                    pothole_ratios: list[float] = []
                    has_manhole = False
                    has_filled = False
                    has_obstacle = False
                    has_invalid_bbox = False

                    for ann in annotations:
                        if not isinstance(ann, dict):
                            has_invalid_bbox = True
                            continue
                        cat_name = categories.get(ann.get("category_id"), str(ann.get("category_id")))
                        if cat_name == TOA_POTHOLE:
                            parsed_box = _validate_coco_bbox(ann.get("bbox"), w_int, h_int)
                            if parsed_box is None:
                                has_invalid_bbox = True
                            else:
                                canon, ratio = parsed_box
                                pothole_bboxes.append(canon)
                                pothole_ratios.append(ratio)
                        elif cat_name == TOA_MANHOLE:
                            has_manhole = True
                            if ann.get("bbox"):
                                if _validate_coco_bbox(ann.get("bbox"), w_int, h_int) is None:
                                    has_invalid_bbox = True
                        elif cat_name == TOA_FILLED:
                            has_filled = True
                            if ann.get("bbox"):
                                if _validate_coco_bbox(ann.get("bbox"), w_int, h_int) is None:
                                    has_invalid_bbox = True
                        else:
                            has_obstacle = True

                    if has_invalid_bbox:
                        status = "invalid_bbox"
                    elif len(annotations) == 0:
                        status = "empty"
                    elif has_obstacle and not allow_obstacles:
                        status = "obstacle"
                    elif pothole_bboxes:
                        if (has_manhole or has_filled) and not allow_pothole_with_normal_markers:
                            status = "pothole_mixed"
                        else:
                            status = "pothole"
                    elif has_manhole or has_filled:
                        status = "normal"
                    else:
                        status = "empty"

                    entry = _ParsedToaEntry(
                        status=status,
                        orig_split=zip_split,
                        width=w_int,
                        height=h_int,
                        zip_name=zip_path.name,
                        pothole_bboxes=tuple(pothole_bboxes),
                        pothole_ratios=tuple(pothole_ratios),
                        has_manhole=has_manhole,
                        has_filled=has_filled,
                        has_obstacle=has_obstacle,
                    )

                existing = toa_entries.get(file_name)
                if existing is None:
                    toa_entries[file_name] = entry
                elif isinstance(existing, list):
                    existing.append(entry)
                else:
                    toa_entries[file_name] = [existing, entry]

    for fn in crack_seen:
        if fn not in toa_entries:
            excluded["crack_only"] += 1

    samples: list[dict[str, Any]] = []
    for file_name in sorted(toa_entries):
        raw_entry = toa_entries[file_name]
        entries = raw_entry if isinstance(raw_entry, list) else [raw_entry]

        splits = {e.orig_split for e in entries if e.orig_split is not None}
        if len(splits) > 1:
            excluded["label_conflict"] += 1
            continue

        dims = {(e.width, e.height) for e in entries if e.width is not None and e.height is not None}
        if len(dims) > 1:
            excluded["label_conflict"] += 1
            continue

        statuses = {e.status for e in entries}
        if len(statuses) > 1:
            excluded["label_conflict"] += 1
            continue

        status = next(iter(statuses))
        if status == "invalid_dimensions":
            excluded["invalid_dimensions"] += 1
            continue
        if status == "invalid_bbox":
            excluded["invalid_bbox"] += 1
            continue
        if status == "empty":
            excluded["empty_annotation"] += 1
            continue
        if status == "obstacle":
            excluded["obstacle_present"] += 1
            continue
        if status == "pothole_mixed":
            excluded["pothole_mixed_markers"] += 1
            continue

        if status == "pothole":
            dedup_boxes: dict[tuple[float, float, float, float], float] = {}
            for e in entries:
                for box, ratio in zip(e.pothole_bboxes, e.pothole_ratios):
                    dedup_boxes[box] = max(dedup_boxes.get(box, 0.0), ratio)
            max_ratio = float(max(dedup_boxes.values()))
            if max_ratio < min_pothole_area:
                excluded["small_pothole_area"] += 1
                continue
            label = 1
            pothole_count = len(dedup_boxes)
        elif status == "normal":
            label = 0
            pothole_count = 0
            max_ratio = 0.0
        else:
            excluded["invalid_annotation"] += 1
            continue

        meta_name = _parse_aihub_filename(file_name)
        drive = meta_name["drive"] or Path(file_name).stem
        orig_split = next(iter(splits), None)
        orig_w, orig_h = next(iter(dims))
        zip_names = sorted({e.zip_name for e in entries})

        samples.append(
            {
                "source": "aihub",
                "orig_file": file_name,
                "orig_zip": zip_names[0],
                "candidate_zips": tuple(zip_names),
                "orig_filekey": None,
                "orig_split": orig_split,
                "country": "KR",
                "drive": drive,
                "group": f"aihub:{drive}",
                "label": label,
                "orig_width": orig_w,
                "orig_height": orig_h,
                "weather": meta_name["weather"],
                "daytime": meta_name["daytime"],
                "road_type": meta_name["road_type"],
                "has_manhole": any(e.has_manhole for e in entries),
                "has_filled": any(e.has_filled for e in entries),
                "has_crack": crack_seen[file_name] if file_name in crack_seen else None,
                "pothole_count": pothole_count,
                "max_pothole_area_ratio": max_ratio,
            }
        )

    return samples, excluded


# ---------------------------------------------------------------------------
# Sampling, input fingerprinting, and pipeline orchestration
# ---------------------------------------------------------------------------


def _normalize_zip_key(zip_name: str) -> str:
    """Normalize AIHub annotation/image zip name mismatches (e.g., C.Mainroad -> C_Mainroad)."""
    if zip_name.startswith("C."):
        return "C_" + zip_name[2:]
    return zip_name


def _balanced_cap(items: Sequence[dict[str, Any]], limit: int, rng: random.Random) -> list[dict[str, Any]]:
    """Deterministically cap items to at most `limit` while preserving class balance."""
    if len(items) <= limit:
        return list(items)
    ordered = sorted(items, key=lambda s: (str(s.get("orig_file", "")), int(s["label"])))
    neg = [s for s in ordered if int(s["label"]) == 0]
    pos = [s for s in ordered if int(s["label"]) == 1]
    rng.shuffle(neg)
    rng.shuffle(pos)

    half = limit // 2
    take_pos = min(len(pos), half)
    take_neg = min(len(neg), half)
    selected_pos = pos[:take_pos]
    selected_neg = neg[:take_neg]

    rem = limit - (len(selected_pos) + len(selected_neg))
    if rem > 0:
        leftover_pos = pos[take_pos:]
        leftover_neg = neg[take_neg:]
        if len(leftover_pos) >= len(leftover_neg):
            extra_pos = min(rem, len(leftover_pos))
            selected_pos.extend(leftover_pos[:extra_pos])
            rem -= extra_pos
            if rem > 0:
                selected_neg.extend(leftover_neg[:rem])
        else:
            extra_neg = min(rem, len(leftover_neg))
            selected_neg.extend(leftover_neg[:extra_neg])
            rem -= extra_neg
            if rem > 0:
                selected_pos.extend(leftover_pos[:rem])

    combined = selected_pos + selected_neg
    combined.sort(key=lambda s: (str(s.get("orig_file", "")), int(s["label"])))
    return combined


def _apply_max_per_drive(
    samples: Sequence[dict[str, Any]],
    max_per_drive: int | None,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], int]:
    """Deterministically limit AIHub frames per drive group."""
    if max_per_drive is None:
        return list(samples), 0
    by_drive: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in samples:
        by_drive[str(item["group"])].append(item)
    kept: list[dict[str, Any]] = []
    dropped = 0
    for grp in sorted(by_drive):
        grp_items = sorted(by_drive[grp], key=lambda s: (str(s.get("orig_file", "")), int(s["label"])))
        if len(grp_items) > max_per_drive:
            rng.shuffle(grp_items)
            dropped += len(grp_items) - max_per_drive
            grp_items = grp_items[:max_per_drive]
        kept.extend(grp_items)
    kept.sort(key=lambda s: (str(s.get("orig_file", "")), int(s["label"])))
    return kept, dropped


def _load_stage_filekeys(stage: int) -> tuple[int, ...]:
    """Load top filekeys for AIHub stage 1..4 from local analysis or tracked scripts fallback."""
    candidates = (
        ROOT / "data" / "aihub" / "analysis" / "download_order_pothole_only.json",
        ROOT / "scripts" / "aihub_stage_order.json",
    )
    order_path = next((p for p in candidates if p.is_file()), None)
    if order_path is None:
        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"AIHub download order file not found (checked: {searched})")
    entries = json.loads(order_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"Invalid download order format in {order_path}")
    entries = sorted(entries, key=lambda item: int(item.get("rank", 0)))
    count = STAGE_ZIP_COUNTS[stage]
    return tuple(int(item["filekey"]) for item in entries[:count])


def _is_annotation_zip_path(path: Path) -> bool:
    return any("1.annotations" in part.lower() for part in path.parts)


def _discover_local_aihub_zips(
    zips_dir: Path,
) -> tuple[dict[tuple[str | None, str], Path], dict[str, list[Path]], dict[str, list[tuple[Path, str]]]]:
    """Index local AIHub image zips by (split, name), normalized zip name, and member basename."""
    by_split_name: dict[tuple[str | None, str], Path] = {}
    by_name: dict[str, list[Path]] = defaultdict(list)
    by_member_name: dict[str, list[tuple[Path, str]]] = defaultdict(list)

    for zpath in sorted(zips_dir.rglob("*.zip")):
        if not zpath.is_file() or _is_annotation_zip_path(zpath):
            continue
        _, split_hint = _infer_aihub_zip_hints(zpath)
        norm_name = _normalize_zip_key(zpath.name)
        by_split_name[(split_hint, norm_name)] = zpath
        by_name[norm_name].append(zpath)
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                for member in zf.namelist():
                    lower = member.lower()
                    if lower.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                        by_member_name[Path(member).name].append((zpath, member))
        except zipfile.BadZipFile:
            continue
    return by_split_name, by_name, by_member_name


def _scan_dir_fingerprint_entries(
    root: Path,
    *,
    only_non_annotation_zips: bool = False,
    skip_dot_files: bool = False,
) -> list[list[Any]]:
    """Fast single-pass os.scandir file inventory returning sorted [rel_posix, size, mtime_ns]."""
    rows: list[list[Any]] = []
    stack: list[tuple[str, str]] = [(str(root), "")]
    while stack:
        cur_dir, rel_prefix = stack.pop()
        try:
            with os.scandir(cur_dir) as entries:
                for entry in entries:
                    name = entry.name
                    if name in (".kaggle_download", "__MACOSX") or name.startswith(".kaggle_tmp_"):
                        continue
                    rel = f"{rel_prefix}/{name}" if rel_prefix else name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if only_non_annotation_zips and "1.annotations" in name.lower():
                                continue
                            stack.append((entry.path, rel))
                        elif entry.is_file(follow_symlinks=False):
                            if skip_dot_files and name.startswith("."):
                                continue
                            if only_non_annotation_zips and not name.lower().endswith(".zip"):
                                continue
                            st = entry.stat(follow_symlinks=False)
                            rows.append([rel, int(st.st_size), int(st.st_mtime_ns)])
                    except OSError:
                        continue
        except OSError:
            continue
    rows.sort(key=lambda item: item[0])
    return rows


def _build_input_fingerprint_payload(
    cfg: PrepareConfig,
    annotation_zips: Sequence[Path],
) -> dict[str, Any]:
    """Scan local inputs once to construct canonical fingerprint payload."""
    ann_rows: list[list[Any]] = []
    for p in sorted(annotation_zips, key=lambda x: x.as_posix()):
        try:
            st = p.stat()
            if p.is_file():
                ann_rows.append([p.as_posix(), int(st.st_size), int(st.st_mtime_ns)])
        except OSError:
            continue
    payload: dict[str, Any] = {
        "annotation_zips": ann_rows,
        "aihub_zips": [],
        "aihub_filekeys": [],
        "rdd_files": [],
    }
    if cfg.aihub_zips_dir and cfg.aihub_zips_dir.is_dir():
        payload["aihub_zips"] = _scan_dir_fingerprint_entries(
            cfg.aihub_zips_dir, only_non_annotation_zips=True
        )
    if cfg.rdd_dir and cfg.rdd_dir.is_dir():
        payload["rdd_files"] = _scan_dir_fingerprint_entries(
            cfg.rdd_dir, skip_dot_files=True
        )
    return payload


def _compute_input_fingerprint(
    cfg: PrepareConfig,
    annotation_zips: Sequence[Path],
    resolved_filekeys: Sequence[int],
) -> str:
    """Compute fingerprint of all local/remote inputs so state invalidates when inputs change."""
    payload = _build_input_fingerprint_payload(cfg, annotation_zips)
    payload["aihub_filekeys"] = list(resolved_filekeys)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _compute_input_fingerprints(
    cfg: PrepareConfig,
    annotation_zips: Sequence[Path],
    resolved_filekeys: Sequence[int],
) -> tuple[str, str]:
    """Compute (input_fp, converted_input_fp) in a single filesystem scan."""
    payload = _build_input_fingerprint_payload(cfg, annotation_zips)
    payload["aihub_filekeys"] = list(resolved_filekeys)
    input_fp = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    payload["aihub_filekeys"] = []
    converted_fp = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return input_fp, converted_fp


def _safe_zip_member_name(member_name: str) -> None:
    """Reject zip members with absolute paths, drive prefixes, or path traversal."""
    if not member_name or "\x00" in member_name or member_name.startswith(("/", "\\")):
        raise ValueError(f"Unsafe zip member path: {member_name!r}")
    if ntpath.splitdrive(member_name)[0]:
        raise ValueError(f"Drive-prefixed zip member path rejected: {member_name!r}")
    parts = [p for p in re.split(r"[/\\]+", member_name) if p]
    if any(p == ".." or ":" in p for p in parts):
        raise ValueError(f"Path traversal in zip member rejected: {member_name!r}")


def _unique_jpeg_rel_path(source: str, orig_file: str, country: str | None, used_paths: set[str]) -> str:
    """Create collision-free relative JPEG path under images/<source>/."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(orig_file).stem).strip("._") or "frame"
    if source == "rdd2022":
        sub = re.sub(r"[^A-Za-z0-9._-]+", "_", country or "unknown")
        candidate = f"images/rdd2022/{sub}/{stem}.jpg"
    else:
        candidate = f"images/{source}/{stem}.jpg"

    if candidate in used_paths:
        digest = hashlib.sha256(f"{source}:{orig_file}".encode("utf-8")).hexdigest()[:8]
        parent = candidate.rsplit("/", 1)[0]
        candidate = f"{parent}/{stem}_{digest}.jpg"
    used_paths.add(candidate)
    return candidate


def _find_zip_member_for_sample(
    file_name: str,
    member_lookup: Mapping[str, str],
) -> str | None:
    """Resolve exact zip member path for a frame filename."""
    return member_lookup.get(file_name)


def _write_checksums(data_dir: Path, manifest_path: Path, rel_paths: Sequence[str]) -> tuple[Path, str]:
    """Write checksums.sha256 for manifest.csv and all referenced image files."""
    checksums_path = data_dir / "checksums.sha256"
    targets = ["manifest.csv", *sorted(set(rel_paths))]
    lines: list[str] = []
    for rel in targets:
        target = (data_dir / rel).resolve()
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel}")
    text = "\n".join(lines) + ("\n" if lines else "")
    atomic_write_text(checksums_path, text)
    checksums_sha = hashlib.sha256(checksums_path.read_bytes()).hexdigest()
    return checksums_path, checksums_sha


def _cleanup_stale_images(images_dir: Path, keep_rel_paths: set[str], data_dir: Path) -> None:
    """Remove stale files under data_dir/images not referenced in final manifest."""
    if not images_dir.is_dir():
        return
    for item in sorted(images_dir.rglob("*"), reverse=True):
        if item.is_file():
            rel = item.relative_to(data_dir).as_posix()
            if rel not in keep_rel_paths:
                item.unlink(missing_ok=True)
        elif item.is_dir():
            try:
                item.rmdir()
            except OSError:
                pass


def _try_reuse_completed_state(
    cfg: PrepareConfig,
    state: Mapping[str, Any],
    config_hash: str,
    input_fp: str,
) -> dict[str, Any] | None:
    """Return existing summary if state, config, inputs, and on-disk outputs all match and validate."""
    if cfg.force_stage:
        return None
    if not (
        state.get("completed") is True
        and state.get("config_hash") == config_hash
        and state.get("input_fingerprint") == input_fp
    ):
        return None

    data_dir = cfg.data_dir
    manifest_path = data_dir / "manifest.csv"
    meta_path = data_dir / "dataset_meta.json"
    checksums_path = data_dir / "checksums.sha256"
    if not (manifest_path.is_file() and meta_path.is_file() and checksums_path.is_file()):
        return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        records = load_manifest(manifest_path)
    except Exception:
        return None

    actual_manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if meta.get("manifest_sha256") != actual_manifest_sha:
        return None

    errors = call_validate_manifest(manifest_path, records, data_dir, meta_path=meta_path)
    if errors:
        return None

    # Existence and SHA-256 verification for all referenced images.
    for rec in records:
        d = record_to_dict(rec)
        rel = d.get("path")
        if not rel:
            return None
        img_file = data_dir / str(rel)
        if not img_file.is_file():
            return None
        expected_sha = d.get("image_sha256")
        if expected_sha and hashlib.sha256(img_file.read_bytes()).hexdigest() != str(expected_sha).lower():
            return None

    return {
        "dataset_id": meta.get("dataset_id"),
        "manifest_sha256": actual_manifest_sha,
        "manifest_path": str(manifest_path),
        "meta_path": str(meta_path),
        "checksums_path": str(checksums_path),
        "counts": meta.get("counts", {}),
        "excluded_stats": meta.get("excluded_stats", {}),
        "reused": True,
    }


def prepare_dataset(cfg: PrepareConfig) -> dict[str, Any]:
    """Run resumable dataset preparation: download/load, filter, convert, dedup, split, validate."""
    progress = ProgressReporter(cfg.verbosity)
    workers = default_worker_count(cfg.workers)
    progress.stage(f"Dataset preparation: {workers} local workers; sequential API downloads")
    data_dir = cfg.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    state_path = data_dir / ".prep_state.json"
    temp_root = data_dir / ".prep_tmp"

    if (
        cfg.aihub_labels_dir is None
        and cfg.aihub_zips_dir is None
        and not cfg.download_aihub
        and cfg.rdd_dir is None
        and not cfg.rdd_download
    ):
        raise ValueError("No data sources configured: provide AIHub and/or RDD2022 options.")

    # Resolve target AIHub filekeys from explicit filekeys and/or stage.
    target_filekeys: list[int] = list(cfg.aihub_filekeys)
    if cfg.aihub_stage is not None:
        for fk in _load_stage_filekeys(cfg.aihub_stage):
            if fk not in target_filekeys:
                target_filekeys.append(fk)

    effective_download_aihub = cfg.download_aihub or (cfg.aihub_zips_dir is None and bool(target_filekeys))

    # Resolve AIHub tree and annotation zips if AIHub is enabled.
    aihub_enabled = bool(
        cfg.aihub_labels_dir is not None
        or cfg.aihub_zips_dir is not None
        or effective_download_aihub
        or target_filekeys
    )
    remote_by_key: dict[int, RemoteFile] = {}
    remote_by_split_name: dict[tuple[str | None, str], RemoteFile] = {}
    remote_by_name: dict[str, list[RemoteFile]] = defaultdict(list)

    if aihub_enabled and (effective_download_aihub or target_filekeys):
        progress.stage("Fetch AIHub file list")
        tree_text, tree_source, tree_status = fetch_tree(
            DATASET_KEY,
            allow_cache=True,
            cache_path=DEFAULT_TREE_CACHE if DEFAULT_TREE_CACHE.is_file() else None,
        )
        progress.info(f"AIHub list: source={tree_source}, HTTP={tree_status}")
        all_remote = parse_tree(tree_text)
        for rf in all_remote:
            remote_by_key[rf.filekey] = rf
            if "/2.Images" in rf.path or "2.Images" in rf.path.split("/"):
                split_hint = "train" if rf.path.startswith("1.") else ("val" if rf.path.startswith("2.") else None)
                norm = _normalize_zip_key(Path(rf.path).name)
                remote_by_split_name[(split_hint, norm)] = rf
                remote_by_name[norm].append(rf)

        if effective_download_aihub and not target_filekeys and cfg.aihub_zips_dir is None:
            raise ValueError(
                "download_aihub=True requires aihub_filekeys, aihub_stage, or local aihub_zips_dir."
            )

    # Locate or download AIHub annotation zips.
    annotation_zips: list[Path] = []
    if cfg.aihub_labels_dir is not None:
        if not cfg.aihub_labels_dir.is_dir():
            raise FileNotFoundError(f"aihub_labels_dir does not exist: {cfg.aihub_labels_dir}")
        annotation_zips = sorted(p for p in cfg.aihub_labels_dir.rglob("*.zip") if p.is_file())
        if not annotation_zips:
            raise FileNotFoundError(f"No AIHub annotation zip files found in {cfg.aihub_labels_dir}.")
    elif aihub_enabled:
        default_labels_dir = data_dir / "aihub" / "labels"
        if default_labels_dir.is_dir():
            annotation_zips = sorted(p for p in default_labels_dir.rglob("*.zip") if p.is_file())
        if effective_download_aihub:
            annotation_zips = ensure_annotations(
                select_files(list(remote_by_key.values()), pattern=r"1\.Annotations/"),
                default_labels_dir, lambda: load_api_key(ROOT), progress,
            )
            if not annotation_zips:
                raise FileNotFoundError(f"No AIHub annotation zip files found in {default_labels_dir}.")

    # Resolve RDD2022 source.
    rdd_dir = cfg.rdd_dir
    if cfg.rdd_download:
        if rdd_dir is None:
            rdd_dir = data_dir / "rdd2022"
        progress.stage("Check RDD2022 source cache")
        has_existing = rdd_cache_complete(rdd_dir, progress=progress)
        if cfg.force_stage or not has_existing:
            download_rdd2022_kaggle(rdd_dir, progress=progress)

    progress.info("Computing input fingerprint...")
    config_hash = cfg.config_hash()
    conv_hash = cfg.conversion_hash()
    input_cfg = dataclasses.replace(cfg, rdd_dir=rdd_dir)
    # Selection changes require rebuilding the manifest, but do not change JPEG
    # bytes of an already acquired image. Keep its cache when sources match.
    input_fp, converted_input_fp = _compute_input_fingerprints(input_cfg, annotation_zips, target_filekeys)

    existing_state: dict[str, Any] = {}
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_state = loaded
        except (OSError, json.JSONDecodeError):
            existing_state = {}

    reused = _try_reuse_completed_state(cfg, existing_state, config_hash, input_fp)
    if reused is not None:
        progress.info("Dataset cache verified; preparation already complete")
        return reused

    # Determine reusable converted-image cache from interrupted or compatible prior run.
    # Reuse depends on conversion settings (short_side/jpeg_quality/upscale_small), NOT on
    # whether additional filekeys or RDD metadata changed since the previous run.
    can_reuse_converted = (
        not cfg.force_stage
        and existing_state.get("conversion_hash") == conv_hash
    )
    allow_disk_recovery = (
        not cfg.force_stage
        and (not existing_state or existing_state.get("conversion_hash") == conv_hash)
    )
    converted_cache: dict[str, dict[str, Any]] = {}
    if can_reuse_converted and isinstance(existing_state.get("converted"), dict):
        converted_cache = dict(existing_state["converted"])
    elif allow_disk_recovery:
        converted_cache = _bootstrap_converted_cache_from_manifest(
            data_dir,
            short_side=cfg.short_side,
            jpeg_quality=cfg.jpeg_quality,
            upscale_small=cfg.upscale_small,
        )
        if converted_cache:
            progress.info(f"Bootstrapped {len(converted_cache)} image cache entries from existing manifest.csv")

    completed_filekeys: dict[str, dict[str, Any]] = {}
    if can_reuse_converted and isinstance(existing_state.get("completed_filekeys"), dict):
        completed_filekeys = {
            str(k): dict(v)
            for k, v in existing_state["completed_filekeys"].items()
            if isinstance(v, dict)
        }

    state_payload: dict[str, Any] = {
        "completed": False,
        "config_hash": config_hash,
        "conversion_hash": conv_hash,
        "input_fingerprint": input_fp,
        "converted_input_fingerprint": converted_input_fp,
        "converted": converted_cache,
        "completed_filekeys": completed_filekeys,
    }
    atomic_write_json(state_path, state_payload)

    rng = random.Random(cfg.seed)
    excluded_stats: dict[str, int] = defaultdict(int)
    converted_records: list[dict[str, Any]] = []
    used_rel_paths: set[str] = set()

    def _save_progress() -> None:
        state_payload["converted"] = converted_cache
        state_payload["completed_filekeys"] = completed_filekeys
        atomic_write_json(state_path, state_payload)

    def _snapshot_cache_entry(cache_key: str, expected_rel: str) -> tuple[str, int, int, str] | None:
        cached = converted_cache.get(cache_key)
        if not isinstance(cached, dict):
            return None
        cached_rel = str(cached.get("path", ""))
        cached_sha = str(cached.get("image_sha256", ""))
        if cached_rel != expected_rel or not cached_sha:
            return None
        try:
            return cached_rel, int(cached["orig_width"]), int(cached["orig_height"]), cached_sha
        except (KeyError, TypeError, ValueError):
            return None

    def _verify_cache_snapshot(snap: tuple[str, int, int, str] | None) -> tuple[int, int, str] | None:
        if snap is None:
            return None
        cached_rel, ow, oh, cached_sha = snap
        disk_path = data_dir / cached_rel
        if not disk_path.is_file():
            return None
        if hashlib.sha256(disk_path.read_bytes()).hexdigest() != cached_sha:
            return None
        return ow, oh, cached_sha

    def _try_cache_hit(
        cache_key: str,
        expected_rel: str,
        *,
        orig_w: Any = None,
        orig_h: Any = None,
    ) -> tuple[int, int, str] | None:
        verified = _verify_cache_snapshot(_snapshot_cache_entry(cache_key, expected_rel))
        if verified is not None:
            return verified
        if allow_disk_recovery and orig_w and orig_h:
            return _try_recover_disk_jpeg(
                data_dir / expected_rel,
                orig_w,
                orig_h,
                short_side=cfg.short_side,
                upscale_small=cfg.upscale_small,
            )
        return None

    def _convert_task(task, local_archives, opened_archives):
        sample, rel, cache_snap, source = task
        verified = _verify_cache_snapshot(cache_snap)
        if verified is None and allow_disk_recovery:
            verified = _try_recover_disk_jpeg(
                data_dir / rel,
                sample.get("orig_width"),
                sample.get("orig_height"),
                short_side=cfg.short_side,
                upscale_small=cfg.upscale_small,
            )
        if verified is not None:
            return sample, rel, verified, True, None
        if isinstance(source, tuple) and source[1] is None:
            return sample, rel, None, False, "missing_image_in_zip"
        try:
            if isinstance(source, tuple):
                archive, member = source
                if not hasattr(local_archives, "files"):
                    local_archives.files = {}
                if archive not in local_archives.files:
                    local_archives.files[archive] = zipfile.ZipFile(archive)
                    opened_archives.append(local_archives.files[archive])
                source = local_archives.files[archive].read(member)
            result = convert_image_to_jpeg(
                source, data_dir / rel, short_side=cfg.short_side,
                quality=cfg.jpeg_quality, upscale_small=cfg.upscale_small,
            )
            return sample, rel, result, False, None
        except (ValueError, RuntimeError, zipfile.BadZipFile):
            return sample, rel, None, False, "unreadable"

    def _convert_tasks(tasks, source, filekey=None):
        hits = 0
        newly_converted = 0
        cache_updated = False
        missing_files: list[str] = []
        unreadable_files: list[str] = []
        local_archives = threading.local()
        opened_archives = []
        results = ordered_map(lambda task: _convert_task(task, local_archives, opened_archives), tasks, workers)
        try:
            for sample, rel, result, cached, fail_reason in progress.track(
                results, total=len(tasks), desc=f"{source} JPEG conversion", unit="images"
            ):
                if result is None:
                    if fail_reason == "missing_image_in_zip":
                        excluded_stats["missing_image_in_zip"] += 1
                        missing_files.append(str(sample["orig_file"]))
                    else:
                        excluded_stats["unreadable_image" if source == "aihub" else "excluded_unreadable_image"] += 1
                        unreadable_files.append(str(sample["orig_file"]))
                    continue
                ow, oh, sha = result
                hits += int(cached)
                if cached:
                    progress.detail(f"Cache hit: {rel}")
                else:
                    newly_converted += 1
                ckey = f"{source}:{sample['orig_file']}"
                new_entry = {"path": rel, "orig_width": ow, "orig_height": oh, "image_sha256": sha}
                if converted_cache.get(ckey) != new_entry:
                    converted_cache[ckey] = new_entry
                    cache_updated = True
                rec = dict(sample)
                for key in ("candidate_zips", "image_path", "annotation_path", "annotation_format"):
                    rec.pop(key, None)
                rec.update(path=rel, orig_width=ow, orig_height=oh, image_sha256=sha)
                if filekey is not None:
                    rec["orig_filekey"] = filekey
                converted_records.append(rec)
                if not cached and newly_converted % 200 == 0:
                    _save_progress()
        finally:
            results.close()
            for archive in opened_archives:
                archive.close()
            if newly_converted > 0 or cache_updated:
                _save_progress()
        progress.info(f"{source}: {len(tasks)} processed ({hits} cache hits, {newly_converted} newly converted)")
        return missing_files, unreadable_files

    # -----------------------------------------------------------------------
    # Stage A: AIHub candidates -> match zips -> sample -> convert sequentially
    # -----------------------------------------------------------------------
    if annotation_zips:
        progress.stage(f"Parse {len(annotation_zips)} AIHub annotation ZIPs")
        aihub_samples, aihub_excl = parse_aihub_annotations(
            annotation_zips,
            allow_pothole_with_normal_markers=cfg.allow_pothole_with_normal_markers,
            allow_obstacles=cfg.allow_obstacles,
            min_pothole_area=cfg.min_pothole_area,
            progress=progress,
        )
        for k, v in aihub_excl.items():
            excluded_stats[k] += v

        local_by_sn, local_by_name, local_by_member = (
            _discover_local_aihub_zips(cfg.aihub_zips_dir)
            if (cfg.aihub_zips_dir and cfg.aihub_zips_dir.is_dir())
            else ({}, {}, {})
        )
        selected_remote_keys = set(target_filekeys) if effective_download_aihub else set()

        matched_aihub: list[tuple[dict[str, Any], tuple[str, Any]]] = []
        for s in aihub_samples:
            orig_split = s["orig_split"]
            cand_zips = [_normalize_zip_key(z) for z in s["candidate_zips"]]
            fn = s["orig_file"]

            # 1) Prefer local image zip matching (split, zip_name) or zip_name
            chosen_local: Path | None = None
            for zname in cand_zips:
                if (orig_split, zname) in local_by_sn:
                    chosen_local = local_by_sn[(orig_split, zname)]
                    break
                if len(local_by_name.get(zname, [])) == 1:
                    chosen_local = local_by_name[zname][0]
                    break
            if chosen_local is None and fn in local_by_member:
                chosen_local = local_by_member[fn][0][0]

            if chosen_local is not None:
                matched_aihub.append((s, ("local", chosen_local)))
                continue

            # 2) Otherwise match a scheduled remote filekey if download_aihub=True
            chosen_remote: RemoteFile | None = None
            if selected_remote_keys:
                for zname in cand_zips:
                    rf = remote_by_split_name.get((orig_split, zname))
                    if rf is None and len(remote_by_name.get(zname, [])) == 1:
                        rf = remote_by_name[zname][0]
                    if rf is not None and rf.filekey in selected_remote_keys:
                        chosen_remote = rf
                        break

            if chosen_remote is not None:
                s["orig_filekey"] = chosen_remote.filekey
                matched_aihub.append((s, ("remote", chosen_remote)))
            else:
                excluded_stats["missing_image_zip"] += 1

        # Apply max_per_drive and aihub_max_samples deterministically
        matched_dicts = [m[0] for m in matched_aihub]
        source_by_file = {m[0]["orig_file"]: m[1] for m in matched_aihub}

        capped_drive, dropped_drive = _apply_max_per_drive(matched_dicts, cfg.max_per_drive, rng)
        excluded_stats["max_per_drive"] += dropped_drive

        if cfg.aihub_max_samples is not None and len(capped_drive) > cfg.aihub_max_samples:
            before = len(capped_drive)
            capped_drive = _balanced_cap(capped_drive, cfg.aihub_max_samples, rng)
            excluded_stats["aihub_max_samples"] += before - len(capped_drive)

        # Group selected frames by image zip source so each zip is processed sequentially.
        by_local_zip: dict[Path, list[dict[str, Any]]] = defaultdict(list)
        by_remote_key: dict[int, tuple[RemoteFile, list[dict[str, Any]]]] = {}
        for s in capped_drive:
            kind, target = source_by_file[s["orig_file"]]
            if kind == "local":
                by_local_zip[target].append(s)
            else:
                rf: RemoteFile = target
                if rf.filekey not in by_remote_key:
                    by_remote_key[rf.filekey] = (rf, [])
                by_remote_key[rf.filekey][1].append(s)

        def _process_zip_frames(
            zip_path: Path,
            frames: Sequence[dict[str, Any]],
            filekey: int | None,
            *,
            ignore_missing: bool = False,
            preplanned_rels: Mapping[str, str] | None = None,
        ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
            unresolved: list[dict[str, Any]] = []
            tasks = []
            with zipfile.ZipFile(zip_path, "r") as zf:
                member_lookup = {}
                for member in zf.namelist():
                    if not member.endswith("/"):
                        _safe_zip_member_name(member)
                        member_lookup[Path(member).name] = member
                for sample in frames:
                    member = _find_zip_member_for_sample(sample["orig_file"], member_lookup)
                    if member is None and ignore_missing:
                        unresolved.append(sample)
                        continue
                    if preplanned_rels is not None and sample["orig_file"] in preplanned_rels:
                        rel = preplanned_rels[sample["orig_file"]]
                    else:
                        rel = call_safe_rel_path(_unique_jpeg_rel_path(
                            "aihub", sample["orig_file"], sample.get("country"), used_rel_paths), data_dir)
                    cache_snap = _snapshot_cache_entry(f"aihub:{sample['orig_file']}", rel)
                    if member is None and cache_snap is None and not (allow_disk_recovery and (data_dir / rel).is_file()):
                        excluded_stats["missing_image_in_zip"] += 1
                        continue
                    tasks.append((sample, rel, cache_snap, (zip_path, member)))
            missing_list, unreadable_list = _convert_tasks(tasks, "aihub", filekey)
            return unresolved, missing_list, unreadable_list

        for zpath in sorted(by_local_zip):
            _process_zip_frames(zpath, by_local_zip[zpath], filekey=None)
            _save_progress()

        if by_remote_key:
            api_key = None
            temp_root.mkdir(parents=True, exist_ok=True)
            cancel_download = threading.Event()
            managed_root = data_dir / "aihub"
            managed_zips = (
                [
                    p
                    for p in sorted(managed_root.rglob("*.zip"))
                    if p.is_file()
                    and not _is_annotation_zip_path(p)
                    and "labels" not in p.relative_to(managed_root).parts
                ]
                if managed_root.is_dir()
                else []
            )
            managed_tars = sorted(managed_root.rglob("download_*.tar*")) if managed_root.is_dir() else []

            # Pre-assign deterministic relative JPEG paths in exact sorted(by_remote_key) order
            # so upfront image-cache auditing and skipped archives preserve identical dataset_id.
            ordered_fkeys = sorted(by_remote_key)
            planned_by_fkey: dict[int, list[tuple[dict[str, Any], str]]] = {}
            for fkey in ordered_fkeys:
                _, frames = by_remote_key[fkey]
                planned_by_fkey[fkey] = [
                    (
                        s,
                        call_safe_rel_path(
                            _unique_jpeg_rel_path("aihub", s["orig_file"], s.get("country"), used_rel_paths),
                            data_dir,
                        ),
                    )
                    for s in frames
                ]

            def _find_local_reusable_zips(fkey: int, rf: RemoteFile) -> list[Path] | None:
                stage = temp_root / f"key_{fkey}"
                merged_dir = stage / "merged"
                if merged_dir.is_dir():
                    merged = sorted(merged_dir.rglob("*.zip"))
                    expected = [path for path in merged if path.name == Path(rf.path).name]
                    if expected and all(_valid_zip(path) for path in expected):
                        return expected
                for path in managed_zips:
                    if path.name != Path(rf.path).name:
                        continue
                    _, split = _infer_aihub_zip_hints(path)
                    remote_split = "train" if rf.path.startswith("1.") else "val" if rf.path.startswith("2.") else None
                    if split is not None and split != remote_split:
                        continue
                    try:
                        with zipfile.ZipFile(path) as local_zip:
                            has_images = any(
                                Path(name).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
                                for name in local_zip.namelist()
                            )
                        if has_images and _valid_zip(path):
                            return [path]
                    except (OSError, zipfile.BadZipFile):
                        continue
                return None

            def _find_existing_tar(fkey: int) -> tuple[Path, int, bool] | None:
                stage = temp_root / f"key_{fkey}"
                candidates = [
                    stage / f"download_{fkey}.tar",
                    stage / f"download_{fkey}.tar.part",
                ]
                for p in managed_tars:
                    if p.name in {f"download_{fkey}.tar", f"download_{fkey}.tar.part"}:
                        candidates.append(p)
                for p in candidates:
                    if p.is_file():
                        size = p.stat().st_size
                        if size > 0:
                            return p, size, p.name.endswith(".part")
                return None

            def _audit_remote_fkey(fkey: int) -> dict[str, Any]:
                rf, _ = by_remote_key[fkey]
                planned = planned_by_fkey[fkey]
                prev_done = completed_filekeys.get(str(fkey), {})
                known_missing = set(prev_done.get("missing", [])) if isinstance(prev_done, dict) else set()
                known_unreadable = set(prev_done.get("unreadable", [])) if isinstance(prev_done, dict) else set()

                verified_hits: list[tuple[dict[str, Any], str, tuple[int, int, str]]] = []
                skipped_missing = 0
                skipped_unreadable = 0
                all_accounted = not cfg.force_stage

                if all_accounted:
                    for s, rel in planned:
                        fname = str(s["orig_file"])
                        hit = _try_cache_hit(
                            f"aihub:{fname}",
                            rel,
                            orig_w=s.get("orig_width"),
                            orig_h=s.get("orig_height"),
                        )
                        if hit is not None:
                            verified_hits.append((s, rel, hit))
                        elif fname in known_missing:
                            skipped_missing += 1
                        elif fname in known_unreadable:
                            skipped_unreadable += 1
                        else:
                            all_accounted = False
                            break

                if all_accounted:
                    return {
                        "fkey": fkey,
                        "status": "cached",
                        "hits": verified_hits,
                        "missing": skipped_missing,
                        "unreadable": skipped_unreadable,
                    }

                local_zips = _find_local_reusable_zips(fkey, rf)
                if local_zips:
                    return {"fkey": fkey, "status": "extracted_zip", "zips": local_zips}

                tar_info = _find_existing_tar(fkey)
                if tar_info is not None:
                    return {"fkey": fkey, "status": "tar_resume", "tar_info": tar_info}

                return {"fkey": fkey, "status": "download"}

            # Upfront parallel audit across all target AIHub image archives (just like labels!)
            progress.stage(f"AIHub image cache: checking {len(ordered_fkeys)} target archives")
            audit_iter = ordered_map(_audit_remote_fkey, ordered_fkeys, workers)
            audit_by_fkey: dict[int, dict[str, Any]] = {}
            try:
                for audit in progress.track(
                    audit_iter,
                    total=len(ordered_fkeys),
                    desc="Verify AIHub image cache",
                    unit="archives",
                ):
                    audit_by_fkey[audit["fkey"]] = audit
            finally:
                audit_iter.close()

            cached_keys: list[int] = []
            extracted_keys: list[int] = []
            resume_keys: list[int] = []
            download_keys: list[int] = []
            cached_jpeg_total = 0
            remaining_bytes = 0.0
            for fkey in ordered_fkeys:
                st = audit_by_fkey[fkey]["status"]
                rf = by_remote_key[fkey][0]
                if st == "cached":
                    cached_keys.append(fkey)
                    cached_jpeg_total += len(audit_by_fkey[fkey]["hits"])
                elif st == "extracted_zip":
                    extracted_keys.append(fkey)
                elif st == "tar_resume":
                    resume_keys.append(fkey)
                    tar_path_found, tar_size, is_part = audit_by_fkey[fkey]["tar_info"]
                    if is_part:
                        remaining_bytes += max(0.0, rf.size_bytes - tar_size)
                else:
                    download_keys.append(fkey)
                    remaining_bytes += rf.size_bytes

            progress.info(
                f"AIHub image cache summary ({len(ordered_fkeys)} target archives): "
                f"{len(cached_keys)} already converted ({cached_jpeg_total} JPEGs, skipping), "
                f"{len(extracted_keys)} extracted ZIP ready, "
                f"{len(resume_keys)} TAR resume ready, "
                f"{len(download_keys)} to download (~{human_bytes(remaining_bytes)} remaining)"
            )

            # Commit verified/recovered records for already-converted archives right away.
            cache_dirty = False
            for fkey in cached_keys:
                audit = audit_by_fkey[fkey]
                rf = by_remote_key[fkey][0]
                progress.detail(
                    f"Skipping filekey={fkey} {rf.path}: {len(audit['hits'])} JPEGs verified on disk"
                )
                excluded_stats["missing_image_in_zip"] += audit["missing"]
                excluded_stats["unreadable_image"] += audit["unreadable"]
                for s, rel, (ow, oh, sha) in audit["hits"]:
                    ckey = f"aihub:{s['orig_file']}"
                    entry = {"path": rel, "orig_width": ow, "orig_height": oh, "image_sha256": sha}
                    if converted_cache.get(ckey) != entry:
                        converted_cache[ckey] = entry
                        cache_dirty = True
                    rec = dict(s)
                    rec.pop("candidate_zips", None)
                    rec["path"] = rel
                    rec["orig_width"] = ow
                    rec["orig_height"] = oh
                    rec["image_sha256"] = sha
                    rec["orig_filekey"] = fkey
                    converted_records.append(rec)
            if cache_dirty:
                _save_progress()

            pending_fkeys = [fkey for fkey in ordered_fkeys if audit_by_fkey[fkey]["status"] != "cached"]
            positions = {key: index for index, key in enumerate(pending_fkeys, 1)}

            def _acquire(fkey):
                nonlocal api_key
                rf, _ = by_remote_key[fkey]
                audit = audit_by_fkey[fkey]
                if audit["status"] == "extracted_zip":
                    progress.info(
                        f"[{positions[fkey]}/{len(pending_fkeys)}] filekey={fkey} {rf.path}: "
                        f"reusing extracted local ZIP"
                    )
                    return audit["zips"]
                progress.info(
                    f"[{positions[fkey]}/{len(pending_fkeys)}] acquire filekey={fkey} "
                    f"{rf.path} ({human_bytes(rf.size_bytes)})"
                )
                stage = temp_root / f"key_{fkey}"
                stage.mkdir(parents=True, exist_ok=True)
                local_zips = _find_local_reusable_zips(fkey, rf)
                if local_zips:
                    progress.info(f"Reusing extracted ZIP for filekey={fkey}")
                    return local_zips
                estimated = max(1024 * 1024, int(rf.size_bytes * 2.5))
                ok, free = check_disk_space(stage, estimated)
                if not ok:
                    raise OSError(f"Insufficient disk space for {rf.path}: need {human_bytes(estimated)}, available {human_bytes(free)}")
                tar = stage / f"download_{fkey}.tar"
                for path in managed_tars:
                    if path.name in {tar.name, tar.name + ".part"}:
                        tar = path.with_name(tar.name)
                        break
                if api_key is None:
                    api_key = load_api_key(ROOT)
                download_tar(rf, api_key, tar, progress=progress, cancel_event=cancel_download)
                return tar

            def _can_prefetch(current, following):
                needed = int((by_remote_key[current][0].size_bytes + by_remote_key[following][0].size_bytes) * 2.5)
                ok, _ = check_disk_space(temp_root, needed)
                enabled = cfg.prefetch and ok
                if cfg.prefetch and not ok:
                    progress.info("Disk backpressure: wait for current archive cleanup before next download")
                return enabled

            if pending_fkeys:
                progress.stage(
                    f"AIHub images: processing {len(pending_fkeys)} remaining archives "
                    f"(~{human_bytes(remaining_bytes)} to download)"
                )
                from contextlib import closing
                with closing(pipeline(pending_fkeys, _acquire, can_prefetch=_can_prefetch,
                                      on_close=cancel_download.set)) as acquired:
                    for archive_index, (fkey, acquired_tar) in enumerate(acquired, 1):
                        rf, frames = by_remote_key[fkey]
                        progress.info(f"[{archive_index}/{len(pending_fkeys)}] processing image filekey={fkey} ({rf.path})")
                        stage_dir = temp_root / f"key_{fkey}"
                        stage_dir.mkdir(parents=True, exist_ok=True)
                        tar_path = stage_dir / f"download_{fkey}.tar"
                        merged_outputs = (
                            acquired_tar
                            if isinstance(acquired_tar, list)
                            else extract_and_merge(acquired_tar, stage_dir / "merged", progress=progress)
                        )
                        if cfg.cleanup_temp_downloads:
                            tar_path.unlink(missing_ok=True)
                        zip_outputs = [p for p in merged_outputs if p.suffix.lower() == ".zip"]
                        preplanned_map = {s["orig_file"]: rel for s, rel in planned_by_fkey[fkey]}
                        pending_frames = list(frames)
                        fkey_missing: list[str] = []
                        fkey_unreadable: list[str] = []
                        for idx_z, zp in enumerate(zip_outputs):
                            is_last = idx_z == len(zip_outputs) - 1
                            pending_frames, miss_part, unread_part = _process_zip_frames(
                                zp,
                                pending_frames,
                                filekey=fkey,
                                ignore_missing=not is_last,
                                preplanned_rels=preplanned_map,
                            )
                            fkey_missing.extend(miss_part)
                            fkey_unreadable.extend(unread_part)
                        completed_filekeys[str(fkey)] = {
                            "missing": sorted(set(fkey_missing)),
                            "unreadable": sorted(set(fkey_unreadable)),
                        }
                        _save_progress()
                        if cfg.cleanup_temp_downloads:
                            progress.info(f"Cleaning temporary archive {fkey}")
                            shutil.rmtree(stage_dir, ignore_errors=True)

    # -----------------------------------------------------------------------
    # Stage B: RDD2022 discovery and conversion
    # -----------------------------------------------------------------------
    if rdd_dir is not None:
        progress.stage(f"RDD2022 image and annotation discovery ({workers} workers)")
        rdd_samples, rdd_stats = discover_rdd2022_samples(rdd_dir, progress=progress, workers=workers)
        for key in ("excluded_missing_label", "excluded_invalid_label", "excluded_unreadable_image"):
            excluded_stats[key] += rdd_stats.get(key, 0)

        if cfg.min_pothole_area > 0.0:
            kept_rdd: list[dict[str, Any]] = []
            for s in rdd_samples:
                if s["label"] == 1 and s["max_pothole_area_ratio"] < cfg.min_pothole_area:
                    excluded_stats["small_pothole_area"] += 1
                    continue
                kept_rdd.append(s)
            rdd_samples = kept_rdd

        if cfg.rdd_max_samples is not None and len(rdd_samples) > cfg.rdd_max_samples:
            before = len(rdd_samples)
            rdd_samples = _balanced_cap(rdd_samples, cfg.rdd_max_samples, rng)
            excluded_stats["rdd_max_samples"] += before - len(rdd_samples)

        tasks = []
        for sample in rdd_samples:
            rel = call_safe_rel_path(_unique_jpeg_rel_path(
                "rdd2022", sample["orig_file"], sample.get("country"), used_rel_paths), data_dir)
            cache_snap = _snapshot_cache_entry(f"rdd2022:{sample['orig_file']}", rel)
            tasks.append((sample, rel, cache_snap, sample["image_path"]))
        _convert_tasks(tasks, "rdd2022")

    if not converted_records:
        raise RuntimeError("No valid samples remained after filtering and image conversion.")

    # -----------------------------------------------------------------------
    # Stage C: Cross-source/name image SHA-256 deduplication before splitting
    # -----------------------------------------------------------------------
    progress.stage("Deduplicate, assign splits, write manifest and checksums")
    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in sorted(converted_records, key=lambda r: (r["source"], r["orig_file"], r["path"])):
        by_sha[str(rec["image_sha256"])].append(rec)

    deduped_rows: list[dict[str, Any]] = []
    for sha, group_recs in sorted(by_sha.items()):
        labels = {int(r["label"]) for r in group_recs}
        if len(labels) > 1:
            excluded_stats["duplicate_image_label_conflict"] += len(group_recs)
            continue
        deduped_rows.append(group_recs[0])
        if len(group_recs) > 1:
            excluded_stats["duplicate_image_sha256"] += len(group_recs) - 1

    if not deduped_rows:
        raise RuntimeError("No valid samples remained after duplicate image resolution.")

    # Prune any images on disk not referenced by final deduplicated records.
    keep_paths = {str(r["path"]) for r in deduped_rows}
    _cleanup_stale_images(data_dir / "images", keep_paths, data_dir)

    # -----------------------------------------------------------------------
    # Stage D: Group-level split assignment, manifest/meta/checksums, validation
    # -----------------------------------------------------------------------
    pre_split_records = [make_manifest_record({**row, "split": ""}) for row in deduped_rows]
    split_records, split_assignments = call_assign_group_splits(
        pre_split_records,
        ratios=cfg.ratios,
        seed=cfg.seed,
    )

    policy = cfg.policy_dict()
    manifest_path = data_dir / "manifest.csv"
    call_write_manifest(manifest_path, split_records)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    dataset_id = call_compute_dataset_id(
        manifest_path,
        split_records,
        data_dir,
        manifest_sha256,
        policy=policy,
    )

    final_dicts = [record_to_dict(r) for r in split_records]
    final_rel_paths = [call_safe_rel_path(str(d["path"]), data_dir) for d in final_dicts]
    checksums_path, checksums_sha256 = _write_checksums(data_dir, manifest_path, final_rel_paths)

    by_split: dict[str, int] = defaultdict(int)
    by_label: dict[str, int] = defaultdict(int)
    by_source: dict[str, int] = defaultdict(int)
    by_source_split_label: dict[str, dict[str, dict[str, int]]] = {}
    rdd_countries: dict[str, int] = defaultdict(int)
    groups: set[str] = set()

    for d in final_dicts:
        sp = str(d["split"])
        lbl_int = int(d["label"])
        lbl_name = CLASSES[lbl_int] if 0 <= lbl_int < len(CLASSES) else str(lbl_int)
        src = str(d["source"])
        grp = str(d["group"])
        groups.add(grp)
        by_split[sp] += 1
        by_label[lbl_name] += 1
        by_source[src] += 1
        src_bucket = by_source_split_label.setdefault(src, {})
        sp_bucket = src_bucket.setdefault(sp, {name: 0 for name in CLASSES})
        sp_bucket[lbl_name] = sp_bucket.get(lbl_name, 0) + 1
        if src == "rdd2022":
            rdd_countries[str(d.get("country") or "unknown")] += 1

    counts = {
        "total": len(final_dicts),
        "by_split": dict(sorted(by_split.items())),
        "by_label": dict(sorted(by_label.items())),
        "by_source": dict(sorted(by_source.items())),
        "by_source_split_label": by_source_split_label,
        "group_count": len(groups),
        "rdd2022_by_country": dict(sorted(rdd_countries.items())),
    }

    notices: list[str] = []
    if by_source.get("aihub"):
        notices.append(AIHUB_LICENSE_NOTICE)
    if by_source.get("rdd2022"):
        notices.append(RDD_LICENSE_NOTICE)

    meta_path = data_dir / "dataset_meta.json"
    dataset_meta = {
        "dataset_id": dataset_id,
        "manifest_sha256": manifest_sha256,
        "checksums_sha256": checksums_sha256,
        "classes": list(CLASSES),
        "positive_label": 1,
        "positive_class": CLASSES[1],
        "policy": policy,
        "config_hash": config_hash,
        "counts": counts,
        "excluded_stats": dict(sorted(excluded_stats.items())),
        "split_assignments": split_assignments,
        "notices": notices,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(meta_path, dataset_meta)

    progress.stage("Validate prepared manifest and images")
    validation_errors = call_validate_manifest(
        manifest_path,
        split_records,
        data_dir,
        meta_path=meta_path,
    )
    if validation_errors:
        raise RuntimeError(
            "Prepared dataset failed manifest validation: " + "; ".join(validation_errors)
        )

    if cfg.cleanup_temp_downloads and temp_root.is_dir():
        shutil.rmtree(temp_root, ignore_errors=True)

    state_payload.update(
        {
            "completed": True,
            "dataset_id": dataset_id,
            "manifest_sha256": manifest_sha256,
            "converted": converted_cache,
        }
    )
    atomic_write_json(state_path, state_payload)

    return {
        "dataset_id": dataset_id,
        "manifest_sha256": manifest_sha256,
        "manifest_path": str(manifest_path),
        "meta_path": str(meta_path),
        "checksums_path": str(checksums_path),
        "counts": counts,
        "excluded_stats": dict(sorted(excluded_stats.items())),
        "reused": False,
    }

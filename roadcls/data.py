"""Manifest schema, safe relative paths, group splitting, validation, and PyTorch Dataset."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, replace
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import random
from typing import Any, Iterable, Mapping, Sequence

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from roadcls.config import CLASSES, atomic_write_text

MANIFEST_COLUMNS = (
    "path",
    "label",
    "split",
    "source",
    "group",
    "orig_file",
    "orig_archive",
    "orig_split",
    "country",
    "drive",
    "orig_width",
    "orig_height",
    "weather",
    "daytime",
    "road_type",
    "has_crack",
    "has_manhole",
    "has_filled",
    "max_pothole_area_ratio",
    "pothole_count",
    "image_sha256",
)
REQUIRED_MANIFEST_COLUMNS = ("path", "label", "split", "source", "group")
VALID_SPLITS = ("train", "val", "test")
VALID_SOURCES = ("aihub", "rdd2022")


@dataclass
class ManifestRecord:
    """Single image entry in manifest.csv.

    Unknown auxiliary metadata must remain None (serialized as empty string ''),
    never disguised as 0 or False.
    """

    path: str
    label: int
    split: str
    source: str
    group: str
    orig_file: str | None = None
    orig_archive: str | None = None
    orig_split: str | None = None
    country: str | None = None
    drive: str | None = None
    orig_width: int | None = None
    orig_height: int | None = None
    weather: str | None = None
    daytime: str | None = None
    road_type: str | None = None
    has_crack: bool | None = None
    has_manhole: bool | None = None
    has_filled: bool | None = None
    max_pothole_area_ratio: float | None = None
    pothole_count: int | None = None
    image_sha256: str | None = None


@dataclass
class ValidationReport:
    """Structured result returned by validate_manifest."""

    valid: bool
    dataset_id: str
    total: int
    counts: dict[str, Any]
    errors: list[str]
    warnings: list[str]


def normalize_rel_path(rel: str) -> str:
    """Validate and normalize a relative path to POSIX '/' form without leading/parent escapes."""
    if not isinstance(rel, str):
        raise ValueError(f"Relative path must be a str, got {type(rel).__name__}")
    raw = rel.strip()
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid empty or null relative path: {rel!r}")
    if raw.endswith(("/", "\\")):
        raise ValueError(f"Relative file path must not end with separator: {rel!r}")
    win_path = PureWindowsPath(raw)
    if win_path.drive or win_path.root or raw.startswith(("/", "\\")):
        raise ValueError(f"Absolute paths and drive letters are forbidden: {rel!r}")

    posix_raw = raw.replace("\\", "/")
    segments = posix_raw.split("/")
    if any(seg == ".." for seg in segments):
        raise ValueError(f"Parent traversal ('..') is forbidden in relative path: {rel!r}")

    clean = PurePosixPath(posix_raw).as_posix()
    if (
        not clean
        or clean in (".", "..")
        or clean.startswith("/")
        or PureWindowsPath(clean).drive
        or PureWindowsPath(clean).root
    ):
        raise ValueError(f"Invalid normalized relative path: {rel!r}")
    return clean


def safe_rel_path(rel: str, root: Path) -> Path:
    """Resolve relative path `rel` strictly inside `root`, raising ValueError on escape.

    Unlike `normalize_rel_path(rel)` which returns a POSIX relative string,
    `safe_rel_path(rel, root)` returns the resolved `Path` inside `root.resolve()`.
    """
    clean = normalize_rel_path(rel)
    root_resolved = Path(root).resolve()
    candidate = (root_resolved / clean).resolve()
    if candidate == root_resolved or not candidate.is_relative_to(root_resolved):
        raise ValueError(f"Path {rel!r} escapes root {root_resolved}")
    return candidate


def compute_dataset_id(
    records: Sequence[ManifestRecord],
    policy: Mapping[str, Any] | None = None,
) -> str:
    """Compute deterministic SHA-256 dataset ID over core record fields and policy."""
    canonical_rows = sorted(
        (
            str(r.path).replace("\\", "/"),
            int(r.label),
            str(r.split),
            str(r.source),
            str(r.group),
        )
        for r in records
    )
    payload = {
        "records": canonical_rows,
        "policy": dict(policy) if policy is not None else {},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _parse_opt_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped != "" else None


def _parse_opt_int(value: str | None, field_name: str, row_num: int) -> int | None:
    if value is None or value.strip() == "":
        return None
    try:
        return int(value.strip())
    except ValueError as exc:
        raise ValueError(f"Row {row_num}: invalid integer for {field_name}: {value!r}") from exc


def _parse_opt_float(value: str | None, field_name: str, row_num: int) -> float | None:
    if value is None or value.strip() == "":
        return None
    try:
        parsed = float(value.strip())
    except ValueError as exc:
        raise ValueError(f"Row {row_num}: invalid float for {field_name}: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Row {row_num}: non-finite float for {field_name}: {value!r}")
    return parsed


def _parse_opt_bool(value: str | None, field_name: str, row_num: int) -> bool | None:
    if value is None or value.strip() == "":
        return None
    normalized = value.strip().lower()
    if normalized in ("1", "true"):
        return True
    if normalized in ("0", "false"):
        return False
    raise ValueError(f"Row {row_num}: invalid boolean for {field_name}: {value!r}")


def _row_to_record(row: Mapping[str, str | None], row_num: int) -> ManifestRecord:
    raw_label = row.get("label")
    if raw_label is None or raw_label.strip() == "":
        raise ValueError(f"Row {row_num}: missing required 'label'")
    try:
        label = int(raw_label.strip())
    except ValueError as exc:
        raise ValueError(f"Row {row_num}: invalid integer for label: {raw_label!r}") from exc

    return ManifestRecord(
        path=(row.get("path") or "").strip(),
        label=label,
        split=(row.get("split") or "").strip(),
        source=(row.get("source") or "").strip(),
        group=(row.get("group") or "").strip(),
        orig_file=_parse_opt_str(row.get("orig_file")),
        orig_archive=_parse_opt_str(row.get("orig_archive")),
        orig_split=_parse_opt_str(row.get("orig_split")),
        country=_parse_opt_str(row.get("country")),
        drive=_parse_opt_str(row.get("drive")),
        orig_width=_parse_opt_int(row.get("orig_width"), "orig_width", row_num),
        orig_height=_parse_opt_int(row.get("orig_height"), "orig_height", row_num),
        weather=_parse_opt_str(row.get("weather")),
        daytime=_parse_opt_str(row.get("daytime")),
        road_type=_parse_opt_str(row.get("road_type")),
        has_crack=_parse_opt_bool(row.get("has_crack"), "has_crack", row_num),
        has_manhole=_parse_opt_bool(row.get("has_manhole"), "has_manhole", row_num),
        has_filled=_parse_opt_bool(row.get("has_filled"), "has_filled", row_num),
        max_pothole_area_ratio=_parse_opt_float(
            row.get("max_pothole_area_ratio"), "max_pothole_area_ratio", row_num
        ),
        pothole_count=_parse_opt_int(row.get("pothole_count"), "pothole_count", row_num),
        image_sha256=_parse_opt_str(row.get("image_sha256")),
    )


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def load_manifest(manifest_path: Path) -> list[ManifestRecord]:
    """Load manifest CSV into typed ManifestRecord objects."""
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty manifest or missing header: {path}")
        missing = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Manifest {path} missing required columns: {missing}")
        return [_row_to_record(row, idx) for idx, row in enumerate(reader, start=2)]


def write_manifest(manifest_path: Path, records: Sequence[ManifestRecord]) -> str:
    """Atomically write manifest CSV and return SHA-256 hex digest of written bytes."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(MANIFEST_COLUMNS)
    for rec in records:
        norm_path = normalize_rel_path(rec.path)
        row_values = []
        for col in MANIFEST_COLUMNS:
            val = norm_path if col == "path" else getattr(rec, col)
            row_values.append(_format_cell(val))
        writer.writerow(row_values)

    text = buf.getvalue()
    target = Path(manifest_path)
    atomic_write_text(target, text, encoding="utf-8")
    return hashlib.sha256(target.read_bytes()).hexdigest()


def validate_manifest(
    manifest_path: Path,
    data_dir: Path,
    *,
    check_files: bool = True,
    check_readable: bool = False,
    meta_path: Path | None = None,
) -> ValidationReport:
    """Validate manifest schema, values, path safety, split leakage, images, and metadata."""
    mpath = Path(manifest_path)
    ddir = Path(data_dir)
    errors: list[str] = []
    warnings: list[str] = []

    by_split: dict[str, int] = {s: 0 for s in VALID_SPLITS}
    by_source: dict[str, int] = {s: 0 for s in VALID_SOURCES}
    by_label: dict[str, int] = {name: 0 for name in CLASSES}
    by_split_source_label: dict[str, dict[str, dict[str, int]]] = {
        s: {} for s in VALID_SPLITS
    }

    empty_counts: dict[str, Any] = {
        "by_split": by_split,
        "by_source": by_source,
        "by_split_source_label": by_split_source_label,
        "by_label": by_label,
    }

    if not mpath.is_file():
        errors.append(f"Manifest file does not exist: {mpath}")
        return ValidationReport(
            valid=False,
            dataset_id="",
            total=0,
            counts=empty_counts,
            errors=errors,
            warnings=warnings,
        )

    file_sha256 = hashlib.sha256(mpath.read_bytes()).hexdigest()

    raw_rows: list[dict[str, str]] = []
    with mpath.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            errors.append(f"Manifest header is missing or file is empty: {mpath}")
            return ValidationReport(
                valid=False,
                dataset_id="",
                total=0,
                counts=empty_counts,
                errors=errors,
                warnings=warnings,
            )
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            errors.append(f"Manifest contains duplicate header columns: {reader.fieldnames}")
        missing_cols = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in reader.fieldnames]
        if missing_cols:
            errors.append(f"Manifest missing required columns: {missing_cols}")
            return ValidationReport(
                valid=False,
                dataset_id="",
                total=0,
                counts=empty_counts,
                errors=errors,
                warnings=warnings,
            )
        for row in reader:
            raw_rows.append(row)

    parsed_records: list[ManifestRecord] = []
    seen_paths: Counter[str] = Counter()
    path_to_splits: dict[str, set[str]] = defaultdict(set)
    group_to_splits: dict[str, set[str]] = defaultdict(set)

    for row_num, row in enumerate(raw_rows, start=2):
        if None in row:
            errors.append(f"Row {row_num}: extra unmapped columns in CSV row")
        try:
            rec = _row_to_record(row, row_num)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        parsed_records.append(rec)

        resolved: Path | None = None
        norm_path: str | None = None
        try:
            norm_path = normalize_rel_path(rec.path)
            resolved = safe_rel_path(rec.path, ddir)
        except ValueError as exc:
            errors.append(f"Row {row_num}: unsafe path {rec.path!r}: {exc}")

        if rec.label not in (0, 1):
            errors.append(f"Row {row_num}: invalid label {rec.label!r} (expected 0 or 1)")
        if rec.split not in VALID_SPLITS:
            errors.append(f"Row {row_num}: invalid split {rec.split!r} (expected one of {VALID_SPLITS})")
        if rec.source not in VALID_SOURCES:
            errors.append(f"Row {row_num}: invalid source {rec.source!r} (expected one of {VALID_SOURCES})")
        if not rec.group:
            errors.append(f"Row {row_num}: group must be non-empty")

        if rec.max_pothole_area_ratio is not None and not (0.0 <= rec.max_pothole_area_ratio <= 1.0):
            errors.append(
                f"Row {row_num}: max_pothole_area_ratio={rec.max_pothole_area_ratio} outside [0.0, 1.0]"
            )
        if rec.pothole_count is not None and rec.pothole_count < 0:
            errors.append(f"Row {row_num}: pothole_count must be >= 0, got {rec.pothole_count}")

        if norm_path is not None:
            seen_paths[norm_path] += 1
            if rec.split:
                path_to_splits[norm_path].add(rec.split)
        if rec.group and rec.split:
            group_to_splits[rec.group].add(rec.split)

        if resolved is not None and (check_files or check_readable):
            if not resolved.is_file():
                errors.append(f"Row {row_num}: image file missing: {norm_path} ({resolved})")
            elif check_readable:
                try:
                    with Image.open(resolved) as img:
                        img.verify()
                    with Image.open(resolved) as img:
                        width, height = img.size
                        img.load()
                    if width <= 0 or height <= 0:
                        errors.append(
                            f"Row {row_num}: invalid image size {width}x{height} for {norm_path}"
                        )
                except Exception as exc:
                    errors.append(f"Row {row_num}: unreadable image {norm_path}: {exc}")

        if rec.split in VALID_SPLITS:
            by_split[rec.split] += 1
        if rec.source in VALID_SOURCES:
            by_source[rec.source] += 1
        if rec.label in (0, 1):
            cls_name = CLASSES[rec.label]
            by_label[cls_name] += 1
            if rec.split in VALID_SPLITS and rec.source in VALID_SOURCES:
                src_bucket = by_split_source_label[rec.split].setdefault(
                    rec.source, {name: 0 for name in CLASSES}
                )
                src_bucket[cls_name] += 1

    if len(raw_rows) == 0:
        errors.append("Manifest contains 0 records.")

    for p, cnt in sorted(seen_paths.items()):
        if cnt > 1:
            errors.append(f"Duplicate path in manifest ({cnt}x): {p}")

    for p, splits in sorted(path_to_splits.items()):
        if len(splits) > 1:
            errors.append(f"Path leakage across splits {sorted(splits)}: {p}")

    for g, splits in sorted(group_to_splits.items()):
        if len(splits) > 1:
            errors.append(f"Group leakage across splits {sorted(splits)}: {g}")

    for split_name in VALID_SPLITS:
        if by_split[split_name] == 0:
            warnings.append(f"Split {split_name!r} has 0 samples.")
            continue
        split_class_totals = {name: 0 for name in CLASSES}
        for src_counts in by_split_source_label[split_name].values():
            for name in CLASSES:
                split_class_totals[name] += src_counts[name]
        for name in CLASSES:
            if split_class_totals[name] == 0:
                warnings.append(f"Split {split_name!r} is missing class {name!r}.")

        for src_name, src_counts in sorted(by_split_source_label[split_name].items()):
            for name in CLASSES:
                if src_counts[name] == 0:
                    warnings.append(
                        f"(split={split_name!r}, source={src_name!r}) is missing class {name!r}."
                    )

    policy: Mapping[str, Any] | None = None
    meta_data: Mapping[str, Any] | None = None
    if meta_path is not None:
        mp = Path(meta_path)
        if not mp.is_file():
            errors.append(f"Metadata file not found: {mp}")
        else:
            try:
                loaded = json.loads(mp.read_text(encoding="utf-8"))
                if not isinstance(loaded, Mapping):
                    errors.append(f"Metadata file must contain a JSON object: {mp}")
                else:
                    meta_data = loaded
                    raw_policy = loaded.get("policy")
                    if isinstance(raw_policy, Mapping):
                        policy = raw_policy
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"Failed to read metadata file {mp}: {exc}")

    dataset_id = compute_dataset_id(parsed_records, policy=policy)
    if meta_data is not None:
        expected_sha = meta_data.get("manifest_sha256")
        if expected_sha != file_sha256:
            errors.append(
                f"manifest_sha256 mismatch: metadata={expected_sha!r}, actual={file_sha256!r}"
            )
        expected_id = meta_data.get("dataset_id")
        if expected_id != dataset_id:
            errors.append(
                f"dataset_id mismatch: metadata={expected_id!r}, actual={dataset_id!r}"
            )

    return ValidationReport(
        valid=len(errors) == 0,
        dataset_id=dataset_id,
        total=len(raw_rows),
        counts=empty_counts,
        errors=errors,
        warnings=warnings,
    )


def assign_group_splits(
    records: Sequence[ManifestRecord],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 123,
) -> tuple[list[ManifestRecord], dict[str, str]]:
    """Assign splits deterministically at group granularity with zero group leakage.

    Balances `(source, label)` strata and overall split totals toward `ratios`
    while keeping all records sharing the same `group` in one split.
    """
    if len(ratios) != len(VALID_SPLITS):
        raise ValueError(f"ratios must have {len(VALID_SPLITS)} entries, got {ratios!r}")
    if any(r < 0 or not math.isfinite(r) for r in ratios) or sum(ratios) <= 0:
        raise ValueError(f"ratios must be non-negative with positive sum, got {ratios!r}")

    if not records:
        return [], {}

    total_ratio = float(sum(ratios))
    fracs = {s: float(r) / total_ratio for s, r in zip(VALID_SPLITS, ratios)}
    eligible_splits = [s for s in VALID_SPLITS if fracs[s] > 0.0]

    groups: dict[str, list[ManifestRecord]] = defaultdict(list)
    total_strata: Counter[tuple[str, int]] = Counter()
    for rec in records:
        if not rec.group or not str(rec.group).strip():
            raise ValueError(f"ManifestRecord has empty group: {rec!r}")
        groups[rec.group].append(rec)
        total_strata[(rec.source, int(rec.label))] += 1

    total_n = len(records)
    target_n = {s: total_n * fracs[s] for s in eligible_splits}
    target_strata = {
        s: {st: cnt * fracs[s] for st, cnt in total_strata.items()} for s in eligible_splits
    }

    rng = random.Random(seed)
    group_keys = sorted(groups.keys())
    rng.shuffle(group_keys)
    # Assign larger groups first so smaller groups can fine-tune ratios.
    group_keys.sort(key=lambda g: -len(groups[g]))

    cur_n = {s: 0 for s in eligible_splits}
    cur_strata = {s: Counter() for s in eligible_splits}
    group_to_split: dict[str, str] = {}

    for g in group_keys:
        grp_records = groups[g]
        g_n = len(grp_records)
        g_strata = Counter((r.source, int(r.label)) for r in grp_records)

        best_split = eligible_splits[0]
        best_score: tuple[float, float, float] | None = None

        for split_name in eligible_splits:
            t_n = max(target_n[split_name], 1e-9)
            before_total = ((cur_n[split_name] - target_n[split_name]) ** 2) / t_n
            after_total = ((cur_n[split_name] + g_n - target_n[split_name]) ** 2) / t_n
            delta_total = after_total - before_total

            delta_strata = 0.0
            for st, st_cnt in g_strata.items():
                t_st = max(target_strata[split_name][st], 1e-9)
                before_st = ((cur_strata[split_name][st] - target_strata[split_name][st]) ** 2) / t_st
                after_st = (
                    (cur_strata[split_name][st] + st_cnt - target_strata[split_name][st]) ** 2
                ) / t_st
                delta_strata += after_st - before_st

            cost = delta_total + delta_strata / max(len(g_strata), 1)
            fill_ratio = cur_n[split_name] / t_n
            score = (round(cost, 12), round(fill_ratio, 12), rng.random())
            if best_score is None or score < best_score:
                best_score = score
                best_split = split_name

        group_to_split[g] = best_split
        cur_n[best_split] += g_n
        cur_strata[best_split].update(g_strata)

    updated = [replace(rec, split=group_to_split[rec.group]) for rec in records]
    return updated, group_to_split


class ManifestDataset(Dataset):
    """PyTorch Dataset backed by a manifest CSV and root data directory."""

    def __init__(
        self,
        manifest_path: Path,
        data_dir: Path,
        split: str,
        transform=None,
        *,
        records: Sequence[ManifestRecord] | None = None,
        return_meta: bool = False,
        source: str | None = None,
        bbox_cropper: Any | None = None,
        bbox_post_transform: Any | None = None,
    ) -> None:
        if bbox_cropper is not None and split != "train":
            raise ValueError("bbox_cropper is only allowed on split='train'")
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
        self.manifest_path = Path(manifest_path)
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.bbox_cropper = bbox_cropper
        self.bbox_post_transform = bbox_post_transform
        self.return_meta = bool(return_meta)
        self.classes = CLASSES

        all_records = list(records) if records is not None else load_manifest(self.manifest_path)
        self.records: list[ManifestRecord] = [r for r in all_records if r.split == split and (source is None or r.source == source)]

        self._resolved_paths: list[Path] = []
        self.paths: list[str] = []
        self.targets: list[int] = []
        self.sources: list[str] = []

        for rec in self.records:
            if int(rec.label) not in (0, 1):
                raise ValueError(f"Invalid label {rec.label!r} for record {rec.path!r}")
            norm = normalize_rel_path(rec.path)
            resolved = safe_rel_path(rec.path, self.data_dir)
            self._resolved_paths.append(resolved)
            self.paths.append(norm)
            self.targets.append(int(rec.label))
            self.sources.append(rec.source)
        self._path_to_idx = {path: idx for idx, path in enumerate(self.paths)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_path = self._resolved_paths[idx]
        with Image.open(img_path) as handle:
            img = handle.convert("RGB")
        did_crop = False
        if self.bbox_cropper is not None:
            img, did_crop = self.bbox_cropper(img, rec)
        transform = self.bbox_post_transform if did_crop and self.bbox_post_transform is not None else self.transform
        if transform is not None:
            img = transform(img)
        label = int(rec.label)
        if self.return_meta:
            return img, label, {
                "path": self.paths[idx],
                "source": rec.source,
                "group": rec.group,
            }
        return img, label

    def get_by_path(self, rel_path: str):
        return self[self._path_to_idx[normalize_rel_path(rel_path)]]

    def subset_by_paths(self, rel_paths: Sequence[str], *, return_meta: bool | None = None) -> ManifestDataset:
        records = [self.records[self._path_to_idx[normalize_rel_path(path)]] for path in rel_paths]
        return ManifestDataset(self.manifest_path, self.data_dir, self.split, self.transform,
                               records=records, return_meta=self.return_meta if return_meta is None else return_meta)


class CombinedRoadDataset(Dataset):
    """Unified manifest ordering with separately accessible source datasets."""

    def __init__(self, manifest_path: Path, data_dir: Path, split: str, transform=None, *,
                 records: Sequence[ManifestRecord] | None = None, return_meta: bool = False,
                 bbox_cropper: Any | None = None, bbox_post_transform: Any | None = None) -> None:
        if bbox_cropper is not None and split != "train":
            raise ValueError("bbox_cropper is only allowed on split='train'")
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
        self.manifest_path, self.data_dir, self.split = Path(manifest_path), Path(data_dir), split
        self.transform, self.return_meta, self.classes = transform, bool(return_meta), CLASSES
        all_records = list(records) if records is not None else load_manifest(self.manifest_path)
        self.records = [r for r in all_records if r.split == split]
        sources = {"aihub", "rdd2022"} | {r.source for r in self.records}
        self.datasets = {s: ManifestDataset(self.manifest_path, self.data_dir, split, transform,
                          records=self.records, source=s, return_meta=return_meta,
                          bbox_cropper=bbox_cropper, bbox_post_transform=bbox_post_transform)
                         for s in sorted(sources)}
        self.aihub, self.rdd = self.datasets["aihub"], self.datasets["rdd2022"]
        counters: dict[str, int] = defaultdict(int)
        self._index_map = []
        for rec in self.records:
            self._index_map.append((rec.source, counters[rec.source]))
            counters[rec.source] += 1
        self.paths = [normalize_rel_path(r.path) for r in self.records]
        self.targets = [int(r.label) for r in self.records]
        self.sources = [r.source for r in self.records]
        self._path_to_idx = {path: idx for idx, path in enumerate(self.paths)}

    def __len__(self) -> int:
        return len(self._index_map)

    def __getitem__(self, idx: int):
        source, local_idx = self._index_map[idx]
        return self.datasets[source][local_idx]

    def get_source_dataset(self, source: str) -> ManifestDataset:
        return self.datasets["rdd2022" if source == "rdd" else source]

    def get_by_path(self, rel_path: str):
        return self[self._path_to_idx[normalize_rel_path(rel_path)]]

    def subset_by_paths(self, rel_paths: Sequence[str], *, return_meta: bool | None = None) -> ManifestDataset:
        records = [self.records[self._path_to_idx[normalize_rel_path(path)]] for path in rel_paths]
        return ManifestDataset(self.manifest_path, self.data_dir, self.split, self.transform,
                               records=records, return_meta=self.return_meta if return_meta is None else return_meta)

    def make_loader(self, *, source: str | None = None, batch_size: int = 32, shuffle: bool = False,
                    sampler=None, num_workers: int = 0, pin_memory: bool = False,
                    persistent_workers: bool = False) -> DataLoader:
        return DataLoader(self if source is None else self.get_source_dataset(source), batch_size=batch_size,
                          shuffle=shuffle, sampler=sampler, num_workers=num_workers, pin_memory=pin_memory,
                          persistent_workers=persistent_workers)


def class_counts(dataset_or_records: Any) -> dict[str, int]:
    """Return {'normal': n0, 'pothole': n1} for a Dataset, records sequence, or label iterable."""
    counts = {name: 0 for name in CLASSES}
    if hasattr(dataset_or_records, "targets"):
        labels: Iterable[Any] = dataset_or_records.targets
    else:
        labels = dataset_or_records

    for item in labels:
        label = int(item.label) if isinstance(item, ManifestRecord) else int(item)
        if label not in (0, 1):
            raise ValueError(f"Invalid label {label!r}; expected 0 or 1.")
        counts[CLASSES[label]] += 1
    return counts


class EpochSampler(Sampler[int]):
    """Deterministic per-epoch permutation sampler supporting mid-epoch resume via start_index."""

    def __init__(self, num_samples: int, seed: int, epoch: int, start_index: int = 0) -> None:
        if num_samples < 0:
            raise ValueError(f"num_samples must be >= 0, got {num_samples}")
        if start_index < 0:
            raise ValueError(f"start_index must be >= 0, got {start_index}")
        try:
            super().__init__()
        except TypeError:
            super().__init__(None)
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.start_index = int(start_index)

    def __iter__(self):
        if self.num_samples == 0 or self.start_index >= self.num_samples:
            return iter(())
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.num_samples, generator=generator).tolist()
        return iter(perm[self.start_index :])

    def __len__(self) -> int:
        return max(0, self.num_samples - self.start_index)

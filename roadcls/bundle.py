"""Dataset bundling, safe import, and cryptographic integrity verification."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from roadcls.aihub_client import safe_extract_tar, safe_extract_zip
from roadcls.config import atomic_write_text
from roadcls.progress import ProgressReporter, ensure_progress
from roadcls.data import load_manifest
from roadcls.prepare import (
    call_compute_dataset_id,
    call_safe_rel_path,
    call_validate_manifest,
    record_to_dict,
)

_SHA256_LINE_RE = re.compile(r"^(?P<digest>[0-9a-fA-F]{64})\s+\*?(?P<path>.+?)\s*$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def upsert_checksum_entry(checksums_path: Path, rel_path: str, digest: str) -> None:
    """Atomically insert or update a single SHA-256 entry in checksums.sha256."""
    checksums_path = Path(checksums_path)
    norm_rel = rel_path.replace("\\", "/").strip()
    norm_digest = digest.strip().lower()
    entries: dict[str, str] = {}
    if checksums_path.is_file():
        for raw_line in checksums_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            match = _SHA256_LINE_RE.match(line)
            if match:
                entries[match.group("path").replace("\\", "/")] = match.group("digest").lower()
    entries[norm_rel] = norm_digest
    lines = [f"{sha}  {path}" for path, sha in sorted(entries.items())]
    atomic_write_text(checksums_path, "\n".join(lines) + "\n", encoding="utf-8")


def _parse_checksums_file(checksums_path: Path, data_dir: Path) -> tuple[dict[str, str], list[str]]:
    """Parse checksums.sha256 lines and validate relative paths."""
    parsed: dict[str, str] = {}
    errors: list[str] = []
    try:
        content = checksums_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return {}, [f"Unable to read checksums.sha256: {exc}"]

    for lineno, raw_line in enumerate(content.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        match = _SHA256_LINE_RE.match(line)
        if not match:
            errors.append(f"Malformed checksums.sha256 line {lineno}: {raw_line!r}")
            continue
        digest = match.group("digest").lower()
        raw_rel = match.group("path")
        try:
            rel = call_safe_rel_path(raw_rel, data_dir)
        except ValueError as exc:
            errors.append(f"Unsafe path in checksums.sha256 line {lineno}: {exc}")
            continue
        if rel in parsed and parsed[rel] != digest:
            errors.append(f"Conflicting checksum entries for {rel}")
            continue
        parsed[rel] = digest
    return parsed, errors


def verify_dataset_integrity(
    data_dir: Path,
    *,
    check_hashes: bool = True,
    check_readable: bool = False,
    require_checksums: bool = True,
    progress: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Verify manifest.csv, dataset_meta.json, checksums.sha256, validate_manifest, and image hashes."""
    data_dir = Path(data_dir)
    errors: list[str] = []
    missing_files: list[str] = []
    mismatched_hashes: list[str] = []
    unreadable_files: list[str] = []

    manifest_path = data_dir / "manifest.csv"
    meta_path = data_dir / "dataset_meta.json"
    checksums_path = data_dir / "checksums.sha256"

    if not manifest_path.is_file():
        missing_files.append("manifest.csv")
        errors.append(f"Missing manifest.csv in {data_dir}")
    if not meta_path.is_file():
        missing_files.append("dataset_meta.json")
        errors.append(f"Missing dataset_meta.json in {data_dir}")
    if check_hashes and require_checksums and not checksums_path.is_file():
        missing_files.append("checksums.sha256")
        errors.append(f"Missing checksums.sha256 in {data_dir}")

    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_meta, dict):
                errors.append("dataset_meta.json must contain a JSON object.")
            else:
                meta = loaded_meta
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid dataset_meta.json: {exc}")

    records: list[Any] = []
    manifest_sha256: str | None = None
    computed_dataset_id: str | None = None
    if manifest_path.is_file():
        manifest_sha256 = _sha256_file(manifest_path)
        try:
            records = list(load_manifest(manifest_path))
        except Exception as exc:
            errors.append(f"Failed to load manifest.csv: {exc}")

    if manifest_path.is_file() and manifest_sha256 is not None:
        val_errors = call_validate_manifest(
            manifest_path,
            records,
            data_dir,
            meta_path=meta_path if meta_path.is_file() else None,
        )
        errors.extend(val_errors)
        try:
            policy = meta.get("policy") if isinstance(meta.get("policy"), dict) else None
            computed_dataset_id = call_compute_dataset_id(
                manifest_path,
                records,
                data_dir,
                manifest_sha256,
                policy=policy,
            )
        except Exception as exc:
            errors.append(f"Failed to compute dataset_id: {exc}")

    meta_dataset_id = meta.get("dataset_id")
    meta_manifest_sha = meta.get("manifest_sha256")
    if meta:
        if not meta_dataset_id:
            errors.append("dataset_meta.json missing 'dataset_id'.")
        elif computed_dataset_id is not None and str(meta_dataset_id) != str(computed_dataset_id):
            errors.append(
                f"dataset_id mismatch: meta has {meta_dataset_id!r}, computed {computed_dataset_id!r}"
            )
        if not meta_manifest_sha:
            errors.append("dataset_meta.json missing 'manifest_sha256'.")
        elif manifest_sha256 is not None and str(meta_manifest_sha) != manifest_sha256:
            errors.append(
                f"manifest_sha256 mismatch: meta has {meta_manifest_sha!r}, actual {manifest_sha256!r}"
            )

    checksum_map: dict[str, str] = {}
    if check_hashes and checksums_path.is_file():
        checksum_map, cs_errors = _parse_checksums_file(checksums_path, data_dir)
        errors.extend(cs_errors)
        if manifest_sha256 is not None:
            recorded_manifest_sha = checksum_map.get("manifest.csv")
            if recorded_manifest_sha is None:
                errors.append("checksums.sha256 missing entry for 'manifest.csv'")
            elif recorded_manifest_sha != manifest_sha256:
                mismatched_hashes.append("manifest.csv")
                errors.append("SHA-256 mismatch for manifest.csv vs checksums.sha256")

    actual_hashes: dict[str, str] = {}
    if manifest_sha256 is not None:
        actual_hashes["manifest.csv"] = manifest_sha256

    checked_files = 0
    seen_rel_paths: set[str] = set()
    for rec in ensure_progress(progress).track(records, desc="Verify dataset hashes and images"):
        d = record_to_dict(rec)
        raw_path = str(d.get("path") or "")
        try:
            rel = call_safe_rel_path(raw_path, data_dir)
        except ValueError as exc:
            errors.append(f"Invalid manifest image path {raw_path!r}: {exc}")
            continue
        seen_rel_paths.add(rel)
        img_path = data_dir / rel
        if not img_path.is_file():
            missing_files.append(rel)
            errors.append(f"Missing image file: {rel}")
            continue

        checked_files += 1
        if check_hashes:
            if rel not in actual_hashes:
                actual_hashes[rel] = _sha256_file(img_path)
            actual_sha = actual_hashes[rel]
            expected_rec_sha = d.get("image_sha256")
            if expected_rec_sha and str(expected_rec_sha).lower() != actual_sha:
                mismatched_hashes.append(rel)
                errors.append(f"Image SHA-256 mismatch vs manifest for {rel}")
            if checksum_map:
                if rel not in checksum_map:
                    errors.append(f"checksums.sha256 missing entry for {rel}")
                elif checksum_map[rel] != actual_sha:
                    if rel not in mismatched_hashes:
                        mismatched_hashes.append(rel)
                    errors.append(f"Image SHA-256 mismatch vs checksums.sha256 for {rel}")

        if check_readable:
            try:
                with Image.open(img_path) as im:
                    im.load()
                    w, h = im.size
                    if w <= 0 or h <= 0:
                        raise ValueError(f"0x0 dimensions {(w, h)}")
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                unreadable_files.append(rel)
                errors.append(f"Unreadable image {rel}: {exc}")

    # Verify any additional files listed in checksums.sha256.
    if check_hashes and checksum_map:
        for rel, expected_sha in sorted(checksum_map.items()):
            if rel in actual_hashes:
                continue
            target = data_dir / rel
            if not target.is_file():
                missing_files.append(rel)
                errors.append(f"File listed in checksums.sha256 is missing: {rel}")
                continue
            actual_sha = _sha256_file(target)
            actual_hashes[rel] = actual_sha
            if actual_sha != expected_sha:
                mismatched_hashes.append(rel)
                errors.append(f"SHA-256 mismatch vs checksums.sha256 for {rel}")

    return {
        "ok": len(errors) == 0,
        "valid": len(errors) == 0,
        "errors": errors,
        "dataset_id": meta_dataset_id or computed_dataset_id,
        "computed_dataset_id": computed_dataset_id,
        "manifest_sha256": manifest_sha256,
        "counts": meta.get("counts", {}),
        "checked_files": checked_files,
        "has_bboxes": (data_dir / "bboxes.json").is_file(),
        "missing_files": sorted(set(missing_files)),
        "mismatched_hashes": sorted(set(mismatched_hashes)),
        "unreadable_files": sorted(set(unreadable_files)),
    }


def _archive_format_for(bundle_path: Path) -> str:
    name_lower = bundle_path.name.lower()
    if name_lower.endswith(".zip"):
        return "zip"
    if name_lower.endswith(".tar"):
        return "tar"
    return "tar.gz"


def export_bundle(
    data_dir: Path,
    bundle_path: Path,
    *,
    include_checksums: bool = True,
    progress: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Verify dataset integrity and atomically pack manifest, metadata, checksums, optional bboxes.json, and images."""
    data_dir = Path(data_dir)
    bundle_path = Path(bundle_path)
    bboxes_path = data_dir / "bboxes.json"
    has_bboxes = bboxes_path.is_file()
    checksums_path = data_dir / "checksums.sha256"
    if has_bboxes and include_checksums and checksums_path.is_file():
        existing_cs, _ = _parse_checksums_file(checksums_path, data_dir)
        if "bboxes.json" not in existing_cs:
            upsert_checksum_entry(checksums_path, "bboxes.json", _sha256_file(bboxes_path))

    report = verify_dataset_integrity(
        data_dir,
        check_hashes=True,
        check_readable=False,
        require_checksums=include_checksums,
        progress=progress,
    )
    if not report["ok"]:
        raise RuntimeError("Dataset failed integrity check before export: " + "; ".join(report["errors"]))

    records = list(load_manifest(data_dir / "manifest.csv"))
    image_rel_paths = sorted(
        {call_safe_rel_path(str(record_to_dict(r)["path"]), data_dir) for r in records}
    )

    archive_rel_paths = ["manifest.csv", "dataset_meta.json"]
    if include_checksums:
        archive_rel_paths.append("checksums.sha256")
    if has_bboxes:
        archive_rel_paths.append("bboxes.json")
    archive_rel_paths.extend(image_rel_paths)

    fmt = _archive_format_for(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=bundle_path.parent,
            prefix=f".{bundle_path.name}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            if fmt == "zip":
                with zipfile.ZipFile(tmp_fh, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for rel in ensure_progress(progress).track(archive_rel_paths, desc="Export bundle"):
                        zf.write(data_dir / rel, arcname=rel)
            else:
                tar_mode = "w" if fmt == "tar" else "w:gz"
                with tarfile.open(fileobj=tmp_fh, mode=tar_mode) as tf:
                    for rel in ensure_progress(progress).track(archive_rel_paths, desc="Export bundle"):
                        tf.add(data_dir / rel, arcname=rel, recursive=False)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())

        os.replace(tmp_path, bundle_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return {
        "bundle_path": str(bundle_path),
        "dataset_id": report["dataset_id"],
        "manifest_sha256": report["manifest_sha256"],
        "has_bboxes": has_bboxes,
        "file_count": len(archive_rel_paths),
        "total_bytes": int(bundle_path.stat().st_size),
    }


def _install_staged_bundle(stage_dir: Path, target_data_dir: Path, rel_paths: list[str]) -> None:
    """Install verified bundle contents into target_data_dir without altering unrelated directories."""
    target_data_dir.mkdir(parents=True, exist_ok=True)

    # Atomically replace images/ directory if bundle uses images/, preserving unrelated dirs (e.g. aihub/).
    staged_images = stage_dir / "images"
    target_images = target_data_dir / "images"
    backup_images: Path | None = None
    if staged_images.is_dir():
        if target_images.exists():
            backup_images = target_data_dir / f".images_backup_{os.getpid()}"
            if backup_images.exists():
                shutil.rmtree(backup_images)
            os.replace(target_images, backup_images)
        try:
            shutil.move(str(staged_images), str(target_images))
        except Exception:
            if backup_images is not None and backup_images.exists() and not target_images.exists():
                os.replace(backup_images, target_images)
            raise
        if backup_images is not None and backup_images.exists():
            shutil.rmtree(backup_images, ignore_errors=True)

    # Copy/move any referenced image paths outside images/ if present.
    for rel in rel_paths:
        if rel.startswith("images/"):
            continue
        src = stage_dir / rel
        dst = target_data_dir / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # Atomically replace top-level metadata/manifest/checksums/bboxes files.
    for fname in ("manifest.csv", "dataset_meta.json", "checksums.sha256", "bboxes.json"):
        src = stage_dir / fname
        if src.is_file():
            dst = target_data_dir / fname
            tmp_dst = target_data_dir / f".{fname}.{os.getpid()}.tmp"
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, dst)


def import_bundle(
    bundle_path: Path,
    target_data_dir: Path,
    *,
    expected_dataset_id: str | None = None,
    verify_readable: bool = True,
    progress: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Safely extract, verify, and install a prepared dataset bundle without resampling or resplitting."""
    bundle_path = Path(bundle_path)
    target_data_dir = Path(target_data_dir)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Bundle archive not found: {bundle_path}")

    target_data_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target_data_dir.parent, prefix=".bundle_stage_") as tmp:
        stage_dir = Path(tmp)
        name_lower = bundle_path.name.lower()
        if name_lower.endswith(".zip") or zipfile.is_zipfile(bundle_path):
            safe_extract_zip(bundle_path, stage_dir, progress=progress)
        elif name_lower.endswith((".tar", ".tar.gz", ".tgz", ".gz")) or tarfile.is_tarfile(bundle_path):
            safe_extract_tar(bundle_path, stage_dir, progress=progress)
        else:
            raise ValueError(f"Unsupported bundle archive format: {bundle_path}")

        report = verify_dataset_integrity(
            stage_dir,
            check_hashes=True,
            check_readable=verify_readable,
            require_checksums=True,
            progress=progress,
        )
        if not report["ok"]:
            raise RuntimeError("Imported bundle failed verification: " + "; ".join(report["errors"]))

        if expected_dataset_id is not None and report["dataset_id"] != expected_dataset_id:
            raise ValueError(
                f"Dataset ID mismatch: expected {expected_dataset_id!r}, got {report['dataset_id']!r}"
            )

        records = list(load_manifest(stage_dir / "manifest.csv"))
        rel_paths = [call_safe_rel_path(str(record_to_dict(r)["path"]), stage_dir) for r in records]
        _install_staged_bundle(stage_dir, target_data_dir, rel_paths)

    return {
        "target_data_dir": str(target_data_dir),
        "dataset_id": report["dataset_id"],
        "manifest_sha256": report["manifest_sha256"],
        "counts": report["counts"],
        "file_count": report["checked_files"],
        "has_bboxes": (target_data_dir / "bboxes.json").is_file(),
        "verified": True,
    }

"""Google Colab helpers for Drive dataset sync, T4 fp16 setup, and training."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from typing import Any, Callable, Mapping
import zipfile

from roadcls.config import CONFIG, ROOT
from roadcls.data import load_manifest
from roadcls.jobs_runner import (
    _apply_config_updates,
    _invoke_make_run_id,
    _invoke_train_fn,
    _resolve_experiments,
    _validate_and_identify_dataset,
)


def is_colab() -> bool:
    """Return True when running in Google Colab."""
    return "google.colab" in sys.modules or Path("/content").is_dir()


def _detect_gpu_precision() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cuda_available": False,
        "device_name": None,
        "compute_capability": None,
        "bf16_supported": False,
        "recommended_amp": "off",
        "torch_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device_name"] = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            info["compute_capability"] = f"{major}.{minor}"
            bf16_ok = bool(major >= 8 and getattr(torch.cuda, "is_bf16_supported", lambda: False)())
            info["bf16_supported"] = bf16_ok
            info["recommended_amp"] = "bf16" if bf16_ok else "fp16"
    except Exception:
        pass
    return info


def setup_colab_env(
    *,
    project_root: Path | str | None = None,
    mount_drive: bool = False,
    drive_mount_point: str = "/content/drive",
    install_deps: bool = False,
    requirements_file: Path | str | None = None,
) -> dict[str, Any]:
    """Configure sys.path, optional Drive mount, optional deps, and GPU precision info."""
    root = Path(project_root).resolve() if project_root is not None else ROOT
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    drive_mounted = False
    if mount_drive:
        try:
            colab_drive = importlib.import_module("google.colab.drive")
            colab_drive.mount(drive_mount_point)
            drive_mounted = True
        except ImportError:
            drive_mounted = False

    deps_installed = False
    if install_deps:
        req_path = Path(requirements_file) if requirements_file is not None else (root / "requirements.txt")
        if req_path.is_file():
            # Install core dependencies needed for Colab training/analysis.
            core_pkgs = [
                "transformers",
                "safetensors",
                "huggingface_hub",
                "scikit-learn",
                "pandas",
                "matplotlib",
                "pillow",
                "tqdm",
            ]
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", *core_pkgs],
                check=True,
            )
            deps_installed = True

    gpu_info = _detect_gpu_precision()
    return {
        "in_colab": is_colab(),
        "project_root": str(root),
        "drive_mounted": drive_mounted,
        "drive_mount_point": drive_mount_point if drive_mounted else None,
        "deps_installed": deps_installed,
        **gpu_info,
    }


def _safe_extract_archive(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract .zip or .tar* archives without path traversal."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    name_lower = archive_path.name.lower()

    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                member_path = (dest_root / member.filename).resolve()
                if member_path != dest_root and dest_root not in member_path.parents:
                    raise ValueError(f"Unsafe zip entry escapes target directory: {member.filename}")
            zf.extractall(dest_root)
        return

    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                member_path = (dest_root / member.name).resolve()
                if member_path != dest_root and dest_root not in member_path.parents:
                    raise ValueError(f"Unsafe tar entry escapes target directory: {member.name}")
            tf.extractall(dest_root)
        return

    raise ValueError(f"Unsupported bundle archive format: {archive_path}")


def _call_bundle_helper(
    bundle_mod: Any,
    fn_names: tuple[str, ...],
    source_path: Path,
    dest_dir: Path,
    expected_dataset_id: str | None,
    verify_images: bool = True,
) -> tuple[Any, str | None]:
    for name in fn_names:
        fn = getattr(bundle_mod, name, None)
        if not callable(fn):
            continue
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        kwargs: dict[str, Any] = {}
        positional: list[Any] = []
        for idx, param in enumerate(params):
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            pname = param.name.lower()
            if pname in ("bundle_path", "archive_path", "src", "source", "bundle", "drive_path", "path"):
                val: Any = source_path
            elif pname in (
                "data_dir",
                "dest",
                "dest_dir",
                "target",
                "target_dir",
                "target_data_dir",
                "output_dir",
                "local_data_dir",
            ):
                val = dest_dir
            elif "expected" in pname and "dataset" in pname:
                val = expected_dataset_id
            elif pname in ("verify_readable", "check_readable"):
                val = verify_images
            elif idx == 0:
                val = source_path
            elif idx == 1:
                val = dest_dir
            else:
                continue

            if param.kind == inspect.Parameter.KEYWORD_ONLY:
                kwargs[param.name] = val
            elif idx == len(positional):
                positional.append(val)
            else:
                kwargs[param.name] = val
        return fn(*positional, **kwargs), name
    return None, None


def _verify_integrity_if_available(data_dir: Path, *, verify_images: bool = True) -> None:
    """Invoke verify_dataset_integrity from roadcls.bundle or roadcls.data when bundle metadata exists."""
    has_meta = (data_dir / "dataset_meta.json").is_file()
    has_checksums = (data_dir / "checksums.sha256").is_file()
    if not has_meta:
        return
    for mod_name in ("roadcls.bundle", "roadcls.data"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        verify_fn = getattr(mod, "verify_dataset_integrity", None)
        if callable(verify_fn):
            sig = inspect.signature(verify_fn)
            params = sig.parameters
            kwargs: dict[str, Any] = {}
            if "check_hashes" in params:
                kwargs["check_hashes"] = has_checksums
            if "check_readable" in params:
                kwargs["check_readable"] = verify_images
            if "require_checksums" in params:
                kwargs["require_checksums"] = has_checksums
            res = verify_fn(data_dir, **kwargs)
            if isinstance(res, Mapping):
                errors = res.get("errors") or res.get("missing_files")
                if res.get("ok") is False or res.get("valid") is False or errors:
                    raise ValueError(f"Dataset integrity check failed: {errors or res}")
            return


def sync_dataset_from_drive(
    drive_bundle_or_dir: Path | str,
    local_data_dir: Path | str,
    expected_dataset_id: str | None = None,
    *,
    verify_images: bool = True,
) -> dict[str, Any]:
    """Import a prepared dataset bundle or directory from Drive and verify its integrity."""
    src = Path(drive_bundle_or_dir)
    dst = Path(local_data_dir)
    if not src.exists():
        raise FileNotFoundError(f"Drive bundle or dataset directory not found: {src}")

    dst.mkdir(parents=True, exist_ok=True)
    bundle_mod = None
    try:
        bundle_mod = importlib.import_module("roadcls.bundle")
    except ImportError:
        bundle_mod = None

    used_helper = None
    if src.is_file():
        if bundle_mod is not None:
            _, used_helper = _call_bundle_helper(
                bundle_mod,
                (
                    "import_bundle",
                    "install_bundle",
                    "unpack_bundle",
                    "extract_bundle",
                    "restore_bundle",
                    "load_bundle",
                ),
                src,
                dst,
                expected_dataset_id,
                verify_images=verify_images,
            )
        if used_helper is None:
            _safe_extract_archive(src, dst)
    elif src.is_dir():
        if src.resolve() != dst.resolve():
            manifest_src = src / "manifest.csv"
            if not manifest_src.is_file():
                raise FileNotFoundError(f"manifest.csv not found in Drive directory: {src}")
            shutil.copy2(manifest_src, dst / "manifest.csv")
            images_src = src / "images"
            if images_src.is_dir():
                shutil.copytree(images_src, dst / "images", dirs_exist_ok=True)
            for meta_file in src.glob("*.json"):
                shutil.copy2(meta_file, dst / meta_file.name)
            checksums_src = src / "checksums.sha256"
            if checksums_src.is_file():
                shutil.copy2(checksums_src, dst / "checksums.sha256")
    else:
        raise ValueError(f"Unsupported source path type: {src}")

    # Normalize nested single-directory archives (e.g. if archive extracted under dst/data/)
    if not (dst / "manifest.csv").is_file():
        nested = [p for p in dst.iterdir() if p.is_dir() and (p / "manifest.csv").is_file()]
        if len(nested) == 1:
            inner = nested[0]
            shutil.copy2(inner / "manifest.csv", dst / "manifest.csv")
            if (inner / "images").is_dir():
                shutil.copytree(inner / "images", dst / "images", dirs_exist_ok=True)
            for meta_file in inner.glob("*.json"):
                shutil.copy2(meta_file, dst / meta_file.name)
            if (inner / "checksums.sha256").is_file():
                shutil.copy2(inner / "checksums.sha256", dst / "checksums.sha256")

    actual_dataset_id = _validate_and_identify_dataset(dst)
    if expected_dataset_id is not None and actual_dataset_id != expected_dataset_id:
        raise ValueError(
            f"Dataset ID mismatch: expected '{expected_dataset_id}', got '{actual_dataset_id}'"
        )

    if verify_images and used_helper != "import_bundle":
        _verify_integrity_if_available(dst, verify_images=verify_images)

    records = load_manifest(dst / "manifest.csv")
    return {
        "data_dir": str(dst),
        "source": str(src),
        "dataset_id": actual_dataset_id,
        "num_records": len(records),
        "bundle_helper": used_helper,
    }


def _resolve_colab_amp(requested_amp: str) -> str:
    """Adapt AMP precision for Colab T4 (fp16) or CPU fallback."""
    gpu_info = _detect_gpu_precision()
    if not gpu_info["cuda_available"]:
        if requested_amp in ("fp16", "bf16", "auto"):
            return "off"
        return requested_amp
    if requested_amp == "bf16" and not gpu_info["bf16_supported"]:
        return "fp16"
    if requested_amp == "auto":
        return str(gpu_info["recommended_amp"])
    return requested_amp


def run_colab_experiment(
    experiment_number: int | str,
    *,
    data_dir: Path | str = ROOT / "data",
    runs_dir: Path | str = ROOT / "runs",
    amp: str = "fp16",
    smoke: bool = False,
    resume_run_id: str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    seed: int | None = None,
    num_workers: int | None = 2,
    image_size: int | None = None,
    checkpoint_interval_sec: int | None = None,
    pretrained: bool | None = None,
    overrides: Mapping[str, Any] | None = None,
    stop_requested: Callable[[], bool] | None = None,
    progress_callback: Callable[..., None] | None = None,
) -> Any:
    """Run a single experiment on Colab using roadcls.trainer.train_experiment (default T4 fp16)."""
    from roadcls.trainer import train_experiment

    resolved_data_dir = Path(data_dir)
    resolved_runs_dir = Path(runs_dir)
    _validate_and_identify_dataset(resolved_data_dir)

    exp = _resolve_experiments([experiment_number], smoke=smoke)[0]
    effective_amp = _resolve_colab_amp(amp)

    raw_updates: dict[str, Any] = {
        "data_dir": resolved_data_dir,
        "runs_dir": resolved_runs_dir,
        "amp": effective_amp,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "num_workers": num_workers,
        "image_size": image_size,
        "checkpoint_interval_sec": checkpoint_interval_sec,
        "pretrained": pretrained,
    }
    if overrides:
        raw_updates.update(overrides)

    exp_cfg = _apply_config_updates(exp.config(CONFIG), raw_updates)
    run_id = resume_run_id or _invoke_make_run_id(exp, exp_cfg)
    resume_flag = bool(resume_run_id)

    return _invoke_train_fn(
        train_experiment,
        exp,
        exp_cfg,
        run_id=run_id,
        resume=resume_flag,
        stop_requested=stop_requested or (lambda: False),
        progress_callback=progress_callback or (lambda *_, **__: None),
        extra_overrides=raw_updates,
    )


def backup_runs_to_drive(
    runs_dir: Path | str,
    drive_runs_dir: Path | str,
    *,
    run_id: str | None = None,
) -> Path:
    """Copy run outputs from local Colab storage to persistent Google Drive."""
    src_root = Path(runs_dir)
    dst_root = Path(drive_runs_dir)
    dst_root.mkdir(parents=True, exist_ok=True)

    if run_id is not None:
        src = src_root / run_id
        if not src.is_dir():
            raise FileNotFoundError(f"Run directory not found: {src}")
        dst = dst_root / run_id
        shutil.copytree(src, dst, dirs_exist_ok=True)
        return dst

    if not src_root.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {src_root}")
    for entry in src_root.iterdir():
        if entry.is_dir():
            shutil.copytree(entry, dst_root / entry.name, dirs_exist_ok=True)
    return dst_root

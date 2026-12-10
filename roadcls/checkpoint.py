"""Atomic checkpoint persistence, fallback recovery, RNG state, and compatibility checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import os
from pathlib import Path
import pickle
import pickletools
import random
import shutil
import tempfile
import time
from typing import Any, BinaryIO
import zipfile

import numpy as np
import torch
import torch.nn as nn


CHECKPOINT_SCHEMA_VERSION = 1
REQUIRED_RESUME_KEYS = ("schema_version", "model_state_dict", "epoch")
RESUME_CRITICAL_CONFIG_KEYS = (
    "optimizer",
    "optimizer_params",
    "lr",
    "batch_size",
    "seed",
    "image_size",
    "pretrained",
    "lr_scheduler", "warmup_epochs", "min_lr", "grad_clip_norm",
    "grad_accum_steps", "bbox_crop_prob", "bbox_crop_scale",
)
_COPY_CHUNK_BYTES = 4 * 1024 * 1024
_LOAD_ERRORS = (
    OSError,
    EOFError,
    RuntimeError,
    ValueError,
    TypeError,
    pickle.UnpicklingError,
    zipfile.BadZipFile,
)


class CheckpointLoadError(RuntimeError):
    """Raised when both primary and fallback checkpoints fail to load."""


class ResumeCompatibilityError(ValueError):
    """Raised when a checkpoint is incompatible with the current training configuration."""


def _replace_with_retry(src: Path, dst: Path, retries: int = 10, delay_sec: float = 0.05) -> None:
    """Atomically replace dst with src, retrying transient Windows file-lock errors."""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay_sec)


def _atomic_write_file(target: Path, writer: Callable[[BinaryIO], None]) -> None:
    """Write via a same-directory temp file with flush, fsync, atomic replace, and cleanup."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())

        _replace_with_retry(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _copy_file_to_handle(src: Path, dst_handle: BinaryIO) -> None:
    with src.open("rb") as src_handle:
        shutil.copyfileobj(src_handle, dst_handle, length=_COPY_CHUNK_BYTES)


def _is_valid_checkpoint_file(path: Path) -> bool:
    """Return True if path looks like an intact, non-corrupted PyTorch checkpoint file."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, "r") as zf:
                if zf.testzip() is not None:
                    return False
                pkl_names = [n for n in zf.namelist() if n == "data.pkl" or n.endswith("/data.pkl")]
                if not pkl_names:
                    return False
                # Verify the pickle stream in data.pkl parses cleanly without allocating tensor storages.
                for _ in pickletools.genops(zf.read(pkl_names[0])):
                    pass
            return True
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return payload is not None
    except _LOAD_ERRORS:
        return False


def atomic_torch_save(
    payload: Any,
    target_path: Path,
    *,
    backup_path: Path | None = None,
) -> None:
    """Atomically save a PyTorch payload, optionally backing up an intact prior target file."""
    target = Path(target_path)
    if backup_path is not None and target.is_file() and _is_valid_checkpoint_file(target):
        backup = Path(backup_path)
        _atomic_write_file(backup, lambda fh: _copy_file_to_handle(target, fh))

    _atomic_write_file(target, lambda fh: torch.save(payload, fh))


def _load_validated_checkpoint(path: Path, map_location: str | torch.device) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {path}")
    if path.stat().st_size == 0:
        raise EOFError(f"Checkpoint file is empty: {path}")

    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected checkpoint dict in {path}, got {type(ckpt).__name__}")

    missing = [key for key in REQUIRED_RESUME_KEYS if key not in ckpt]
    if missing:
        raise ValueError(f"Checkpoint {path} is missing required key(s): {', '.join(missing)}")

    schema_version = ckpt.get("schema_version")
    if schema_version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported checkpoint schema_version {schema_version!r} in {path} "
            f"(expected {CHECKPOINT_SCHEMA_VERSION})"
        )
    return ckpt


def load_checkpoint_with_fallback(
    last_path: Path,
    prev_path: Path | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, Any], bool]:
    """Load last_path or fall back to prev_path; returns (checkpoint_dict, recovered_from_prev)."""
    primary = Path(last_path)
    try:
        return _load_validated_checkpoint(primary, map_location=map_location), False
    except _LOAD_ERRORS as primary_exc:
        if prev_path is None:
            raise CheckpointLoadError(
                f"Failed to load checkpoint {primary} and no fallback path was provided: {primary_exc}"
            ) from primary_exc

        fallback = Path(prev_path)
        try:
            return _load_validated_checkpoint(fallback, map_location=map_location), True
        except _LOAD_ERRORS as fallback_exc:
            raise CheckpointLoadError(
                f"Failed to load primary checkpoint {primary} ({primary_exc}) "
                f"and fallback checkpoint {fallback} ({fallback_exc})"
            ) from fallback_exc


def _values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, Path) or isinstance(right, Path):
        return str(left) == str(right)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        left_str = {str(k): v for k, v in left.items()}
        right_str = {str(k): v for k, v in right.items()}
        if left_str.keys() != right_str.keys():
            return False
        return all(_values_equal(left_str[k], right_str[k]) for k in left_str)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_values_equal(a, b) for a, b in zip(left, right))
    return bool(left == right)


def verify_resume_compatibility(
    ckpt: Mapping[str, Any],
    *,
    experiment_key: str,
    dataset_id: str,
    model_spec: Mapping[str, Any],
    config_dict: Mapping[str, Any],
    split_sizes: Mapping[str, int] | None = None,
) -> None:
    """Verify that a loaded checkpoint matches the current experiment, dataset, split, and config."""
    mismatches: list[str] = []

    if ckpt.get("experiment_key") != experiment_key:
        mismatches.append(
            f"experiment_key (checkpoint={ckpt.get('experiment_key')!r}, current={experiment_key!r})"
        )
    if ckpt.get("dataset_id") != dataset_id:
        mismatches.append(
            f"dataset_id (checkpoint={ckpt.get('dataset_id')!r}, current={dataset_id!r})"
        )
    if not _values_equal(ckpt.get("model_spec"), model_spec):
        mismatches.append(
            f"model_spec (checkpoint={ckpt.get('model_spec')!r}, current={dict(model_spec)!r})"
        )
    if split_sizes is not None and "split_sizes" in ckpt:
        if not _values_equal(ckpt.get("split_sizes"), split_sizes):
            mismatches.append(
                f"split_sizes (checkpoint={ckpt.get('split_sizes')!r}, current={dict(split_sizes)!r})"
            )

    ckpt_cfg = ckpt.get("config")
    if not isinstance(ckpt_cfg, Mapping):
        mismatches.append(f"config (missing or invalid mapping in checkpoint: {type(ckpt_cfg).__name__})")
    else:
        for key in RESUME_CRITICAL_CONFIG_KEYS:
            if key not in ckpt_cfg and key in (
                "lr_scheduler", "warmup_epochs", "min_lr", "grad_clip_norm",
                "grad_accum_steps", "bbox_crop_prob", "bbox_crop_scale",
            ):
                continue
            ckpt_val = ckpt_cfg.get(key)
            curr_val = config_dict.get(key)
            if not _values_equal(ckpt_val, curr_val):
                mismatches.append(f"config.{key} (checkpoint={ckpt_val!r}, current={curr_val!r})")

    target_epochs = config_dict.get("epochs")
    if target_epochs is not None:
        target_epochs_int = int(target_epochs)
        completed_epochs = len(ckpt.get("history") or [])
        resume_epoch = int(ckpt.get("epoch", 1))
        next_batch_idx = int(ckpt.get("next_batch_idx", 0))
        if target_epochs_int < completed_epochs:
            mismatches.append(
                f"config.epochs (target={target_epochs_int} < completed_epochs={completed_epochs})"
            )
        elif next_batch_idx > 0 and target_epochs_int < resume_epoch:
            mismatches.append(
                f"config.epochs (target={target_epochs_int} < in_progress_epoch={resume_epoch})"
            )

    if mismatches:
        raise ResumeCompatibilityError(
            "Checkpoint is incompatible with current run: " + "; ".join(mismatches)
        )


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch CPU/CUDA RNG states."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [tensor.clone() for tensor in torch.cuda.get_rng_state_all()]
    return state


def _as_cpu_byte_tensor(tensor_like: Any) -> torch.Tensor:
    if isinstance(tensor_like, torch.Tensor):
        return tensor_like.detach().to(device="cpu", dtype=torch.uint8)
    return torch.as_tensor(tensor_like, device="cpu", dtype=torch.uint8)


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore Python, NumPy, and PyTorch CPU/CUDA RNG states safely across devices."""
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy" in state and state["numpy"] is not None:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state and state["torch_cpu"] is not None:
        torch.random.set_rng_state(_as_cpu_byte_tensor(state["torch_cpu"]))

    cuda_states = state.get("torch_cuda")
    if cuda_states and torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        if len(cuda_states) == device_count:
            torch.cuda.set_rng_state_all([_as_cpu_byte_tensor(s) for s in cuda_states])
        else:
            for idx in range(min(device_count, len(cuda_states))):
                torch.cuda.set_rng_state(_as_cpu_byte_tensor(cuda_states[idx]), device=idx)


def save_best_checkpoint(
    best_path: Path,
    *,
    model: nn.Module,
    classes: tuple[str, ...],
    preprocess: Mapping[str, Any],
    model_spec: Mapping[str, Any],
    epoch: int,
    val_f1: float,
    val_loss: float,
    config_dict: Mapping[str, Any],
    dataset_id: str,
    experiment_key: str,
    threshold: float = 0.5,
) -> None:
    """Atomically save best.pth with CPU weights, class labels, preprocess spec, and metadata."""
    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_state_dict": cpu_state_dict,
        "classes": tuple(classes),
        "preprocess": dict(preprocess),
        "model_spec": dict(model_spec),
        "epoch": int(epoch),
        "val_f1": float(val_f1),
        "val_loss": float(val_loss),
        "config": dict(config_dict),
        "dataset_id": str(dataset_id),
        "experiment_key": str(experiment_key),
        "threshold": float(threshold),
    }
    atomic_torch_save(payload, Path(best_path))

"""Training loop, AMP resolution, evaluation, host telemetry, and resume orchestration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import contextlib
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import math
import os
from pathlib import Path
import platform
import socket
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from roadcls.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    atomic_torch_save,
    capture_rng_state,
    load_checkpoint_with_fallback,
    restore_rng_state,
    save_best_checkpoint,
    verify_resume_compatibility,
)
from roadcls.config import (
    CLASSES,
    CONFIG,
    POSITIVE_LABEL,
    Config,
    atomic_write_json,
    atomic_write_text,
    get_device,
    seed_everything,
)
from roadcls.data import (
    EpochSampler,
    CombinedRoadDataset,
    ManifestDataset,
    class_counts,
    compute_dataset_id,
    load_manifest,
    validate_manifest,
)
from roadcls.experiments import Experiment
from roadcls.metrics import (compute_grouped_metrics, is_better_best, select_threshold_on_val,
                             compute_prob_metrics, compute_slice_metrics, bootstrap_f1_ci)
from roadcls.model import count_parameters


HISTORY_COLUMNS = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "val_precision",
    "val_recall",
    "val_f1",
    "lr",
    "seconds",
)


@dataclass
class TrainResult:
    """Result summary returned by train_experiment."""

    status: str
    run_id: str
    run_dir: Path
    best_epoch: int | None
    best_val_f1: float | None
    best_val_loss: float | None
    metrics: dict[str, Any] | None
    recovered_from_prev: bool


class _NullIO(io.TextIOBase):
    """No-op text stream fallback when running without console streams (e.g. pythonw.exe)."""

    def write(self, s: str) -> int:
        return len(s)

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


def _tqdm_kwargs() -> dict[str, Any]:
    if sys.stderr is not None:
        return {}
    if sys.stdout is not None:
        return {"file": sys.stdout}
    return {"disable": True, "file": _NullIO()}


def _log(message: str) -> None:
    stream = sys.stderr if sys.stderr is not None else sys.stdout
    if stream is not None:
        tqdm.write(message, file=stream)


def _effective_num_workers(cfg: Config) -> int:
    fn = getattr(cfg, "effective_num_workers", None)
    if callable(fn):
        return max(0, int(fn()))
    return max(0, int(cfg.num_workers))


def resolve_amp(amp_mode: str, device: torch.device) -> tuple[bool, torch.dtype | None, bool]:
    """Resolve AMP policy into (use_amp, dtype, use_grad_scaler)."""
    mode = (amp_mode or "auto").strip().lower()
    if mode in ("off", "none"):
        return False, None, False
    if mode not in ("auto", "bf16", "fp16"):
        raise ValueError(f"Unsupported amp_mode {amp_mode!r}; expected auto, bf16, fp16, or off.")

    if mode == "bf16":
        bf16_ok = device.type == "cuda" and bool(
            hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
        )
        if not bf16_ok:
            raise ValueError(f"AMP mode 'bf16' is not supported on device {device}.")
        return True, torch.bfloat16, False

    if device.type != "cuda":
        return False, None, False

    if mode == "fp16":
        return True, torch.float16, True

    # auto on CUDA: prefer bf16 when hardware supports it, otherwise fp16 + GradScaler.
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def make_run_id(experiment_key: str, runs_dir: Path | Config | None = None) -> str:
    """Create a collision-free timestamped run ID under runs_dir (also accepts a Config)."""
    if runs_dir is None:
        base_dir = Path(CONFIG.runs_dir)
    elif hasattr(runs_dir, "runs_dir"):
        base_dir = Path(runs_dir.runs_dir)
    else:
        base_dir = Path(runs_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = f"{experiment_key}_{stamp}"
    if not (base_dir / candidate).exists():
        return candidate
    suffix = 2
    while (base_dir / f"{candidate}_{suffix}").exists():
        suffix += 1
    return f"{candidate}_{suffix}"


def _optional_pkg_version(module_name: str) -> str | None:
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", None)
    except Exception:
        return None


def collect_host_info(
    device: torch.device,
    trainable_params: int,
    total_params: int,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    """Collect hardware, software, device, AMP, and parameter count metadata for host.json."""
    info: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": getattr(torch, "__version__", None),
        "torchvision_version": _optional_pkg_version("torchvision"),
        "transformers_version": _optional_pkg_version("transformers"),
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else None,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "pid": os.getpid(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            idx = device.index if device.index is not None else torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            info["gpu_name"] = torch.cuda.get_device_name(idx)
            info["gpu_vram_bytes"] = int(props.total_memory)
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        except Exception:
            pass
    return info


def _autocast_context(device: torch.device, use_amp: bool, amp_dtype: torch.dtype | None):
    if use_amp and amp_dtype is not None:
        return torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)
    return contextlib.nullcontext()


def _extract_sample_meta(
    dataset: ManifestDataset,
    meta_batch: Any,
    batch_idx_in_batch: int,
    sample_idx: int,
) -> tuple[str, str, str]:
    path_val: str | None = None
    source_val: str | None = None
    group_val: str | None = None

    if isinstance(meta_batch, Mapping):
        if "path" in meta_batch:
            path_val = str(meta_batch["path"][batch_idx_in_batch])
        if "source" in meta_batch:
            source_val = str(meta_batch["source"][batch_idx_in_batch])
        if "group" in meta_batch:
            group_val = str(meta_batch["group"][batch_idx_in_batch])
    elif isinstance(meta_batch, (list, tuple)) and batch_idx_in_batch < len(meta_batch):
        item = meta_batch[batch_idx_in_batch]
        if isinstance(item, Mapping):
            path_val = str(item.get("path")) if item.get("path") is not None else None
            source_val = str(item.get("source")) if item.get("source") is not None else None
            group_val = str(item.get("group")) if item.get("group") is not None else None

    records = getattr(dataset, "records", None)
    if records is not None and sample_idx < len(records):
        rec = records[sample_idx]
        if path_val is None:
            path_val = str(rec["path"] if isinstance(rec, Mapping) else getattr(rec, "path", ""))
        if source_val is None:
            source_val = str(rec["source"] if isinstance(rec, Mapping) else getattr(rec, "source", "unknown"))
        if group_val is None:
            group_val = str(rec["group"] if isinstance(rec, Mapping) else getattr(rec, "group", "unknown"))

    return (
        path_val if path_val is not None else f"sample_{sample_idx}",
        source_val if source_val is not None else "unknown",
        group_val if group_val is not None else "unknown",
    )


def _collect_grouped_warnings(grouped: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    seen: set[str] = set()
    overall = grouped.get("overall") or {}
    for w in overall.get("warnings") or []:
        if w not in seen:
            seen.add(w)
            warnings.append(w)
    by_source = grouped.get("by_source") or {}
    for src, metrics in sorted(by_source.items()):
        for w in metrics.get("warnings") or []:
            tagged = f"[{src}] {w}"
            if tagged not in seen:
                seen.add(tagged)
                warnings.append(tagged)
    return warnings


def evaluate_model(
    model: nn.Module,
    dataset: ManifestDataset,
    cfg: Config,
    device: torch.device,
    *,
    threshold: float = 0.5,
    max_misclassified: int = 50,
    criterion: nn.Module | None = None,
    return_outputs: bool = False,
) -> dict[str, Any]:
    """Evaluate model on dataset and return loss, overall/by_source metrics, warnings, and misclassified."""
    if len(dataset) == 0:
        raise ValueError("Cannot evaluate on an empty dataset.")

    model.eval()
    model.to(device)
    loss_fn = criterion if criterion is not None else nn.CrossEntropyLoss()
    use_amp, amp_dtype, _ = resolve_amp(getattr(cfg, "amp", "auto"), device)
    eff_workers = _effective_num_workers(cfg)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=eff_workers,
        pin_memory=(device.type == "cuda"),
    )

    total_loss = 0.0
    total_count = 0
    sample_offset = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_sources: list[str] = []
    all_paths: list[str] = []
    all_probs: list[np.ndarray] = []
    infer_elapsed_sec = 0.0
    misclassified: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                images, labels, meta_batch = batch
            else:
                images, labels = batch[0], batch[1]
                meta_batch = None

            batch_n = int(labels.size(0))
            images_dev = images.to(device, non_blocking=(device.type == "cuda"))
            labels_dev = labels.to(device, non_blocking=(device.type == "cuda"))

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            infer_started = time.perf_counter()
            with _autocast_context(device, use_amp, amp_dtype):
                logits = model(images_dev)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            infer_elapsed_sec += time.perf_counter() - infer_started
            with _autocast_context(device, use_amp, amp_dtype):
                loss = loss_fn(logits, labels_dev)

            total_loss += float(loss.item()) * batch_n
            total_count += batch_n

            probs = torch.softmax(logits.float(), dim=1)[:, POSITIVE_LABEL].detach().cpu().numpy()
            preds = (probs >= float(threshold)).astype(np.int64)
            y_true_np = labels.detach().cpu().numpy().astype(np.int64)

            all_true.append(y_true_np)
            all_pred.append(preds)
            all_probs.append(probs)

            for i in range(batch_n):
                path_i, source_i, group_i = _extract_sample_meta(
                    dataset, meta_batch, i, sample_offset + i
                )
                all_sources.append(source_i)
                all_paths.append(path_i)
                if preds[i] != y_true_np[i] and len(misclassified) < max_misclassified:
                    misclassified.append(
                        {
                            "path": path_i,
                            "source": source_i,
                            "group": group_i,
                            "true_label": int(y_true_np[i]),
                            "pred_label": int(preds[i]),
                            "prob_pothole": float(probs[i]),
                        }
                    )

            sample_offset += batch_n

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    grouped = compute_grouped_metrics(y_true, y_pred, all_sources)

    result = dict(grouped)
    result["loss"] = float(total_loss / max(1, total_count))
    result["count"] = int(total_count)
    result["threshold"] = float(threshold)
    result["warnings"] = _collect_grouped_warnings(grouped)
    result["misclassified"] = misclassified
    result["infer_ms_per_img"] = infer_elapsed_sec * 1000.0 / total_count
    if return_outputs:
        result.update(y_true=y_true, y_pred=y_pred, probs_pos=np.concatenate(all_probs),
                      paths=all_paths, sources=all_sources)
    return result


def build_lr_scheduler(optimizer, cfg: Config, steps_per_epoch: int):
    """Build an optimizer-step schedule from the number of micro-batches per epoch."""
    if cfg.lr_scheduler == "none":
        return None
    optimizer_steps = math.ceil(steps_per_epoch / cfg.grad_accum_steps)
    total_steps = max(1, optimizer_steps * cfg.epochs)
    warmup_steps = int(round(cfg.warmup_epochs * optimizer_steps)) if cfg.lr_scheduler == "warmup_cosine" else 0
    warmup_steps = min(warmup_steps, max(0, total_steps - 1))
    min_factor = cfg.min_lr / cfg.lr

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return min_factor + (1.0 - min_factor) * step / warmup_steps
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def _write_history_csv(history_path: Path, history_rows: list[Mapping[str, Any]]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(HISTORY_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in history_rows:
        writer.writerow({col: row[col] for col in HISTORY_COLUMNS})
    atomic_write_text(history_path, buf.getvalue(), encoding="utf-8")


def _validate_and_get_dataset_id(cfg: Config) -> tuple[Path, Path, str]:
    manifest_path = Path(cfg.resolved_manifest_path)
    data_dir = Path(cfg.data_dir)
    candidate_meta = data_dir / "dataset_meta.json"
    meta_path = candidate_meta if candidate_meta.is_file() else None

    report = validate_manifest(
        manifest_path,
        data_dir,
        check_files=True,
        meta_path=meta_path,
    )
    if not report.valid:
        details = "; ".join(report.errors) if report.errors else "unknown validation error"
        raise RuntimeError(f"Manifest validation failed for {manifest_path}: {details}")

    dataset_id = report.dataset_id
    if not dataset_id:
        dataset_id = compute_dataset_id(load_manifest(manifest_path))
    return manifest_path, data_dir, dataset_id


def train_experiment(
    experiment: Experiment,
    cfg: Config,
    *,
    run_id: str | None = None,
    resume: bool = True,
    device: torch.device | None = None,
    stop_requested: Callable[[], bool] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    batch_hook: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> TrainResult:
    """Train or resume an experiment with atomic checkpointing, fallback recovery, and test evaluation."""
    manifest_path, data_dir, dataset_id = _validate_and_get_dataset_id(cfg)
    target_device = torch.device(device) if device is not None else get_device()

    resolved_run_id = run_id if run_id is not None else make_run_id(experiment.key, cfg.runs_dir)
    run_dir = Path(cfg.runs_dir) / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(cfg.seed)
    train_transform = experiment.get_train_transform(cfg)
    test_transform = experiment.get_test_transform(cfg)

    crop_kwargs: dict[str, Any] = {}
    cropper = None
    if cfg.bbox_crop_prob > 0.0:
        from roadcls.bboxes import SymmetricBBoxCropper, load_bboxes_index
        if not cfg.resolved_bboxes_path.is_file():
            raise FileNotFoundError(f"BBox index missing: {cfg.resolved_bboxes_path}. Run python scripts/extract_bboxes.py first.")
        cropper = SymmetricBBoxCropper(load_bboxes_index(cfg.resolved_bboxes_path),
                                      prob=cfg.bbox_crop_prob, scale_range=cfg.bbox_crop_scale, seed=cfg.seed)
        crop_kwargs = {
            "bbox_cropper": cropper,
            "bbox_post_transform": experiment.get_bbox_post_transform(cfg),
        }
    train_set = CombinedRoadDataset(manifest_path, data_dir, "train", transform=train_transform, return_meta=False, **crop_kwargs)
    val_set = CombinedRoadDataset(manifest_path, data_dir, "val", transform=test_transform, return_meta=False)
    if len(train_set) == 0:
        raise RuntimeError(f"Training split in {manifest_path} is empty.")
    if len(val_set) == 0:
        raise RuntimeError(f"Validation split in {manifest_path} is empty.")

    model_spec = dict(experiment.model_spec)
    preprocess = experiment.get_preprocess_spec(cfg)
    config_dict = cfg.to_dict()
    config_hash = cfg.config_hash()

    model = experiment.build_model(cfg).to(target_device)
    try:
        criterion = experiment.criterion(cfg).to(target_device)
    except TypeError:
        criterion = experiment.criterion().to(target_device)
    eval_criterion = (
        nn.CrossEntropyLoss().to(target_device)
        if float(getattr(cfg, "label_smoothing", 0.0)) > 0.0
        else criterion
    )
    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = cfg.build_optimizer(trainable_params_list)
    scheduler = build_lr_scheduler(optimizer, cfg, math.ceil(len(train_set) / cfg.batch_size))
    trainable_params, total_params = count_parameters(model)

    amp_mode = getattr(cfg, "amp", "auto")
    use_amp, amp_dtype, use_scaler = resolve_amp(amp_mode, target_device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if target_device.type == "cuda" else None

    last_path = run_dir / "last.pth"
    prev_path = run_dir / "last.prev.pth"
    best_path = run_dir / "best.pth"
    best_valloss_path = run_dir / "best_valloss.pth"
    history_path = run_dir / "history.csv"

    recovered_from_prev = False
    start_epoch = 1
    next_batch_idx = 0
    history_rows: list[dict[str, Any]] = []
    best_epoch: int | None = None
    best_val_f1: float | None = None
    best_val_loss: float | None = None
    best_valloss_epoch: int | None = None
    min_val_loss: float | None = None
    train_loss_sum = 0.0
    train_correct = 0
    train_count = 0
    train_elapsed = 0.0
    split_sizes = {"train": len(train_set), "val": len(val_set)}

    if resume and (last_path.exists() or prev_path.exists()):
        ckpt, recovered_from_prev = load_checkpoint_with_fallback(
            last_path, prev_path, map_location="cpu"
        )
        verify_resume_compatibility(
            ckpt,
            experiment_key=experiment.key,
            dataset_id=dataset_id,
            model_spec=model_spec,
            config_dict=config_dict,
            split_sizes=split_sizes,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and use_scaler and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])

        history_rows = [dict(row) for row in (ckpt.get("history") or [])]
        best_epoch = ckpt.get("best_epoch")
        best_val_f1 = ckpt.get("best_val_f1")
        best_val_loss = ckpt.get("best_val_loss")
        best_valloss_epoch = ckpt.get("best_valloss_epoch")
        min_val_loss = ckpt.get("min_val_loss")
        start_epoch = int(ckpt.get("epoch", 1))
        next_batch_idx = int(ckpt.get("next_batch_idx", 0))

        accum = ckpt.get("epoch_accumulators") or {}
        train_loss_sum = float(accum.get("train_loss_sum", 0.0))
        train_correct = int(accum.get("train_correct", 0))
        train_count = int(accum.get("train_count", 0))
        train_elapsed = float(accum.get("train_elapsed", 0.0))

        if ckpt.get("rng_state"):
            restore_rng_state(ckpt["rng_state"])
        if cropper is not None and ckpt.get("bbox_cropper_rng_state") is not None:
            cropper.rng.setstate(ckpt["bbox_cropper_rng_state"])

        _write_history_csv(history_path, history_rows)

    config_payload = {
        "experiment_key": experiment.key,
        "experiment_title": experiment.title,
        "model_spec": model_spec,
        "preprocess": preprocess,
        "dataset_id": dataset_id,
        "config": config_dict,
        "config_hash": config_hash,
        "train_counts": class_counts(train_set),
        "val_counts": class_counts(val_set),
    }
    atomic_write_json(run_dir / "config.json", config_payload)
    atomic_write_json(
        run_dir / "host.json",
        collect_host_info(target_device, trainable_params, total_params, amp_dtype),
    )
    if not history_path.exists():
        _write_history_csv(history_path, history_rows)

    def _save_last_checkpoint(
        epoch_num: int,
        batch_idx_next: int,
        accumulators: Mapping[str, Any],
        *,
        done: bool = False,
    ) -> None:
        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "experiment_key": experiment.key,
            "dataset_id": dataset_id,
            "model_spec": model_spec,
            "preprocess": preprocess,
            "config": config_dict,
            "config_hash": config_hash,
            "split_sizes": split_sizes,
            "epoch": int(epoch_num),
            "next_batch_idx": int(batch_idx_next),
            "done": bool(done),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if (scaler is not None and use_scaler) else None,
            "history": [dict(r) for r in history_rows],
            "best_epoch": best_epoch,
            "best_val_f1": best_val_f1,
            "best_val_loss": best_val_loss,
            "best_valloss_epoch": best_valloss_epoch,
            "min_val_loss": min_val_loss,
            "epoch_accumulators": dict(accumulators),
            "rng_state": capture_rng_state(),
            "bbox_cropper_rng_state": cropper.rng.getstate() if cropper is not None else None,
        }
        atomic_torch_save(payload, last_path, backup_path=prev_path)

    threshold = float(getattr(cfg, "threshold", 0.5))
    ckpt_interval = float(getattr(cfg, "checkpoint_interval_sec", 600))
    eff_workers = _effective_num_workers(cfg)
    last_ckpt_time = time.monotonic()
    run_started_mono = time.monotonic()
    total_batches_per_epoch = math.ceil(len(train_set) / cfg.batch_size)
    session_batches_done = 0

    _log(
        f"[{experiment.title}] run={resolved_run_id}, train={class_counts(train_set)}, "
        f"val={class_counts(val_set)}, trainable={trainable_params:,}/{total_params:,}, "
        f"device={target_device}, amp={amp_dtype or 'off'}"
    )

    for epoch in range(start_epoch, cfg.epochs + 1):
        if not (epoch == start_epoch and next_batch_idx > 0):
            next_batch_idx = 0
            train_loss_sum = 0.0
            train_correct = 0
            train_count = 0
            train_elapsed = 0.0

        start_sample_idx = next_batch_idx * cfg.batch_size
        phase_started = time.perf_counter()

        if start_sample_idx < len(train_set):
            sampler = EpochSampler(len(train_set), cfg.seed, epoch, start_index=start_sample_idx)
            train_loader = DataLoader(
                train_set,
                batch_size=cfg.batch_size,
                sampler=sampler,
                num_workers=eff_workers,
                pin_memory=(target_device.type == "cuda"),
                persistent_workers=(eff_workers > 0),
                generator=torch.Generator().manual_seed(cfg.seed + epoch),
            )
            model.train()
            optimizer.zero_grad(set_to_none=True)
            pending_stop = False
            progress = tqdm(
                train_loader,
                desc=f"Epoch {epoch}/{cfg.epochs} Train",
                leave=False,
                **_tqdm_kwargs(),
            )
            for batch in progress:
                current_batch_idx = next_batch_idx
                inputs, labels = batch[0], batch[1]
                inputs_dev = inputs.to(target_device, non_blocking=(target_device.type == "cuda"))
                labels_dev = labels.to(target_device, non_blocking=(target_device.type == "cuda"))

                window_start = (current_batch_idx // cfg.grad_accum_steps) * cfg.grad_accum_steps
                accum_window = min(cfg.grad_accum_steps, total_batches_per_epoch - window_start)
                step_boundary = ((current_batch_idx + 1) % cfg.grad_accum_steps == 0
                                 or current_batch_idx + 1 == total_batches_per_epoch)
                with _autocast_context(target_device, use_amp, amp_dtype):
                    logits = model(inputs_dev)
                    loss = criterion(logits, labels_dev)

                loss_scaled = loss / accum_window
                if use_scaler and scaler is not None:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()
                if step_boundary:
                    if use_scaler and scaler is not None:
                        scaler.unscale_(optimizer)
                    if cfg.grad_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(trainable_params_list, cfg.grad_clip_norm)
                    if use_scaler and scaler is not None:
                        old_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        stepped = scaler.get_scale() >= old_scale
                    else:
                        optimizer.step()
                        stepped = True
                    if scheduler is not None and stepped:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                bs = int(labels_dev.size(0))
                train_loss_sum += float(loss.item()) * bs
                train_correct += int((logits.detach().argmax(dim=1) == labels_dev).sum().item())
                train_count += bs
                next_batch_idx += 1
                session_batches_done += 1

                step_elapsed = train_elapsed + (time.perf_counter() - phase_started)
                running_loss = train_loss_sum / max(1, train_count)
                running_acc = train_correct / max(1, train_count)
                progress.set_postfix(loss=f"{running_loss:.4f}", acc=f"{running_acc:.2%}")

                remaining_batches = max(0, total_batches_per_epoch - next_batch_idx) + (
                    max(0, cfg.epochs - epoch) * total_batches_per_epoch
                )
                sec_per_batch = (time.monotonic() - run_started_mono) / max(1, session_batches_done)
                eta_seconds = float(remaining_batches * sec_per_batch)

                step_info = {
                    "event": "batch",
                    "run_id": resolved_run_id,
                    "experiment_key": experiment.key,
                    "epoch": epoch,
                    "total_epochs": cfg.epochs,
                    "batch_idx": current_batch_idx,
                    "next_batch_idx": next_batch_idx,
                    "total_batches": total_batches_per_epoch,
                    "train_loss": running_loss,
                    "train_accuracy": running_acc,
                    "samples_seen": train_count,
                    "total_samples": len(train_set),
                    "elapsed_seconds": step_elapsed,
                    "eta_seconds": eta_seconds,
                }
                if batch_hook is not None:
                    batch_hook(epoch, current_batch_idx, step_info)
                if progress_callback is not None:
                    progress_callback(step_info)

                pending_stop = pending_stop or (stop_requested is not None and stop_requested())
                if pending_stop and step_boundary:
                    accum = {
                        "train_loss_sum": train_loss_sum,
                        "train_correct": train_correct,
                        "train_count": train_count,
                        "train_elapsed": step_elapsed,
                    }
                    progress.close()
                    del progress, train_loader
                    _save_last_checkpoint(epoch, next_batch_idx, accum, done=False)
                    return TrainResult(
                        status="stopped",
                        run_id=resolved_run_id,
                        run_dir=run_dir,
                        best_epoch=best_epoch,
                        best_val_f1=best_val_f1,
                        best_val_loss=best_val_loss,
                        metrics=None,
                        recovered_from_prev=recovered_from_prev,
                    )

                now = time.monotonic()
                if step_boundary and ckpt_interval > 0 and (now - last_ckpt_time) >= ckpt_interval:
                    accum = {
                        "train_loss_sum": train_loss_sum,
                        "train_correct": train_correct,
                        "train_count": train_count,
                        "train_elapsed": step_elapsed,
                    }
                    _save_last_checkpoint(epoch, next_batch_idx, accum, done=False)
                    last_ckpt_time = now

            progress.close()
            del progress, train_loader

        train_phase_elapsed = train_elapsed + (time.perf_counter() - phase_started)
        val_started = time.perf_counter()
        val_eval = evaluate_model(
            model,
            val_set,
            cfg,
            target_device,
            threshold=threshold,
            max_misclassified=0,
            criterion=eval_criterion,
        )
        val_elapsed = time.perf_counter() - val_started

        train_loss = train_loss_sum / max(1, train_count)
        train_accuracy = train_correct / max(1, train_count)
        val_overall = val_eval["overall"]
        val_loss = float(val_eval["loss"])
        val_accuracy = float(val_overall["accuracy"])
        val_precision = float(val_overall["precision"])
        val_recall = float(val_overall["recall"])
        val_f1 = float(val_overall["f1"])
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_seconds = float(train_phase_elapsed + val_elapsed)

        if is_better_best(val_f1, val_loss, best_val_f1, best_val_loss):
            best_epoch = int(epoch)
            best_val_f1 = val_f1
            best_val_loss = val_loss
            save_best_checkpoint(
                best_path,
                model=model,
                classes=CLASSES,
                preprocess=preprocess,
                model_spec=model_spec,
                epoch=epoch,
                val_f1=val_f1,
                val_loss=val_loss,
                config_dict=config_dict,
                dataset_id=dataset_id,
                experiment_key=experiment.key,
                threshold=threshold,
            )

        if min_val_loss is None or val_loss < min_val_loss:
            best_valloss_epoch = int(epoch)
            min_val_loss = val_loss
            save_best_checkpoint(
                best_valloss_path,
                model=model,
                classes=CLASSES,
                preprocess=preprocess,
                model_spec=model_spec,
                epoch=epoch,
                val_f1=val_f1,
                val_loss=val_loss,
                config_dict=config_dict,
                dataset_id=dataset_id,
                experiment_key=experiment.key,
                threshold=threshold,
            )

        row = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_precision": val_precision,
            "val_recall": val_recall,
            "val_f1": val_f1,
            "lr": current_lr,
            "seconds": epoch_seconds,
        }
        history_rows.append(row)
        _write_history_csv(history_path, history_rows)

        next_batch_idx = 0
        _save_last_checkpoint(epoch + 1, 0, {}, done=(epoch == cfg.epochs))
        last_ckpt_time = time.monotonic()

        _log(
            f"[{experiment.title}] Epoch {epoch}/{cfg.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.2%} "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.2%} val_f1={val_f1:.4f} "
            f"({epoch_seconds:.1f}s)"
        )
        if progress_callback is not None:
            mean_epoch_sec = sum(float(r["seconds"]) for r in history_rows) / max(1, len(history_rows))
            epoch_eta = float(max(0, cfg.epochs - epoch) * mean_epoch_sec)
            progress_callback(
                {
                    "event": "epoch",
                    "run_id": resolved_run_id,
                    "experiment_key": experiment.key,
                    "total_epochs": cfg.epochs,
                    "batch_idx": total_batches_per_epoch,
                    "total_batches": total_batches_per_epoch,
                    "best_epoch": best_epoch,
                    "best_val_f1": best_val_f1,
                    "best_val_loss": best_val_loss,
                    "eta_seconds": epoch_eta,
                    **row,
                }
            )

        if stop_requested is not None and epoch < cfg.epochs and stop_requested():
            return TrainResult(
                status="stopped",
                run_id=resolved_run_id,
                run_dir=run_dir,
                best_epoch=best_epoch,
                best_val_f1=best_val_f1,
                best_val_loss=best_val_loss,
                metrics=None,
                recovered_from_prev=recovered_from_prev,
            )

    if not best_path.is_file():
        raise RuntimeError(f"Expected best checkpoint at {best_path} before final test evaluation.")

    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(target_device)

    val_outputs = evaluate_model(model, val_set, cfg, target_device, threshold=threshold,
                                 max_misclassified=0, criterion=eval_criterion, return_outputs=True)
    t_star, val_tuned_metrics = select_threshold_on_val(val_outputs["y_true"], val_outputs["probs_pos"])
    test_set = CombinedRoadDataset(manifest_path, data_dir, "test", transform=test_transform, return_meta=True)
    if len(test_set) == 0:
        raise RuntimeError(
            f"Independent 'test' split in {manifest_path} is empty; validation split cannot substitute for test."
        )

    test_eval = evaluate_model(
        model,
        test_set,
        cfg,
        target_device,
        threshold=threshold,
        max_misclassified=50,
        criterion=eval_criterion,
        return_outputs=True,
    )

    yt, yp, probs = test_eval["y_true"], test_eval["y_pred"], test_eval["probs_pos"]
    sources = np.asarray(test_eval["sources"])
    tuned_predictions = (probs >= t_star).astype(np.int64)
    tuned = compute_grouped_metrics(yt, tuned_predictions, sources)
    prob_metrics = {"overall": compute_prob_metrics(yt, probs), "by_source": {}}
    for source in ("aihub", "rdd2022"):
        mask = sources == source
        prob_metrics["by_source"][source] = compute_prob_metrics(yt[mask], probs[mask])
    prediction_buf = io.StringIO()
    writer = csv.writer(prediction_buf, lineterminator="\n")
    writer.writerow(("path", "source", "label", "prob_pothole", "pred_05", "pred_tuned"))
    for path, source, label, prob, pred_tuned in zip(test_eval["paths"], sources, yt, probs, tuned_predictions):
        writer.writerow((path, source, int(label), float(prob), int(prob >= 0.5), int(pred_tuned)))
    atomic_write_text(run_dir / "test_predictions.csv", prediction_buf.getvalue())

    metrics_payload = {
        "experiment_key": experiment.key,
        "run_id": resolved_run_id,
        "dataset_id": dataset_id,
        "config_hash": config_hash,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "best_val_loss": best_val_loss,
        "best_valloss_epoch": best_valloss_epoch,
        "min_val_loss": min_val_loss,
        "threshold": threshold,
        "t_star": t_star,
        "val_tuned_f1": val_tuned_metrics["f1"],
        "trainable_params": trainable_params,
        "total_params": total_params,
        "infer_ms_per_img": test_eval["infer_ms_per_img"],
        "test": {
            "prob_metrics": prob_metrics,
            "slices": compute_slice_metrics(test_set.records, yt, yp, probs),
            "bootstrap_f1_ci": bootstrap_f1_ci(yt, yp, n_boot=1000, seed=cfg.seed),
            "tuned_at_t_star": {"overall": tuned["overall"], "by_source": tuned["by_source"], "threshold": t_star},
            "overall": test_eval["overall"],
            "by_source": test_eval["by_source"],
            "warnings": test_eval["warnings"],
            "loss": test_eval["loss"],
            "count": test_eval["count"],
            "misclassified": test_eval["misclassified"],
        },
        "history_epochs": len(history_rows),
    }
    atomic_write_json(run_dir / "metrics.json", metrics_payload)

    overall_test = test_eval["overall"]
    _log(
        f"[{experiment.title}] Test (best epoch {best_epoch}): "
        f"acc={overall_test['accuracy']:.2%} prec={overall_test['precision']:.4f} "
        f"rec={overall_test['recall']:.4f} f1={overall_test['f1']:.4f} "
        f"cm={overall_test['confusion_matrix']}"
    )

    return TrainResult(
        status="completed",
        run_id=resolved_run_id,
        run_dir=run_dir,
        best_epoch=best_epoch,
        best_val_f1=best_val_f1,
        best_val_loss=best_val_loss,
        metrics=metrics_payload,
        recovered_from_prev=recovered_from_prev,
    )

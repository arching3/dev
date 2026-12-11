"""Shared configuration, path defaults, reproducibility, and atomic I/O utilities."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]

CLASSES = ("normal", "pothole")
CLASS_TO_IDX = {"normal": 0, "pothole": 1}
POSITIVE_LABEL = 1
POSITIVE_CLASS = "pothole"

VALID_AMP_MODES = ("auto", "bf16", "fp16", "off")

OPTIMIZERS: dict[str, type[optim.Optimizer]] = {
    "adam": optim.Adam,
    "adamw": optim.AdamW,
    "sgd": optim.SGD,
    "rmsprop": optim.RMSprop,
}


def resolve_optimizer(name: str) -> type[optim.Optimizer]:
    """Resolve an optimizer name (case-insensitive alias or torch.optim class name)."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Unknown optimizer: {name!r}")
    cls = OPTIMIZERS.get(name.lower()) or getattr(optim, name, None)
    if not (isinstance(cls, type) and issubclass(cls, optim.Optimizer) and cls is not optim.Optimizer):
        available = ", ".join(OPTIMIZERS)
        raise ValueError(f"Unknown optimizer: {name!r} (examples: {available})")
    return cls


def _coerce_path(value: str | os.PathLike[str], field_name: str) -> Path:
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{field_name} must not be empty.")
        return Path(value)
    if isinstance(value, os.PathLike):
        return Path(value)
    raise TypeError(f"{field_name} must be a path or str, got {type(value).__name__}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Config:
    """Immutable configuration shared across experiments and jobs."""

    epochs: int = 15
    batch_size: int = 32
    lr: float = 3e-5
    lr_scheduler: str = "warmup_cosine"
    warmup_epochs: float = 1.0
    min_lr: float = 1e-6
    grad_clip_norm: float | None = 1.0
    grad_accum_steps: int = 1
    bbox_crop_prob: float = 0.0
    bbox_crop_scale: tuple[float, float] = (1.5, 6.0)
    bboxes_path: Path | None = None
    label_smoothing: float = 0.0
    seed: int = 123
    num_workers: int = 4
    max_workers: int = 4
    image_size: int = 224
    amp: str = "auto"
    checkpoint_interval_sec: int = 600
    pretrained: bool = True
    threshold: float = 0.5
    data_dir: Path = ROOT / "data"
    manifest_path: Path | None = None
    runs_dir: Path = ROOT / "runs"
    jobs_dir: Path = ROOT / "jobs"
    logs_dir: Path = ROOT / "logs"
    optimizer: str = "adamw"
    optimizer_params: Mapping[str, Any] = field(default_factory=lambda: {"weight_decay": 0.01})

    def __post_init__(self) -> None:
        if self.lr_scheduler not in ("warmup_cosine", "cosine", "none"):
            raise ValueError("lr_scheduler must be warmup_cosine, cosine, or none")
        for name in ("warmup_epochs", "min_lr", "bbox_crop_prob", "grad_clip_norm", "label_smoothing"):
            value = getattr(self, name)
            if name == "grad_clip_norm" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if (
                value < 0
                or (name == "grad_clip_norm" and value == 0)
                or (name == "bbox_crop_prob" and value > 1)
                or (name == "label_smoothing" and value >= 1)
            ):
                raise ValueError(f"Invalid {name}: {value!r}")
            object.__setattr__(self, name, float(value))
        if not _is_int(self.grad_accum_steps) or self.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be an integer >= 1")
        scale = self.bbox_crop_scale
        if not isinstance(scale, (tuple, list)) or len(scale) != 2 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in scale
        ) or not 1.0 <= scale[0] <= scale[1]:
            raise ValueError("bbox_crop_scale must contain two finite numbers with 1 <= lo <= hi")
        object.__setattr__(self, "bbox_crop_scale", tuple(float(v) for v in scale))
        if self.bboxes_path is not None:
            object.__setattr__(self, "bboxes_path", _coerce_path(self.bboxes_path, "bboxes_path"))
        if not _is_int(self.epochs) or self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs!r}")
        if not _is_int(self.batch_size) or self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}")
        if isinstance(self.lr, bool) or not isinstance(self.lr, (int, float)) or not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError(f"lr must be a finite positive number, got {self.lr!r}")
        if not _is_int(self.seed):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")
        if not _is_int(self.num_workers) or self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers!r}")
        if not _is_int(self.max_workers) or self.max_workers < 0:
            raise ValueError(f"max_workers must be >= 0, got {self.max_workers!r}")
        if not _is_int(self.image_size) or self.image_size < 16:
            raise ValueError(f"image_size must be >= 16, got {self.image_size!r}")

        if not isinstance(self.amp, str):
            raise ValueError(f"amp must be a string in {VALID_AMP_MODES}, got {self.amp!r}")
        amp_norm = self.amp.lower()
        if amp_norm not in VALID_AMP_MODES:
            raise ValueError(f"amp must be one of {VALID_AMP_MODES}, got {self.amp!r}")
        object.__setattr__(self, "amp", amp_norm)

        if not _is_int(self.checkpoint_interval_sec) or self.checkpoint_interval_sec <= 0:
            raise ValueError(
                f"checkpoint_interval_sec must be > 0, got {self.checkpoint_interval_sec!r}"
            )
        if not isinstance(self.pretrained, bool):
            raise ValueError(f"pretrained must be a bool, got {self.pretrained!r}")
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not math.isfinite(self.threshold)
            or not (0.0 < float(self.threshold) < 1.0)
        ):
            raise ValueError(f"threshold must satisfy 0.0 < threshold < 1.0, got {self.threshold!r}")
        object.__setattr__(self, "threshold", float(self.threshold))
        object.__setattr__(self, "lr", float(self.lr))

        for name in ("data_dir", "runs_dir", "jobs_dir", "logs_dir"):
            object.__setattr__(self, name, _coerce_path(getattr(self, name), name))

        if self.manifest_path is not None:
            object.__setattr__(self, "manifest_path", _coerce_path(self.manifest_path, "manifest_path"))

        resolve_optimizer(self.optimizer)
        if not isinstance(self.optimizer_params, Mapping):
            raise TypeError("optimizer_params must be a mapping.")
        params_copy = dict(self.optimizer_params)
        if "lr" in params_copy:
            raise ValueError("Specify 'lr' on Config.lr instead of optimizer_params.")
        object.__setattr__(self, "optimizer_params", params_copy)

    @property
    def resolved_bboxes_path(self) -> Path:
        return self.bboxes_path if self.bboxes_path is not None else self.data_dir / "bboxes.json"

    @property
    def resolved_manifest_path(self) -> Path:
        """Return explicit manifest_path or default data_dir / 'manifest.csv'."""
        return self.manifest_path if self.manifest_path is not None else (self.data_dir / "manifest.csv")

    def updated(self, **changes: Any) -> Config:
        """Return a new Config applying non-None updates.

        Unknown field names raise TypeError. When optimizer is unchanged,
        optimizer_params are merged; when optimizer changes, optimizer_params
        are replaced rather than carried over.
        """
        valid_names = {f.name for f in fields(self)}
        unknown = set(changes) - valid_names
        if unknown:
            raise TypeError(f"Unknown config field(s): {', '.join(sorted(unknown))}")

        filtered = {k: v for k, v in changes.items() if v is not None}
        if not filtered:
            return self

        new_optimizer = filtered.get("optimizer", self.optimizer)
        same_optimizer = isinstance(new_optimizer, str) and new_optimizer.lower() == self.optimizer.lower()
        merged_params = dict(self.optimizer_params) if same_optimizer else {}
        if "optimizer_params" in filtered:
            extra_params = filtered["optimizer_params"]
            if not isinstance(extra_params, Mapping):
                raise TypeError("optimizer_params must be a mapping.")
            merged_params.update(extra_params)
        filtered["optimizer_params"] = merged_params
        return replace(self, **filtered)

    def effective_num_workers(self) -> int:
        """Return DataLoader worker count capped by max_workers."""
        return min(self.num_workers, self.max_workers)

    def build_optimizer(self, params: Iterable[Any]) -> optim.Optimizer:
        """Instantiate the configured optimizer for the given parameters."""
        opt_cls = resolve_optimizer(self.optimizer)
        return opt_cls(params, lr=self.lr, **self.optimizer_params)

    def optimizer_summary(self) -> str:
        """Human-readable optimizer summary string."""
        extra = "".join(f", {k}={v}" for k, v in self.optimizer_params.items())
        return f"{self.optimizer}(lr={self.lr}{extra})"

    def to_dict(self) -> dict[str, Any]:
        """Serialize Config into a JSON-compatible dictionary."""
        return {
            "epochs": int(self.epochs),
            "batch_size": int(self.batch_size),
            "lr": float(self.lr),
            "lr_scheduler": self.lr_scheduler,
            "warmup_epochs": self.warmup_epochs,
            "min_lr": self.min_lr,
            "grad_clip_norm": self.grad_clip_norm,
            "grad_accum_steps": self.grad_accum_steps,
            "bbox_crop_prob": self.bbox_crop_prob,
            "bbox_crop_scale": list(self.bbox_crop_scale),
            "bboxes_path": str(self.bboxes_path) if self.bboxes_path is not None else None,
            "label_smoothing": float(self.label_smoothing),
            "seed": int(self.seed),
            "num_workers": int(self.num_workers),
            "max_workers": int(self.max_workers),
            "image_size": int(self.image_size),
            "amp": self.amp,
            "checkpoint_interval_sec": int(self.checkpoint_interval_sec),
            "pretrained": bool(self.pretrained),
            "threshold": float(self.threshold),
            "data_dir": str(self.data_dir),
            "manifest_path": str(self.manifest_path) if self.manifest_path is not None else None,
            "runs_dir": str(self.runs_dir),
            "jobs_dir": str(self.jobs_dir),
            "logs_dir": str(self.logs_dir),
            "optimizer": self.optimizer,
            "optimizer_params": dict(self.optimizer_params),
        }

    def config_hash(self) -> str:
        """SHA-256 hex digest over canonical JSON of training-affecting fields."""
        payload = {
            "epochs": int(self.epochs),
            "batch_size": int(self.batch_size),
            "lr": float(self.lr),
            "seed": int(self.seed),
            "image_size": int(self.image_size),
            "amp": self.amp,
            "optimizer": self.optimizer,
            "optimizer_params": dict(self.optimizer_params),
            "pretrained": bool(self.pretrained),
            "threshold": float(self.threshold),
        }
        payload.update({k: self.to_dict()[k] for k in (
            "lr_scheduler", "warmup_epochs", "min_lr", "grad_clip_norm",
            "grad_accum_steps", "bbox_crop_prob", "bbox_crop_scale",
        )})
        if float(self.label_smoothing) > 0.0:
            payload["label_smoothing"] = float(self.label_smoothing)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Config:
        """Reconstruct Config from a mapping, ignoring unknown keys."""
        if not isinstance(data, Mapping):
            raise TypeError("Config.from_dict expects a mapping.")
        valid_names = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key not in valid_names:
                continue
            if value is None and key not in ("manifest_path", "bboxes_path", "grad_clip_norm"):
                continue
            if key in ("data_dir", "runs_dir", "jobs_dir", "logs_dir"):
                kwargs[key] = _coerce_path(value, key)
            elif key in ("manifest_path", "bboxes_path"):
                kwargs[key] = _coerce_path(value, key) if value is not None else None
            elif key == "optimizer_params":
                kwargs[key] = dict(value)
            else:
                kwargs[key] = value
        return cls(**kwargs)


CONFIG = Config()


def get_device(prefer: str | None = None) -> torch.device:
    """Return torch.device honoring an optional device preference ('cuda', 'cpu', 'auto', ...)."""
    if prefer is None or (isinstance(prefer, str) and prefer.strip().lower() in ("", "auto")):
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    spec = prefer.strip()
    if spec.lower().startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {spec!r} is unavailable (CUDA not available).")
    if spec.lower() == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("Requested device 'mps' is unavailable.")
    return torch.device(spec)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Atomically write text to disk with fsync and Windows PermissionError retries."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())

        for attempt in range(10):
            try:
                os.replace(tmp_path, target)
                tmp_path = None
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.05)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write formatted UTF-8 JSON to disk."""
    serialized = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, serialized, encoding="utf-8")

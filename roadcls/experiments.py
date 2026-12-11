"""Experiment registry, preprocessing transforms, and smoke experiment factory."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch.nn as nn
from torchvision import transforms

from roadcls.config import CLASSES, CONFIG, Config
from roadcls.model import VIT_IMAGE_SIZE, VIT_MEAN, VIT_STD, build_model_from_spec, get_backbone_norm_stats


def base_transform(size: int = VIT_IMAGE_SIZE, mean=VIT_MEAN, std=VIT_STD) -> transforms.Compose:
    """Deterministic resize + tensor + ViT normalization for validation, test, and inference."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def augment_transform(
    size: int = VIT_IMAGE_SIZE,
    crop_scale: tuple[float, float] = (0.85, 1.0),
    mean=VIT_MEAN, std=VIT_STD,
) -> transforms.Compose:
    """Training augmentation with conservative RandomResizedCrop, HorizontalFlip, and ColorJitter."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=crop_scale, ratio=(0.85, 1.18)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def safe_augment_transform(size: int = VIT_IMAGE_SIZE, mean=VIT_MEAN, std=VIT_STD) -> transforms.Compose:
    return augment_transform(size, mean=mean, std=std)


def bbox_post_transform(size: int = VIT_IMAGE_SIZE, mean=VIT_MEAN, std=VIT_STD) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((size, size)), transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])


def ood_augment_transform(size: int = VIT_IMAGE_SIZE, mean=VIT_MEAN, std=VIT_STD) -> transforms.Compose:
    """Phase 2 (D12) domain-randomization augmentation for zero-shot OOD generalization."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.55, 1.0), ratio=(0.65, 1.50)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomRotation(degrees=10)], p=0.4),
        transforms.RandomPerspective(distortion_scale=0.15, p=0.25),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.30, hue=0.05),
        transforms.RandomGrayscale(p=0.10),
        transforms.RandomAutocontrast(p=0.20),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.20, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0),
    ])


def ood_bbox_post_transform(size: int = VIT_IMAGE_SIZE, mean=VIT_MEAN, std=VIT_STD) -> transforms.Compose:
    """Post-BBox-crop domain-randomization transform for Phase 2 mixed-scale training."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomRotation(degrees=10)], p=0.3),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.30, hue=0.05),
        transforms.RandomGrayscale(p=0.10),
        transforms.RandomAutocontrast(p=0.20),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=0),
    ])


def preprocess_spec(size: int = VIT_IMAGE_SIZE, *, arch: str | None = None, mean=None, std=None) -> dict[str, Any]:
    """Serializable preprocessing specification saved into checkpoints and predictions."""
    default_mean, default_std = get_backbone_norm_stats(arch) if arch is not None else (VIT_MEAN, VIT_STD)
    mean = default_mean if mean is None else mean
    std = default_std if std is None else std
    return {
        "image_size": int(size),
        "mean": [float(x) for x in mean],
        "std": [float(x) for x in std],
    }


_TRANSFORM_BUILDERS = {
    "base": base_transform,
    "augment": augment_transform,
    "safe_augment": safe_augment_transform,
    "bbox_post": bbox_post_transform,
    "ood_augment": ood_augment_transform,
    "ood_bbox_post": ood_bbox_post_transform,
}


def _build_transform(name: str, size: int, mean=VIT_MEAN, std=VIT_STD) -> transforms.Compose:
    builder = _TRANSFORM_BUILDERS.get(name)
    if builder is None:
        available = ", ".join(sorted(_TRANSFORM_BUILDERS))
        raise ValueError(f"Unknown transform {name!r}; expected one of: {available}")
    return builder(size=size, mean=mean, std=std)


@dataclass(frozen=True)
class Experiment:
    """Declarative training experiment specification."""

    number: int
    key: str
    title: str
    model_spec: Mapping[str, Any]
    train_transform_name: str = "augment"
    test_transform_name: str = "base"
    overrides: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.train_transform_name not in _TRANSFORM_BUILDERS:
            raise ValueError(f"Unknown train_transform_name: {self.train_transform_name!r}")
        if self.test_transform_name not in _TRANSFORM_BUILDERS:
            raise ValueError(f"Unknown test_transform_name: {self.test_transform_name!r}")
        object.__setattr__(self, "model_spec", dict(self.model_spec))
        object.__setattr__(self, "overrides", dict(self.overrides))

    def config(self, base: Config = CONFIG) -> Config:
        """Apply experiment overrides onto a base Config."""
        return base.updated(**self.overrides)

    def build_model(self, cfg: Config = CONFIG) -> nn.Module:
        """Build the model according to model_spec and resolved Config."""
        spec = dict(self.model_spec)
        spec.setdefault("num_classes", len(CLASSES))
        spec.setdefault("image_size", cfg.image_size)
        return build_model_from_spec(spec, pretrained=cfg.pretrained)

    def get_train_transform(self, cfg: Config = CONFIG) -> transforms.Compose:
        """Return training transform configured for cfg.image_size."""
        return _build_transform(self.train_transform_name, cfg.image_size, **self._norm_kwargs())

    def get_test_transform(self, cfg: Config = CONFIG) -> transforms.Compose:
        """Return deterministic validation/test transform configured for cfg.image_size."""
        return _build_transform(self.test_transform_name, cfg.image_size, **self._norm_kwargs())

    def _norm_kwargs(self) -> dict[str, Any]:
        mean, std = get_backbone_norm_stats(self.model_spec.get("arch", "vit_b16"))
        return {"mean": mean, "std": std}

    def get_bbox_post_transform(self, cfg: Config = CONFIG) -> transforms.Compose:
        if self.train_transform_name == "ood_augment":
            return ood_bbox_post_transform(cfg.image_size, **self._norm_kwargs())
        return bbox_post_transform(cfg.image_size, **self._norm_kwargs())

    def get_preprocess_spec(self, cfg: Config = CONFIG) -> dict[str, Any]:
        return preprocess_spec(cfg.image_size, **self._norm_kwargs())

    def criterion(self, cfg: Config | None = None) -> nn.Module:
        """Return loss criterion (CrossEntropyLoss with optional label smoothing)."""
        ls = float(getattr(cfg, "label_smoothing", 0.0)) if cfg is not None else 0.0
        if ls > 0.0:
            return nn.CrossEntropyLoss(label_smoothing=ls)
        return nn.CrossEntropyLoss()


EXPERIMENTS: dict[int, Experiment] = {}


def register(exp: Experiment) -> Experiment:
    """Register an Experiment by its unique integer number."""
    if exp.number in EXPERIMENTS:
        raise ValueError(f"Experiment number {exp.number} is already registered.")
    EXPERIMENTS[exp.number] = exp
    return exp


def select(numbers: Sequence[int]) -> list[Experiment]:
    """Resolve experiment numbers to Experiments, preserving order without duplicates."""
    unknown = [n for n in numbers if n not in EXPERIMENTS]
    if unknown:
        available = ", ".join(map(str, sorted(EXPERIMENTS)))
        raise KeyError(f"Unknown experiment(s): {unknown} (available: {available})")
    return [EXPERIMENTS[n] for n in dict.fromkeys(numbers)]


def make_smoke_experiment(
    number: int = 0,
    key: str = "vit_tiny_smoke",
    train_blocks: int | None = 1,
    image_size: int = 64,
) -> Experiment:
    """Create a tiny offline smoke-test Experiment (not registered in EXPERIMENTS)."""
    return Experiment(
        number=number,
        key=key,
        title=f"ViT-Tiny Smoke (train_blocks={train_blocks})",
        model_spec={"arch": "vit_tiny_smoke", "train_blocks": train_blocks},
        train_transform_name="augment",
        test_transform_name="base",
        overrides={"image_size": image_size, "pretrained": False},
    )


# The locked research matrix (Parts 1-4: 1..10, Part 5 Segmentation/Detection transfer: 11..13).
# Experiment numbers 1..3 are stable.
for number, key, arch, blocks, extra in (
    (1, "vit_b16_linear_probe", "vit_b16", 0, {"lr": 1e-3}),
    (2, "vit_b16_last4", "vit_b16", 4, {}),
    (3, "vit_b16_full", "vit_b16", None, {}),
    (4, "vgg16_bn_full", "vgg16_bn", None, {}),
    (5, "resnet50_full", "resnet50", None, {}),
    (6, "mixer_b16_full", "mixer_b16", None, {}),
    (7, "swin_base_full", "swin_base", None, {}),
    (8, "dinov2_vitb14_full", "dinov2_vitb14", None, {}),
    (9, "vit_b16_384", "vit_b16", None, {"image_size": 384, "batch_size": 16, "grad_accum_steps": 2}),
    (10, "vit_b16_full_bbox_crop", "vit_b16", None, {"bbox_crop_prob": 0.5, "bbox_crop_scale": (1.5, 6.0)}),
    (11, "unet_resnet50_full", "unet_resnet50", None, {}),
    (12, "deeplabv3_resnet50_full", "deeplabv3_resnet50", None, {}),
    (13, "yolo11m_seg_full", "yolo11m_seg", None, {}),
):
    register(Experiment(number, key, key.replace("_", " "),
                        {"arch": arch, "train_blocks": blocks, "head": "common_head"},
                        train_transform_name="safe_augment",
                        overrides={"lr": 3e-5, "epochs": 15, "batch_size": 32, **extra}))

# Phase 2 (D12): Zero-Shot OOD-robust fine-tuning on Top-3 backbones (Exp 14..17).
_PHASE2_COMMON: dict[str, Any] = {
    "lr": 3e-5,
    "epochs": 15,
    "batch_size": 32,
    "label_smoothing": 0.1,
    "optimizer_params": {"weight_decay": 0.05},
}
for number, key, arch, extra in (
    (14, "swin_base_ood_aug", "swin_base", {"bbox_crop_prob": 0.0}),
    (15, "swin_base_ood_full", "swin_base", {"bbox_crop_prob": 0.25, "bbox_crop_scale": (2.0, 6.0)}),
    (
        16,
        "vit_b16_384_ood_full",
        "vit_b16",
        {"image_size": 384, "batch_size": 16, "grad_accum_steps": 2, "bbox_crop_prob": 0.25, "bbox_crop_scale": (2.0, 6.0)},
    ),
    (17, "yolo11m_seg_ood_full", "yolo11m_seg", {"bbox_crop_prob": 0.25, "bbox_crop_scale": (2.0, 6.0)}),
):
    register(Experiment(
        number,
        key,
        key.replace("_", " "),
        {"arch": arch, "train_blocks": None, "head": "common_head", "head_dropout": 0.2},
        train_transform_name="ood_augment",
        overrides={**_PHASE2_COMMON, **extra},
    ))

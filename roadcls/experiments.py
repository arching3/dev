"""Experiment registry, preprocessing transforms, and smoke experiment factory."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch.nn as nn
from torchvision import transforms

from roadcls.config import CLASSES, CONFIG, Config
from roadcls.model import VIT_IMAGE_SIZE, VIT_MEAN, VIT_STD, build_model_from_spec


def base_transform(size: int = VIT_IMAGE_SIZE) -> transforms.Compose:
    """Deterministic resize + tensor + ViT normalization for validation, test, and inference."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(VIT_MEAN, VIT_STD),
    ])


def augment_transform(
    size: int = VIT_IMAGE_SIZE,
    crop_scale: tuple[float, float] = (0.6, 1.0),
) -> transforms.Compose:
    """Training augmentation with conservative RandomResizedCrop, HorizontalFlip, and ColorJitter."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=crop_scale, ratio=(3 / 4, 4 / 3)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(VIT_MEAN, VIT_STD),
    ])


def preprocess_spec(size: int = VIT_IMAGE_SIZE) -> dict[str, Any]:
    """Serializable preprocessing specification saved into checkpoints and predictions."""
    return {
        "image_size": int(size),
        "mean": [float(x) for x in VIT_MEAN],
        "std": [float(x) for x in VIT_STD],
    }


_TRANSFORM_BUILDERS = {
    "base": base_transform,
    "augment": augment_transform,
}


def _build_transform(name: str, size: int) -> transforms.Compose:
    builder = _TRANSFORM_BUILDERS.get(name)
    if builder is None:
        available = ", ".join(sorted(_TRANSFORM_BUILDERS))
        raise ValueError(f"Unknown transform {name!r}; expected one of: {available}")
    return builder(size=size)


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
        return _build_transform(self.train_transform_name, cfg.image_size)

    def get_test_transform(self, cfg: Config = CONFIG) -> transforms.Compose:
        """Return deterministic validation/test transform configured for cfg.image_size."""
        return _build_transform(self.test_transform_name, cfg.image_size)

    def criterion(self) -> nn.Module:
        """Return loss criterion (CrossEntropyLoss with mean reduction)."""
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


# 1) Linear probing: freeze backbone, train classification head only.
register(
    Experiment(
        number=1,
        key="vit_b16_linear_probe",
        title="ViT-B/16 Linear probe",
        model_spec={"arch": "vit_b16", "train_blocks": 0},
        train_transform_name="augment",
        test_transform_name="base",
        overrides={"lr": 1e-3},
    )
)

# 2) Partial fine-tuning: train last 4 encoder blocks + final layernorm + head.
register(
    Experiment(
        number=2,
        key="vit_b16_last4",
        title="ViT-B/16 Fine-tune last 4 blocks",
        model_spec={"arch": "vit_b16", "train_blocks": 4},
        train_transform_name="augment",
        test_transform_name="base",
        overrides={"lr": 5e-5},
    )
)

# 3) Full fine-tuning: train all parameters with smaller learning rate.
register(
    Experiment(
        number=3,
        key="vit_b16_full",
        title="ViT-B/16 Full fine-tune",
        model_spec={"arch": "vit_b16", "train_blocks": None},
        train_transform_name="augment",
        test_transform_name="base",
        overrides={"lr": 2e-5},
    )
)

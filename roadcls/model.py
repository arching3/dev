"""ViT model definitions, layer freezing, spec builder, and parameter counting."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
from transformers import ViTConfig, ViTForImageClassification

VIT_CHECKPOINT = "google/vit-base-patch16-224"
VIT_IMAGE_SIZE = 224
VIT_MEAN = (0.5, 0.5, 0.5)
VIT_STD = (0.5, 0.5, 0.5)


class ViTClassifier(nn.Module):
    """Wrapper around ViTForImageClassification returning raw logits."""

    def __init__(self, model: nn.Module, image_size: int | None = None) -> None:
        super().__init__()
        self.model = model
        cfg_size = self._expected_hw()
        self.image_size = int(image_size) if image_size is not None else cfg_size[0]

    def _expected_hw(self) -> tuple[int, int]:
        cfg_size = getattr(getattr(self.model, "config", None), "image_size", VIT_IMAGE_SIZE)
        if isinstance(cfg_size, (tuple, list)):
            return int(cfg_size[0]), int(cfg_size[1])
        size_int = int(cfg_size)
        return size_int, size_int

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        expected_hw = self._expected_hw()
        kwargs: dict[str, Any] = {}
        if tuple(pixel_values.shape[-2:]) != expected_hw:
            kwargs["interpolate_pos_encoding"] = True
        try:
            outputs = self.model(pixel_values=pixel_values, **kwargs)
        except TypeError:
            if "interpolate_pos_encoding" not in kwargs:
                raise
            outputs = self.model(pixel_values=pixel_values)
        return outputs.logits


def _unwrap_vit(model: nn.Module) -> nn.Module:
    if hasattr(model, "vit"):
        return model
    if hasattr(model, "model") and hasattr(model.model, "vit"):
        return model.model
    raise AttributeError(f"Expected ViTForImageClassification or ViTClassifier, got {type(model).__name__}")


def encoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return transformer encoder ModuleList across transformers 4.x and 5.x."""
    inner = _unwrap_vit(model)
    vit = inner.vit
    if hasattr(vit, "layers"):
        return vit.layers
    return vit.encoder.layer


def apply_train_blocks(model: nn.Module, train_blocks: int | None) -> None:
    """Configure requires_grad according to train_blocks (0=head only, N=last N+norm+head, None=all)."""
    inner = _unwrap_vit(model)
    if train_blocks is None:
        for param in inner.parameters():
            param.requires_grad = True
        return

    layers = encoder_layers(inner)
    if isinstance(train_blocks, bool) or not isinstance(train_blocks, int):
        raise ValueError(f"train_blocks must be an int or None, got {train_blocks!r}")
    if not 0 <= train_blocks <= len(layers):
        raise ValueError(f"train_blocks must be between 0 and {len(layers)}, got {train_blocks}")

    for param in inner.vit.parameters():
        param.requires_grad = False

    if train_blocks > 0:
        for param in inner.vit.layernorm.parameters():
            param.requires_grad = True
        for layer in layers[len(layers) - train_blocks :]:
            for param in layer.parameters():
                param.requires_grad = True

    for param in inner.classifier.parameters():
        param.requires_grad = True


def vit_b16(
    num_classes: int = 2,
    train_blocks: int | None = None,
    *,
    pretrained: bool = True,
    image_size: int = 224,
) -> ViTClassifier:
    """Build ViT-B/16 classifier, optionally loading pretrained weights and freezing blocks."""
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if image_size < 16:
        raise ValueError(f"image_size must be >= 16, got {image_size}")

    if pretrained:
        # Keep config.image_size=224 so pretrained pos embeddings are preserved and
        # interpolated cleanly by ViTClassifier when image_size != 224.
        model = ViTForImageClassification.from_pretrained(
            VIT_CHECKPOINT,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
    else:
        cfg = ViTConfig(image_size=image_size, num_labels=num_classes)
        model = ViTForImageClassification(cfg)

    apply_train_blocks(model, train_blocks)
    return ViTClassifier(model, image_size=image_size)


def vit_tiny_smoke(
    num_classes: int = 2,
    train_blocks: int | None = 1,
    *,
    image_size: int = 64,
) -> ViTClassifier:
    """Build a tiny offline ViT model for fast smoke tests (no network/pretrained weights)."""
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if image_size < 16:
        raise ValueError(f"image_size must be >= 16, got {image_size}")

    cfg = ViTConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        image_size=image_size,
        patch_size=16,
        num_labels=num_classes,
    )
    model = ViTForImageClassification(cfg)
    apply_train_blocks(model, train_blocks)
    return ViTClassifier(model, image_size=image_size)


def build_model_from_spec(spec: Mapping[str, Any], *, pretrained: bool = True) -> nn.Module:
    """Instantiate a model from a declarative experiment model_spec mapping."""
    if not isinstance(spec, Mapping):
        raise TypeError("spec must be a mapping.")
    arch = spec.get("arch")
    num_classes = int(spec.get("num_classes", 2))
    train_blocks = spec.get("train_blocks", None)

    if arch == "vit_b16":
        image_size = int(spec.get("image_size", VIT_IMAGE_SIZE))
        use_pretrained = bool(spec.get("pretrained", pretrained))
        return vit_b16(
            num_classes=num_classes,
            train_blocks=train_blocks,
            pretrained=use_pretrained,
            image_size=image_size,
        )
    if arch == "vit_tiny_smoke":
        image_size = int(spec.get("image_size", 64))
        return vit_tiny_smoke(
            num_classes=num_classes,
            train_blocks=train_blocks,
            image_size=image_size,
        )
    raise ValueError(f"Unknown model architecture in spec: {arch!r}")


def count_parameters(net: nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params)."""
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return trainable, total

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
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
YOLO_MEAN = (0.0, 0.0, 0.0)
YOLO_STD = (1.0, 1.0, 1.0)
BACKBONE_NORM_STATS = {
    **{a: (VIT_MEAN, VIT_STD) for a in ("vit_b16", "vit_tiny_smoke", "mixer_b16")},
    **{
        a: (IMAGENET_MEAN, IMAGENET_STD)
        for a in ("vgg16_bn", "resnet50", "swin_base", "dinov2_vitb14", "unet_resnet50", "deeplabv3_resnet50")
    },
    "yolo11m_seg": (YOLO_MEAN, YOLO_STD),
}
TIMM_CHECKPOINTS = {
    "mixer_b16": "mixer_b16_224.goog_in21k_ft_in1k",
    "swin_base": "swin_base_patch4_window7_224.ms_in22k_ft_in1k",
    "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
}
YOLO_SEG_CHECKPOINT = "yolo11m-seg.pt"


def get_backbone_norm_stats(arch: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    try:
        return BACKBONE_NORM_STATS[arch]
    except KeyError as exc:
        raise ValueError(f"Unknown backbone: {arch!r}") from exc


def get_backbone_preprocess(arch: str, image_size: int = 224) -> dict[str, Any]:
    mean, std = get_backbone_norm_stats(arch)
    return {"image_size": int(image_size), "mean": list(mean), "std": list(std)}


class CommonHead(nn.Sequential):
    """Shared classification head for every research backbone."""

    def __init__(self, in_features: int, num_classes: int = 2, dropout: float = 0.1) -> None:
        super().__init__(nn.LayerNorm(in_features), nn.Dropout(dropout), nn.Linear(in_features, num_classes))


class ViTClassifier(nn.Module):
    """Wrapper around ViTForImageClassification returning raw logits."""

    def __init__(self, model: nn.Module, image_size: int | None = None, arch: str = "vit_b16") -> None:
        super().__init__()
        self.model = model
        self.arch = arch
        self.feature_dim = int(model.config.hidden_size)
        self.num_classes = int(model.config.num_labels)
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

    def forward_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        kwargs = {"interpolate_pos_encoding": True} if tuple(pixel_values.shape[-2:]) != self._expected_hw() else {}
        return self.model.vit(pixel_values=pixel_values, **kwargs).last_hidden_state[:, 0]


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
    head_dropout: float = 0.1,
    use_common_head: bool = True,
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

    if use_common_head:
        model.classifier = CommonHead(model.config.hidden_size, num_classes, head_dropout)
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
    return ViTClassifier(model, image_size=image_size, arch="vit_tiny_smoke")


class BackboneClassifier(nn.Module):
    """Backbone with pooled features and the shared classification head."""

    def __init__(self, arch: str, backbone: nn.Module, feature_dim: int, num_classes: int = 2,
                 image_size: int = 224, head_dropout: float = 0.1,
                 pool: nn.Module | None = None, train_blocks: int | None = None) -> None:
        super().__init__()
        if train_blocks not in (None, 0):
            raise ValueError("Non-ViT backbones support train_blocks=None or 0")
        self.arch, self.backbone = arch, backbone
        self.feature_dim, self.num_classes, self.image_size = feature_dim, num_classes, image_size
        self.pool = pool
        self.head = CommonHead(feature_dim, num_classes, head_dropout)
        for param in self.backbone.parameters():
            param.requires_grad = train_blocks is None

    def forward_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        features = self.backbone(pixel_values)
        return self.pool(features) if self.pool is not None else features

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(pixel_values))


def vgg16_bn(num_classes=2, *, pretrained=True, image_size=224, head_dropout=0.1, train_blocks=None) -> BackboneClassifier:
    from torchvision import models
    net = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None)
    return BackboneClassifier("vgg16_bn", net.features, 512, num_classes, image_size, head_dropout,
                              nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(1)), train_blocks)


def resnet50(num_classes=2, *, pretrained=True, image_size=224, head_dropout=0.1, train_blocks=None) -> BackboneClassifier:
    from torchvision import models
    net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    net.fc = nn.Identity()
    return BackboneClassifier("resnet50", net, 2048, num_classes, image_size, head_dropout, train_blocks=train_blocks)


def _timm_classifier(arch, num_classes, pretrained, image_size, head_dropout, train_blocks):
    import timm
    kwargs = {} if arch == "mixer_b16" else {"img_size": image_size}
    if arch == "dinov2_vitb14":
        kwargs["dynamic_img_size"] = True
    net = timm.create_model(TIMM_CHECKPOINTS[arch], pretrained=pretrained, num_classes=0, **kwargs)
    return BackboneClassifier(arch, net, net.num_features, num_classes, image_size, head_dropout, train_blocks=train_blocks)


def mixer_b16(num_classes=2, *, pretrained=True, image_size=224, head_dropout=0.1, train_blocks=None) -> BackboneClassifier:
    return _timm_classifier("mixer_b16", num_classes, pretrained, image_size, head_dropout, train_blocks)


def swin_base(num_classes=2, *, pretrained=True, image_size=224, head_dropout=0.1, train_blocks=None) -> BackboneClassifier:
    return _timm_classifier("swin_base", num_classes, pretrained, image_size, head_dropout, train_blocks)


def dinov2_vitb14(num_classes=2, *, pretrained=True, image_size=224, head_dropout=0.1, train_blocks=None) -> BackboneClassifier:
    return _timm_classifier("dinov2_vitb14", num_classes, pretrained, image_size, head_dropout, train_blocks)


class _UNetDecoderBlock(nn.Module):
    """Bilinear upsampling + skip concatenation + double 3x3 Conv-BN-ReLU block."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class UNetResNet50Backbone(nn.Module):
    """U-Net with ResNet-50 encoder and 4-stage skip decoder (segmentation 1x1 head removed)."""

    out_channels = 128

    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision import models

        enc = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.conv1 = enc.conv1
        self.bn1 = enc.bn1
        self.relu = enc.relu
        self.maxpool = enc.maxpool
        self.layer1 = enc.layer1
        self.layer2 = enc.layer2
        self.layer3 = enc.layer3
        self.layer4 = enc.layer4

        self.dec4 = _UNetDecoderBlock(2048, 1024, 512)
        self.dec3 = _UNetDecoderBlock(512, 512, 256)
        self.dec2 = _UNetDecoderBlock(256, 256, 128)
        self.dec1 = _UNetDecoderBlock(128, 64, self.out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.relu(self.bn1(self.conv1(x)))
        s1 = self.layer1(self.maxpool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)

        d4 = self.dec4(s4, s3)
        d3 = self.dec3(d4, s2)
        d2 = self.dec2(d3, s1)
        return self.dec1(d2, s0)


def unet_resnet50(
    num_classes: int = 2,
    *,
    pretrained: bool = True,
    image_size: int = 224,
    head_dropout: float = 0.1,
    train_blocks: int | None = None,
) -> BackboneClassifier:
    """Build U-Net (ResNet-50 IMAGENET1K_V2 encoder + skip decoder) adapted for classification."""
    net = UNetResNet50Backbone(pretrained=pretrained)
    return BackboneClassifier(
        "unet_resnet50",
        net,
        net.out_channels,
        num_classes,
        image_size,
        head_dropout,
        nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(1)),
        train_blocks,
    )


class DeepLabV3ResNet50Backbone(nn.Module):
    """COCO-Seg pretrained DeepLabV3-ResNet50 backbone + ASPP decoder (1x1 seg head removed)."""

    out_channels = 256

    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import segmentation as seg_models

        if pretrained:
            net = seg_models.deeplabv3_resnet50(
                weights=seg_models.DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
            )
        else:
            net = seg_models.deeplabv3_resnet50(weights=None, weights_backbone=None, aux_loss=False)

        self.encoder = net.backbone
        # Keep ASPP + 3x3 Conv-BN-ReLU, drop only the final 1x1 segmentation Conv2d(256, 21).
        self.decoder = nn.Sequential(*list(net.classifier.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)["out"]
        # Guard ASPPPooling's BatchNorm2d(1x1 spatial) when a tail training batch has size 1 (e.g., 44065 % 32 == 1).
        if self.training and x.size(0) == 1:
            aspp = self.decoder[0]
            pool_branch = getattr(aspp, "convs", [None])[-1] if hasattr(aspp, "convs") else None
            bns = [m for m in pool_branch.modules() if isinstance(m, nn.BatchNorm2d)] if pool_branch is not None else []
            prev_modes = [bn.training for bn in bns]
            for bn in bns:
                bn.eval()
            try:
                return self.decoder(feats)
            finally:
                for bn, mode in zip(bns, prev_modes):
                    bn.train(mode)
        return self.decoder(feats)


def deeplabv3_resnet50(
    num_classes: int = 2,
    *,
    pretrained: bool = True,
    image_size: int = 224,
    head_dropout: float = 0.1,
    train_blocks: int | None = None,
) -> BackboneClassifier:
    """Build COCO-Seg pretrained DeepLabV3-ResNet50 with segmentation head replaced by CommonHead."""
    net = DeepLabV3ResNet50Backbone(pretrained=pretrained)
    return BackboneClassifier(
        "deeplabv3_resnet50",
        net,
        net.out_channels,
        num_classes,
        image_size,
        head_dropout,
        nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(1)),
        train_blocks,
    )


class YOLO11SegBackbone(nn.Module):
    """YOLO11m-seg Backbone + FPN/PANet Neck with Segment head replaced by P3/P4/P5 multi-scale GAP."""

    def __init__(
        self,
        *,
        pretrained: bool = True,
        checkpoint: str = YOLO_SEG_CHECKPOINT,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        try:
            import ultralytics
            from ultralytics.nn.tasks import SegmentationModel
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for yolo11m_seg. Install with `pip install ultralytics`."
            ) from exc

        if pretrained:
            raw_model = ultralytics.YOLO(checkpoint).model
        else:
            raw_model = SegmentationModel("yolo11m-seg.yaml", verbose=False)

        all_layers = list(raw_model.model)
        if len(all_layers) < 2:
            raise RuntimeError(f"Unexpected YOLO segmentation model structure ({len(all_layers)} layers).")

        seg_head = all_layers[-1]
        n_kept = len(all_layers) - 1
        raw_from = getattr(seg_head, "f", [-1])
        if isinstance(raw_from, int):
            raw_from = [raw_from]
        neck_indices = tuple(idx if idx >= 0 else n_kept + idx for idx in raw_from)

        self.layers = nn.ModuleList(all_layers[:-1])
        self.neck_indices = neck_indices
        save_set = {idx if idx >= 0 else n_kept + idx for idx in getattr(raw_model, "save", [])}
        save_set.update(neck_indices)
        self.save_indices = frozenset(i for i in save_set if 0 <= i < n_kept)

        # Named identity taps so XAI hooks can cleanly read P3/P4/P5 neck outputs.
        self.neck_taps = nn.ModuleList([nn.Identity() for _ in self.neck_indices])
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # Ensure parameters are trainable after Ultralytics inference-oriented loading.
        for param in self.layers.parameters():
            param.requires_grad = True

        # Infer concatenated multi-scale feature dimension once in eval mode.
        probe_size = max(32, ((int(image_size) + 31) // 32) * 32)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, probe_size, probe_size)
            self.out_channels = int(self.forward(dummy).shape[1])
        self.train(was_training)

    def forward_pyramid(self, x: torch.Tensor) -> list[torch.Tensor]:
        cached: dict[int, torch.Tensor] = {}
        cur = x
        for idx, layer in enumerate(self.layers):
            src = getattr(layer, "f", -1)
            if src != -1:
                if isinstance(src, int):
                    inp = cached[src if src >= 0 else idx + src]
                else:
                    inp = [cur if j == -1 else cached[j if j >= 0 else idx + j] for j in src]
            else:
                inp = cur
            cur = layer(inp)
            if idx in self.save_indices:
                cached[idx] = cur
        return [tap(cached[idx]) for tap, idx in zip(self.neck_taps, self.neck_indices)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pyramids = self.forward_pyramid(x)
        pooled = [self.gap(feat).flatten(1) for feat in pyramids]
        return torch.cat(pooled, dim=1)


def yolo11m_seg(
    num_classes: int = 2,
    *,
    pretrained: bool = True,
    image_size: int = 224,
    head_dropout: float = 0.1,
    train_blocks: int | None = None,
) -> BackboneClassifier:
    """Build COCO-Seg pretrained YOLO11m-seg (Backbone + Neck P3/P4/P5 GAP) with CommonHead."""
    net = YOLO11SegBackbone(pretrained=pretrained, image_size=image_size)
    return BackboneClassifier(
        "yolo11m_seg",
        net,
        net.out_channels,
        num_classes,
        image_size,
        head_dropout,
        train_blocks=train_blocks,
    )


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
            head_dropout=float(spec.get("head_dropout", 0.1)),
            use_common_head=bool(spec.get("use_common_head", spec.get("head", "common_head") == "common_head")),
        )
    if arch == "vit_tiny_smoke":
        image_size = int(spec.get("image_size", 64))
        return vit_tiny_smoke(
            num_classes=num_classes,
            train_blocks=train_blocks,
            image_size=image_size,
        )
    factories = {
        "vgg16_bn": vgg16_bn,
        "resnet50": resnet50,
        "mixer_b16": mixer_b16,
        "swin_base": swin_base,
        "dinov2_vitb14": dinov2_vitb14,
        "unet_resnet50": unet_resnet50,
        "deeplabv3_resnet50": deeplabv3_resnet50,
        "yolo11m_seg": yolo11m_seg,
    }
    if arch in factories:
        return factories[arch](num_classes, pretrained=bool(spec.get("pretrained", pretrained)),
                               image_size=int(spec.get("image_size", VIT_IMAGE_SIZE)),
                               head_dropout=float(spec.get("head_dropout", 0.1)), train_blocks=train_blocks)
    raise ValueError(f"Unknown model architecture in spec: {arch!r}")


def count_parameters(net: nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params)."""
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return trainable, total

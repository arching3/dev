"""Inference utilities and CLI for saved pothole classification checkpoints."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torchvision import transforms

from roadcls.config import CLASSES, POSITIVE_LABEL, get_device
from roadcls.model import VIT_IMAGE_SIZE, VIT_MEAN, VIT_STD, build_model_from_spec, get_backbone_preprocess


@dataclass
class Predictor:
    """Loaded inference model, deterministic preprocessing, device, threshold, and metadata."""

    model: nn.Module
    classes: tuple[str, ...]
    transform: Callable[[Image.Image], torch.Tensor]
    device: torch.device
    threshold: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)


def _build_eval_transform(preprocess: Mapping[str, Any]) -> transforms.Compose:
    raw_size = preprocess.get("image_size", VIT_IMAGE_SIZE)
    if isinstance(raw_size, (list, tuple)):
        if len(raw_size) != 2:
            raise ValueError(f"Expected 2-element image_size, got {raw_size!r}")
        size_hw = (int(raw_size[0]), int(raw_size[1]))
    else:
        side = int(raw_size)
        size_hw = (side, side)

    mean = tuple(float(x) for x in preprocess.get("mean", VIT_MEAN))
    std = tuple(float(x) for x in preprocess.get("std", VIT_STD))
    return transforms.Compose(
        [
            transforms.Resize(size_hw),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def load_predictor(
    checkpoint_path: Path,
    device: str | torch.device | None = None,
) -> Predictor:
    """Load best.pth (or compatible checkpoint) and return a ready-to-run Predictor."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    target_device = (
        get_device(device) if (device is None or isinstance(device, str)) else torch.device(device)
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Checkpoint {ckpt_path} did not deserialize to a mapping.")

    required = ("model_state_dict", "model_spec", "classes", "preprocess")
    missing = [key for key in required if key not in ckpt]
    if missing:
        raise ValueError(f"Checkpoint {ckpt_path} is missing required key(s): {', '.join(missing)}")

    classes = tuple(str(c) for c in ckpt["classes"])
    preprocess = dict(ckpt["preprocess"])
    model_spec = dict(ckpt["model_spec"])
    model_spec.setdefault("arch", "vit_b16")
    raw_size = preprocess.get("image_size", model_spec.get("image_size", VIT_IMAGE_SIZE))
    default_size = raw_size[0] if isinstance(raw_size, (list, tuple)) else raw_size
    defaults = get_backbone_preprocess(model_spec["arch"], default_size)
    preprocess = {**defaults, **preprocess}
    if model_spec["arch"] == "vit_b16" and "model.classifier.weight" in ckpt["model_state_dict"]:
        model_spec["use_common_head"] = False
    model_spec.setdefault("num_classes", len(classes))
    if "image_size" not in model_spec and "image_size" in preprocess:
        raw_sz = preprocess["image_size"]
        model_spec["image_size"] = int(raw_sz[0] if isinstance(raw_sz, (list, tuple)) else raw_sz)
    runtime_image_size = int(model_spec.get("image_size", default_size))
    if model_spec["arch"] == "vit_b16":
        pos_emb = ckpt["model_state_dict"].get("model.vit.embeddings.position_embeddings")
        patch_w = ckpt["model_state_dict"].get("model.vit.embeddings.patch_embeddings.projection.weight")
        if pos_emb is not None and getattr(pos_emb, "ndim", 0) == 3:
            num_patches = int(pos_emb.shape[1]) - 1
            grid = math.isqrt(num_patches) if num_patches > 0 else 0
            patch_size = int(patch_w.shape[-1]) if (patch_w is not None and getattr(patch_w, "ndim", 0) == 4) else 16
            if grid > 0 and grid * grid == num_patches:
                model_spec["image_size"] = grid * patch_size
    model_spec["pretrained"] = False

    model = build_model_from_spec(model_spec, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if hasattr(model, "image_size"):
        model.image_size = runtime_image_size
    model.to(target_device)
    model.eval()

    transform = _build_eval_transform(preprocess)
    threshold = float(ckpt.get("threshold", 0.5))
    metadata = {
        "epoch": ckpt.get("epoch"),
        "val_f1": ckpt.get("val_f1"),
        "val_loss": ckpt.get("val_loss"),
        "experiment_key": ckpt.get("experiment_key"),
        "dataset_id": ckpt.get("dataset_id"),
        "model_spec": dict(ckpt["model_spec"]),
        "preprocess": preprocess,
    }

    return Predictor(
        model=model,
        classes=classes,
        transform=transform,
        device=target_device,
        threshold=threshold,
        metadata=metadata,
    )


def predict_images(
    predictor: Predictor,
    paths: Sequence[Path],
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Run batched inference over image paths and return class predictions and probabilities."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    path_list = [Path(p) for p in paths]
    if not path_list:
        return []

    normal_idx = predictor.classes.index("normal") if "normal" in predictor.classes else 0
    pothole_idx = (
        predictor.classes.index("pothole") if "pothole" in predictor.classes else POSITIVE_LABEL
    )

    results: list[dict[str, Any]] = []
    predictor.model.eval()

    with torch.no_grad():
        for start in range(0, len(path_list), batch_size):
            chunk_paths = path_list[start : start + batch_size]
            tensors: list[torch.Tensor] = []
            for img_path in chunk_paths:
                with Image.open(img_path) as handle:
                    rgb = ImageOps.exif_transpose(handle).convert("RGB")
                tensors.append(predictor.transform(rgb))

            batch_tensor = torch.stack(tensors, dim=0).to(predictor.device)
            logits = predictor.model(batch_tensor)
            probs = torch.softmax(logits.float(), dim=1).detach().cpu()

            for idx, img_path in enumerate(chunk_paths):
                prob_normal = float(probs[idx, normal_idx].item())
                prob_pothole = float(probs[idx, pothole_idx].item())
                pred_label = pothole_idx if prob_pothole >= predictor.threshold else normal_idx
                pred_class = (
                    predictor.classes[pred_label]
                    if pred_label < len(predictor.classes)
                    else CLASSES[pred_label]
                )
                results.append(
                    {
                        "path": str(img_path),
                        "pred_label": int(pred_label),
                        "pred_class": str(pred_class),
                        "prob_normal": prob_normal,
                        "prob_pothole": prob_pothole,
                    }
                )

    return results


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pothole binary classification inference from a saved best.pth checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to best.pth (or compatible) checkpoint.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output predictions as formatted JSON.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override decision threshold for positive class (pothole) in [0.0, 1.0].",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for inference (default: 16).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target device ('auto', 'cpu', 'cuda:0', ...).",
    )
    parser.add_argument(
        "image_paths",
        nargs="+",
        type=Path,
        help="One or more image paths to classify.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.threshold is not None and (
        not math.isfinite(args.threshold) or not (0.0 <= args.threshold <= 1.0)
    ):
        raise SystemExit(f"Invalid --threshold {args.threshold!r}; expected a value in [0.0, 1.0].")

    missing_imgs = [str(p) for p in args.image_paths if not Path(p).is_file()]
    if missing_imgs:
        raise SystemExit(f"Image file(s) not found: {', '.join(missing_imgs)}")

    predictor = load_predictor(args.checkpoint, device=args.device)
    if args.threshold is not None:
        predictor.threshold = float(args.threshold)

    results = predict_images(predictor, args.image_paths, batch_size=args.batch_size)
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for item in results:
            print(
                f"{item['path']}: {item['pred_class']} "
                f"(pothole={item['prob_pothole']:.4f}, normal={item['prob_normal']:.4f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

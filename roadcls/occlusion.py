"""Model-agnostic, signed probability-drop occlusion sensitivity."""

from __future__ import annotations

import math
from numbers import Integral, Real

import torch


def _pair(value, name, limits):
    if isinstance(value, Integral) and not isinstance(value, bool):
        pair = (int(value), int(value))
    elif isinstance(value, (tuple, list)) and len(value) == 2 and all(
        isinstance(v, Integral) and not isinstance(v, bool) for v in value
    ):
        pair = tuple(int(v) for v in value)
    else:
        raise ValueError(f"{name} must be an integer or a pair of integers")
    if any(v < 1 or v > limit for v, limit in zip(pair, limits)):
        raise ValueError(f"{name} must be positive and no larger than {limits}")
    return pair


def _starts(length, window, stride):
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def occlusion_sensitivity(model, image_tensor, *, target_class=1, window_size=None,
                          stride=None, batch_size=8, baseline=0.0):
    """Average signed target-probability drops over covering rectangular masks.

    ``window_size`` and ``stride`` accept an integer or (height, width) pair.
    ``evaluations`` counts masked images; the original image is evaluated once
    separately. The baseline is in the input's normalized space.
    """
    if not isinstance(image_tensor, torch.Tensor):
        raise TypeError("image_tensor must be a torch.Tensor")
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    if (image_tensor.ndim != 4 or image_tensor.shape[:2] != (1, 3)
            or min(image_tensor.shape[-2:]) < 1):
        raise ValueError("image_tensor must have shape (3,H,W) or (1,3,H,W) with nonempty dimensions")
    if not image_tensor.is_floating_point():
        raise ValueError("image_tensor must be floating point")
    if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(target_class, Integral) or isinstance(target_class, bool) or target_class < 0:
        raise ValueError("target_class must be a nonnegative integer")
    if not isinstance(baseline, Real) or not math.isfinite(baseline):
        raise ValueError("baseline must be finite")
    height, width = image_tensor.shape[-2:]
    window = _pair(window_size if window_size is not None else
                   (max(1, round(height / 7)), max(1, round(width / 7))),
                   "window_size", (height, width))
    step = _pair(stride if stride is not None else
                 (max(1, window[0] // 2), max(1, window[1] // 2)), "stride", window)
    locations = [(y, x) for y in _starts(height, window[0], step[0])
                 for x in _starts(width, window[1], step[1])]
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            original_logits = model(image_tensor)
            if (not isinstance(original_logits, torch.Tensor) or original_logits.ndim != 2
                    or original_logits.shape[0] != 1 or target_class >= original_logits.shape[1]):
                raise ValueError("model must return (batch, classes) logits with a valid target_class")
            original = torch.softmax(original_logits.float(), dim=1)[0, target_class]
            sums = torch.zeros((height, width), device=image_tensor.device, dtype=torch.float32)
            counts = torch.zeros_like(sums)
            for start in range(0, len(locations), batch_size):
                chunk = locations[start:start + batch_size]
                masked = image_tensor.expand(len(chunk), -1, -1, -1).clone()
                for i, (y, x) in enumerate(chunk):
                    masked[i, :, y:y + window[0], x:x + window[1]] = baseline
                logits = model(masked)
                if not isinstance(logits, torch.Tensor) or logits.shape != (len(chunk), original_logits.shape[1]):
                    raise ValueError("model returned invalid batched logits")
                drops = original - torch.softmax(logits.float(), dim=1)[:, target_class]
                for drop, (y, x) in zip(drops, chunk):
                    sums[y:y + window[0], x:x + window[1]] += drop
                    counts[y:y + window[0], x:x + window[1]] += 1
            heatmap = (sums / counts).cpu().numpy()
            probability = float(original.item())
    finally:
        for module, training in modes:
            module.training = training
    return {"heatmap": heatmap, "original_probability": probability,
            "target_class": int(target_class), "window_size": window, "stride": step,
            "evaluations": len(locations), "baseline": float(baseline)}

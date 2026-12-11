"""Architecture-aware XAI, fixed anchor samples, and embedding extraction for all 6 backbones.

Supported architectures (``arch`` strings):

* ``vgg16_bn``      - Grad-CAM (last Conv2d) + first 3x3 kernels + stage activation maps
* ``resnet50``      - Grad-CAM (layer4) + conv1 7x7 kernels + layer1..4 activation maps
* ``mixer_b16``     - Patch Grad-CAM (last MixerBlock) + 16x16 stem filters + token-mixing MLP weights
* ``vit_b16`` / ``vit_tiny_smoke`` - Attention Rollout + Token Grad-CAM + per-head attention + MAD
* ``swin_base``     - Stage-4 Token Grad-CAM + window attention + 4x4 patch filters + stage maps
* ``dinov2_vitb14`` - Last-layer CLS attention + Rollout + Token Grad-CAM + per-head attention + MAD

All hooks are registered inside ``try/finally`` blocks and always removed; temporary
attention-implementation switches (HF ``_attn_implementation`` / timm ``fused_attn``)
are restored; model ``training`` mode is restored. Gradients are taken with
``torch.autograd.grad`` w.r.t. captured activations only, so parameter ``.grad``
buffers are never touched (works for frozen / linear-probe backbones as well).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, is_dataclass
import math
from pathlib import Path
import random
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from roadcls.config import POSITIVE_LABEL, atomic_write_json

ANCHOR_CATEGORIES: tuple[str, ...] = (
    "pothole_aihub",
    "pothole_rdd",
    "pothole_small",
    "pothole_large",
    "normal_manhole",
    "normal_filled",
    "normal_crack",
    "normal_plain_rdd",
)

CNN_ARCHS = ("vgg16_bn", "resnet50", "unet_resnet50", "deeplabv3_resnet50", "yolo11m_seg")
VIT_HF_ARCHS = ("vit_b16", "vit_tiny_smoke")
TIMM_VIT_ARCHS = ("dinov2_vitb14",)
SUPPORTED_ARCHS = (
    "vgg16_bn",
    "resnet50",
    "mixer_b16",
    "vit_b16",
    "vit_tiny_smoke",
    "swin_base",
    "dinov2_vitb14",
    "unet_resnet50",
    "deeplabv3_resnet50",
    "yolo11m_seg",
)

AREA_SMALL_MAX = 0.001
AREA_LARGE_MIN = 0.005


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "t")
    try:
        return bool(value)
    except Exception:
        return False


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _record_get(rec: Any, key: str, default: Any = None) -> Any:
    if isinstance(rec, Mapping):
        return rec.get(key, default)
    return getattr(rec, key, default)


def _record_to_dict(rec: Any) -> dict[str, Any]:
    if rec is None:
        return {}
    if is_dataclass(rec) and not isinstance(rec, type):
        return asdict(rec)
    if isinstance(rec, Mapping):
        return dict(rec)
    if hasattr(rec, "__dict__"):
        return {k: v for k, v in vars(rec).items() if not k.startswith("_")}
    return {"value": rec}


def _normalize01(arr: Any) -> np.ndarray:
    """Min-max normalize to float32 [0, 1]; constant/empty maps become zeros."""
    a = np.asarray(arr, dtype=np.float32)
    if a.size == 0:
        return a
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(a, dtype=np.float32)
    return ((a - lo) / (hi - lo)).astype(np.float32)


def _normalize_each(maps: np.ndarray) -> np.ndarray:
    """Normalize each leading-axis map independently to [0, 1]."""
    maps = np.asarray(maps, dtype=np.float32)
    if maps.ndim < 2:
        return _normalize01(maps)
    return np.stack([_normalize01(m) for m in maps], axis=0) if len(maps) else maps


def _square_side(n: int) -> int | None:
    side = int(round(math.sqrt(max(0, int(n)))))
    return side if side > 0 and side * side == int(n) else None


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def _resolve_device(model: nn.Module, device: Any) -> torch.device:
    if device is not None and str(device) != "auto":
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _unwrap_hf_vit(model: nn.Module) -> nn.Module | None:
    """Return the HF ``ViTForImageClassification`` (has ``.vit``) inside wrappers, or None."""
    if hasattr(model, "vit"):
        return model
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "vit"):
        return inner
    return None


def _backbone(model: nn.Module) -> nn.Module:
    bb = getattr(model, "backbone", None)
    return bb if isinstance(bb, nn.Module) else model


def _first_conv_with_rgb(module: nn.Module) -> nn.Conv2d | None:
    for sub in module.modules():
        if isinstance(sub, nn.Conv2d) and sub.in_channels == 3:
            return sub
    return None


def _last_conv(module: nn.Module) -> nn.Conv2d | None:
    last = None
    for sub in module.modules():
        if isinstance(sub, nn.Conv2d):
            last = sub
    return last


def _first_tensor(out: Any) -> torch.Tensor | None:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)):
        for item in out:
            if isinstance(item, torch.Tensor):
                return item
    if isinstance(out, Mapping):
        for item in out.values():
            if isinstance(item, torch.Tensor):
                return item
    for attr in ("last_hidden_state", "hidden_states"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    return None


class _HookManager:
    """Collects hook handles and temporary attribute changes; ``close()`` reverts everything."""

    def __init__(self) -> None:
        self.handles: list[Any] = []
        self._restore: list[tuple[Any, str, Any, bool]] = []

    def forward(self, module: nn.Module, fn: Callable[..., Any]) -> None:
        self.handles.append(module.register_forward_hook(fn))

    def forward_pre(self, module: nn.Module, fn: Callable[..., Any]) -> None:
        self.handles.append(module.register_forward_pre_hook(fn))

    def set_attr(self, obj: Any, name: str, value: Any) -> bool:
        try:
            had = hasattr(obj, name)
            old = getattr(obj, name, None)
            setattr(obj, name, value)
        except Exception:
            return False
        self._restore.append((obj, name, old, had))
        return True

    def close(self) -> None:
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.handles.clear()
        for obj, name, old, had in reversed(self._restore):
            try:
                if had:
                    setattr(obj, name, old)
                else:
                    delattr(obj, name)
            except Exception:
                pass
        self._restore.clear()


def _grads(score: torch.Tensor, tensors: Sequence[torch.Tensor | None]) -> list[torch.Tensor | None]:
    """Gradients of ``score`` w.r.t. tensors (None-safe, never touches parameter .grad)."""
    idx = [i for i, t in enumerate(tensors) if isinstance(t, torch.Tensor) and t.requires_grad]
    out: list[torch.Tensor | None] = [None] * len(tensors)
    if not idx:
        return out
    grads = torch.autograd.grad(
        score,
        [tensors[i] for i in idx],
        retain_graph=False,
        allow_unused=True,
    )
    for i, g in zip(idx, grads):
        out[i] = g
    return out


def _gradcam_spatial(act: torch.Tensor | None, grad: torch.Tensor | None) -> np.ndarray | None:
    """Grad-CAM for (1, C, h, w) activations."""
    if act is None or grad is None or act.ndim != 4:
        return None
    weights = grad.float().mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act.float()).sum(dim=1))[0]
    return _normalize01(_to_numpy(cam))


def _tokens_to_bnc(t: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int] | None]:
    """Convert (B,H,W,C) NHWC or (B,N,C) tokens to (B,N,C) with known grid if NHWC."""
    if t.ndim == 4:
        b, h, w, c = t.shape
        return t.reshape(b, h * w, c), (int(h), int(w))
    return t, None


def _gradcam_tokens(
    tokens: torch.Tensor | None,
    grad: torch.Tensor | None,
    *,
    num_prefix: int = 0,
    grid: tuple[int, int] | None = None,
) -> np.ndarray | None:
    """Token Grad-CAM: tokens (1, N[+prefix], C) or NHWC (1, H, W, C) -> (gh, gw)."""
    if tokens is None or grad is None:
        return None
    tok, nhwc_grid = _tokens_to_bnc(tokens.float())
    grd, _ = _tokens_to_bnc(grad.float())
    if tok.ndim != 3:
        return None
    if num_prefix:
        tok = tok[:, num_prefix:]
        grd = grd[:, num_prefix:]
    n = tok.shape[1]
    grid = grid or nhwc_grid
    if grid is None or grid[0] * grid[1] != n:
        side = _square_side(n)
        if side is None:
            return None
        grid = (side, side)
    weights = grd.mean(dim=1, keepdim=True)  # (1, 1, C)
    cam = F.relu((tok * weights).sum(dim=-1))[0]
    return _normalize01(_to_numpy(cam).reshape(grid))


def _token_norm_map(tokens: torch.Tensor, *, num_prefix: int = 0) -> np.ndarray | None:
    tok, grid = _tokens_to_bnc(tokens.detach().float())
    if tok.ndim != 3:
        return None
    if num_prefix:
        tok = tok[:, num_prefix:]
    n = tok.shape[1]
    if grid is None or grid[0] * grid[1] != n:
        side = _square_side(n)
        if side is None:
            return None
        grid = (side, side)
    return _normalize01(_to_numpy(tok[0].norm(dim=-1)).reshape(grid))


def _topk_channel_maps(act: torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return (top-K normalized channel maps (K,h,w), mean map (h,w), channel indices) for (1,C,h,w)."""
    a = act.detach().float()[0]
    scores = a.mean(dim=(1, 2))
    k = max(1, min(int(k), a.shape[0]))
    idx = torch.topk(scores, k).indices
    maps = _normalize_each(_to_numpy(a[idx]))
    mean_map = _normalize01(_to_numpy(a.mean(dim=0)))
    return maps, mean_map, [int(i) for i in idx.tolist()]


def _input_gradient_saliency(model: nn.Module, x: torch.Tensor, target_class: int) -> np.ndarray:
    xin = x.detach().clone().requires_grad_(True)
    logits = model(xin)
    (g,) = torch.autograd.grad(logits[0, target_class], [xin])
    return _normalize01(_to_numpy(g[0].abs().amax(dim=0)))


# ---------------------------------------------------------------------------
# Attention utilities
# ---------------------------------------------------------------------------


def attention_rollout(attentions: Sequence[np.ndarray | torch.Tensor], *, num_prefix: int = 1) -> np.ndarray | None:
    """Abnar & Zuidema (2020) rollout. attentions: per layer (heads, T, T). Returns CLS->patch (N,)."""
    mats = []
    for att in attentions:
        if att is None:
            continue
        a = att.detach().float().cpu().numpy() if isinstance(att, torch.Tensor) else np.asarray(att, dtype=np.float32)
        if a.ndim == 4:
            a = a[0]
        if a.ndim != 3:
            continue
        mats.append(a.mean(axis=0))
    if not mats:
        return None
    t = mats[0].shape[-1]
    result = np.eye(t, dtype=np.float64)
    for a in mats:
        if a.shape != (t, t):
            return None
        a = a + np.eye(t)
        a = a / np.clip(a.sum(axis=-1, keepdims=True), 1e-12, None)
        result = a @ result
    return result[0, num_prefix:].astype(np.float32)


def mean_attention_distance(
    attentions: Sequence[np.ndarray | torch.Tensor],
    *,
    grid: tuple[int, int],
    patch_size: int,
    num_prefix: int = 1,
) -> tuple[list[float], list[list[float]]]:
    """Layer-wise mean attention distance in pixels (Dosovitskiy et al., 2021 style).

    Patch-to-patch attention rows are renormalized to sum to 1 before weighting by the
    Euclidean pixel distance between query and key patch centers.
    Returns (per-layer mean over heads, per-layer per-head list).
    """
    gh, gw = grid
    yy, xx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    coords = np.stack([yy.ravel(), xx.ravel()], axis=-1).astype(np.float64) * float(patch_size)
    dist = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))
    n = gh * gw
    per_layer: list[float] = []
    per_head: list[list[float]] = []
    for att in attentions:
        if att is None:
            continue
        a = att.detach().float().cpu().numpy() if isinstance(att, torch.Tensor) else np.asarray(att, dtype=np.float64)
        if a.ndim == 4:
            a = a[0]
        if a.ndim != 3 or a.shape[-1] < n + num_prefix:
            continue
        pp = a[:, num_prefix : num_prefix + n, num_prefix : num_prefix + n].astype(np.float64)
        pp = pp / np.clip(pp.sum(-1, keepdims=True), 1e-12, None)
        heads = (pp * dist[None]).sum(-1).mean(-1)
        per_head.append([float(v) for v in heads])
        per_layer.append(float(heads.mean()))
    return per_layer, per_head


def _cls_head_maps(att: np.ndarray | torch.Tensor, *, num_prefix: int, grid: tuple[int, int]) -> np.ndarray:
    a = att.detach().float().cpu().numpy() if isinstance(att, torch.Tensor) else np.asarray(att, dtype=np.float32)
    if a.ndim == 4:
        a = a[0]
    n = grid[0] * grid[1]
    cls_to_patch = a[:, 0, num_prefix : num_prefix + n]
    return _normalize_each(cls_to_patch.reshape(a.shape[0], grid[0], grid[1]))


def _manual_attention_from_qkv(attn_module: nn.Module, qkv_out: torch.Tensor) -> torch.Tensor | None:
    """Recompute timm Attention probabilities from captured qkv projection output."""
    try:
        b, t, three_c = qkv_out.shape
        heads = int(getattr(attn_module, "num_heads"))
        head_dim = three_c // (3 * heads)
        qkv = qkv_out.detach().float().reshape(b, t, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k = qkv[0], qkv[1]
        q_norm = getattr(attn_module, "q_norm", None)
        k_norm = getattr(attn_module, "k_norm", None)
        if callable(q_norm):
            q = q_norm(q)
        if callable(k_norm):
            k = k_norm(k)
        scale = float(getattr(attn_module, "scale", head_dim ** -0.5))
        return ((q * scale) @ k.transpose(-2, -1)).softmax(dim=-1)
    except Exception:
        return None


def _capture_timm_attention(hooks: _HookManager, attn_modules: Sequence[nn.Module]) -> list[dict[str, Any]]:
    """Force non-fused attention and register hooks to capture attention probabilities.

    Primary path: temporarily set ``fused_attn=False`` and hook ``attn_drop`` (receives softmax probs).
    Fallback path: hook the ``qkv`` projection and recompute softmax(q k^T * scale).
    """
    store: list[dict[str, Any]] = [dict() for _ in attn_modules]
    for i, attn in enumerate(attn_modules):
        if hasattr(attn, "fused_attn"):
            hooks.set_attr(attn, "fused_attn", False)
        drop = getattr(attn, "attn_drop", None)
        if isinstance(drop, nn.Module):
            def _drop_hook(_m, _inp, out, _i=i):
                if isinstance(out, torch.Tensor) and out.ndim == 4:
                    store[_i]["attn"] = out.detach()
            hooks.forward(drop, _drop_hook)
        qkv = getattr(attn, "qkv", None)
        if isinstance(qkv, nn.Module):
            def _qkv_hook(_m, _inp, out, _i=i):
                if isinstance(out, torch.Tensor) and out.ndim == 3:
                    store[_i]["qkv"] = out.detach()
            hooks.forward(qkv, _qkv_hook)
    return store


def _resolve_captured_attention(store: list[dict[str, Any]], attn_modules: Sequence[nn.Module]) -> list[torch.Tensor | None]:
    out: list[torch.Tensor | None] = []
    for entry, mod in zip(store, attn_modules):
        att = entry.get("attn")
        if att is None and entry.get("qkv") is not None:
            att = _manual_attention_from_qkv(mod, entry["qkv"])
        out.append(att)
    return out


# ---------------------------------------------------------------------------
# Anchor samples
# ---------------------------------------------------------------------------


def _anchor_rng(seed: int, category: str) -> random.Random:
    return random.Random(f"roadcls-anchor:{int(seed)}:{category}")


def _pick_median_area(cands: list[Any], rng: random.Random) -> Any:
    with_area = [(r, _as_float(_record_get(r, "max_pothole_area_ratio"))) for r in cands]
    with_area = [(r, a) for r, a in with_area if a is not None and a > 0]
    if not with_area:
        return rng.choice(cands)
    with_area.sort(key=lambda ra: (ra[1], str(_record_get(ra[0], "path"))))
    lo = int(len(with_area) * 0.4)
    hi = max(lo + 1, int(math.ceil(len(with_area) * 0.6)))
    band = [r for r, _ in with_area[lo:hi]] or [r for r, _ in with_area]
    return rng.choice(band)


def select_anchor_samples(
    manifest_path: Path,
    data_dir: Path,
    *,
    split: str = "test",
    output_path: Path | None = None,
    seed: int = 123,
) -> dict[str, Any]:
    """Deterministically select representative fixed sample paths shared by all models' XAI figures."""
    from roadcls.data import load_manifest

    records = [r for r in load_manifest(Path(manifest_path)) if str(_record_get(r, "split")) == split]
    records.sort(key=lambda r: str(_record_get(r, "path")))
    data_root = Path(data_dir)
    exists_cache: dict[str, bool] = {}

    def _exists(rec: Any) -> bool:
        rel = str(_record_get(rec, "path"))
        if rel not in exists_cache:
            try:
                exists_cache[rel] = (data_root / rel).is_file()
            except OSError:
                exists_cache[rel] = False
        return exists_cache[rel]

    data_available = data_root.is_dir() and any(_exists(r) for r in records[: min(len(records), 64)])

    def label(r: Any) -> int:
        try:
            return int(_record_get(r, "label"))
        except (TypeError, ValueError):
            return -1

    def source(r: Any) -> str:
        return str(_record_get(r, "source") or "").lower()

    def area(r: Any) -> float | None:
        return _as_float(_record_get(r, "max_pothole_area_ratio"))

    pos = [r for r in records if label(r) == 1]
    neg = [r for r in records if label(r) == 0]

    def is_plain(r: Any) -> bool:
        return not any(_truthy(_record_get(r, k)) for k in ("has_crack", "has_manhole", "has_filled"))

    rules: dict[str, tuple[list[Callable[[Any], bool]], str]] = {
        "pothole_aihub": ([lambda r: source(r) == "aihub" and _as_float(_record_get(r, "pothole_count")) in (None, 1.0)], "median"),
        "pothole_rdd": ([lambda r: source(r) == "rdd2022"], "median"),
        "pothole_small": ([lambda r: (area(r) is not None and 0 < area(r) < AREA_SMALL_MAX)], "median"),
        "pothole_large": ([lambda r: (area(r) is not None and area(r) >= AREA_LARGE_MIN)], "median"),
        "normal_manhole": (
            [
                lambda r: source(r) == "aihub" and _truthy(_record_get(r, "has_manhole")) and not _truthy(_record_get(r, "has_filled")),
                lambda r: _truthy(_record_get(r, "has_manhole")),
            ],
            "random",
        ),
        "normal_filled": (
            [
                lambda r: source(r) == "aihub" and _truthy(_record_get(r, "has_filled")) and not _truthy(_record_get(r, "has_manhole")),
                lambda r: _truthy(_record_get(r, "has_filled")),
            ],
            "random",
        ),
        "normal_crack": (
            [
                lambda r: _truthy(_record_get(r, "has_crack")) and not _truthy(_record_get(r, "has_manhole")) and not _truthy(_record_get(r, "has_filled")),
                lambda r: _truthy(_record_get(r, "has_crack")),
            ],
            "random",
        ),
        "normal_plain_rdd": ([lambda r: source(r) == "rdd2022" and is_plain(r), lambda r: is_plain(r)], "random"),
    }

    used: set[str] = set()
    anchors: dict[str, str] = {}
    fallbacks: dict[str, str] = {}
    for cat in ANCHOR_CATEGORIES:
        base_pool = pos if cat.startswith("pothole") else neg
        filters, mode = rules[cat]
        rng = _anchor_rng(seed, cat)
        chosen = None
        tiers: list[tuple[str, list[Any]]] = []
        for tier_idx, fn in enumerate(filters):
            tiers.append((f"rule{tier_idx}", [r for r in base_pool if fn(r)]))
        tiers.append(("any_same_class", list(base_pool)))
        tiers.append(("any_record", list(records)))
        for tier_name, pool in tiers:
            pool = [r for r in pool if str(_record_get(r, "path")) not in used]
            if data_available:
                existing = [r for r in pool if _exists(r)]
                pool = existing or pool
            if not pool:
                continue
            chosen = _pick_median_area(pool, rng) if mode == "median" else rng.choice(pool)
            if tier_name != "rule0":
                fallbacks[cat] = tier_name
            break
        if chosen is None:
            continue
        rel = str(_record_get(chosen, "path"))
        anchors[cat] = rel
        used.add(rel)

    result: dict[str, Any] = {
        "split": split,
        "seed": int(seed),
        "anchors": anchors,
        "ordered_paths": [anchors[c] for c in ANCHOR_CATEGORIES if c in anchors],
    }
    if fallbacks:
        result["fallbacks"] = fallbacks
    if output_path is not None:
        atomic_write_json(Path(output_path), result)
    return result


def load_anchor_samples(path: Path) -> dict[str, Any]:
    """Load a viz_anchors.json file produced by ``select_anchor_samples``."""
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("anchors"), dict):
        raise ValueError(f"Invalid anchor file (missing 'anchors' mapping): {path}")
    anchors = {str(k): str(v) for k, v in data["anchors"].items()}
    data["anchors"] = anchors
    if not isinstance(data.get("ordered_paths"), list):
        data["ordered_paths"] = [anchors[c] for c in ANCHOR_CATEGORIES if c in anchors]
    return data


# ---------------------------------------------------------------------------
# Heatmap overlay & filters
# ---------------------------------------------------------------------------


def _resize_bilinear(arr: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    h, w = size_hw
    img = Image.fromarray(np.ascontiguousarray(arr, dtype=np.float32))  # 2D float32 -> mode "F"
    resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
    return np.asarray(img.resize((int(w), int(h)), resample=resample), dtype=np.float32)


def _apply_cmap(values01: np.ndarray, cmap: str) -> np.ndarray:
    try:
        import matplotlib

        try:
            cm = matplotlib.colormaps[cmap]
        except (AttributeError, KeyError):
            from matplotlib import cm as _cm

            cm = _cm.get_cmap(cmap)
        return np.asarray(cm(values01)[..., :3], dtype=np.float32)
    except Exception:
        v = np.clip(values01, 0.0, 1.0)
        r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
        return np.stack([r, g, b], axis=-1).astype(np.float32)


def _rgb01(image: Any) -> np.ndarray:
    try:
        from PIL import Image

        if isinstance(image, Image.Image):
            return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    except Exception:
        pass
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
        if arr.size and float(arr.max()) > 1.0:
            arr = arr / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.clip(arr, 0.0, 1.0)


def overlay_heatmap(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    *,
    alpha: float = 0.45,
    cmap: str = "jet",
) -> np.ndarray:
    """Bilinearly resize a 2D [0,1] heatmap to the image and alpha-blend a colormap; returns float32 HxWx3."""
    rgb = _rgb01(rgb_image)
    h, w = rgb.shape[:2]
    hm = np.asarray(heatmap, dtype=np.float32)
    if hm.ndim == 3:
        hm = hm.mean(axis=0) if hm.shape[0] < hm.shape[-1] else hm.mean(axis=-1)
    hm = np.nan_to_num(hm, nan=0.0, posinf=0.0, neginf=0.0)
    if hm.size and (float(hm.min()) < 0.0 or float(hm.max()) > 1.0):
        hm = _normalize01(hm)
    if hm.shape != (h, w):
        hm = _resize_bilinear(hm, (h, w))
    hm = np.clip(hm, 0.0, 1.0)
    colored = _apply_cmap(hm, cmap)
    a = float(np.clip(alpha, 0.0, 1.0))
    return np.clip((1.0 - a) * rgb + a * colored, 0.0, 1.0).astype(np.float32)


def _initial_rgb_module(model: nn.Module, arch: str) -> nn.Module | None:
    arch = str(arch)
    try:
        if arch in VIT_HF_ARCHS or _unwrap_hf_vit(model) is not None:
            hf = _unwrap_hf_vit(model)
            if hf is not None:
                return hf.vit.embeddings.patch_embeddings.projection
        bb = _backbone(model)
        if arch == "vgg16_bn":
            return _first_conv_with_rgb(bb)
        if arch in ("resnet50", "unet_resnet50"):
            return getattr(bb, "conv1", None) or _first_conv_with_rgb(bb)
        if arch == "deeplabv3_resnet50":
            enc = getattr(bb, "encoder", None)
            return getattr(enc, "conv1", None) or _first_conv_with_rgb(bb)
        if arch == "yolo11m_seg":
            return _first_conv_with_rgb(bb)
        if arch == "mixer_b16":
            stem = getattr(bb, "stem", None)
            return getattr(stem, "proj", None) or _first_conv_with_rgb(bb)
        if arch in ("swin_base", "dinov2_vitb14"):
            pe = getattr(bb, "patch_embed", None)
            return getattr(pe, "proj", None) or _first_conv_with_rgb(bb)
        return _first_conv_with_rgb(bb)
    except AttributeError:
        return _first_conv_with_rgb(model)


def extract_initial_filters(model: nn.Module, arch: str, *, max_filters: int = 16) -> np.ndarray | None:
    """First RGB conv / patch-embedding kernels (K, 3, kh, kw), each min-max normalized to [0, 1].

    The K filters with the largest L2 norm are returned (deterministic, most informative).
    """
    module = _initial_rgb_module(model, arch)
    weight = getattr(module, "weight", None) if module is not None else None
    if not isinstance(weight, torch.Tensor) or weight.ndim != 4 or weight.shape[1] != 3:
        return None
    w = weight.detach().float().cpu()
    k = max(1, min(int(max_filters), w.shape[0]))
    order = torch.argsort(w.flatten(1).norm(dim=1), descending=True)[:k]
    w = w[order].numpy()
    out = np.empty_like(w, dtype=np.float32)
    for i, f in enumerate(w):
        out[i] = _normalize01(f)
    return out


# ---------------------------------------------------------------------------
# Per-architecture explainers
# ---------------------------------------------------------------------------


def _base_result(arch: str, target_class: int) -> dict[str, Any]:
    return {
        "arch": arch,
        "target_class": int(target_class),
        "logits": [],
        "prob_pothole": float("nan"),
        "saliency": None,
        "saliency_method": "",
        "extra_maps": {},
        "initial_filters": None,
        "internal_maps": {},
    }


def _fill_logits(result: dict[str, Any], logits: torch.Tensor) -> None:
    lg = logits.detach().float()[0]
    result["logits"] = [float(v) for v in lg.cpu().tolist()]
    probs = torch.softmax(lg, dim=-1)
    idx = POSITIVE_LABEL if probs.numel() > POSITIVE_LABEL else int(probs.numel() - 1)
    result["prob_pothole"] = float(probs[idx].item())


def _explain_cnn(model: nn.Module, x: torch.Tensor, arch: str, target: int, top_k: int, result: dict[str, Any]) -> None:
    bb = _backbone(model)
    hooks = _HookManager()
    acts: dict[str, torch.Tensor] = {}
    stage_modules: list[tuple[str, nn.Module]] = []
    if arch == "resnet50":
        target_mod = getattr(bb, "layer4", None)
        for name in ("layer1", "layer2", "layer3", "layer4"):
            mod = getattr(bb, name, None)
            if isinstance(mod, nn.Module):
                stage_modules.append((name, mod))
        method = "Grad-CAM (layer4)"
    elif arch == "unet_resnet50":
        target_mod = getattr(bb, "dec1", None)
        for name in ("layer1", "layer4", "dec3", "dec2", "dec1"):
            mod = getattr(bb, name, None)
            if isinstance(mod, nn.Module):
                stage_modules.append((name, mod))
        method = "Grad-CAM (U-Net decoder)"
    elif arch == "deeplabv3_resnet50":
        target_mod = getattr(bb, "decoder", None)
        enc = getattr(bb, "encoder", None)
        if isinstance(enc, nn.Module):
            for name in ("layer1", "layer2", "layer3", "layer4"):
                mod = getattr(enc, name, None)
                if isinstance(mod, nn.Module):
                    stage_modules.append((name, mod))
        if isinstance(target_mod, nn.Module):
            stage_modules.append(("aspp_decoder", target_mod))
        method = "Grad-CAM (DeepLabV3 ASPP)"
    elif arch == "yolo11m_seg":
        taps = list(getattr(bb, "neck_taps", []) or [])
        if taps:
            target_mod = taps[1] if len(taps) >= 2 else taps[0]
            for idx, tap in enumerate(taps):
                stage_modules.append((f"P{idx + 3}", tap))
            method = f"Grad-CAM (YOLO11 Neck P{4 if len(taps) >= 2 else 3})"
        else:
            target_mod = _last_conv(bb)
            method = "Grad-CAM (YOLO11)"
    else:
        target_mod = _last_conv(bb)
        pools = [m for m in bb.modules() if isinstance(m, nn.MaxPool2d)]
        stage_modules = [(f"stage{i + 1}", m) for i, m in enumerate(pools[:5])]
        method = "Grad-CAM"
    if target_mod is None:
        target_mod = _last_conv(bb)
        method = "Grad-CAM"
    try:
        if target_mod is not None:
            def _t_hook(_m, _i, out):
                t = _first_tensor(out)
                if t is not None:
                    acts["__target__"] = t
            hooks.forward(target_mod, _t_hook)
        for name, mod in stage_modules:
            def _s_hook(_m, _i, out, _n=name):
                t = _first_tensor(out)
                if t is not None and t.ndim == 4:
                    acts[_n] = t.detach().clone()
            hooks.forward(mod, _s_hook)
        logits = model(x)
        _fill_logits(result, logits)
        target_act = acts.get("__target__")
        (g,) = _grads(logits[0, target], [target_act])
        cam = _gradcam_spatial(target_act, g)
    finally:
        hooks.close()
    if cam is None:
        cam = _input_gradient_saliency(model, x, target)
        method = "Input-gradient saliency (fallback)"
    result["saliency"] = cam
    result["saliency_method"] = method
    stage_maps: dict[str, np.ndarray] = {}
    stage_means: dict[str, np.ndarray] = {}
    stage_channels: dict[str, list[int]] = {}
    for name, _mod in stage_modules:
        if name in acts:
            maps, mean_map, chans = _topk_channel_maps(acts[name], top_k)
            stage_maps[name] = maps
            stage_means[name] = mean_map
            stage_channels[name] = chans
    result["internal_maps"]["stage_activations"] = stage_maps
    result["internal_maps"]["stage_mean_activations"] = stage_means
    result["internal_maps"]["stage_channels"] = stage_channels


def _explain_mixer(model: nn.Module, x: torch.Tensor, target: int, top_k: int, result: dict[str, Any]) -> None:
    bb = _backbone(model)
    blocks = list(getattr(bb, "blocks", []) or [])
    if not blocks:
        _explain_generic(model, x, target, result)
        return
    selected_weights = sorted({0, len(blocks) // 2, len(blocks) - 1})
    sel = list(range(len(blocks))) if result.get('_include_layers') else selected_weights
    hooks = _HookManager()
    acts: dict[int, torch.Tensor] = {}
    try:
        for i in sel:
            def _hook(_m, _i, out, _idx=i):
                t = _first_tensor(out)
                if t is not None:
                    acts[_idx] = t
            hooks.forward(blocks[i], _hook)
        logits = model(x)
        _fill_logits(result, logits)
        last = acts.get(len(blocks) - 1)
        (g,) = _grads(logits[0, target], [last])
        cam = _gradcam_tokens(last, g)
    finally:
        hooks.close()
    if cam is None:
        cam = _input_gradient_saliency(model, x, target)
        result["saliency_method"] = "Input-gradient saliency (fallback)"
    else:
        result["saliency_method"] = "Patch Grad-CAM"
    result["saliency"] = cam

    block_maps: dict[str, np.ndarray] = {}
    for i in sel:
        if i in acts:
            m = _token_norm_map(acts[i])
            if m is not None:
                block_maps[f"block{i}"] = m
    result["internal_maps"]["block_activations"] = block_maps

    mixing: dict[str, np.ndarray] = {}
    for i in selected_weights:
        fc1 = getattr(getattr(blocks[i], "mlp_tokens", None), "fc1", None)
        w = getattr(fc1, "weight", None)
        if not isinstance(w, torch.Tensor) or w.ndim != 2:
            continue
        side = _square_side(w.shape[1])
        if side is None:
            continue
        wf = w.detach().float().cpu()
        k = max(1, min(int(top_k), wf.shape[0]))
        order = torch.argsort(wf.norm(dim=1), descending=True)[:k]
        pats = wf[order].numpy().reshape(k, side, side)
        scale = np.abs(pats).reshape(k, -1).max(axis=1).reshape(k, 1, 1)
        mixing[f"block{i}"] = (pats / np.clip(scale, 1e-12, None)).astype(np.float32)
    result["internal_maps"]["token_mixing_weights"] = mixing


def _explain_hf_vit(model: nn.Module, x: torch.Tensor, target: int, result: dict[str, Any]) -> None:
    hf = _unwrap_hf_vit(model)
    if hf is None:
        _explain_generic(model, x, target, result)
        return
    cfg = getattr(hf, "config", None)
    patch = int(getattr(cfg, "patch_size", 16) or 16)
    hooks = _HookManager()
    attentions: list[torch.Tensor] | None = None
    # transformers 5.x dynamically attaches output_capturing_hook on first output_attentions/hidden_states call.
    prior_fwd_hooks = {id(mod): set(mod._forward_hooks.keys()) for mod in hf.modules()}
    prior_capture_flags = {
        id(mod): ("_output_capturing_hooks_installed" in mod.__dict__, getattr(mod, "_output_capturing_hooks_installed", None))
        for mod in hf.modules()
    }
    try:
        if cfg is not None:
            hooks.set_attr(cfg, "_attn_implementation", "eager")
        kwargs: dict[str, Any] = {"output_attentions": True, "output_hidden_states": True}
        cfg_size = getattr(cfg, "image_size", 224)
        cfg_hw = tuple(cfg_size) if isinstance(cfg_size, (list, tuple)) else (int(cfg_size), int(cfg_size))
        if tuple(x.shape[-2:]) != tuple(int(v) for v in cfg_hw):
            kwargs["interpolate_pos_encoding"] = True
        try:
            outputs = hf(pixel_values=x, **kwargs)
        except TypeError:
            kwargs.pop("interpolate_pos_encoding", None)
            outputs = hf(pixel_values=x, **kwargs)
        logits = outputs.logits
        _fill_logits(result, logits)
        raw_atts = getattr(outputs, "attentions", None)
        if raw_atts:
            attentions = [a.detach() for a in raw_atts if isinstance(a, torch.Tensor)]
        hidden = getattr(outputs, "hidden_states", None)
        # Input to the last encoder block: patch tokens there still influence the CLS token.
        token_src = hidden[-2] if hidden is not None and len(hidden) >= 2 else None
        (g,) = _grads(logits[0, target], [token_src])
        tok_cam = _gradcam_tokens(token_src, g, num_prefix=1)
    finally:
        hooks.close()
        for mod in hf.modules():
            prev_keys = prior_fwd_hooks.get(id(mod))
            if prev_keys is not None:
                for hk in list(mod._forward_hooks.keys()):
                    if hk not in prev_keys:
                        mod._forward_hooks.pop(hk, None)
            flag_info = prior_capture_flags.get(id(mod))
            if flag_info is not None:
                had_flag, prev_val = flag_info
                if had_flag:
                    setattr(mod, "_output_capturing_hooks_installed", prev_val)
                elif "_output_capturing_hooks_installed" in mod.__dict__:
                    delattr(mod, "_output_capturing_hooks_installed")

    n_tokens = None
    if attentions:
        n_tokens = attentions[-1].shape[-1] - 1
    elif token_src is not None:
        n_tokens = token_src.shape[1] - 1
    side = _square_side(n_tokens or 0)
    grid = (side, side) if side else None

    if result.get('_include_layers'):
        result['internal_maps']['layer_activations'] = {}
        for i, tokens in enumerate(hidden[1:] if hidden is not None else []):
            layer_map = _token_norm_map(tokens, num_prefix=1)
            if layer_map is not None:
                result['internal_maps']['layer_activations'][f'Block {i + 1}'] = layer_map
        if attentions and grid:
            result['internal_maps']['layer_attentions'] = {
                f'Block {i + 1}': _normalize01(_cls_head_maps(att, num_prefix=1, grid=grid).mean(axis=0))
                for i, att in enumerate(attentions)
            }

    if tok_cam is not None:
        result["extra_maps"]["token_gradcam"] = tok_cam
    if attentions and grid is not None:
        roll = attention_rollout(attentions, num_prefix=1)
        if roll is not None:
            rmap = _normalize01(roll.reshape(grid))
            result["saliency"] = rmap
            result["saliency_method"] = "Attention Rollout"
            result["extra_maps"]["attention_rollout"] = rmap
        result["internal_maps"]["head_attentions"] = _cls_head_maps(attentions[-1], num_prefix=1, grid=grid)
        mad, mad_heads = mean_attention_distance(attentions, grid=grid, patch_size=patch, num_prefix=1)
        result["internal_maps"]["mean_attention_distance"] = mad
        result["internal_maps"]["mean_attention_distance_per_head"] = mad_heads
        result["internal_maps"]["patch_size"] = patch
    if result["saliency"] is None:
        if tok_cam is not None:
            result["saliency"] = tok_cam
            result["saliency_method"] = "Token Grad-CAM (attention weights unavailable)"
        else:
            result["saliency"] = _input_gradient_saliency(model, x, target)
            result["saliency_method"] = "Input-gradient saliency (fallback)"


def _explain_dinov2(model: nn.Module, x: torch.Tensor, target: int, result: dict[str, Any]) -> None:
    bb = _backbone(model)
    blocks = list(getattr(bb, "blocks", []) or [])
    attn_mods = [getattr(b, "attn", None) for b in blocks]
    if not blocks or any(a is None for a in attn_mods):
        _explain_generic(model, x, target, result)
        return
    num_prefix = int(getattr(bb, "num_prefix_tokens", 1) or 1)
    pe = getattr(bb, "patch_embed", None)
    ps = getattr(pe, "patch_size", 14)
    patch = int(ps[0] if isinstance(ps, (tuple, list)) else ps)
    hooks = _HookManager()
    captured: dict[str, torch.Tensor] = {}
    try:
        store = _capture_timm_attention(hooks, attn_mods)
        if result.get('_include_layers'):
            layer_maps = result['internal_maps'].setdefault('layer_activations', {})
            for i, block in enumerate(blocks):
                def _layer_hook(_m, _i, out, index=i):
                    tokens = _first_tensor(out)
                    if tokens is not None:
                        layer_map = _token_norm_map(tokens, num_prefix=num_prefix)
                        if layer_map is not None:
                            layer_maps[f'Block {index + 1}'] = layer_map
                hooks.forward(block, _layer_hook)

        def _pre(_m, args, _kw=None):
            if args and isinstance(args[0], torch.Tensor):
                captured["last_in"] = args[0]
        hooks.forward_pre(blocks[-1], _pre)
        logits = model(x)
        _fill_logits(result, logits)
        tok_in = captured.get("last_in")
        (g,) = _grads(logits[0, target], [tok_in])
        tok_cam = _gradcam_tokens(tok_in, g, num_prefix=num_prefix)
        attentions = _resolve_captured_attention(store, attn_mods)
    finally:
        hooks.close()

    valid = [a for a in attentions if a is not None]
    if tok_cam is not None:
        result["extra_maps"]["token_gradcam"] = tok_cam
    grid = None
    if valid:
        t = valid[-1].shape[-1]
        n = t - num_prefix
        gs = getattr(pe, "grid_size", None)
        if isinstance(gs, (tuple, list)) and len(gs) == 2 and int(gs[0]) * int(gs[1]) == n:
            grid = (int(gs[0]), int(gs[1]))
        else:
            side = _square_side(n)
            grid = (side, side) if side else None
    if valid and grid is not None:
        if result.get('_include_layers'):
            result['internal_maps']['layer_attentions'] = {
                f'Block {i + 1}': _normalize01(_cls_head_maps(att, num_prefix=num_prefix, grid=grid).mean(axis=0))
                for i, att in enumerate(attentions) if att is not None
            }
        heads = _cls_head_maps(valid[-1], num_prefix=num_prefix, grid=grid)
        cls_map = _normalize01(heads.mean(axis=0))
        result["saliency"] = cls_map
        result["saliency_method"] = "Last-layer CLS Attention"
        if len(valid) == len(attentions):
            roll = attention_rollout(valid, num_prefix=num_prefix)
            if roll is not None:
                result["extra_maps"]["attention_rollout"] = _normalize01(roll[: grid[0] * grid[1]].reshape(grid))
        result["internal_maps"]["head_attentions"] = heads
        mad, mad_heads = mean_attention_distance(valid, grid=grid, patch_size=patch, num_prefix=num_prefix)
        result["internal_maps"]["mean_attention_distance"] = mad
        result["internal_maps"]["mean_attention_distance_per_head"] = mad_heads
        result["internal_maps"]["patch_size"] = patch
        result["internal_maps"]["num_prefix_tokens"] = num_prefix
    if result["saliency"] is None:
        if tok_cam is not None:
            result["saliency"] = tok_cam
            result["saliency_method"] = "Token Grad-CAM (attention weights unavailable)"
        else:
            result["saliency"] = _input_gradient_saliency(model, x, target)
            result["saliency_method"] = "Input-gradient saliency (fallback)"


def _shift_is_zero(block: nn.Module) -> bool:
    shift = getattr(block, "shift_size", 0)
    if isinstance(shift, (tuple, list)):
        return all(int(s) == 0 for s in shift)
    try:
        return int(shift) == 0
    except (TypeError, ValueError):
        return True


def _window_received_map(att: torch.Tensor) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Aggregate (nW, heads, N, N) window attention into received-attention grids.

    Returns (mean map (H, W), per-head maps (heads, H, W)) assuming a square window layout.
    """
    a = att.detach().float()
    if a.ndim != 4:
        return None, None
    n_w, heads, n, _ = a.shape
    ws = _square_side(n)
    nw_side = _square_side(n_w)
    if ws is None or nw_side is None:
        return None, None
    received = a.mean(dim=2)  # (nW, heads, N): attention each key token receives
    per_head = received.permute(1, 0, 2).reshape(heads, nw_side, nw_side, ws, ws)
    per_head = per_head.permute(0, 1, 3, 2, 4).reshape(heads, nw_side * ws, nw_side * ws)
    head_maps = _normalize_each(_to_numpy(per_head))
    mean_map = _normalize01(_to_numpy(per_head.mean(dim=0)))
    return mean_map, head_maps


def _explain_swin(model: nn.Module, x: torch.Tensor, target: int, result: dict[str, Any]) -> None:
    bb = _backbone(model)
    stages = list(getattr(bb, "layers", []) or [])
    if not stages:
        _explain_generic(model, x, target, result)
        return
    norm = getattr(bb, "norm", None)
    hooks = _HookManager()
    acts: dict[str, torch.Tensor] = {}
    stage_attn_blocks: list[tuple[str, nn.Module, nn.Module]] = []
    for si, stage in enumerate(stages):
        blocks = list(getattr(stage, "blocks", []) or [])
        cand = [b for b in blocks if _shift_is_zero(b)] or blocks
        if cand and getattr(cand[-1], "attn", None) is not None:
            stage_attn_blocks.append((f"stage{si + 1}", cand[-1], cand[-1].attn))
    try:
        for si, stage in enumerate(stages):
            def _s_hook(_m, _i, out, _n=f"stage{si + 1}"):
                t = _first_tensor(out)
                if t is not None:
                    acts[_n] = t
            hooks.forward(stage, _s_hook)
        if isinstance(norm, nn.Module) and not isinstance(norm, nn.Identity):
            def _n_hook(_m, _i, out):
                t = _first_tensor(out)
                if t is not None:
                    acts["__norm__"] = t
            hooks.forward(norm, _n_hook)
        store = _capture_timm_attention(hooks, [entry[2] for entry in stage_attn_blocks])
        logits = model(x)
        _fill_logits(result, logits)
        target_tokens = acts.get("__norm__")
        if target_tokens is None:
            target_tokens = acts.get(f"stage{len(stages)}")
        (g,) = _grads(logits[0, target], [target_tokens])
        cam = _gradcam_tokens(target_tokens, g)
        attentions = _resolve_captured_attention(store, [entry[2] for entry in stage_attn_blocks])
    finally:
        hooks.close()

    if cam is not None:
        result["saliency"] = cam
        result["saliency_method"] = "Stage-4 Grad-CAM"
    else:
        result["saliency"] = _input_gradient_saliency(model, x, target)
        result["saliency_method"] = "Input-gradient saliency (fallback)"

    stage_maps: dict[str, np.ndarray] = {}
    for si in range(len(stages)):
        name = f"stage{si + 1}"
        t = acts.get(name)
        if t is None:
            continue
        if t.ndim == 4 and t.shape[1] > t.shape[-1] and t.shape[2] == t.shape[3]:
            # NCHW (unusual for timm swin) -> treat channel norm on dim 1.
            m = _normalize01(_to_numpy(t.detach().float()[0].norm(dim=0)))
        else:
            m = _token_norm_map(t)
        if m is not None:
            stage_maps[name] = m
    result["internal_maps"]["stage_activations"] = stage_maps

    window_maps: dict[str, np.ndarray] = {}
    window_heads: dict[str, np.ndarray] = {}
    for (name, _blk, _attn), att in zip(stage_attn_blocks, attentions):
        if att is None:
            continue
        mean_map, head_maps = _window_received_map(att)
        if mean_map is not None:
            window_maps[name] = mean_map
            window_heads[name] = head_maps
    if window_maps:
        last_name = sorted(window_maps)[-1]
        result["extra_maps"]["window_attention"] = window_maps[last_name]
        result["internal_maps"]["window_attention_weights"] = {
            "stage_maps": window_maps,
            "last_stage": last_name,
            "last_stage_heads": window_heads[last_name],
        }


def _explain_generic(model: nn.Module, x: torch.Tensor, target: int, result: dict[str, Any]) -> None:
    conv = _last_conv(_backbone(model))
    if conv is not None:
        hooks = _HookManager()
        acts: dict[str, torch.Tensor] = {}
        try:
            def _hook(_m, _i, out):
                t = _first_tensor(out)
                if t is not None:
                    acts["t"] = t
            hooks.forward(conv, _hook)
            logits = model(x)
            _fill_logits(result, logits)
            (g,) = _grads(logits[0, target], [acts.get("t")])
            cam = _gradcam_spatial(acts.get("t"), g)
        finally:
            hooks.close()
        if cam is not None:
            result["saliency"] = cam
            result["saliency_method"] = "Grad-CAM (last Conv2d)"
            return
    with torch.no_grad():
        _fill_logits(result, model(x))
    result["saliency"] = _input_gradient_saliency(model, x, target)
    result["saliency_method"] = "Input-gradient saliency"


def explain_image(
    model: nn.Module,
    img_tensor: torch.Tensor,
    arch: str | None = None,
    *,
    target_class: int = 1,
    device: Any = None,
    top_k_channels: int = 8,
    include_layers: bool = False,
) -> dict[str, Any]:
    """Run architecture-specific saliency + internal-weight analysis on one normalized image tensor."""
    if not isinstance(img_tensor, torch.Tensor):
        raise TypeError(f"img_tensor must be a torch.Tensor, got {type(img_tensor).__name__}")
    if img_tensor.ndim == 3:
        img_tensor = img_tensor.unsqueeze(0)
    if img_tensor.ndim != 4 or img_tensor.shape[0] != 1 or img_tensor.shape[1] != 3:
        raise ValueError(f"Expected (3,H,W) or (1,3,H,W) tensor, got {tuple(img_tensor.shape)}")
    arch = str(arch or getattr(model, "arch", "") or "")
    target = int(target_class)
    dev = _resolve_device(model, device)
    was_training = model.training
    orig_device = None
    try:
        orig_device = next(model.parameters()).device
    except StopIteration:
        pass

    result = _base_result(arch, target)
    result['_include_layers'] = bool(include_layers)
    model.eval()
    if orig_device is not None and orig_device != dev:
        model.to(dev)
    try:
        # Gradient flows from the input so frozen (linear-probe) backbones still yield activation grads;
        # the caller's tensor is cloned so its requires_grad flag is never mutated.
        x = img_tensor.detach().to(dev, dtype=torch.float32).clone().requires_grad_(True)
        with torch.enable_grad():
            if arch in CNN_ARCHS:
                _explain_cnn(model, x, arch, target, top_k_channels, result)
            elif arch == "mixer_b16":
                _explain_mixer(model, x, target, top_k_channels, result)
            elif arch in VIT_HF_ARCHS or (arch not in SUPPORTED_ARCHS and _unwrap_hf_vit(model) is not None):
                _explain_hf_vit(model, x, target, result)
            elif arch == "swin_base":
                _explain_swin(model, x, target, result)
            elif arch in TIMM_VIT_ARCHS:
                _explain_dinov2(model, x, target, result)
            else:
                _explain_generic(model, x, target, result)
        result["initial_filters"] = extract_initial_filters(model, arch)
        result["input_size"] = [int(img_tensor.shape[-2]), int(img_tensor.shape[-1])]
    finally:
        if orig_device is not None and orig_device != dev:
            model.to(orig_device)
        model.train(was_training)
    sal = result.get("saliency")
    if sal is not None:
        result["saliency"] = np.asarray(sal, dtype=np.float32)
    result.pop('_include_layers', None)
    return result


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


def _collate_with_meta(batch: Sequence[Any]) -> tuple[torch.Tensor, torch.Tensor, list[Any]]:
    images = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.as_tensor([int(item[1]) for item in batch], dtype=torch.long)
    metas = [item[2] if len(item) > 2 else None for item in batch]
    return images, labels, metas


def _dataset_index_info(dataset: Any) -> tuple[list[Any] | None, list[int] | None, list[str] | None, list[str] | None]:
    records = getattr(dataset, "records", None)
    records = list(records) if records is not None and len(records) == len(dataset) else None
    targets = getattr(dataset, "targets", None)
    targets = [int(t) for t in targets] if targets is not None and len(targets) == len(dataset) else None
    sources = getattr(dataset, "sources", None)
    sources = [str(s) for s in sources] if sources is not None and len(sources) == len(dataset) else None
    paths = getattr(dataset, "paths", None)
    paths = [str(p) for p in paths] if paths is not None and len(paths) == len(dataset) else None
    if records is not None:
        targets = targets or [int(_record_get(r, "label", -1)) for r in records]
        sources = sources or [str(_record_get(r, "source", "") or "") for r in records]
        paths = paths or [str(_record_get(r, "path", "") or "") for r in records]
    return records, targets, sources, paths


def _stratified_indices(n: int, strata: Sequence[Any], max_samples: int, seed: int) -> list[int]:
    groups: dict[Any, list[int]] = defaultdict(list)
    for i, key in enumerate(strata):
        groups[key].append(i)
    rng = random.Random(f"roadcls-embed:{int(seed)}")
    keys = sorted(groups, key=lambda k: str(k))
    for key in keys:
        rng.shuffle(groups[key])
    alloc = {k: int(math.floor(max_samples * len(groups[k]) / n)) for k in keys}
    remainder = max_samples - sum(alloc.values())
    by_frac = sorted(keys, key=lambda k: (-(max_samples * len(groups[k]) / n - alloc[k]), str(k)))
    for k in by_frac:
        if remainder <= 0:
            break
        if alloc[k] < len(groups[k]):
            alloc[k] += 1
            remainder -= 1
    chosen: list[int] = []
    for k in keys:
        chosen.extend(groups[k][: alloc[k]])
    return sorted(chosen)


def _forward_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    fn = getattr(model, "forward_features", None)
    if callable(fn):
        return fn(x)
    hf = _unwrap_hf_vit(model)
    if hf is not None:
        return hf.vit(pixel_values=x).last_hidden_state[:, 0]
    raise AttributeError(f"{type(model).__name__} provides no forward_features(x)")


def extract_embeddings(
    model: nn.Module,
    dataset: Any,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    device: Any = None,
    max_samples: int | None = None,
    seed: int = 123,
) -> dict[str, Any]:
    """Extract pre-head embeddings (N, D) via ``model.forward_features`` with stratified subsampling."""
    from torch.utils.data import DataLoader, Subset

    n = len(dataset)
    records, targets, sources, paths = _dataset_index_info(dataset)
    indices = list(range(n))
    if max_samples is not None and 0 < int(max_samples) < n:
        if targets is not None:
            strata = list(zip(sources or [""] * n, targets))
            indices = _stratified_indices(n, strata, int(max_samples), seed)
        else:
            rng = random.Random(f"roadcls-embed:{int(seed)}")
            indices = sorted(rng.sample(range(n), int(max_samples)))

    dev = _resolve_device(model, device)
    was_training = model.training
    model.eval()
    model.to(dev)
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        num_workers=max(0, int(num_workers)),
        collate_fn=_collate_with_meta,
        pin_memory=(dev.type == "cuda"),
    )
    feats: list[np.ndarray] = []
    labels: list[int] = []
    metas: list[Any] = []
    try:
        with torch.no_grad():
            for images, lbls, batch_meta in loader:
                emb = _forward_features(model, images.to(dev, dtype=torch.float32))
                if emb.ndim > 2:
                    emb = emb.flatten(1)
                feats.append(emb.detach().float().cpu().numpy())
                labels.extend(int(v) for v in lbls.tolist())
                metas.extend(batch_meta)
    finally:
        model.train(was_training)

    out_records: list[dict[str, Any]] = []
    out_sources: list[str] = []
    out_paths: list[str] = []
    for pos, idx in enumerate(indices):
        rec = _record_to_dict(records[idx]) if records is not None else {}
        meta = metas[pos] if pos < len(metas) and isinstance(metas[pos], Mapping) else {}
        merged = {**rec, **{k: v for k, v in dict(meta).items() if k not in rec or rec.get(k) in (None, "")}}
        src = (sources[idx] if sources is not None else None) or str(merged.get("source", "") or "")
        pth = (paths[idx] if paths is not None else None) or str(merged.get("path", "") or "")
        merged.setdefault("source", src)
        merged.setdefault("path", pth)
        out_records.append(merged)
        out_sources.append(src)
        out_paths.append(pth)

    embeddings = np.concatenate(feats, axis=0) if feats else np.zeros((0, 0), dtype=np.float32)
    return {
        "embeddings": embeddings.astype(np.float32, copy=False),
        "labels": np.asarray(labels, dtype=np.int64),
        "sources": out_sources,
        "paths": out_paths,
        "records": out_records,
    }


__all__ = [
    "ANCHOR_CATEGORIES",
    "SUPPORTED_ARCHS",
    "attention_rollout",
    "explain_image",
    "extract_embeddings",
    "extract_initial_filters",
    "load_anchor_samples",
    "mean_attention_distance",
    "overlay_heatmap",
    "select_anchor_samples",
]

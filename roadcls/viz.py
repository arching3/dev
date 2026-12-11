"""Visualization utilities for training history, confusion matrices, and prediction samples."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from roadcls.config import CLASSES, POSITIVE_LABEL
from roadcls.metrics import is_better_best


def _is_headless() -> bool:
    if sys.platform.startswith("linux"):
        return not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
    return False


def _get_pyplot(show: bool = False):
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules and (not show or _is_headless()):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _finalize_figure(plt, fig, output_path: Path | str | None, show: bool) -> Path | None:
    saved_path: Path | None = None
    if output_path is not None:
        saved_path = Path(output_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved_path, dpi=150, bbox_inches="tight")
    if show and not _is_headless():
        plt.show()
    plt.close(fig)
    return saved_path


def _to_display_image(image: Any, mean: Sequence[float] = (0.5, 0.5, 0.5), std: Sequence[float] = (0.5, 0.5, 0.5)) -> np.ndarray:
    """Convert PIL Image, numpy array, or CHW Tensor into an HWC float array in [0, 1]."""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        return np.clip(arr, 0.0, 1.0)

    if hasattr(image, "detach"):
        arr = image.detach().cpu().numpy()
    else:
        arr = np.asarray(image)

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    if arr.min() < 0.0:
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, -1)
        std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, -1)
        arr = arr * std_arr + mean_arr
    elif arr.max() > 1.0:
        arr = arr / 255.0

    return np.clip(arr, 0.0, 1.0)


def _label_name(value: Any, classes: Sequence[str]) -> str:
    if isinstance(value, str):
        return value
    idx = int(value)
    if 0 <= idx < len(classes):
        return str(classes[idx])
    return str(idx)


def load_history_csv(history_path: Path | str) -> list[dict[str, float]]:
    """Load training history.csv into a list of numeric row dicts."""
    path = Path(history_path)
    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty history CSV: {path}")
        for raw in reader:
            parsed: dict[str, float] = {}
            for key, val in raw.items():
                if key is None or val is None or val.strip() == "":
                    continue
                parsed[key.strip()] = float(val.strip())
            if "train_accuracy" not in parsed and "train_acc" in parsed:
                parsed["train_accuracy"] = parsed["train_acc"]
            if "val_accuracy" not in parsed and "val_acc" in parsed:
                parsed["val_accuracy"] = parsed["val_acc"]
            if parsed:
                rows.append(parsed)
    if not rows:
        raise ValueError(f"No history rows found in {path}")
    return rows


def _normalize_history_input(history: Any) -> dict[str, list[dict[str, float]]]:
    if isinstance(history, (Path, str)):
        return {"Training": load_history_csv(history)}

    if isinstance(history, Mapping):
        if not history:
            raise ValueError("History mapping is empty.")
        return {
            str(name): _normalize_single_run(val)
            for name, val in history.items()
        }

    return {"Training": _normalize_single_run(history)}


def _normalize_single_run(run: Any) -> list[dict[str, float]]:
    if isinstance(run, (Path, str)):
        return load_history_csv(run)
    if isinstance(run, np.ndarray) or (
        isinstance(run, Sequence)
        and run
        and not isinstance(run[0], Mapping)
    ):
        arr = np.asarray(run, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 5 or len(arr) == 0:
            raise ValueError("Array history must be non-empty with shape (N, >=5).")
        rows = []
        for row in arr:
            item = {
                "epoch": float(row[0]),
                "train_loss": float(row[1]),
                "train_accuracy": float(row[2]),
                "val_loss": float(row[3]),
                "val_accuracy": float(row[4]),
            }
            if arr.shape[1] >= 8:
                item["val_precision"] = float(row[5])
                item["val_recall"] = float(row[6])
                item["val_f1"] = float(row[7])
            rows.append(item)
        return rows

    if isinstance(run, Sequence):
        rows = []
        for raw in run:
            if not isinstance(raw, Mapping):
                raise TypeError(f"Expected mapping row in history, got {type(raw).__name__}")
            item = {str(k): float(v) for k, v in raw.items() if v is not None}
            if "train_accuracy" not in item and "train_acc" in item:
                item["train_accuracy"] = item["train_acc"]
            if "val_accuracy" not in item and "val_acc" in item:
                item["val_accuracy"] = item["val_acc"]
            rows.append(item)
        if not rows:
            raise ValueError("History sequence is empty.")
        return rows

    raise TypeError(f"Unsupported history type: {type(run).__name__}")


def plot_history(
    history: Path | str | Sequence[Mapping[str, Any]] | Mapping[str, Any],
    output_path: Path | str | None = None,
    *,
    title: str = "Training History",
    show: bool = False,
) -> Path | None:
    """Plot loss, accuracy, and validation precision/recall/F1 curves from history.csv or rows."""
    runs = _normalize_history_input(history)
    plt = _get_pyplot(show=show)

    n_runs = len(runs)
    fig, axes = plt.subplots(n_runs, 3, figsize=(16, 4.8 * n_runs), squeeze=False)
    if title:
        fig.suptitle(title, fontsize=14, y=1.02 if n_runs == 1 else 1.0)

    for row_idx, (run_name, rows) in enumerate(runs.items()):
        epochs = [r["epoch"] for r in rows]

        # Panel 1: Loss
        ax_loss = axes[row_idx, 0]
        if any("train_loss" in r for r in rows):
            ax_loss.plot(epochs, [r.get("train_loss", np.nan) for r in rows], marker="o", label="Train loss")
        if any("val_loss" in r for r in rows):
            ax_loss.plot(epochs, [r.get("val_loss", np.nan) for r in rows], marker="s", label="Val loss")
        ax_loss.set(xlabel="Epoch", ylabel="Loss", title=f"{run_name} - Loss")
        ax_loss.grid(alpha=0.3)
        ax_loss.legend()

        # Panel 2: Accuracy
        ax_acc = axes[row_idx, 1]
        if any("train_accuracy" in r for r in rows):
            ax_acc.plot(
                epochs,
                [r.get("train_accuracy", np.nan) for r in rows],
                marker="o",
                label="Train accuracy",
            )
        if any("val_accuracy" in r for r in rows):
            ax_acc.plot(
                epochs,
                [r.get("val_accuracy", np.nan) for r in rows],
                marker="s",
                label="Val accuracy",
            )
        ax_acc.set(xlabel="Epoch", ylabel="Accuracy", title=f"{run_name} - Accuracy", ylim=(0.0, 1.05))
        ax_acc.grid(alpha=0.3)
        ax_acc.legend()

        # Panel 3: Validation Precision / Recall / F1
        ax_prf = axes[row_idx, 2]
        has_prf = any(k in r for r in rows for k in ("val_precision", "val_recall", "val_f1"))
        if has_prf:
            for key, label, marker in (
                ("val_precision", "Val precision (pothole)", "^"),
                ("val_recall", "Val recall (pothole)", "v"),
                ("val_f1", "Val F1 (pothole)", "o"),
            ):
                if any(key in r for r in rows):
                    ax_prf.plot(epochs, [r.get(key, np.nan) for r in rows], marker=marker, label=label)

            # Highlight best val_f1 epoch (tie-broken by val_loss)
            best_row = None
            best_f1 = None
            best_vloss = None
            for r in rows:
                vf1 = r.get("val_f1")
                vloss = r.get("val_loss", float("inf"))
                if vf1 is not None and is_better_best(vf1, vloss, best_f1, best_vloss):
                    best_f1 = vf1
                    best_vloss = vloss
                    best_row = r
            if best_row is not None and best_f1 is not None:
                ax_prf.scatter(
                    [best_row["epoch"]],
                    [best_f1],
                    color="tab:red",
                    marker="*",
                    s=150,
                    zorder=5,
                    label=f"Best F1 ({best_f1:.3f} @ ep {int(best_row['epoch'])})",
                )
            ax_prf.legend()
        else:
            ax_prf.text(
                0.5,
                0.5,
                "Validation P / R / F1 not recorded",
                ha="center",
                va="center",
                transform=ax_prf.transAxes,
                color="#6b7280",
            )
        ax_prf.set(
            xlabel="Epoch",
            ylabel="Score",
            title=f"{run_name} - Validation P/R/F1",
            ylim=(0.0, 1.05),
        )
        ax_prf.grid(alpha=0.3)

    fig.tight_layout()
    return _finalize_figure(plt, fig, output_path, show)


def plot_confusion_matrix(
    cm: Sequence[Sequence[int | float]] | np.ndarray | Mapping[str, Any],
    classes: Sequence[str] = CLASSES,
    output_path: Path | str | None = None,
    *,
    title: str = "Confusion Matrix (normal / pothole)",
    normalize: bool = False,
    show: bool = False,
) -> Path | None:
    """Render a confusion matrix with rows=true [normal, pothole], cols=pred [normal, pothole]."""
    if isinstance(cm, Mapping):
        classes = cm.get("classes", classes)
        cm = cm["confusion_matrix"]

    classes_list = list(classes)
    mat = np.asarray(cm, dtype=float)
    n_cls = len(classes_list)
    if mat.shape != (n_cls, n_cls):
        raise ValueError(f"Expected confusion matrix of shape ({n_cls}, {n_cls}), got {mat.shape}")

    if normalize:
        row_sums = mat.sum(axis=1, keepdims=True)
        display_mat = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)
    else:
        display_mat = mat

    plt = _get_pyplot(show=show)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(
        display_mat,
        interpolation="nearest",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0 if normalize else max(float(display_mat.max()), 1.0),
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(n_cls)
    ax.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=classes_list,
        yticklabels=classes_list,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )

    thresh = (display_mat.max() + display_mat.min()) / 2.0 if display_mat.size else 0.5
    for i in range(n_cls):
        for j in range(n_cls):
            raw_val = int(round(mat[i, j]))
            text = f"{display_mat[i, j]:.1%}\n({raw_val})" if normalize else f"{raw_val}"
            color = "white" if display_mat[i, j] > thresh else "#111827"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.tight_layout()
    return _finalize_figure(plt, fig, output_path, show)


def plot_misclassified(
    samples: Sequence[Mapping[str, Any]],
    classes: Sequence[str] = CLASSES,
    output_path: Path | str | None = None,
    *,
    max_items: int = 24,
    cols: int = 4,
    title: str = "Misclassified Samples (normal / pothole)",
    show: bool = False,
) -> Path | None:
    """Render a gallery of misclassified image samples with true/predicted labels."""
    classes_list = list(classes)
    plt = _get_pyplot(show=show)

    items = list(samples)[: max(0, int(max_items))]
    if not items:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No misclassified samples", ha="center", va="center", fontsize=12)
        ax.set_title(title)
        ax.set_axis_off()
        fig.tight_layout()
        return _finalize_figure(plt, fig, output_path, show)

    cols = max(1, int(cols))
    rows = math.ceil(len(items) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows), squeeze=False)
    fig.suptitle(title, fontsize=13)

    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        if idx >= len(items):
            ax.set_axis_off()
            continue

        item = items[idx]
        if "image" in item and item["image"] is not None:
            img_arr = _to_display_image(item["image"])
        elif "path" in item and item["path"] is not None:
            with Image.open(item["path"]) as handle:
                img_arr = _to_display_image(handle)
        else:
            raise ValueError(f"Sample at index {idx} must provide 'image' or 'path'.")

        true_raw = item.get("true", item.get("y_true", item.get("label")))
        pred_raw = item.get("pred", item.get("y_pred"))
        true_str = _label_name(true_raw, classes_list) if true_raw is not None else "?"
        pred_str = _label_name(pred_raw, classes_list) if pred_raw is not None else "?"

        subtitle_parts = [f"T:{true_str} | P:{pred_str}"]
        meta_bits = []
        if item.get("source"):
            meta_bits.append(str(item["source"]))
        prob = item.get("prob", item.get("score"))
        if prob is not None:
            meta_bits.append(f"p={float(prob):.2f}")
        if meta_bits:
            subtitle_parts.append(" ".join(meta_bits))

        ax.imshow(img_arr)
        ax.set_title("\n".join(subtitle_parts), fontsize=9.5, color="#b91c1c")
        ax.set_axis_off()

    fig.tight_layout()
    return _finalize_figure(plt, fig, output_path, show)


def show_images_labels(
    loader: Any,
    classes: Sequence[str] = CLASSES,
    net: Any = None,
    device: Any = None,
    n_images: int = 20,
    *,
    output_path: Path | str | None = None,
    threshold: float = 0.5,
    cols: int = 5,
    title: str = "Sample Predictions (normal / pothole)",
    show: bool = False,
) -> Path | None:
    """Display or save a grid of sample images with true (:predicted) labels."""
    classes_list = list(classes)
    batch = next(iter(loader))
    images, labels = batch[0], batch[1]

    count = min(int(n_images), len(images))
    predicted: list[int] | None = None
    probs_pos: list[float] | None = None

    if net is not None and count > 0:
        import torch

        target_device = device
        if target_device is None:
            try:
                target_device = next(net.parameters()).device
            except StopIteration:
                target_device = torch.device("cpu")

        net.eval()
        with torch.no_grad():
            logits = net(images[:count].to(target_device))
            if len(classes_list) == 2 and logits.shape[-1] == 2:
                pos_probs = torch.softmax(logits, dim=1)[:, POSITIVE_LABEL]
                preds = (pos_probs >= threshold).long()
                probs_pos = pos_probs.detach().cpu().tolist()
            else:
                preds = logits.argmax(dim=1)
            predicted = preds.detach().cpu().tolist()

    plt = _get_pyplot(show=show)
    if count == 0:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.text(0.5, 0.5, "No samples in batch", ha="center", va="center")
        ax.set_title(title)
        ax.set_axis_off()
        fig.tight_layout()
        return _finalize_figure(plt, fig, output_path, show)

    cols = max(1, int(cols))
    rows = math.ceil(count / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.4 * rows), squeeze=False)
    fig.suptitle(title, fontsize=13)

    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        if idx >= count:
            ax.set_axis_off()
            continue

        true_idx = int(labels[idx].item() if hasattr(labels[idx], "item") else labels[idx])
        true_name = _label_name(true_idx, classes_list)
        if predicted is None:
            ax.set_title(true_name, fontsize=10)
        else:
            pred_name = _label_name(predicted[idx], classes_list)
            color = "#111827" if true_name == pred_name else "#1d4ed8"
            label_title = f"{true_name}:{pred_name}"
            if probs_pos is not None:
                label_title += f" ({probs_pos[idx]:.2f})"
            ax.set_title(label_title, color=color, fontsize=10)

        ax.imshow(_to_display_image(images[idx]))
        ax.set_axis_off()

    fig.tight_layout()
    return _finalize_figure(plt, fig, output_path, show)


# =============================================================================
# Topic-grouped multi-panel Subplot suites (fig01 .. fig11, 300 dpi by default)
# =============================================================================
#
# Shared input conventions (all optional pieces degrade gracefully):
#
# * ``predictions_by_run``: ``{label: rows}`` where rows is a list of dicts / a pandas
#   DataFrame / a path to ``test_predictions.csv`` with columns
#   ``path, source, label, prob_pothole, pred_05, pred_tuned`` optionally enriched with
#   manifest fields (``has_manhole``, ``has_filled``, ``has_crack``, ``max_pothole_area_ratio``,
#   ``pothole_count``, ``country``, ``weather``, ``daytime``, ``road_type``).
# * ``metrics_by_run``: ``{label: metrics.json dict}`` (``test.overall``, ``test.by_source``,
#   ``test.slices``, ``test.prob_metrics``, ``test.bootstrap_f1_ci``, ``test.tuned_at_t_star``,
#   ``t_star``, ``total_params``, ``infer_ms_per_img``).
# * ``histories_by_run``: ``{label: history.csv path | rows}``.
# Labels are display names (see ``MODEL_DISPLAY_NAMES``); colors stay consistent across suites.

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "vit_b16_linear_probe": "ViT-B/16 Linear",
    "vit_b16_last4": "ViT-B/16 Last-4",
    "vit_b16_full": "ViT-B/16",
    "vgg16_bn_full": "VGG16-BN",
    "resnet50_full": "ResNet-50",
    "mixer_b16_full": "MLP-Mixer-B/16",
    "swin_base_full": "Swin-B",
    "dinov2_vitb14_full": "DINOv2-B/14",
    "vit_b16_384": "ViT-B/16 384px",
    "vit_b16_full_bbox_crop": "ViT-B/16 BBox-Crop",
    "unet_resnet50_full": "U-Net (ResNet-50)",
    "deeplabv3_resnet50_full": "DeepLabV3-R50",
    "yolo11m_seg_full": "YOLO11m-seg",
    "swin_base_ood_aug": "Swin-B OOD-Aug",
    "swin_base_ood_full": "Swin-B OOD-Full",
    "vit_b16_384_ood_full": "ViT-B/16 384px OOD",
    "yolo11m_seg_ood_full": "YOLO11m-seg OOD",
    "vit_b16": "ViT-B/16",
    "vit_tiny_smoke": "ViT-Tiny (smoke)",
    "vgg16_bn": "VGG16-BN",
    "resnet50": "ResNet-50",
    "mixer_b16": "MLP-Mixer-B/16",
    "swin_base": "Swin-B",
    "dinov2_vitb14": "DINOv2-B/14",
    "unet_resnet50": "U-Net (ResNet-50)",
    "deeplabv3_resnet50": "DeepLabV3-R50",
    "yolo11m_seg": "YOLO11m-seg",
}

# Ordered keyword -> color rules (colorblind-aware, Okabe-Ito based).
_MODEL_COLOR_RULES: tuple[tuple[str, str], ...] = (
    ("smoke", "#8c564b"),
    ("tiny", "#8c564b"),
    ("linear", "#7f7f7f"),
    ("last", "#6a3d9a"),
    ("384", "#1b2a6b"),
    ("bbox", "#a68f00"),
    ("unet", "#2b8cbe"),
    ("deeplab", "#e31a1c"),
    ("yolo", "#33a02c"),
    ("vgg", "#e69f00"),
    ("resnet", "#d55e00"),
    ("mixer", "#cc79a7"),
    ("swin", "#009e73"),
    ("dino", "#56b4e9"),
    ("vit", "#0072b2"),
)
_FALLBACK_COLORS = ("#332288", "#117733", "#44aa99", "#88ccee", "#ddcc77", "#cc6677", "#aa4499", "#882255")

_SUITE_RC: dict[str, Any] = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#4b5563",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "figure.titlesize": 16,
    "figure.titleweight": "bold",
    "image.interpolation": "nearest",
}

_CLASS_COLORS = {
    "Normal": "#9ca3af",
    "Pothole": "#dc2626",
    "Normal: Manhole": "#2563eb",
    "Normal: Filled": "#f59e0b",
}
_SOURCE_COLORS = {"aihub": "#0d9488", "rdd2022": "#7c3aed"}
_SOURCE_NAMES = {"aihub": "AIHub", "rdd2022": "RDD2022"}
_BOOL_FIELDS = ("has_crack", "has_manhole", "has_filled")
_TRUE_STR = ("1", "true", "yes", "y", "t")
_FALSE_STR = ("0", "false", "no", "n", "f")


def display_name(key: Any) -> str:
    """Map an experiment key / arch to a presentation-friendly model name."""
    text = str(key or "")
    return MODEL_DISPLAY_NAMES.get(text, text)


def model_color(label: Any, index: int = 0) -> str:
    """Deterministic color per model label (keyword rules, then fallback palette)."""
    low = str(label).lower()
    for token, color in _MODEL_COLOR_RULES:
        if token in low:
            return color
    return _FALLBACK_COLORS[int(index) % len(_FALLBACK_COLORS)]


def _model_colors(labels: Sequence[str]) -> dict[str, str]:
    """Keyword colors first; duplicates / unknown labels get distinct fallback colors."""
    colors: dict[str, str] = {}
    used: set[str] = set()
    fallback = iter([c for c in _FALLBACK_COLORS] * 4)
    for label in labels:
        color = model_color(label)
        known = any(tok in str(label).lower() for tok, _ in _MODEL_COLOR_RULES)
        if not known or color in used:
            color = next((c for c in fallback if c not in used), "#6b7280")
        colors[label] = color
        used.add(color)
    return colors


# ---------------------------------------------------------------------------
# Suite helpers
# ---------------------------------------------------------------------------


def _new_figure(plt, figsize: tuple[float, float]):
    try:
        return plt.figure(figsize=figsize, layout="constrained")
    except TypeError:
        return plt.figure(figsize=figsize, constrained_layout=True)


def _finalize_suite(plt, fig, output_path: Path | str | None, show: bool, dpi: int) -> Path | None:
    saved_path: Path | None = None
    if output_path is not None:
        saved_path = Path(output_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved_path, dpi=int(dpi), bbox_inches="tight", facecolor="white")
    if show and not _is_headless():
        plt.show()
    plt.close(fig)
    return saved_path


def _panel(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}", loc="left")


def _empty_panel(ax, message: str, *, letter: str | None = None, title: str | None = None) -> None:
    if letter is not None and title is not None:
        _panel(ax, letter, title)
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes,
            color="#6b7280", fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _sf(value: Any) -> float | None:
    """Safe float: None for missing / blank / non-finite."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _nan(value: Any) -> float:
    out = _sf(value)
    return float("nan") if out is None else out


def _opt_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("", "none", "nan"):
            return None
        if low in _TRUE_STR:
            return True
        if low in _FALSE_STR:
            return False
    try:
        return bool(float(value))
    except (TypeError, ValueError):
        return None


def _dig(obj: Any, *path: Any, default: Any = None) -> Any:
    cur = obj
    for key in path:
        if isinstance(cur, Mapping) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur


def _record_dict(rec: Any) -> dict[str, Any]:
    if isinstance(rec, Mapping):
        return dict(rec)
    from dataclasses import asdict, is_dataclass

    if is_dataclass(rec) and not isinstance(rec, type):
        return asdict(rec)
    if hasattr(rec, "__dict__"):
        return {k: v for k, v in vars(rec).items() if not k.startswith("_")}
    return {}


def _read_csv_rows(path: Path | str) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _manifest_index(manifest_records: Sequence[Any] | None) -> dict[str, Any] | None:
    if not manifest_records:
        return None
    return {str(_record_dict(r).get("path", "")): r for r in manifest_records}


def _normalize_pred_rows(obj: Any, manifest_index: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Canonicalize prediction rows: path, label, prob, pred_05, pred_tuned, source + typed manifest meta."""
    if obj is None:
        return []
    if isinstance(obj, (str, Path)):
        rows: Sequence[Any] = _read_csv_rows(obj)
    elif hasattr(obj, "to_dict") and hasattr(obj, "columns"):
        rows = obj.to_dict("records")
    else:
        rows = list(obj)
    out: list[dict[str, Any]] = []
    for raw in rows:
        row = _record_dict(raw)
        label = _sf(row.get("label", row.get("y_true", row.get("true"))))
        prob = _sf(row.get("prob_pothole", row.get("p_pothole", row.get("prob", row.get("score")))))
        if label is None or prob is None:
            continue
        path = str(row.get("path", "") or "")
        if manifest_index and path in manifest_index:
            for key, val in _record_dict(manifest_index[path]).items():
                if row.get(key) in (None, ""):
                    row[key] = val
        pred05 = _sf(row.get("pred_05", row.get("pred", row.get("y_pred"))))
        pred_tuned = _sf(row.get("pred_tuned"))
        item = dict(row)
        item.update(
            path=path,
            label=int(label),
            prob=float(prob),
            pred_05=int(pred05) if pred05 is not None else int(prob >= 0.5),
            pred_tuned=int(pred_tuned) if pred_tuned is not None else None,
            source=str(row.get("source", "") or "").lower(),
        )
        for key in _BOOL_FIELDS:
            if key in item:
                item[key] = _opt_bool(item[key])
        if "max_pothole_area_ratio" in item:
            item["max_pothole_area_ratio"] = _sf(item["max_pothole_area_ratio"])
        if "pothole_count" in item:
            cnt = _sf(item["pothole_count"])
            item["pothole_count"] = int(cnt) if cnt is not None else None
        for key in ("country", "weather", "daytime", "road_type"):
            if key in item and (item[key] is None or str(item[key]).strip() == ""):
                item[key] = None
        out.append(item)
    return out


def _normalize_preds_by_run(
    predictions_by_run: Mapping[str, Any] | None,
    manifest_records: Sequence[Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    if not predictions_by_run:
        return {}
    index = _manifest_index(manifest_records)
    out: dict[str, list[dict[str, Any]]] = {}
    for label, rows in predictions_by_run.items():
        try:
            norm = _normalize_pred_rows(rows, index)
        except (OSError, ValueError):
            norm = []
        if norm:
            out[str(label)] = norm
    return out


def _arrays(rows: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    p = np.asarray([float(r["prob"]) for r in rows], dtype=np.float64)
    pred = np.asarray([int(r["pred_05"]) for r in rows], dtype=np.int64)
    return y, p, pred


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0


def _ranked_counts(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    if len(ps) == 0:
        return tp, fp
    distinct = np.r_[np.where(np.diff(ps))[0], len(ps) - 1]
    return tp[distinct], fp[distinct]


def _pr_curve(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    tp, fp = _ranked_counts(y, p)
    n_pos = max(1, int((y == 1).sum()))
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision)) if len(recall) else 0.0
    return np.r_[1.0, precision], np.r_[0.0, recall], ap


def _roc_curve(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    tp, fp = _ranked_counts(y, p)
    tpr = np.r_[0.0, tp / max(1, int((y == 1).sum()))]
    fpr = np.r_[0.0, fp / max(1, int((y == 0).sum()))]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))
    return fpr, tpr, auc


def _threshold_sweep(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred = p[None, :] >= thresholds[:, None]
    pos = (y == 1)[None, :]
    tp = (pred & pos).sum(1).astype(float)
    fp = (pred & ~pos).sum(1).astype(float)
    fn = (~pred & pos).sum(1).astype(float)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)
    return prec, rec, f1


def _reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    clipped = np.clip(p, 0.0, 1.0)
    idx = np.minimum((clipped * n_bins).astype(int), n_bins - 1)
    conf = np.full(n_bins, np.nan)
    acc = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        counts[b] = int(mask.sum())
        if counts[b]:
            conf[b] = float(clipped[mask].mean())
            acc[b] = float((y[mask] == 1).mean())
            ece += counts[b] / max(1, len(y)) * abs(acc[b] - conf[b])
    return conf, acc, counts, float(ece)


def _slices_for(metrics: Mapping[str, Any] | None, rows: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
    """Slice metrics from metrics.json (preferred) or recomputed from enriched predictions."""
    slices = _dig(metrics, "test", "slices")
    if isinstance(slices, Mapping) and slices:
        return dict(slices)
    if rows:
        try:
            from roadcls.metrics import compute_slice_metrics

            y, p, pred = _arrays(rows)
            return compute_slice_metrics(list(rows), y, pred, p)
        except Exception:
            return {}
    return {}


def _cm_for(metrics: Mapping[str, Any] | None, rows: Sequence[Mapping[str, Any]] | None) -> np.ndarray | None:
    cm = _dig(metrics, "test", "overall", "confusion_matrix")
    if cm is not None:
        arr = np.asarray(cm, dtype=float)
        if arr.shape == (2, 2):
            return arr
    if rows:
        y, _p, pred = _arrays(rows)
        return np.asarray([[((y == i) & (pred == j)).sum() for j in (0, 1)] for i in (0, 1)], dtype=float)
    return None


def _overall_f1(metrics: Mapping[str, Any] | None, rows: Sequence[Mapping[str, Any]] | None) -> float | None:
    val = _sf(_dig(metrics, "test", "overall", "f1"))
    if val is None and rows:
        y, _p, pred = _arrays(rows)
        val = _f1(y, pred)
    return val


def _figure_model_legend(fig, labels: Sequence[str], colors: Mapping[str, str], *, marker: str = "s") -> None:
    if not labels:
        return
    from matplotlib.lines import Line2D

    handles = [Line2D([0], [0], marker=marker, linestyle="none", markersize=9,
                      markerfacecolor=colors[l], markeredgecolor="none", label=l) for l in labels]
    ncol = min(len(labels), 6)
    try:
        fig.legend(handles=handles, loc="outside lower center", ncol=ncol, frameon=False, fontsize=9.5)
    except (ValueError, TypeError):
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=ncol, frameon=False, fontsize=9.5)


def _cmap(name: str, bad: str = "white"):
    import matplotlib

    try:
        cm = matplotlib.colormaps[name].copy()
    except (AttributeError, KeyError):
        from matplotlib import cm as _cm

        cm = _cm.get_cmap(name).copy()
    cm.set_bad(bad)
    return cm


def _heatmap(ax, mat: Any, row_labels: Sequence[str], col_labels: Sequence[str], *, cmap: str = "YlGnBu",
             vmin: float | None = 0.0, vmax: float | None = 1.0, fmt: str = "{:.2f}",
             annotate: Sequence[Sequence[str]] | None = None, colorbar_label: str | None = None,
             text_size: float = 8.0):
    arr = np.asarray(mat, dtype=float)
    finite = arr[np.isfinite(arr)]
    lo = vmin if vmin is not None else (float(finite.min()) if finite.size else 0.0)
    hi = vmax if vmax is not None else (float(finite.max()) if finite.size else 1.0)
    im = ax.imshow(np.ma.masked_invalid(arr), cmap=_cmap(cmap, "#f3f4f6"), vmin=lo, vmax=hi, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    mid = (lo + hi) / 2.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            if annotate is not None:
                text = annotate[i][j]
            else:
                text = fmt.format(val) if np.isfinite(val) else "–"
            color = "white" if (np.isfinite(val) and val > mid) else "#111827"
            ax.text(j, i, text, ha="center", va="center", fontsize=text_size, color=color)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.outline.set_visible(False)
    if colorbar_label:
        cbar.set_label(colorbar_label)
    return im


def _load_rgb(data_dir: Path | str | None, rel_path: str, *, max_side: int = 512) -> np.ndarray | None:
    if data_dir is None or not rel_path:
        return None
    try:
        from roadcls.data import safe_rel_path

        path = safe_rel_path(str(rel_path), Path(data_dir))
        with Image.open(path) as handle:
            img = handle.convert("RGB")
            img.thumbnail((max_side, max_side))
            return np.asarray(img, dtype=np.float32) / 255.0
    except Exception:
        return None


def _image_from_item(item: Mapping[str, Any], data_dir: Path | str | None = None) -> np.ndarray | None:
    img = item.get("image")
    if img is not None:
        try:
            return _to_display_image(img)
        except Exception:
            return None
    path = item.get("path")
    if path:
        if data_dir is not None:
            return _load_rgb(data_dir, str(path), max_side=1024)
        try:
            with Image.open(path) as handle:
                return _to_display_image(handle)
        except Exception:
            return None
    return None


def _tile(maps: Any, ncols: int | None = None, pad: int = 1) -> np.ndarray:
    """Tile (K,h,w) or (K,h,w,3) maps into one mosaic with NaN (gray) or white (RGB) padding."""
    arr = np.asarray(maps, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    k = arr.shape[0]
    if k == 0:
        return np.full((1, 1), np.nan, dtype=np.float32)
    ncols = max(1, min(int(ncols or math.ceil(math.sqrt(k))), k))
    nrows = int(math.ceil(k / ncols))
    h, w = arr.shape[1], arr.shape[2]
    rgb = arr.ndim == 4
    shape = (nrows * (h + pad) - pad, ncols * (w + pad) - pad) + ((arr.shape[3],) if rgb else ())
    canvas = np.full(shape, 1.0 if rgb else np.nan, dtype=np.float32)
    for i in range(k):
        r, c = divmod(i, ncols)
        canvas[r * (h + pad): r * (h + pad) + h, c * (w + pad): c * (w + pad) + w] = arr[i]
    return canvas


def _imshow_map(ax, data: Any, *, cmap: str = "viridis", vmin: float | None = None, vmax: float | None = None):
    im = ax.imshow(np.ma.masked_invalid(np.asarray(data, dtype=np.float32)), cmap=_cmap(cmap), vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def _image_axis(ax, img: np.ndarray | None, title: str | None = None, *, title_color: str = "#111827",
                fontsize: float = 8.5) -> None:
    if img is None:
        ax.text(0.5, 0.5, "image\nunavailable", ha="center", va="center", transform=ax.transAxes, color="#9ca3af")
        ax.set_facecolor("#f3f4f6")
    else:
        ax.imshow(img, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=fontsize, color=title_color, loc="center")


def _short_path(path: str, keep: int = 28) -> str:
    text = str(path).replace("\\", "/").split("/")[-1]
    return text if len(text) <= keep else "…" + text[-(keep - 1):]


def _tags(row: Mapping[str, Any]) -> str:
    bits: list[str] = []
    src = str(row.get("source", "") or "")
    if src:
        bits.append(_SOURCE_NAMES.get(src, src))
    if row.get("country"):
        bits.append(str(row["country"]))
    for key, name in (("has_manhole", "manhole"), ("has_filled", "filled"), ("has_crack", "crack")):
        if _opt_bool(row.get(key)):
            bits.append(name)
    area = _sf(row.get("max_pothole_area_ratio"))
    if area is not None and int(row.get("label", 0) or 0) == 1:
        bits.append(f"area={area:.4f}")
    return " · ".join(bits)


def _hard_negative_class(row: Mapping[str, Any]) -> str:
    if int(row.get("label", 0) or 0) == 1:
        return "Pothole"
    if _opt_bool(row.get("has_manhole")):
        return "Normal: Manhole"
    if _opt_bool(row.get("has_filled")):
        return "Normal: Filled"
    return "Normal"


def _results_label(row: Mapping[str, Any]) -> str:
    return str(row.get("label") or display_name(row.get("experiment_key")) or row.get("run_id") or "?")


def _grouped_bars(ax, groups: Sequence[str], series: Mapping[str, Sequence[float | None]], colors: Mapping[str, str]) -> None:
    names = list(series)
    if not names:
        return
    width = 0.8 / len(names)
    x = np.arange(len(groups))
    for i, name in enumerate(names):
        vals = [_nan(v) for v in series[name]]
        ax.bar(x - 0.4 + width * (i + 0.5), vals, width=width, color=colors.get(name, "#6b7280"), label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)


def _count_tick(name: str, count: Any) -> str:
    return f"{name}\n(n={count:,})" if isinstance(count, int) and not isinstance(count, bool) else name


# ---------------------------------------------------------------------------
# Suite 01 - Learning curves & evaluation overview
# ---------------------------------------------------------------------------


def plot_suite01_learning_and_overview(
    results_rows: Sequence[Mapping[str, Any]],
    histories_by_run: Mapping[str, Any] | None,
    output_path: Path | str | None = None,
    *,
    dpi: int = 300,
    show: bool = False,
) -> Path | None:
    """(a) loss curves (b) val F1 (c) test F1 + 95% CI (d) PR/ROC-AUC (e) AIHub vs RDD F1/FPR (f) efficiency Pareto.

    ``results_rows``: results.csv-like rows (``label``/``experiment_key``, ``test_f1``, ``test_f1_ci_low``,
    ``test_f1_ci_high``, ``pr_auc``, ``roc_auc``, ``aihub_f1``, ``rdd_f1``, ``aihub_fpr``, ``rdd_fpr``,
    ``total_params``, ``infer_ms``).
    """
    from matplotlib.lines import Line2D

    rows = [dict(r) for r in (results_rows or [])]
    histories: dict[str, list[dict[str, float]]] = {}
    for name, hist in (histories_by_run or {}).items():
        try:
            histories[str(name)] = _normalize_single_run(hist)
        except Exception:
            continue
    colors = _model_colors(list(dict.fromkeys([_results_label(r) for r in rows] + list(histories))))

    plt = _get_pyplot(show=show)
    with plt.rc_context(_SUITE_RC):
        fig = _new_figure(plt, (19, 11))
        fig.suptitle("Suite 1 · Learning Curves & Evaluation Overview (primary metric: overall test F1)")
        gs = fig.add_gridspec(2, 3)
        ax_loss, ax_vf1, ax_f1 = (fig.add_subplot(gs[0, i]) for i in range(3))
        ax_auc, ax_src, ax_eff = (fig.add_subplot(gs[1, i]) for i in range(3))

        # (a) Loss
        if histories:
            for name, hist in histories.items():
                ep = [r.get("epoch", i + 1) for i, r in enumerate(hist)]
                if any("train_loss" in r for r in hist):
                    ax_loss.plot(ep, [r.get("train_loss", np.nan) for r in hist], ls="--", lw=1.2, color=colors[name], alpha=0.8)
                if any("val_loss" in r for r in hist):
                    ax_loss.plot(ep, [r.get("val_loss", np.nan) for r in hist], ls="-", lw=1.6, color=colors[name])
            _panel(ax_loss, "a", "Train / Val Loss")
            ax_loss.set(xlabel="Epoch", ylabel="Cross-entropy loss")
            ax_loss.grid(alpha=0.3)
            ax_loss.legend(handles=[Line2D([0], [0], color="#374151", ls="--", label="train"),
                                    Line2D([0], [0], color="#374151", ls="-", label="val")], loc="upper right")
        else:
            _empty_panel(ax_loss, "history.csv not available", letter="a", title="Train / Val Loss")

        # (b) Val F1
        if histories and any("val_f1" in r for h in histories.values() for r in h):
            for name, hist in histories.items():
                ep = [r.get("epoch", i + 1) for i, r in enumerate(hist)]
                vals = [r.get("val_f1", np.nan) for r in hist]
                ax_vf1.plot(ep, vals, marker="o", ms=3, lw=1.6, color=colors[name], label=name)
                finite = [(e, v) for e, v in zip(ep, vals) if np.isfinite(v)]
                if finite:
                    be, bv = max(finite, key=lambda ev: ev[1])
                    ax_vf1.scatter([be], [bv], marker="*", s=90, color=colors[name], edgecolor="white", zorder=5)
            _panel(ax_vf1, "b", "Validation F1 (pothole) · ★ best epoch")
            ax_vf1.set(xlabel="Epoch", ylabel="Val F1")
            ax_vf1.grid(alpha=0.3)
            ax_vf1.legend(loc="lower right", ncol=2 if len(histories) > 5 else 1, fontsize=7.5)
        else:
            _empty_panel(ax_vf1, "val_f1 not recorded", letter="b", title="Validation F1")

        # (c) Test F1 + CI (sorted; primary = best overall F1)
        scored = [(r, _sf(r.get("test_f1"))) for r in rows]
        order = [r for r, v in sorted([rv for rv in scored if rv[1] is not None], key=lambda rv: rv[1], reverse=True)]
        names = [_results_label(r) for r in order]
        ypos = np.arange(len(order))
        if order:
            vals = np.asarray([_nan(r.get("test_f1")) for r in order])
            lo = np.asarray([_nan(r.get("test_f1_ci_low")) for r in order])
            hi = np.asarray([_nan(r.get("test_f1_ci_high")) for r in order])
            xerr = np.vstack([np.where(np.isfinite(lo), np.clip(vals - lo, 0, None), 0.0),
                              np.where(np.isfinite(hi), np.clip(hi - vals, 0, None), 0.0)])
            bars = ax_f1.barh(ypos, vals, color=[colors.get(n, "#6b7280") for n in names], xerr=xerr,
                              error_kw={"elinewidth": 1, "capsize": 3, "ecolor": "#374151"})
            bars[0].set_edgecolor("#111827")
            bars[0].set_linewidth(1.8)
            for y_i, v, h_i in zip(ypos, vals, hi):
                ax_f1.text((h_i if np.isfinite(h_i) else v) + 0.006, y_i, f"{v:.4f}", va="center", fontsize=8)
            ax_f1.set_yticks(ypos)
            ax_f1.set_yticklabels([("★ " if i == 0 else "") + n for i, n in enumerate(names)])
            ax_f1.invert_yaxis()
            low_lim = max(0.0, float(np.nanmin(np.where(np.isfinite(lo), lo, vals))) - 0.08)
            ax_f1.set_xlim(low_lim, 1.04)
            ax_f1.set_xlabel("Test F1 (pothole) · error bar = bootstrap 95% CI")
            ax_f1.grid(axis="x", alpha=0.3)
            _panel(ax_f1, "c", "Overall Test F1 (selection metric)")
        else:
            _empty_panel(ax_f1, "No recorded test F1", letter="c", title="Overall Test F1")

        # (d) PR-AUC / ROC-AUC
        pr = [_nan(r.get("pr_auc")) for r in order]
        roc = [_nan(r.get("roc_auc")) for r in order]
        if order and np.isfinite(pr + roc).any():
            h = 0.38
            ax_auc.barh(ypos - h / 2, pr, height=h, color=[colors.get(n) for n in names], label="PR-AUC (AP)")
            ax_auc.barh(ypos + h / 2, roc, height=h, color=[colors.get(n) for n in names], alpha=0.45, hatch="///",
                        edgecolor="white", label="ROC-AUC")
            for y_i, a, b in zip(ypos, pr, roc):
                if np.isfinite(a):
                    ax_auc.text(a + 0.003, y_i - h / 2, f"{a:.3f}", va="center", fontsize=7)
                if np.isfinite(b):
                    ax_auc.text(b + 0.003, y_i + h / 2, f"{b:.3f}", va="center", fontsize=7)
            ax_auc.set_yticks(ypos)
            ax_auc.set_yticklabels(names)
            ax_auc.invert_yaxis()
            finite = [v for v in pr + roc if np.isfinite(v)]
            ax_auc.set_xlim(max(0.0, min(finite) - 0.05), 1.04)
            ax_auc.set_xlabel("Score (auxiliary, not used for selection)")
            ax_auc.legend(loc="lower right")
            ax_auc.grid(axis="x", alpha=0.3)
            _panel(ax_auc, "d", "PR-AUC & ROC-AUC")
        else:
            _empty_panel(ax_auc, "PR-AUC / ROC-AUC not recorded", letter="d", title="PR-AUC & ROC-AUC")

        # (e) AIHub vs RDD F1 & normal FPR
        src_keys = (("aihub_f1", "AIHub F1"), ("rdd_f1", "RDD2022 F1"), ("aihub_fpr", "AIHub Normal FPR"), ("rdd_fpr", "RDD2022 Normal FPR"))
        if order and any(_sf(r.get(k)) is not None for r in order for k, _ in src_keys):
            h = 0.2
            for j, (key, lab) in enumerate(src_keys):
                vals_s = [_nan(r.get(key)) for r in order]
                base = _SOURCE_COLORS["aihub"] if key.startswith("aihub") else _SOURCE_COLORS["rdd2022"]
                is_fpr = key.endswith("fpr")
                ax_src.barh(ypos + (j - 1.5) * h, vals_s, height=h, color=base if not is_fpr else "white",
                            edgecolor=base, hatch="xxx" if is_fpr else None, linewidth=0.8, label=lab)
            ax_src.set_yticks(ypos)
            ax_src.set_yticklabels(names)
            ax_src.invert_yaxis()
            ax_src.set_xlim(0, 1.02)
            ax_src.set_xlabel("F1 (solid) / Normal FPR (hatched), t = 0.5")
            ax_src.legend(loc="lower right", fontsize=7)
            ax_src.grid(axis="x", alpha=0.3)
            _panel(ax_src, "e", "AIHub vs RDD2022: F1 & Normal FPR")
        else:
            _empty_panel(ax_src, "Per-source metrics not recorded", letter="e", title="AIHub vs RDD2022")

        # (f) Efficiency Pareto
        pts = []
        for r in order:
            params = _sf(r.get("total_params"))
            ms = _sf(r.get("infer_ms", r.get("infer_ms_per_img")))
            pts.append((_results_label(r), params, ms, _sf(r.get("test_f1"))))
        use_params = any(p[1] is not None for p in pts)
        pts = [(n, (p / 1e6 if use_params else ms), ms, f) for n, p, ms, f in pts
               if f is not None and (p if use_params else ms) is not None]
        if pts:
            ms_vals = [ms for _n, _x, ms, _f in pts if ms is not None]
            ms_max = max(ms_vals) if ms_vals else 1.0
            for n, x, ms, f in pts:
                size = 60 + 340 * (ms / ms_max) if (ms is not None and use_params and ms_max > 0) else 90
                ax_eff.scatter([x], [f], s=size, color=colors.get(n, "#6b7280"), alpha=0.85, edgecolor="white", linewidth=1, zorder=3)
                tag = n + (f"\n{ms:.2f} ms/img" if ms is not None else "")
                ax_eff.annotate(tag, (x, f), textcoords="offset points", xytext=(6, 4), fontsize=7)
            frontier, best = [], -1.0
            for _n, x, _ms, f in sorted(pts, key=lambda t: t[1]):
                if f > best:
                    frontier.append((x, f))
                    best = f
            if len(frontier) > 1:
                fx, fy = zip(*frontier)
                ax_eff.step(fx, fy, where="post", color="#9ca3af", ls=":", lw=1.2, zorder=1, label="Pareto frontier")
                ax_eff.legend(loc="lower right")
            if min(p[1] for p in pts) > 0:
                ax_eff.set_xscale("log")
            ax_eff.set_xlabel("Total parameters (M, log) · marker size ∝ ms/img" if use_params else "Inference ms/img (log)")
            ax_eff.set_ylabel("Test F1")
            ax_eff.margins(x=0.2, y=0.15)
            ax_eff.grid(alpha=0.3, which="both")
            _panel(ax_eff, "f", "Efficiency Pareto (F1 vs Params / Latency)")
        else:
            _empty_panel(ax_eff, "Params / latency not recorded", letter="f", title="Efficiency Pareto")

        return _finalize_suite(plt, fig, output_path, show, dpi)


# ---------------------------------------------------------------------------
# Suite 02 - Slices & confusion
# ---------------------------------------------------------------------------


def plot_suite02_slices_and_confusion(
    metrics_by_run: Mapping[str, Mapping[str, Any]],
    predictions_by_run: Mapping[str, Any] | None = None,
    output_path: Path | str | None = None,
    *,
    dpi: int = 300,
    show: bool = False,
) -> Path | None:
    """(a) confusion grid (b) PR overlay (c) hard-negative FPR (d) area-bin recall (e) RDD country F1 (f) t=0.5 vs t*."""
    metrics_by_run = {str(k): (v or {}) for k, v in (metrics_by_run or {}).items()}
    preds = _normalize_preds_by_run(predictions_by_run)
    labels = list(dict.fromkeys(list(metrics_by_run) + list(preds)))
    colors = _model_colors(labels)
    slices = {l: _slices_for(metrics_by_run.get(l), preds.get(l)) for l in labels}

    plt = _get_pyplot(show=show)
    with plt.rc_context(_SUITE_RC):
        fig = _new_figure(plt, (20, 17))
        fig.suptitle("Suite 2 · Slice Metrics & Confusion Matrices (auxiliary; selection = overall F1)")
        if not labels:
            _empty_panel(fig.add_subplot(1, 1, 1), "No metrics.json / predictions available")
            return _finalize_suite(plt, fig, output_path, show, dpi)
        _figure_model_legend(fig, labels, colors)
        gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 1.0, 1.0])

        # (a) Confusion matrices
        cms = [(l, _cm_for(metrics_by_run.get(l), preds.get(l))) for l in labels]
        cms = [(l, c) for l, c in cms if c is not None]
        if cms:
            ncols = min(len(cms), 5)
            nrows = int(math.ceil(len(cms) / ncols))
            sub = gs[0, :].subgridspec(nrows, ncols)
            for i in range(nrows * ncols):
                ax = fig.add_subplot(sub[i // ncols, i % ncols])
                if i >= len(cms):
                    ax.set_axis_off()
                    continue
                name, cm = cms[i]
                rs = cm.sum(axis=1, keepdims=True)
                norm = np.divide(cm, rs, out=np.zeros_like(cm), where=rs > 0)
                ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
                for r_i in range(2):
                    for c_i in range(2):
                        ax.text(c_i, r_i, f"{norm[r_i, c_i]:.1%}\n({int(cm[r_i, c_i]):,})", ha="center", va="center",
                                fontsize=7.5, color="white" if norm[r_i, c_i] > 0.5 else "#111827")
                ax.set_xticks([0, 1])
                ax.set_xticklabels(["normal", "pothole"], fontsize=7.5)
                ax.set_yticks([0, 1])
                ax.set_yticklabels(["normal", "pothole"], fontsize=7.5)
                ax.tick_params(length=0)
                f1v = _overall_f1(metrics_by_run.get(name), preds.get(name))
                ttl = name + (f" · F1 {f1v:.3f}" if f1v is not None else "")
                ax.set_title(("(a) " if i == 0 else "") + ttl, fontsize=9, color=colors[name], loc="left")
                if i % ncols == 0:
                    ax.set_ylabel("True")
                if i // ncols == nrows - 1:
                    ax.set_xlabel("Predicted (t = 0.5)")
        else:
            _empty_panel(fig.add_subplot(gs[0, :]), "No confusion matrices available", letter="a", title="Confusion Matrices")

        # (b) PR curves
        ax_pr = fig.add_subplot(gs[1, 0])
        if preds:
            prevalence = None
            for name in labels:
                rows = preds.get(name)
                if not rows:
                    continue
                y, p, _ = _arrays(rows)
                prec, rec, ap = _pr_curve(y, p)
                ap_m = _sf(_dig(metrics_by_run.get(name), "test", "prob_metrics", "overall", "pr_auc"))
                ax_pr.plot(rec, prec, lw=1.5, color=colors[name], label=f"{name} (AP {ap_m if ap_m is not None else ap:.3f})")
                prevalence = float((y == 1).mean())
            if prevalence is not None:
                ax_pr.axhline(prevalence, color="#9ca3af", ls=":", lw=1, label=f"chance ({prevalence:.2f})")
            ax_pr.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
            ax_pr.legend(loc="lower left", fontsize=7)
            ax_pr.grid(alpha=0.3)
            _panel(ax_pr, "b", "Precision–Recall Curves (test)")
        else:
            _empty_panel(ax_pr, "test_predictions.csv not available", letter="b", title="PR Curves")

        # (c) Hard-negative FPR
        ax_hn = fig.add_subplot(gs[1, 1])
        hn_keys = (("manhole", "Manhole"), ("filled", "Filled pothole"), ("crack", "Crack"))
        hn = {l: [_sf(_dig(slices[l], "aihub_hard_negatives", k, "fpr")) for k, _ in hn_keys] for l in labels}
        hn = {l: v for l, v in hn.items() if any(x is not None for x in v)}
        if hn:
            first = next(iter(hn))
            groups = [_count_tick(n, _dig(slices[first], "aihub_hard_negatives", k, "count")) for k, n in hn_keys]
            _grouped_bars(ax_hn, groups, hn, colors)
            top = max(x for v in hn.values() for x in v if x is not None)
            ax_hn.set_ylim(0, max(0.05, top * 1.15))
            ax_hn.set_ylabel("False-positive rate (lower is better)")
            ax_hn.grid(axis="y", alpha=0.3)
            _panel(ax_hn, "c", "AIHub Hard-Negative FPR")
        else:
            _empty_panel(ax_hn, "Hard-negative slices unavailable", letter="c", title="AIHub Hard-Negative FPR")

        # (d) Area-bin recall
        ax_ar = fig.add_subplot(gs[1, 2])
        bins = (("<0.001", "<0.001"), ("0.001_0.005", "0.001–0.005"), (">=0.005", "≥0.005"))
        ar = {l: [_sf(_dig(slices[l], "pothole_area_bins", k, "recall")) for k, _ in bins] for l in labels}
        ar = {l: v for l, v in ar.items() if any(x is not None for x in v)}
        if ar:
            first = next(iter(ar))
            groups = [_count_tick(n, _dig(slices[first], "pothole_area_bins", k, "count")) for k, n in bins]
            _grouped_bars(ax_ar, groups, ar, colors)
            ax_ar.set_xlabel("Max pothole area ratio (bbox area / image area)")
            ax_ar.set_ylabel("Recall")
            ax_ar.set_ylim(0, 1.05)
            ax_ar.grid(axis="y", alpha=0.3)
            _panel(ax_ar, "d", "Pothole Recall by Area Bin")
        else:
            _empty_panel(ax_ar, "Area-bin slices unavailable", letter="d", title="Pothole Recall by Area")

        # (e) RDD2022 country heatmap
        ax_ct = fig.add_subplot(gs[2, 0:2])
        countries = sorted({str(c) for l in labels for c in (_dig(slices[l], "rdd_by_country") or {})})
        if countries:
            mat = np.array([[_nan(_dig(slices[l], "rdd_by_country", c, "f1")) for c in countries] for l in labels])
            ref = next((l for l in labels if _dig(slices[l], "rdd_by_country")), labels[0])
            col_labels = [_count_tick(c, _dig(slices[ref], "rdd_by_country", c, "count")) for c in countries]
            _heatmap(ax_ct, mat, labels, col_labels, cmap="YlGnBu", colorbar_label="F1")
            _panel(ax_ct, "e", "RDD2022 F1 by Country")
        else:
            _empty_panel(ax_ct, "RDD2022 country slices unavailable", letter="e", title="RDD2022 F1 by Country")

        # (f) t=0.5 vs t*
        ax_t = fig.add_subplot(gs[2, 2])
        t_rows = []
        for name in labels:
            met = metrics_by_run.get(name)
            rows = preds.get(name)
            f05 = _overall_f1(met, rows)
            ft = _sf(_dig(met, "test", "tuned_at_t_star", "overall", "f1"))
            tstar = _sf(_dig(met, "t_star"))
            if tstar is None:
                tstar = _sf(_dig(met, "test", "tuned_at_t_star", "threshold"))
            if ft is None and rows and all(r.get("pred_tuned") is not None for r in rows):
                y, _p, _ = _arrays(rows)
                ft = _f1(y, np.asarray([int(r["pred_tuned"]) for r in rows]))
            if f05 is not None:
                t_rows.append((name, f05, ft, tstar))
        if t_rows:
            ypos = np.arange(len(t_rows))
            h = 0.38
            ax_t.barh(ypos - h / 2, [r[1] for r in t_rows], height=h, color=[colors[r[0]] for r in t_rows], label="t = 0.5")
            ax_t.barh(ypos + h / 2, [_nan(r[2]) for r in t_rows], height=h, color=[colors[r[0]] for r in t_rows],
                      alpha=0.45, hatch="///", edgecolor="white", label="val-tuned t*")
            for y_i, (_n, f05, ft, ts) in zip(ypos, t_rows):
                ax_t.text(f05 + 0.003, y_i - h / 2, f"{f05:.3f}", va="center", fontsize=7)
                if ft is not None:
                    ax_t.text(ft + 0.003, y_i + h / 2, f"{ft:.3f}" + (f" (t*={ts:.2f})" if ts is not None else ""),
                              va="center", fontsize=7)
            ax_t.set_yticks(ypos)
            ax_t.set_yticklabels([r[0] for r in t_rows])
            ax_t.invert_yaxis()
            vals = [v for r in t_rows for v in (r[1], r[2]) if v is not None]
            ax_t.set_xlim(max(0.0, min(vals) - 0.08), min(1.1, max(vals) + 0.12))
            ax_t.set_xlabel("Test F1")
            ax_t.legend(loc="lower right")
            ax_t.grid(axis="x", alpha=0.3)
            _panel(ax_t, "f", "Test F1: t = 0.5 vs val-tuned t*")
        else:
            _empty_panel(ax_t, "Threshold metrics unavailable", letter="f", title="t = 0.5 vs t*")

        return _finalize_suite(plt, fig, output_path, show, dpi)


# ---------------------------------------------------------------------------
# Suite 03 - Misclassified gallery
# ---------------------------------------------------------------------------


def plot_suite03_misclassified_gallery(
    predictions_csv_or_df: Any,
    data_dir: Path | str | None,
    output_path: Path | str | None = None,
    *,
    top_k: int = 8,
    title: str = "High-Confidence Misclassified Samples",
    threshold: float = 0.5,
    manifest_records: Sequence[Any] | None = None,
    dpi: int = 300,
    show: bool = False,
) -> Path | None:
    """Top-K most confident false positives (top rows) and lowest-probability false negatives (bottom rows)."""
    rows = _normalize_pred_rows(predictions_csv_or_df, _manifest_index(manifest_records))
    thr = float(threshold)
    k = max(1, int(top_k))
    fps = sorted([r for r in rows if r["label"] == 0 and r["prob"] >= thr], key=lambda r: (-r["prob"], r["path"]))[:k]
    fns = sorted([r for r in rows if r["label"] == 1 and r["prob"] < thr], key=lambda r: (r["prob"], r["path"]))[:k]
    cols = min(k, 4)
    nrows = int(math.ceil(k / cols))

    plt = _get_pyplot(show=show)
    with plt.rc_context(_SUITE_RC):
        fig = _new_figure(plt, (3.7 * cols, 3.6 * nrows * 2 + 1.2))
        fig.suptitle(f"Suite 3 · {title} (t = {thr:.2f})")
        subfigs = fig.subfigures(2, 1, hspace=0.04)
        groups = (
            (subfigs[0], fps, f"False Positives — Normal predicted Pothole (highest p, n={len(fps)})", "#b91c1c"),
            (subfigs[1], fns, f"False Negatives — missed Pothole (lowest p, n={len(fns)})", "#1d4ed8"),
        )
        for sub, items, header, color in groups:
            sub.suptitle(header, fontsize=12, color=color, fontweight="bold")
            axes = sub.subplots(nrows, cols, squeeze=False)
            for i in range(nrows * cols):
                ax = axes[i // cols, i % cols]
                if i >= len(items):
                    if i == 0:
                        _empty_panel(ax, "None at this threshold")
                    else:
                        ax.set_axis_off()
                    continue
                row = items[i]
                caption = f"p(pothole) = {row['prob']:.3f}\n{_tags(row)}\n{_short_path(row['path'])}"
                _image_axis(ax, _load_rgb(data_dir, row["path"]), caption, title_color=color, fontsize=7.5)
        return _finalize_suite(plt, fig, output_path, show, dpi)


# ---------------------------------------------------------------------------
# Suite 04 - Single-model XAI deep dive
# ---------------------------------------------------------------------------

_EXTRA_MAP_TITLES = {
    "token_gradcam": "Token Grad-CAM",
    "attention_rollout": "Attention Rollout",
    "window_attention": "Window Attention (last stage)",
}


def _xai_overlay(rgb: np.ndarray | None, heat: Any) -> np.ndarray | None:
    if heat is None:
        return None
    if rgb is None:
        return np.asarray(heat, dtype=np.float32)
    from roadcls.xai import overlay_heatmap

    return overlay_heatmap(rgb, np.asarray(heat, dtype=np.float32))


def _xai_internal_panels(xai: Mapping[str, Any], max_panels: int = 6) -> list[dict[str, Any]]:
    """Build an ordered list of architecture-specific internal panels from an explain_image() result."""
    internal = xai.get("internal_maps") or {}
    arch = str(xai.get("arch", ""))
    panels: list[dict[str, Any]] = []

    def add(title: str, data: Any, **kw: Any) -> None:
        if data is None:
            return
        arr = np.asarray(data, dtype=np.float32)
        if arr.size:
            panels.append({"title": title, "kind": "map", "data": arr, **kw})

    stage = internal.get("stage_activations") or {}
    if arch in ("vgg16_bn", "resnet50", "unet_resnet50", "deeplabv3_resnet50", "yolo11m_seg"):
        for name, maps in list(stage.items())[-5:]:
            arr = np.asarray(maps, dtype=np.float32)
            if arr.ndim == 3:
                add(f"{name} · top-{min(4, len(arr))} ch ({arr.shape[1]}×{arr.shape[2]})", _tile(arr[:4], ncols=2), cmap="viridis")
            else:
                add(f"{name} activation", arr, cmap="viridis")
    for name, pats in (internal.get("token_mixing_weights") or {}).items():
        arr = np.asarray(pats, dtype=np.float32)
        add(f"Token-mixing fc1 · {name} (top-{len(arr)} rows)", _tile(arr, ncols=4), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    for name, m in (internal.get("block_activations") or {}).items():
        add(f"Patch activation ‖x‖ · {name}", m, cmap="viridis")
    heads = internal.get("head_attentions")
    if heads is not None:
        arr = np.asarray(heads, dtype=np.float32)
        add(f"Last-layer CLS attention · {len(arr)} heads", _tile(arr, ncols=min(4, len(arr))), cmap="inferno")
    if internal.get("mean_attention_distance"):
        panels.append({"title": "Mean attention distance", "kind": "mad", "data": list(internal["mean_attention_distance"]),
                       "per_head": internal.get("mean_attention_distance_per_head") or []})
    window = internal.get("window_attention_weights") or {}
    if window:
        for name, m in (window.get("stage_maps") or {}).items():
            add(f"Window attn (received) · {name}", m, cmap="magma")
        if window.get("last_stage_heads") is not None:
            arr = np.asarray(window["last_stage_heads"], dtype=np.float32)
            add(f"Window attn heads · {window.get('last_stage', '')}", _tile(arr, ncols=min(8, len(arr))), cmap="magma")
    if arch == "swin_base":
        for name, m in stage.items():
            add(f"Stage activation ‖x‖ · {name}", m, cmap="viridis")
    if not panels:
        for name, maps in stage.items():
            arr = np.asarray(maps, dtype=np.float32)
            add(str(name), _tile(arr[:4], ncols=2) if arr.ndim == 3 else arr, cmap="viridis")
    return panels[: max(1, int(max_panels))]


def _draw_internal_panel(ax, panel: Mapping[str, Any]) -> None:
    if panel["kind"] == "mad":
        mad = list(panel["data"])
        for li, heads in enumerate(panel.get("per_head") or [], start=1):
            ax.scatter([li] * len(heads), heads, s=10, color="#93c5fd", alpha=0.85, zorder=2)
        ax.plot(np.arange(1, len(mad) + 1), mad, color="#1d4ed8", marker="o", lw=1.8, ms=4, zorder=3, label="mean over heads")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Distance (px)")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=7)
        ax.set_title(panel["title"] + " (· = head)", fontsize=9, loc="left")
        return
    im = _imshow_map(ax, panel["data"], cmap=panel.get("cmap", "viridis"), vmin=panel.get("vmin"), vmax=panel.get("vmax"))
    ax.set_title(panel["title"], fontsize=8.5, loc="left")
    if panel.get("cmap") == "RdBu_r":
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.outline.set_visible(False)


def plot_suite04_model_xai_detail(
    rgb_image: Any,
    xai_result: Mapping[str, Any],
    output_path: Path | str | None = None,
    *,
    title: str | None = None,
    dpi: int = 300,
    show: bool = False,
) -> Path | None:
    """Single-model XAI deep dive: image, primary/secondary saliency, initial filters, arch-specific internals."""
    rgb = _to_display_image(rgb_image) if rgb_image is not None else None
    xai = dict(xai_result or {})
    arch = str(xai.get("arch", ""))
    sal = xai.get("saliency")
    extras = [(k, v) for k, v in (xai.get("extra_maps") or {}).items() if v is not None]
    if sal is not None:
        sal_arr = np.asarray(sal, dtype=np.float32)
        extras = [(k, v) for k, v in extras
                  if not (np.asarray(v).shape == sal_arr.shape and np.allclose(np.asarray(v, dtype=np.float32), sal_arr))]
    extras = extras[:2]
    panels = _xai_internal_panels(xai)
    filters = xai.get("initial_filters")

    plt = _get_pyplot(show=show)
    with plt.rc_context(_SUITE_RC):
        n_top = 3 + len(extras)
        fig = _new_figure(plt, (max(4.0 * n_top, 3.7 * len(panels), 12.0), 9.8))
        prob = _sf(xai.get("prob_pothole"))
        head = title or f"{display_name(arch)} · XAI deep dive"
        fig.suptitle(f"Suite 4 · {head}" + (f"  (p(pothole) = {prob:.3f})" if prob is not None else ""))
        subfigs = fig.subfigures(2, 1, hspace=0.05)
        top = subfigs[0].subplots(1, n_top, squeeze=False)[0]
        letters = iter("abcdefghijklmnopqrstuvwxyz")
        _image_axis(top[0], rgb)
        _panel(top[0], next(letters), "Input image")
        _image_axis(top[1], _xai_overlay(rgb, sal))
        _panel(top[1], next(letters), f"Primary: {xai.get('saliency_method') or 'saliency'}")
        for i, (key, val) in enumerate(extras):
            _image_axis(top[2 + i], _xai_overlay(rgb, val))
            _panel(top[2 + i], next(letters), f"Secondary: {_EXTRA_MAP_TITLES.get(key, key)}")
        ax_f = top[-1]
        if filters is not None and np.asarray(filters).ndim == 4:
            farr = np.transpose(np.asarray(filters, dtype=np.float32), (0, 2, 3, 1))
            ax_f.imshow(_tile(farr, pad=max(1, farr.shape[1] // 8)), interpolation="nearest")
            ax_f.set_xticks([])
            ax_f.set_yticks([])
            for spine in ax_f.spines.values():
                spine.set_visible(False)
            _panel(ax_f, next(letters), f"Initial RGB filters {farr.shape[1]}×{farr.shape[2]} (top-{len(farr)} by ‖w‖)")
        else:
            _empty_panel(ax_f, "Initial filters unavailable", letter=next(letters), title="Initial RGB filters")

        bottom = subfigs[1]
        letter = next(letters)
        if panels:
            axes = bottom.subplots(1, len(panels), squeeze=False)[0]
            for ax, panel in zip(axes, panels):
                _draw_internal_panel(ax, panel)
            bottom.suptitle(f"({letter}) Architecture-specific internals — {display_name(arch)}", fontsize=11,
                            fontweight="bold", x=0.01, ha="left")
        else:
            _empty_panel(bottom.subplots(1, 1), "No internal maps captured for this architecture", letter=letter, title="Internals")
        return _finalize_suite(plt, fig, output_path, show, dpi)


# ---------------------------------------------------------------------------
# Suite 05 - BBox crop preview
# ---------------------------------------------------------------------------


def _scaled_box(box: Sequence[float], w: int, h: int, sx: float, sy: float) -> tuple[float, float, float, float] | None:
    if box is None or len(box) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    if max(x1, y1, x2, y2) <= 1.0 + 1e-6:
        return x1 * w, y1 * h, x2 * w, y2 * h
    return x1 * sx, y1 * sy, x2 * sx, y2 * sy


def plot_suite05_bbox_crop_preview(
    pothole_items: Sequence[Mapping[str, Any]],
    normal_items: Sequence[Mapping[str, Any]],
    output_path: Path | str | None = None,
    *,
    data_dir: Path | str | None = None,
    dpi: int = 300,
    show: bool = False,
) -> Path | None:
    """Full frame (bbox = yellow, crop = cyan dashed) + resulting crop for 8 pothole and 8 normal symmetric crops.

    Items: ``{"image" | "path", "bbox": [x1,y1,x2,y2] (normalized or px), "crop": [l,t,r,b] (px of original),
    "orig_size": (W, H) of the original image when ``image`` is downscaled, "title"}``.
    """
    from matplotlib.patches import Rectangle

    plt = _get_pyplot(show=show)
    with plt.rc_context(_SUITE_RC):
        fig = _new_figure(plt, (24, 13))
        fig.suptitle("Suite 5 · Symmetric BBox 1.5–6× Crop Preview (train only; val/test stay full-frame)")
        subfigs = fig.subfigures(2, 1, hspace=0.04)
        groups = ((subfigs[0], list(pothole_items or [])[:8], "Pothole — 1.5–6× bbox crops", "#b91c1c"),
                  (subfigs[1], list(normal_items or [])[:8], "Normal — symmetric crops (Manhole / Filled / Crack / Road pseudo)", "#1d4ed8"))
        for sub, items, header, color in groups:
            sub.suptitle(header, fontsize=12, color=color, fontweight="bold")
            axes = sub.subplots(2, 8, squeeze=False)
            for i in range(8):
                ax_full, ax_crop = axes[i // 4, (i % 4) * 2], axes[i // 4, (i % 4) * 2 + 1]
                if i >= len(items):
                    if i == 0:
                        _empty_panel(ax_full, "No eligible samples")
                    else:
                        ax_full.set_axis_off()
                    ax_crop.set_axis_off()
                    continue
                item = items[i]
                img = _image_from_item(item, data_dir)
                label = str(item.get("title") or item.get("mode") or item.get("category") or "")
                _image_axis(ax_full, img, label, fontsize=7.5)
                if img is None:
                    ax_crop.set_axis_off()
                    continue
                h, w = img.shape[:2]
                sx = sy = 1.0
                orig = item.get("orig_size")
                if orig and len(orig) == 2 and orig[0] and orig[1]:
                    sx, sy = w / float(orig[0]), h / float(orig[1])
                boxes = item.get("bboxes") or ([item["bbox"]] if item.get("bbox") is not None else [])
                first_box = None
                for box in boxes:
                    pb = _scaled_box(box, w, h, sx, sy)
                    if pb is not None:
                        first_box = first_box or pb
                        ax_full.add_patch(Rectangle((pb[0], pb[1]), pb[2] - pb[0], pb[3] - pb[1], fill=False,
                                                    edgecolor="yellow", lw=1.4))
                crop = _scaled_box(item.get("crop"), w, h, sx, sy) if item.get("crop") is not None else None
                if crop is None:
                    ax_crop.set_axis_off()
                    continue
                l, t, r, b = crop
                ax_full.add_patch(Rectangle((l, t), r - l, b - t, fill=False, edgecolor="cyan", lw=1.4, ls="--"))
                li, ti = int(max(0, math.floor(l))), int(max(0, math.floor(t)))
                ri, bi = int(min(w, math.ceil(r))), int(min(h, math.ceil(b)))
                crop_img = img[ti:bi, li:ri] if (ri > li and bi > ti) else None
                ratio = ""
                if first_box is not None:
                    side = max(first_box[2] - first_box[0], first_box[3] - first_box[1])
                    if side > 0:
                        ratio = f" · {max(r - l, b - t) / side:.1f}× bbox"
                _image_axis(ax_crop, crop_img, f"crop {int(round((r - l) / sx))}×{int(round((b - t) / sy))}px{ratio}", fontsize=7)
        return _finalize_suite(plt, fig, output_path, show, dpi)


# ---------------------------------------------------------------------------
# Suite 06 - Dataset EDA
# ---------------------------------------------------------------------------


def plot_suite06_dataset_eda(
    manifest_records: Sequence[Any],
    data_dir: Path | str | None = None,
    output_path: Path | str | None = None,
    *,
    seed: int = 123,
    dpi: int = 300,
    show: bool = False,
) -> Path | None:
    """(a) source×split×class (b) RDD countries (c) AIHub env / hard negatives (d) area log-hist (e) montage."""
    import random as _random
    from collections import Counter

    recs = [_record_dict(r) for r in (manifest_records or [])]
    for r in recs:
        r["label"] = int(_sf(r.get("label")) or 0)
        r["source"] = str(r.get("source", "") or "").lower()
        for key in _BOOL_FIELDS:
            r[key] = _opt_bool(r.get(key))
        r["max_pothole_area_ratio"] = _sf(r.get("max_pothole_area_ratio"))

    plt = _get_pyplot(show=show)
    with plt.rc_context(_SUITE_RC):
        fig = _new_figure(plt, (20, 16))
        fig.suptitle(f"Suite 6 · Dataset EDA & Bias Diagnostics (n = {len(recs):,})")
        if not recs:
            _empty_panel(fig.add_subplot(1, 1, 1), "manifest.csv not available")
            return _finalize_suite(plt, fig, output_path, show, dpi)
        gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 0.95, 1.05])

        # (a) Source x split x class
        ax_a = fig.add_subplot(gs[0, 0:2])
        sources = ["aihub", "rdd2022"] + sorted({r["source"] for r in recs} - {"aihub", "rdd2022"})
        combos = [(s, sp) for s in sources for sp in ("train", "val", "test")]
        cnt = Counter((r["source"], r.get("split"), r["label"]) for r in recs)
        x = np.arange(len(combos))
        neg = np.array([cnt[(s, sp, 0)] for s, sp in combos])
        pos = np.array([cnt[(s, sp, 1)] for s, sp in combos])
        ax_a.bar(x, neg, color=_CLASS_COLORS["Normal"], label="normal")
        ax_a.bar(x, pos, bottom=neg, color=_CLASS_COLORS["Pothole"], label="pothole")
        for xi, n0, n1 in zip(x, neg, pos):
            if n0 + n1:
                ax_a.text(xi, n0 + n1, f"{n0 + n1:,}\n{n1 / (n0 + n1):.0%} pos", ha="center", va="bottom", fontsize=7.5)
        ax_a.set_xticks(x)
        ax_a.set_xticklabels([f"{_SOURCE_NAMES.get(s, s)}\n{sp}" for s, sp in combos])
        ax_a.set_ylabel("Images")
        ax_a.margins(y=0.18)
        ax_a.legend(loc="upper right")
        ax_a.grid(axis="y", alpha=0.3)
        _panel(ax_a, "a", "Source × Split × Class")

        # (b) RDD countries
        ax_b = fig.add_subplot(gs[0, 2:4])
        rdd = [r for r in recs if r["source"] == "rdd2022" and r.get("country")]
        if rdd:
            countries = sorted({str(r["country"]) for r in rdd})
            c_neg = np.array([sum(1 for r in rdd if str(r["country"]) == c and r["label"] == 0) for c in countries])
            c_pos = np.array([sum(1 for r in rdd if str(r["country"]) == c and r["label"] == 1) for c in countries])
            xb = np.arange(len(countries))
            ax_b.bar(xb, c_neg, color=_CLASS_COLORS["Normal"], label="normal")
            ax_b.bar(xb, c_pos, bottom=c_neg, color=_CLASS_COLORS["Pothole"], label="pothole")
            ax_b.set_xticks(xb)
            ax_b.set_xticklabels(countries, rotation=20)
            ax_b.set_ylabel("Images")
            ax_b.grid(axis="y", alpha=0.3)
            tw = ax_b.twinx()
            rate = np.divide(c_pos, c_neg + c_pos, out=np.zeros(len(countries)), where=(c_neg + c_pos) > 0)
            tw.plot(xb, rate, color="#111827", marker="D", ms=5, lw=1.2, label="pothole rate")
            for xi, rv in zip(xb, rate):
                tw.text(xi, rv + 0.03, f"{rv:.0%}", ha="center", fontsize=7.5)
            tw.set_ylim(0, 1.1)
            tw.set_ylabel("Pothole rate")
            tw.spines["right"].set_visible(True)
            h1, l1 = ax_b.get_legend_handles_labels()
            h2, l2 = tw.get_legend_handles_labels()
            ax_b.legend(h1 + h2, l1 + l2, loc="upper right")
            _panel(ax_b, "b", "RDD2022 Countries: Count & Pothole Rate")
        else:
            _empty_panel(ax_b, "No RDD2022 country metadata", letter="b", title="RDD2022 Countries")

        # (c) AIHub breakdown
        aih = [r for r in recs if r["source"] == "aihub"]
        sub = gs[1, :].subgridspec(1, 4)
        for j, (key, name) in enumerate((("weather", "Weather"), ("daytime", "Daytime"), ("road_type", "Road type"))):
            ax = fig.add_subplot(sub[0, j])
            title = ("(c) AIHub · " if j == 0 else "AIHub · ") + name
            vals = sorted({str(r[key]) for r in aih if r.get(key) not in (None, "")})
            if not vals:
                _empty_panel(ax, f"No {name.lower()} metadata")
                ax.set_title(title, loc="left")
                continue
            n0 = np.array([sum(1 for r in aih if str(r.get(key)) == v and r["label"] == 0) for v in vals])
            n1 = np.array([sum(1 for r in aih if str(r.get(key)) == v and r["label"] == 1) for v in vals])
            yv = np.arange(len(vals))
            ax.barh(yv, n0, color=_CLASS_COLORS["Normal"], label="normal")
            ax.barh(yv, n1, left=n0, color=_CLASS_COLORS["Pothole"], label="pothole")
            ax.set_yticks(yv)
            ax.set_yticklabels(vals)
            ax.invert_yaxis()
            ax.set_xlabel("Images")
            ax.grid(axis="x", alpha=0.3)
            ax.set_title(title, loc="left")
            if j == 0:
                ax.legend(loc="best")
        ax_hn = fig.add_subplot(sub[0, 3])
        hn_names = (("has_manhole", "Manhole"), ("has_filled", "Filled pothole"), ("has_crack", "Crack"))
        if aih and any(r.get(k) is not None for r in aih for k, _ in hn_names):
            hn0 = [sum(1 for r in aih if r.get(k) and r["label"] == 0) for k, _ in hn_names]
            hn1 = [sum(1 for r in aih if r.get(k) and r["label"] == 1) for k, _ in hn_names]
            yv = np.arange(len(hn_names))
            ax_hn.barh(yv, hn0, color=_CLASS_COLORS["Normal: Manhole"], label="normal (hard negative)")
            ax_hn.barh(yv, hn1, left=hn0, color=_CLASS_COLORS["Pothole"], alpha=0.6, label="co-occurs with pothole")
            for yi, a, b in zip(yv, hn0, hn1):
                ax_hn.text(a + b, yi, f" {a:,} / {a + b:,}", va="center", fontsize=7.5)
            ax_hn.set_yticks(yv)
            ax_hn.set_yticklabels([n for _, n in hn_names])
            ax_hn.invert_yaxis()
            ax_hn.margins(x=0.3)
            ax_hn.set_xlabel("Images")
            ax_hn.legend(loc="lower right", fontsize=7)
            ax_hn.grid(axis="x", alpha=0.3)
            ax_hn.set_title("AIHub · hard-negative objects", loc="left")
        else:
            _empty_panel(ax_hn, "No hard-negative flags")
            ax_hn.set_title("AIHub · hard-negative objects", loc="left")

        # (d) Area histogram
        ax_d = fig.add_subplot(gs[2, 0:2])
        bins = np.logspace(-5, 0, 41)
        plotted = False
        for src in ("aihub", "rdd2022"):
            areas = [r["max_pothole_area_ratio"] for r in recs if r["source"] == src and r["label"] == 1
                     and r["max_pothole_area_ratio"] is not None and r["max_pothole_area_ratio"] > 0]
            if areas:
                clipped = np.clip(areas, 1e-5, 1.0)
                ax_d.hist(clipped, bins=bins, histtype="stepfilled", alpha=0.3, color=_SOURCE_COLORS[src],
                          label=f"{_SOURCE_NAMES[src]} (n={len(areas):,}, median={np.median(areas):.4f})")
                ax_d.hist(clipped, bins=bins, histtype="step", lw=1.4, color=_SOURCE_COLORS[src])
                plotted = True
        if plotted:
            ax_d.set_xscale("log")
            for edge in (0.001, 0.005):
                ax_d.axvline(edge, color="#374151", ls="--", lw=1)
                ax_d.text(edge, 0.97, f" {edge}", fontsize=7.5, va="top", transform=ax_d.get_xaxis_transform())
            ax_d.set_xlabel("Max pothole area ratio (log scale)")
            ax_d.set_ylabel("Pothole images")
            ax_d.legend(loc="upper left")
            ax_d.grid(alpha=0.3)
            _panel(ax_d, "d", "Pothole Area-Ratio Distribution")
        else:
            _empty_panel(ax_d, "No pothole area metadata", letter="d", title="Pothole Area-Ratio Distribution")

        # (e) Montage
        cats = (
            ("Pothole · AIHub", lambda r: r["label"] == 1 and r["source"] == "aihub"),
            ("Pothole · RDD2022", lambda r: r["label"] == 1 and r["source"] == "rdd2022"),
            ("Normal · Manhole", lambda r: r["label"] == 0 and bool(r.get("has_manhole"))),
            ("Normal · Filled", lambda r: r["label"] == 0 and bool(r.get("has_filled"))),
            ("Normal · Crack", lambda r: r["label"] == 0 and bool(r.get("has_crack"))),
            ("Normal · plain RDD", lambda r: r["label"] == 0 and r["source"] == "rdd2022"
             and not (r.get("has_crack") or r.get("has_manhole") or r.get("has_filled"))),
        )
        sub_e = gs[2, 2:4].subgridspec(2, 3)
        data_ok = data_dir is not None and Path(data_dir).is_dir()
        for j, (name, fn) in enumerate(cats):
            ax = fig.add_subplot(sub_e[j // 3, j % 3])
            pool = sorted((r for r in recs if fn(r)), key=lambda r: str(r.get("path")))
            img, chosen = None, None
            if data_ok and pool:
                candidates = pool[:]
                _random.Random(f"suite06:{seed}:{name}").shuffle(candidates)
                for cand in candidates[:20]:
                    img = _load_rgb(data_dir, str(cand.get("path")), max_side=320)
                    if img is not None:
                        chosen = cand
                        break
            caption = f"{'(e) ' if j == 0 else ''}{name}\nn={len(pool):,}" + (f" · {chosen.get('split')}" if chosen else "")
            _image_axis(ax, img, caption, fontsize=8)
        return _finalize_suite(plt, fig, output_path, show, dpi)


# ---------------------------------------------------------------------------
# Suite 07 - Calibration & thresholds
# ---------------------------------------------------------------------------


def plot_suite07_calibration_and_thresholds(
    predictions_by_run: Mapping[str, Any],
    manifest_records: Sequence[Any] | None = None,
    output_path: Path | str | None = None,
    *,
    dpi: int = 300,
    show: bool = False,
) -> Path | None:
    """(a) reliability + ECE (b) p(pothole) histograms (c) threshold sweep (d) ROC + PR overlays."""
    preds = _normalize_preds_by_run(predictions_by_run, manifest_records)
    labels = list(preds)
    colors = _model_colors(labels)

    plt = _get_pyplot(show=show)
    with plt.rc_context(_SUITE_RC):
        fig = _new_figure(plt, (20, 12.5))
        fig.suptitle("Suite 7 · Probability Calibration, Prediction Distributions & Threshold Sensitivity")
        if not preds:
            _empty_panel(fig.add_subplot(1, 1, 1), "test_predictions.csv not available for any run")
            return _finalize_suite(plt, fig, output_path, show, dpi)
        _figure_model_legend(fig, labels, colors)
        gs = fig.add_gridspec(2, 4)
        arrays = {name: _arrays(preds[name]) for name in labels}

        # (a) Reliability
        ax_a = fig.add_subplot(gs[0, 0:2])
        ax_a.plot([0, 1], [0, 1], color="#9ca3af", ls=":", lw=1, label="perfect calibration")
        for name in labels:
            y, p, _ = arrays[name]
            conf, acc, counts, ece = _reliability(y, p)
            mask = counts > 0
            ax_a.plot(conf[mask], acc[mask], marker="o", ms=3.5, lw=1.5, color=colors[name], label=f"{name} (ECE {ece:.3f})")
        ax_a.set(xlabel="Mean predicted p(pothole)", ylabel="Observed pothole fraction", xlim=(0, 1), ylim=(0, 1))
        ax_a.legend(loc="upper left", fontsize=7, ncol=2 if len(labels) > 5 else 1)
        ax_a.grid(alpha=0.3)
        _panel(ax_a, "a", "Reliability Diagram (15 bins) + ECE")

        # (c) Threshold sweep
        ax_c = fig.add_subplot(gs[0, 2:4])
        ts = np.linspace(0.01, 0.99, 99)
        sweeps = {name: _threshold_sweep(arrays[name][0], arrays[name][1], ts) for name in labels}
        best_name = max(labels, key=lambda n: _f1(arrays[n][0], arrays[n][2]))
        for name in labels:
            _prec, _rec, f1 = sweeps[name]
            strong = name == best_name
            ax_c.plot(ts, f1, color=colors[name], lw=2.0 if strong else 1.2, alpha=1.0 if strong else 0.75)
            bi = int(np.argmax(f1))
            ax_c.scatter([ts[bi]], [f1[bi]], color=colors[name], s=28, zorder=4, edgecolor="white")
        prec, rec, _f = sweeps[best_name]
        ax_c.plot(ts, prec, color=colors[best_name], ls="--", lw=1.1, label=f"Precision · {best_name}")
        ax_c.plot(ts, rec, color=colors[best_name], ls=":", lw=1.5, label=f"Recall · {best_name}")
        ax_c.plot([], [], color="#374151", lw=1.5, label="F1 per model (● = max on test)")
        ax_c.axvline(0.5, color="#374151", lw=0.8, ls="-.", label="t = 0.5")
        ax_c.set(xlabel="Decision threshold t", ylabel="Score", xlim=(0, 1), ylim=(0, 1.02))
        ax_c.legend(loc="lower center", fontsize=7)
        ax_c.grid(alpha=0.3)
        _panel(ax_c, "c", "Threshold Sweep (descriptive; official t* is tuned on val)")

        # (b) Histograms
        sub = gs[1, 0:2].subgridspec(2, 3)
        bins = np.linspace(0, 1, 26)
        gcol = {"Normal": _CLASS_COLORS["Normal"], "AIHub Manhole/Filled": _CLASS_COLORS["Normal: Manhole"],
                "Pothole": _CLASS_COLORS["Pothole"]}
        for i in range(6):
            ax = fig.add_subplot(sub[i // 3, i % 3])
            if i >= len(labels):
                ax.set_axis_off()
                continue
            name = labels[i]
            groups: dict[str, list[float]] = {k: [] for k in gcol}
            for r in preds[name]:
                if r["label"] == 1:
                    groups["Pothole"].append(r["prob"])
                elif r.get("source") == "aihub" and (r.get("has_manhole") or r.get("has_filled")):
                    groups["AIHub Manhole/Filled"].append(r["prob"])
                else:
                    groups["Normal"].append(r["prob"])
            for gname, vals in groups.items():
                if vals:
                    ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.25, color=gcol[gname])
                    ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.2, color=gcol[gname], label=f"{gname} ({len(vals):,})")
            ax.set_yscale("log")
            ax.set_title(("(b) " if i == 0 else "") + name, fontsize=9, loc="left", color=colors[name])
            ax.set_xlabel("p(pothole)", fontsize=8)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.legend(fontsize=6.5, loc="upper center")
        if len(labels) > 6:
            fig.text(0.01, 0.01, f"(b) shows the first 6 of {len(labels)} models", fontsize=8, color="#6b7280")

        # (d) ROC + PR
        ax_roc = fig.add_subplot(gs[1, 2])
        ax_prc = fig.add_subplot(gs[1, 3])
        for name in labels:
            y, p, _ = arrays[name]
            fpr, tpr, auc = _roc_curve(y, p)
            ax_roc.plot(fpr, tpr, color=colors[name], lw=1.4, label=f"{name} ({auc:.3f})")
            prc, rcl, ap = _pr_curve(y, p)
            ax_prc.plot(rcl, prc, color=colors[name], lw=1.4, label=f"{name} ({ap:.3f})")
        ax_roc.plot([0, 1], [0, 1], color="#9ca3af", ls=":", lw=1)
        ax_roc.set(xlabel="False-positive rate", ylabel="True-positive rate", xlim=(0, 1), ylim=(0, 1.02))
        ax_roc.legend(loc="lower right", fontsize=6.5, title="ROC-AUC", title_fontsize=7)
        ax_roc.grid(alpha=0.3)
        _panel(ax_roc, "d", "ROC Curves")
        ax_prc.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
        ax_prc.legend(loc="lower left", fontsize=6.5, title="AP", title_fontsize=7)
        ax_prc.grid(alpha=0.3)
        ax_prc.set_title("PR Curves", loc="left")
        return _finalize_suite(plt, fig, output_path, show, dpi)


# ---------------------------------------------------------------------------
# Suite 08 - Feature-space projection
# ---------------------------------------------------------------------------


def _pca(x: np.ndarray, k: int) -> np.ndarray:
    xc = x - x.mean(axis=0, keepdims=True)
    k = max(1, min(int(k), xc.shape[0], xc.shape[1]))
    u, s, _vt = np.linalg.svd(xc, full_matrices=False)
    out = (u[:, :k] * s[:k]).astype(np.float32)
    if out.shape[1] < 2:
        out = np.pad(out, ((0, 0), (0, 2 - out.shape[1])))
    return out


def project_embeddings(embeddings: Any, *, method: str = "tsne", seed: int = 123) -> tuple[np.ndarray, str]:
    """Project (N, D) embeddings to 2D: UMAP (if installed) -> t-SNE (sklearn) -> PCA fallback. Returns (xy, method)."""
    x = np.nan_to_num(np.asarray(embeddings, dtype=np.float32))
    if x.ndim != 2 or x.shape[0] < 3:
        return np.zeros((x.shape[0] if x.ndim else 0, 2), dtype=np.float32), "none"
    n = x.shape[0]
    method = str(method or "tsne").lower()
    if method == "umap":
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(n_components=2, n_neighbors=max(2, min(15, n - 1)), min_dist=0.1, random_state=int(seed))
            return np.asarray(reducer.fit_transform(x), dtype=np.float32), "UMAP"
        except Exception:
            method = "tsne"
    if method == "tsne" and n >= 5:
        try:
            from sklearn.manifold import TSNE

            reduced = _pca(x, 50) if x.shape[1] > 50 else x
            perplexity = float(max(2.0, min(30.0, (n - 1) / 3.0)))
            try:
                tsne = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=int(seed))
            except TypeError:
                tsne = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=int(seed))
            return np.asarray(tsne.fit_transform(reduced), dtype=np.float32), "t-SNE"
        except Exception:
            pass
    return _pca(x, 2), "PCA"


def plot_suite08_feature_space_projection(
    embeddings_by_model: Mapping[str, Mapping[str, Any]],
    output_path: Path | str | None = None,
    *,
    method: str = "tsne",
    seed: int = 123,
    dpi: int = 300,
    show: bool = False,
) -> Path | None:
    """2×N projections of pre-head embeddings: row 1 class + AIHub hard negatives, row 2 AIHub vs RDD2022 domain."""
    models = []
    for name, emb in (embeddings_by_model or {}).items():
        arr = np.asarray((emb or {}).get("embeddings", []))
        if arr.ndim == 2 and arr.shape[0] >= 3:
            models.append((str(name), emb))

    plt = _get_pyplot(show=show)
    with plt.rc_context(_SUITE_RC):
        n = max(1, len(models))
        fig = _new_figure(plt, (4.3 * n + 0.8, 9.4))
        fig.suptitle("Suite 8 · Feature-Space Projection of Pre-Head Embeddings (common-head input, D)")
        if not models:
            _empty_panel(fig.add_subplot(1, 1, 1), "No embeddings available (best.pth / data missing)")
            return _finalize_suite(plt, fig, output_path, show, dpi)
        axes = fig.subplots(2, n, squeeze=False)
        for j, (name, emb) in enumerate(models):
            feats = np.asarray(emb["embeddings"], dtype=np.float32)
            xy, used = project_embeddings(feats, method=method, seed=seed)
            labels = np.asarray(emb.get("labels", []), dtype=int)
            if len(labels) != len(xy):
                labels = np.zeros(len(xy), dtype=int)
            records = list(emb.get("records") or [])
            if len(records) != len(xy):
                records = [{} for _ in range(len(xy))]
            sources = [str(s).lower() for s in (emb.get("sources") or [])]
            if len(sources) != len(xy):
                sources = [str(r.get("source", "")).lower() for r in records]
            cls = np.asarray([_hard_negative_class({**_record_dict(r), "label": int(l)}) for r, l in zip(records, labels)])
            src = np.asarray(sources)
            ax1, ax2 = axes[0, j], axes[1, j]
            for cname in ("Normal", "Normal: Manhole", "Normal: Filled", "Pothole"):
                m = cls == cname
                if m.any():
                    ax1.scatter(xy[m, 0], xy[m, 1], s=5 if cname == "Normal" else 8, alpha=0.5 if cname == "Normal" else 0.8,
                                color=_CLASS_COLORS[cname], label=f"{cname} ({int(m.sum())})", linewidths=0, rasterized=True)
            for s_key in ("aihub", "rdd2022"):
                m = src == s_key
                if m.any():
                    ax2.scatter(xy[m, 0], xy[m, 1], s=5, alpha=0.6, color=_SOURCE_COLORS[s_key],
                                label=f"{_SOURCE_NAMES[s_key]} ({int(m.sum())})", linewidths=0, rasterized=True)
            for ax in (ax1, ax2):
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color("#d1d5db")
                ax.legend(loc="best", fontsize=6.5, markerscale=2.2, handletextpad=0.2)
            ax1.set_title(f"{'(a) ' if j == 0 else ''}{name}\n{used} · D={feats.shape[1]} · n={len(xy):,}", fontsize=9.5, loc="left")
            ax2.set_title(f"{'(b) ' if j == 0 else ''}{name} · domain", fontsize=9.5, loc="left")
        axes[0, 0].set_ylabel("Class + AIHub hard negatives", fontsize=10)
        axes[1, 0].set_ylabel("Domain (source)", fontsize=10)
        return _finalize_suite(plt, fig, output_path, show, dpi)


# ---------------------------------------------------------------------------
# Suite 09 - Model agreement & difficulty
# ---------------------------------------------------------------------------


def model_family(label: str) -> str:
    """Coarse architecture family from a display label / experiment key."""
    low = str(label).lower()
    if "vgg" in low or "resnet" in low:
        return "cnn"
    if "mixer" in low:
        return "mlp"
    if "vit" in low or "swin" in low or "dino" in low:
        return "transformer"
    return "other"


def _mcnemar_p(y: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> float:
    try:
        from roadcls.metrics import mcnemar_test

        return float(mcnemar_test(y, pa, pb)["p_value"])
    except ImportError:
        ca, cb = pa == y, pb == y
        b = int((ca & ~cb).sum())
        c = int((~ca & cb).sum())
        if b + c == 0:
            return 1.0
        stat = (abs(b - c) - 1) ** 2 / (b + c)
        return float(math.erfc(math.sqrt(stat / 2.0)))


def plot_suite09_model_agreement_and_difficulty(
    predictions_by_run: Mapping[str, Any],
    data_dir: Path | str | None = None,
    output_path: Path | str | None = None,
    *,
    families: Mapping[str, str] | None = None,
    manifest_records: Sequence[Any] | None = None,
    gallery_per_row: int = 6,
    dpi: int = 300,
    show: bool = False,
) -> Path | None:
    """(a) error-overlap Jaccard (b) McNemar p-values (c) difficulty spectrum (d) complementarity galleries."""
    preds = _normalize_preds_by_run(predictions_by_run, manifest_records)
    labels = list(preds)
    plt = _get_pyplot(show=show)
    with plt.rc_context(_SUITE_RC):
        fig = _new_figure(plt, (20, 15))
        fig.suptitle("Suite 9 · Model Agreement, Complementarity & Sample Difficulty (test, t = 0.5)")
        if len(labels) < 2:
            _empty_panel(fig.add_subplot(1, 1, 1), "Need test_predictions.csv for at least 2 models")
            return _finalize_suite(plt, fig, output_path, show, dpi)
        maps = {l: {r["path"]: r for r in preds[l]} for l in labels}
        common = sorted(set.intersection(*(set(m) for m in maps.values())))
        if not common:
            _empty_panel(fig.add_subplot(1, 1, 1), "Prediction files share no common test paths")
            return _finalize_suite(plt, fig, output_path, show, dpi)
        y = np.asarray([maps[labels[0]][p]["label"] for p in common], dtype=int)
        pred = np.asarray([[maps[l][p]["pred_05"] for p in common] for l in labels], dtype=int)
        prob = np.asarray([[maps[l][p]["prob"] for p in common] for l in labels], dtype=float)
        correct = pred == y[None, :]
        m = len(labels)
        top_fig, bottom_fig = fig.subfigures(2, 1, height_ratios=[1.0, 1.2], hspace=0.03)
        ax_a, ax_b, ax_c = top_fig.subplots(1, 3)

        # (a) Jaccard error overlap (diagonal = each model's own error count)
        err = ~correct
        jac = np.full((m, m), np.nan)
        ann = [["–" for _ in range(m)] for _ in range(m)]
        for i in range(m):
            for j in range(m):
                inter = int((err[i] & err[j]).sum())
                union = int((err[i] | err[j]).sum())
                if i == j:
                    ann[i][j] = f"errors\n{inter:,}"
                elif union:
                    jac[i, j] = inter / union
                    ann[i][j] = f"{jac[i, j]:.2f}\n({inter:,})"
        _heatmap(ax_a, jac, labels, labels, cmap="OrRd", annotate=ann, colorbar_label="Jaccard(error sets)", text_size=6.5)
        _panel(ax_a, "a", f"Error Overlap (Jaccard, n∩) · N = {len(common):,}")

        # (b) McNemar
        logp = np.full((m, m), np.nan)
        pann = [["—" for _ in range(m)] for _ in range(m)]
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                pv = _mcnemar_p(y, pred[i], pred[j])
                logp[i, j] = min(10.0, -math.log10(max(pv, 1e-300)))
                pann[i][j] = ("<1e-4" if pv < 1e-4 else f"{pv:.3f}") + ("*" if pv < 0.05 else "")
        _heatmap(ax_b, logp, labels, labels, cmap="PuBu", vmin=0.0, vmax=10.0, annotate=pann,
                 colorbar_label="−log10 p (clipped at 10)", text_size=6.5)
        _panel(ax_b, "b", "Pairwise McNemar p-values (* p < 0.05)")

        # (c) Difficulty spectrum
        k_correct = correct.sum(axis=0)
        ks = np.arange(m + 1)
        n_neg = np.array([int(((k_correct == k) & (y == 0)).sum()) for k in ks])
        n_pos = np.array([int(((k_correct == k) & (y == 1)).sum()) for k in ks])
        ax_c.bar(ks, n_neg, color=_CLASS_COLORS["Normal"], label="normal")
        ax_c.bar(ks, n_pos, bottom=n_neg, color=_CLASS_COLORS["Pothole"], label="pothole")
        for k, a, b in zip(ks, n_neg, n_pos):
            if a + b:
                ax_c.text(k, a + b, f"{a + b:,}", ha="center", va="bottom", fontsize=7)
        ax_c.set_yscale("log")
        ax_c.set_xticks(ks)
        ax_c.set_xticklabels([f"{k}/{m}" for k in ks])
        ax_c.set_xlabel("# models correct")
        ax_c.set_ylabel("Test images (log)")
        ax_c.legend(loc="upper left")
        ax_c.grid(axis="y", alpha=0.3)
        _panel(ax_c, "c", "Difficulty Spectrum")

        # (d) Galleries
        fam = {l: (families or {}).get(l) or model_family(l) for l in labels}
        tr_idx = [i for i, l in enumerate(labels) if fam[l] == "transformer"]
        cnn_idx = [i for i, l in enumerate(labels) if fam[l] == "cnn"]
        mean_prob = prob.mean(axis=0)
        conf_true = np.where(y == 1, mean_prob, 1 - mean_prob)
        groups_g: list[tuple[str, np.ndarray]] = []
        if tr_idx and cnn_idx:
            tr_only = correct[tr_idx].all(axis=0) & (~correct[cnn_idx]).all(axis=0)
            cnn_only = correct[cnn_idx].all(axis=0) & (~correct[tr_idx]).all(axis=0)
            groups_g.append((f"ViT-family-only correct (all {len(tr_idx)} transformers ✓, all {len(cnn_idx)} CNNs ✗; n={int(tr_only.sum())})",
                             np.where(tr_only)[0]))
            groups_g.append((f"CNN-only correct (n={int(cnn_only.sum())})", np.where(cnn_only)[0]))
        all_wrong = np.where(k_correct == 0)[0]
        groups_g.append((f"All {m} models wrong — hardest samples (n={len(all_wrong)})", all_wrong))
        cols = max(1, int(gallery_per_row))
        group_figs = bottom_fig.subfigures(len(groups_g), 1, hspace=0.02)
        group_figs = list(np.atleast_1d(group_figs))
        for gi, ((gname, idx_arr), gfig) in enumerate(zip(groups_g, group_figs)):
            gfig.suptitle(("(d) " if gi == 0 else "") + gname, fontsize=10, fontweight="bold", x=0.005, ha="left")
            idx = sorted(idx_arr.tolist(), key=lambda t: (conf_true[t], common[t]))[:cols]
            axes = gfig.subplots(1, cols, squeeze=False)[0]
            for ci, ax in enumerate(axes):
                if ci >= len(idx):
                    if ci == 0:
                        _empty_panel(ax, "none")
                    else:
                        ax.set_axis_off()
                    continue
                t = idx[ci]
                row = maps[labels[0]][common[t]]
                img = _load_rgb(data_dir, common[t], max_side=320) if data_dir is not None else None
                cap = f"{'pothole' if y[t] == 1 else 'normal'} · mean p = {mean_prob[t]:.2f}\n{_tags(row)}"
                _image_axis(ax, img, cap, fontsize=7, title_color="#b91c1c" if y[t] == 1 else "#1d4ed8")
        return _finalize_suite(plt, fig, output_path, show, dpi)


# ---------------------------------------------------------------------------
# Suite 10 - Environment & pothole-size sensitivity
# ---------------------------------------------------------------------------


def _subset_f1_fpr(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    f1 = _f1(y, pred) if (y == 1).any() else float("nan")
    neg = y == 0
    fpr = float((pred[neg] == 1).mean()) if neg.any() else float("nan")
    return f1, fpr


def plot_suite10_env_and_size_sensitivity(
    metrics_by_run: Mapping[str, Mapping[str, Any]],
    output_path: Path | str | None = None,
    *,
    predictions_by_run: Mapping[str, Any] | None = None,
    manifest_records: Sequence[Any] | None = None,
    primary: str | None = None,
    dpi: int = 300,
    show: bool = False,
) -> Path | None:
    """(a) AIHub env F1/FPR heatmaps (b) area-quintile recall (c) pothole-count recall (d) domain-gap dumbbell."""
    metrics_by_run = {str(k): (v or {}) for k, v in (metrics_by_run or {}).items()}
    preds = _normalize_preds_by_run(predictions_by_run, manifest_records)
    labels = list(dict.fromkeys(list(metrics_by_run) + list(preds)))
    colors = _model_colors(labels)
    slices = {l: _slices_for(metrics_by_run.get(l), preds.get(l)) for l in labels}
    if primary is None and labels:
        scored = [(l, _overall_f1(metrics_by_run.get(l), preds.get(l))) for l in labels]
        scored = [(l, f) for l, f in scored if f is not None]
        primary = max(scored, key=lambda lf: lf[1])[0] if scored else labels[0]

    plt = _get_pyplot(show=show)
    with plt.rc_context(_SUITE_RC):
        fig = _new_figure(plt, (21, 15))
        fig.suptitle("Suite 10 · Environment & Pothole-Size Sensitivity (auxiliary slices)")
        if not labels:
            _empty_panel(fig.add_subplot(1, 1, 1), "No metrics available")
            return _finalize_suite(plt, fig, output_path, show, dpi)
        _figure_model_legend(fig, labels, colors)
        gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0])

        # (a) Environment heatmaps (marginal F1 / FPR per model + joint map for primary model)
        sub = gs[0, :].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.15])
        env_keys = ("weather", "daytime", "road_type")
        env_rows: list[tuple[str, str]] = []
        for l in labels:
            env = _dig(slices[l], "aihub_env") or {}
            for key in env_keys:
                for v in (env.get(key) or {}):
                    if (key, str(v)) not in env_rows:
                        env_rows.append((key, str(v)))
        env_rows.sort(key=lambda kv: (env_keys.index(kv[0]), kv[1]))
        ax_f1 = fig.add_subplot(sub[0, 0])
        ax_fpr = fig.add_subplot(sub[0, 1])
        if env_rows:
            row_names = [f"{k} = {v}" for k, v in env_rows]
            f1m = np.array([[_nan(_dig(slices[l], "aihub_env", k, v, "f1")) for l in labels] for k, v in env_rows])
            fprm = np.array([[_nan(_dig(slices[l], "aihub_env", k, v, "normal_fpr")) for l in labels] for k, v in env_rows])
            _heatmap(ax_f1, f1m, row_names, labels, cmap="YlGnBu", colorbar_label="F1", text_size=6.5)
            _panel(ax_f1, "a", "AIHub F1 by environment")
            vmax = float(np.nanmax(fprm)) if np.isfinite(fprm).any() else 1.0
            _heatmap(ax_fpr, fprm, row_names, labels, cmap="OrRd", vmin=0.0, vmax=max(0.05, vmax),
                     colorbar_label="Normal FPR", text_size=6.5)
            ax_fpr.set_title("AIHub Normal FPR by environment", loc="left")
        else:
            _empty_panel(ax_f1, "AIHub environment slices unavailable", letter="a", title="AIHub F1 by environment")
            ax_fpr.set_axis_off()
        ax_joint = fig.add_subplot(sub[0, 2])
        prim_rows = [r for r in preds.get(primary or "", []) if r.get("source") == "aihub"
                     and r.get("weather") and r.get("daytime") and r.get("road_type")]
        if prim_rows:
            wd = sorted({(str(r["weather"]), str(r["daytime"])) for r in prim_rows})
            rt = sorted({str(r["road_type"]) for r in prim_rows})
            y_all, _p_all, pred_all = _arrays(prim_rows)
            keys = [(str(r["weather"]), str(r["daytime"]), str(r["road_type"])) for r in prim_rows]
            mat = np.full((len(wd), len(rt)), np.nan)
            ann = [["–" for _ in rt] for _ in wd]
            for i, (w_, d_) in enumerate(wd):
                for j, rtv in enumerate(rt):
                    mask = np.array([k == (w_, d_, rtv) for k in keys])
                    if mask.any():
                        f1v, fprv = _subset_f1_fpr(y_all[mask], pred_all[mask])
                        mat[i, j] = f1v
                        ann[i][j] = (f"F1 {f1v:.2f}" if np.isfinite(f1v) else "F1 –") + \
                                    (f"\nFPR {fprv:.2f}" if np.isfinite(fprv) else "") + f"\nn={int(mask.sum())}"
            _heatmap(ax_joint, mat, [f"{w_} · {d_}" for w_, d_ in wd], rt, cmap="YlGnBu", annotate=ann,
                     colorbar_label="F1", text_size=6)
            ax_joint.set_title(f"{primary}: weather·daytime × road type", loc="left")
        else:
            _empty_panel(ax_joint, "Joint heatmap needs test_predictions.csv\nenriched with manifest metadata")
            ax_joint.set_title("Weather·daytime × road type", loc="left")

        # (b) Area quintile recall
        ax_q = fig.add_subplot(gs[1, 0])
        qkeys = ("Q1", "Q2", "Q3", "Q4", "Q5")
        ref_q = None
        for l in labels:
            q = _dig(slices[l], "pothole_area_quintiles") or {}
            vals = [_sf(_dig(q, k, "recall")) for k in qkeys]
            if not any(v is not None for v in vals):
                continue
            ref_q = ref_q or q
            low = l.lower()
            strong = "384" in low or "bbox" in low or low.strip() in ("vit-b/16", "vit_b16_full")
            ax_q.plot(range(1, 6), [_nan(v) for v in vals], marker="o", ms=4, lw=2.4 if strong else 1.1,
                      alpha=1.0 if strong else 0.55, color=colors[l], label=l if strong else None, zorder=3 if strong else 2)
        if ref_q is not None:
            ticks = []
            for k in qkeys:
                lo, hi = _sf(_dig(ref_q, k, "min")), _sf(_dig(ref_q, k, "max"))
                ticks.append(f"{k}\n{lo:.4f}–{hi:.4f}" if lo is not None and hi is not None else k)
            ax_q.set_xticks(range(1, 6))
            ax_q.set_xticklabels(ticks, fontsize=7)
            ax_q.set(xlabel="Pothole area-ratio quintile (small → large)", ylabel="Recall", ylim=(0, 1.05))
            if ax_q.get_legend_handles_labels()[0]:
                ax_q.legend(loc="lower right", title="bold: 224px / 384px / BBox crop", title_fontsize=7)
            ax_q.grid(alpha=0.3)
            _panel(ax_q, "b", "Recall by Pothole-Size Quintile")
        else:
            _empty_panel(ax_q, "Area-quintile slices unavailable", letter="b", title="Recall by Size Quintile")

        # (c) Pothole count recall
        ax_c = fig.add_subplot(gs[1, 1])
        ckeys = ("1", "2", "3+")
        cnt = {l: [_sf(_dig(slices[l], "pothole_count_bins", k, "recall")) for k in ckeys] for l in labels}
        cnt = {l: v for l, v in cnt.items() if any(x is not None for x in v)}
        if cnt:
            first = next(iter(cnt))
            groups = [_count_tick(f"{k} pothole{'' if k == '1' else 's'}", _dig(slices[first], "pothole_count_bins", k, "count"))
                      for k in ckeys]
            _grouped_bars(ax_c, groups, cnt, colors)
            ax_c.set(ylabel="Recall", ylim=(0, 1.05))
            ax_c.grid(axis="y", alpha=0.3)
            _panel(ax_c, "c", "Recall by Pothole Count")
        else:
            _empty_panel(ax_c, "Pothole-count slices unavailable", letter="c", title="Recall by Pothole Count")

        # (d) Domain gap dumbbell
        ax_d = fig.add_subplot(gs[1, 2])
        pairs = []
        for l in labels:
            a = _sf(_dig(metrics_by_run.get(l), "test", "by_source", "aihub", "f1"))
            r = _sf(_dig(metrics_by_run.get(l), "test", "by_source", "rdd2022", "f1"))
            rows = preds.get(l)
            if (a is None or r is None) and rows:
                y_l, _p, pr_l = _arrays(rows)
                src = np.asarray([row.get("source") for row in rows])
                if a is None and (src == "aihub").any():
                    a = _f1(y_l[src == "aihub"], pr_l[src == "aihub"])
                if r is None and (src == "rdd2022").any():
                    r = _f1(y_l[src == "rdd2022"], pr_l[src == "rdd2022"])
            if a is not None and r is not None:
                pairs.append((l, a, r))
        if pairs:
            pairs.sort(key=lambda t: abs(t[1] - t[2]), reverse=True)
            yv = np.arange(len(pairs))
            for yi, (l, a, r) in zip(yv, pairs):
                ax_d.plot([a, r], [yi, yi], color="#d1d5db", lw=3, zorder=1)
                ax_d.scatter([a], [yi], color=_SOURCE_COLORS["aihub"], s=55, zorder=3, label="AIHub" if yi == 0 else None)
                ax_d.scatter([r], [yi], color=_SOURCE_COLORS["rdd2022"], s=55, zorder=3, label="RDD2022" if yi == 0 else None)
                ax_d.text(max(a, r) + 0.01, yi, f"Δ = {a - r:+.3f}", va="center", fontsize=7.5)
            ax_d.set_yticks(yv)
            ax_d.set_yticklabels([p[0] for p in pairs])
            for tick, (l, _a, _r) in zip(ax_d.get_yticklabels(), pairs):
                tick.set_color(colors[l])
            ax_d.invert_yaxis()
            ax_d.set_xlim(max(0.0, min(min(a, r) for _, a, r in pairs) - 0.05), 1.1)
            ax_d.set_xlabel("Test F1 (t = 0.5)")
            ax_d.legend(loc="lower left")
            ax_d.grid(axis="x", alpha=0.3)
            _panel(ax_d, "d", "Domain Gap: AIHub ↔ RDD2022 F1")
        else:
            _empty_panel(ax_d, "Per-source F1 unavailable", letter="d", title="Domain Gap")
        return _finalize_suite(plt, fig, output_path, show, dpi)


# ---------------------------------------------------------------------------
# Suite 11 - Same-image multi-model XAI + training dynamics
# ---------------------------------------------------------------------------

ANCHOR_TITLES = {
    "pothole_aihub": "Pothole · AIHub",
    "pothole_rdd": "Pothole · RDD2022",
    "pothole_small": "Pothole · small/distant",
    "pothole_large": "Pothole · large",
    "normal_manhole": "Normal · Manhole",
    "normal_filled": "Normal · Filled pothole",
    "normal_crack": "Normal · Crack",
    "normal_plain_rdd": "Normal · plain road (RDD)",
}


def plot_suite11_six_model_xai_and_dynamics(
    anchor_xai_rows: Sequence[Mapping[str, Any]],
    histories_by_run: Mapping[str, Any] | None = None,
    output_path: Path | str | None = None,
    *,
    max_models: int = 6,
    dpi: int = 300,
    show: bool = False,
) -> Path | None:
    """Same-image saliency for up to 6 models side by side + LR schedule and train–val overfitting gaps.

    ``anchor_xai_rows``: ``[{"category", "path", "image": HxWx3, "models": {label: explain_image() result}}]``.
    """
    rows = [dict(r) for r in (anchor_xai_rows or []) if r]
    model_names: list[str] = []
    for r in rows:
        for name in (r.get("models") or {}):
            if str(name) not in model_names:
                model_names.append(str(name))
    model_names = model_names[: max(1, int(max_models))]
    histories: dict[str, list[dict[str, float]]] = {}
    for name, hist in (histories_by_run or {}).items():
        try:
            histories[str(name)] = _normalize_single_run(hist)
        except Exception:
            continue
    colors = _model_colors(list(dict.fromkeys(model_names + list(histories))))

    plt = _get_pyplot(show=show)
    with plt.rc_context(_SUITE_RC):
        n_rows = max(1, len(rows))
        ncols = 1 + max(1, len(model_names))
        fig = _new_figure(plt, (max(2.9 * ncols + 0.5, 16.0), 3.1 * n_rows + 4.8))
        fig.suptitle("Suite 11 · Same-Image Multi-Model XAI Comparison & Training Dynamics")
        subfigs = fig.subfigures(2, 1, height_ratios=[3.1 * n_rows, 4.3], hspace=0.03)
        top = subfigs[0]
        if rows and model_names:
            axes = top.subplots(n_rows, ncols, squeeze=False)
            for i, row in enumerate(rows):
                img = row.get("image")
                rgb = _to_display_image(img) if img is not None else None
                cat = str(row.get("category", ""))
                caption = f"{'(a) ' if i == 0 else ''}{ANCHOR_TITLES.get(cat, cat)}\n{_short_path(str(row.get('path', '')))}"
                _image_axis(axes[i, 0], rgb, caption, fontsize=8)
                models = row.get("models") or {}
                for j, name in enumerate(model_names):
                    ax = axes[i, j + 1]
                    res = models.get(name)
                    if not res or res.get("saliency") is None:
                        _image_axis(ax, None, f"{name}\n(not available)", fontsize=8)
                        continue
                    prob = _sf(res.get("prob_pothole"))
                    cap = f"{name}\n{res.get('saliency_method', '')}" + (f" · p={prob:.2f}" if prob is not None else "")
                    _image_axis(ax, _xai_overlay(rgb, res.get("saliency")), cap, fontsize=7.5,
                                title_color=colors.get(name, "#111827"))
        else:
            _empty_panel(top.subplots(1, 1), "No anchor XAI results (best.pth / anchors / images missing)",
                         letter="a", title="Same-image XAI")

        ax_lr, ax_acc, ax_loss = subfigs[1].subplots(1, 3)
        have_lr = any("lr" in r for h in histories.values() for r in h)
        for name, hist in histories.items():
            ep = [r.get("epoch", k + 1) for k, r in enumerate(hist)]
            col = colors.get(name, "#6b7280")
            if have_lr and any("lr" in r for r in hist):
                ax_lr.plot(ep, [r.get("lr", np.nan) for r in hist], color=col, lw=1.5, marker="o", ms=2.5, label=name)
            if any("train_accuracy" in r and "val_accuracy" in r for r in hist):
                ax_acc.plot(ep, [r.get("train_accuracy", np.nan) - r.get("val_accuracy", np.nan) for r in hist],
                            color=col, lw=1.5, label=name)
            if any("train_loss" in r and "val_loss" in r for r in hist):
                ax_loss.plot(ep, [r.get("val_loss", np.nan) - r.get("train_loss", np.nan) for r in hist],
                             color=col, lw=1.5, label=name)
        if have_lr:
            positive = [r["lr"] for h in histories.values() for r in h if "lr" in r and r["lr"] > 0]
            if positive:
                ax_lr.set_yscale("log")
            ax_lr.set(xlabel="Epoch", ylabel="Learning rate")
            ax_lr.grid(alpha=0.3, which="both")
            ax_lr.legend(fontsize=6.5, ncol=2 if len(histories) > 5 else 1)
            _panel(ax_lr, "b", "LR schedule (warmup + cosine; logged per epoch)")
        else:
            _empty_panel(ax_lr, "lr column not recorded in history.csv", letter="b", title="LR schedule")
        for ax, letter, ttl, ylab in ((ax_acc, "c", "Overfitting gap: train_acc − val_acc", "Accuracy gap"),
                                      (ax_loss, "d", "Overfitting gap: val_loss − train_loss", "Loss gap")):
            if ax.lines:
                ax.axhline(0.0, color="#9ca3af", lw=0.8, ls=":")
                ax.set(xlabel="Epoch", ylabel=ylab)
                ax.grid(alpha=0.3)
                _panel(ax, letter, ttl)
            else:
                _empty_panel(ax, "history.csv not available", letter=letter, title=ttl)
        return _finalize_suite(plt, fig, output_path, show, dpi)

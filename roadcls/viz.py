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

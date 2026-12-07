"""Binary classification metrics, grouped source evaluation, best-model selection, and threshold tuning."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

from roadcls.config import CLASSES, POSITIVE_LABEL


def _to_1d_array(values: Any, *, dtype: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    elif not isinstance(values, (np.ndarray, list, tuple)):
        values = list(values)
    arr = np.asarray(values, dtype=dtype)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim > 1:
        arr = arr.ravel()
    return arr


def compute_binary_metrics(
    y_true: Any,
    y_pred: Any,
    classes: Sequence[str] = CLASSES,
    positive: int = POSITIVE_LABEL,
) -> dict[str, Any]:
    """Compute binary classification metrics with rows=true [0, 1], cols=pred [0, 1]."""
    classes_list = list(classes)
    if len(classes_list) != 2:
        raise ValueError(f"Expected 2 classes, got {len(classes_list)}: {classes_list!r}")
    if positive not in (0, 1):
        raise ValueError(f"positive label index must be 0 or 1, got {positive!r}")

    yt = _to_1d_array(y_true, dtype=int)
    yp = _to_1d_array(y_pred, dtype=int)
    if len(yt) != len(yp):
        raise ValueError(f"y_true ({len(yt)}) and y_pred ({len(yp)}) must have equal length.")

    count = int(len(yt))
    warnings: list[str] = []

    if count == 0:
        warnings.append("No samples to evaluate.")
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "confusion_matrix": [[0, 0], [0, 0]],
            "classes": classes_list,
            "positive": classes_list[positive],
            "count": 0,
            "class_counts": {classes_list[0]: 0, classes_list[1]: 0},
            "warnings": warnings,
        }

    bad_true = set(np.unique(yt).tolist()) - {0, 1}
    bad_pred = set(np.unique(yp).tolist()) - {0, 1}
    if bad_true:
        raise ValueError(f"y_true contains invalid label(s): {sorted(bad_true)}")
    if bad_pred:
        raise ValueError(f"y_pred contains invalid label(s): {sorted(bad_pred)}")

    c00 = int(((yt == 0) & (yp == 0)).sum())
    c01 = int(((yt == 0) & (yp == 1)).sum())
    c10 = int(((yt == 1) & (yp == 0)).sum())
    c11 = int(((yt == 1) & (yp == 1)).sum())

    n0 = c00 + c01
    n1 = c10 + c11
    if n0 == 0:
        warnings.append(f"Only class {classes_list[1]!r} present in y_true; missing {classes_list[0]!r}.")
    if n1 == 0:
        warnings.append(f"Only class {classes_list[0]!r} present in y_true; missing {classes_list[1]!r}.")

    accuracy = float((c00 + c11) / count)
    if positive == 1:
        tp, fp, fn = c11, c01, c10
    else:
        tp, fp, fn = c00, c10, c01

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": [[c00, c01], [c10, c11]],
        "classes": classes_list,
        "positive": classes_list[positive],
        "count": count,
        "class_counts": {classes_list[0]: n0, classes_list[1]: n1},
        "warnings": warnings,
    }


def compute_grouped_metrics(
    y_true: Any,
    y_pred: Any,
    sources: Sequence[str],
    classes: Sequence[str] = CLASSES,
    positive: int = POSITIVE_LABEL,
) -> dict[str, Any]:
    """Compute overall metrics and per-source breakdown."""
    yt = _to_1d_array(y_true, dtype=int)
    yp = _to_1d_array(y_pred, dtype=int)
    src_list = list(sources)
    if not (len(yt) == len(yp) == len(src_list)):
        raise ValueError(
            f"Length mismatch: y_true={len(yt)}, y_pred={len(yp)}, sources={len(src_list)}"
        )

    overall = compute_binary_metrics(yt, yp, classes=classes, positive=positive)
    by_source: dict[str, dict[str, Any]] = {}
    src_arr = np.asarray(src_list, dtype=object)
    for src in sorted(set(src_list)):
        mask = src_arr == src
        by_source[src] = compute_binary_metrics(
            yt[mask], yp[mask], classes=classes, positive=positive
        )

    return {
        "overall": overall,
        "by_source": by_source,
    }


def is_better_best(
    val_f1: float,
    val_loss: float,
    best_f1: float | None,
    best_val_loss: float | None,
) -> bool:
    """Return True if (val_f1, val_loss) beats the current best (higher F1, then lower loss)."""
    if math.isnan(val_f1) or math.isnan(val_loss):
        return False
    if best_f1 is None:
        return True
    if val_f1 > best_f1 + 1e-12:
        return True
    if abs(val_f1 - best_f1) <= 1e-12:
        if best_val_loss is None:
            return True
        return val_loss < best_val_loss
    return False


def select_threshold_on_val(
    y_true: Any,
    probs_pos: Any,
    thresholds: Iterable[float] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Sweep probability thresholds on validation data to maximize positive-class F1."""
    yt = _to_1d_array(y_true, dtype=int)
    probs = _to_1d_array(probs_pos, dtype=float)
    if len(yt) != len(probs):
        raise ValueError(f"y_true ({len(yt)}) and probs_pos ({len(probs)}) must have equal length.")
    if len(yt) == 0:
        raise ValueError("Cannot select threshold on empty validation set.")
    if not np.all(np.isfinite(probs)):
        raise ValueError("probs_pos contains non-finite values.")

    if thresholds is None:
        cand_thresholds = [round(0.05 * i, 4) for i in range(1, 20)]
    else:
        cand_thresholds = [float(t) for t in thresholds]
        if not cand_thresholds:
            raise ValueError("thresholds must not be empty.")
        for t in cand_thresholds:
            if not math.isfinite(t) or not (0.0 <= t <= 1.0):
                raise ValueError(f"Threshold must be in [0.0, 1.0], got {t!r}")

    best_threshold = cand_thresholds[0]
    best_metrics: dict[str, Any] = {}
    best_key: tuple[float, float, float] | None = None

    for t in cand_thresholds:
        yp = (probs >= t).astype(int)
        metrics = compute_binary_metrics(yt, yp, classes=CLASSES, positive=POSITIVE_LABEL)
        score_key = (
            round(metrics["f1"], 12),
            round(metrics["accuracy"], 12),
            -abs(t - 0.5),
        )
        if best_key is None or score_key > best_key:
            best_key = score_key
            best_threshold = t
            best_metrics = metrics

    return float(best_threshold), best_metrics

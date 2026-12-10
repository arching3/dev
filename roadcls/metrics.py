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


# ---------------------------------------------------------------------------
# Auxiliary measurement utilities (visualization / interpretation only).
# Model selection remains overall integrated F1 via is_better_best().
# ---------------------------------------------------------------------------


def _get_field(rec: Any, name: str, default: Any = None) -> Any:
    """Read a field from a ManifestRecord-like object or a dict."""
    if isinstance(rec, dict):
        return rec.get(name, default)
    return getattr(rec, name, default)


def _average_precision(yt: np.ndarray, scores: np.ndarray) -> float:
    """Average precision (sum (R_n - R_{n-1}) * P_n), tie-aware like sklearn."""
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    y = yt[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(y) - 1]
    tps = np.cumsum(y)[idx].astype(float)
    fps = (1 + idx) - tps
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    prev_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev_recall) * precision))


def _roc_auc(yt: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC via average-rank (Mann-Whitney U), tie-aware."""
    n_pos = int(yt.sum())
    n_neg = len(yt) - n_pos
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[yt == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def compute_prob_metrics(y_true: Any, probs_pos: Any, *, n_bins: int = 15) -> dict[str, Any]:
    """Threshold-independent metrics: PR-AUC (AP), ROC-AUC, ECE and reliability bins."""
    yt = _to_1d_array(y_true, dtype=int)
    probs = _to_1d_array(probs_pos, dtype=float)
    if len(yt) != len(probs):
        raise ValueError(f"y_true ({len(yt)}) and probs_pos ({len(probs)}) must have equal length.")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins!r}")
    count = int(len(yt))
    warnings: list[str] = []
    result: dict[str, Any] = {
        "pr_auc": None,
        "roc_auc": None,
        "ece": 0.0,
        "reliability_bins": [],
        "count": count,
        "warnings": warnings,
    }
    if count == 0:
        warnings.append("No samples to evaluate.")
        return result
    if not np.all(np.isfinite(probs)):
        raise ValueError("probs_pos contains non-finite values.")
    bad = set(np.unique(yt).tolist()) - {0, 1}
    if bad:
        raise ValueError(f"y_true contains invalid label(s): {sorted(bad)}")

    n_pos = int(yt.sum())
    n_neg = count - n_pos
    if n_pos == 0:
        warnings.append("No positive samples in y_true; PR-AUC undefined.")
    else:
        result["pr_auc"] = _average_precision(yt, probs)
    if n_pos == 0 or n_neg == 0:
        warnings.append("Only one class present in y_true; ROC-AUC undefined.")
    else:
        result["roc_auc"] = _roc_auc(yt, probs)

    clipped = np.clip(probs, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.minimum((clipped * n_bins).astype(int), n_bins - 1)
    correct = (yt == 1).astype(float)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        mask = bin_idx == b
        cnt = int(mask.sum())
        if cnt > 0:
            conf = float(clipped[mask].mean())
            acc = float(correct[mask].mean())
            gap = abs(acc - conf)
            ece += cnt / count * gap
        else:
            conf = acc = gap = 0.0
        bins.append({
            "bin_idx": b,
            "lower": float(edges[b]),
            "upper": float(edges[b + 1]),
            "count": cnt,
            "avg_confidence": conf,
            "avg_accuracy": acc,
            "gap": gap,
        })
    result["ece"] = float(ece)
    result["reliability_bins"] = bins
    return result


def _normal_fpr(metrics: dict[str, Any]) -> float | None:
    (tn, fp), _ = metrics["confusion_matrix"]
    return float(fp / (tn + fp)) if (tn + fp) > 0 else None


def _group_metrics(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    m = compute_binary_metrics(yt[mask], yp[mask])
    m["normal_fpr"] = _normal_fpr(m)
    return m


def _recall_block(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    cnt = int(mask.sum())
    tp = int(((yp == 1) & mask).sum())
    return {"count": cnt, "tp": tp, "fn": cnt - tp, "recall": float(tp / cnt) if cnt else None}


def compute_slice_metrics(
    records: Sequence[Any],
    y_true: Any,
    y_pred: Any,
    probs_pos: Any | None = None,
) -> dict[str, Any]:
    """Slice metrics (hard negatives, pothole size/count, environment, RDD countries)."""
    yt = _to_1d_array(y_true, dtype=int)
    yp = _to_1d_array(y_pred, dtype=int)
    recs = list(records)
    if not (len(recs) == len(yt) == len(yp)):
        raise ValueError(f"Length mismatch: records={len(recs)}, y_true={len(yt)}, y_pred={len(yp)}")
    if probs_pos is not None:
        pp = _to_1d_array(probs_pos, dtype=float)
        if len(pp) != len(yt):
            raise ValueError(f"probs_pos ({len(pp)}) must match y_true ({len(yt)}).")

    def col(name: str) -> list[Any]:
        return [_get_field(r, name) for r in recs]

    source = col("source")
    is_aihub = np.array([s == "aihub" for s in source], dtype=bool)
    is_rdd = np.array([s == "rdd2022" for s in source], dtype=bool)

    # AIHub hard negatives
    hard: dict[str, Any] = {}
    for key, field in (("manhole", "has_manhole"), ("filled", "has_filled"), ("crack", "has_crack")):
        flag = np.array([v is not None and bool(v) for v in col(field)], dtype=bool)
        mask = is_aihub & (yt == 0) & flag
        cnt = int(mask.sum())
        fp = int(((yp == 1) & mask).sum())
        hard[key] = {"count": cnt, "fp": fp, "tn": cnt - fp, "fpr": float(fp / cnt) if cnt else None}

    # Pothole area bins / quintiles
    areas = col("max_pothole_area_ratio")
    has_area = np.array([a is not None for a in areas], dtype=bool)
    area_vals = np.array([float(a) if a is not None else np.nan for a in areas])
    pos_area = (yt == 1) & has_area
    area_bins = {
        "<0.001": pos_area & (area_vals < 0.001),
        "0.001_0.005": pos_area & (area_vals >= 0.001) & (area_vals < 0.005),
        ">=0.005": pos_area & (area_vals >= 0.005),
    }
    area_out = {k: _recall_block(yt, yp, m) for k, m in area_bins.items()}

    quint: dict[str, Any] = {}
    idxs = np.where(pos_area)[0]
    if len(idxs) > 0:
        order = idxs[np.argsort(area_vals[idxs], kind="mergesort")]
        chunks = np.array_split(order, 5)
    else:
        chunks = [np.array([], dtype=int)] * 5
    for q, chunk in enumerate(chunks, start=1):
        mask = np.zeros(len(yt), dtype=bool)
        mask[chunk] = True
        block = _recall_block(yt, yp, mask)
        block = {
            "min": float(area_vals[chunk].min()) if len(chunk) else None,
            "max": float(area_vals[chunk].max()) if len(chunk) else None,
            **block,
        }
        quint[f"Q{q}"] = block

    # Pothole count bins
    counts = col("pothole_count")
    has_cnt = np.array([c is not None for c in counts], dtype=bool)
    cnt_vals = np.array([int(c) if c is not None else -1 for c in counts])
    pos_cnt = (yt == 1) & has_cnt
    count_out = {
        "1": _recall_block(yt, yp, pos_cnt & (cnt_vals == 1)),
        "2": _recall_block(yt, yp, pos_cnt & (cnt_vals == 2)),
        "3+": _recall_block(yt, yp, pos_cnt & (cnt_vals >= 3)),
    }

    # AIHub environment
    env: dict[str, dict[str, Any]] = {}
    for key in ("weather", "daytime", "road_type"):
        vals = col(key)
        env[key] = {}
        for v in sorted({v for v in vals if v is not None and str(v) != ""}, key=str):
            mask = is_aihub & np.array([x == v for x in vals])
            env[key][str(v)] = _group_metrics(yt, yp, mask)

    # RDD by country
    countries = col("country")
    rdd: dict[str, Any] = {}
    for c in sorted({c for c, r in zip(countries, is_rdd) if r and c is not None and str(c) != ""}, key=str):
        mask = is_rdd & np.array([x == c for x in countries])
        rdd[str(c)] = _group_metrics(yt, yp, mask)

    return {
        "aihub_hard_negatives": hard,
        "pothole_area_bins": area_out,
        "pothole_area_quintiles": quint,
        "pothole_count_bins": count_out,
        "aihub_env": env,
        "rdd_by_country": rdd,
        "count": int(len(yt)),
    }


def bootstrap_f1_ci(
    y_true: Any,
    y_pred: Any,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 123,
    positive: int = POSITIVE_LABEL,
) -> dict[str, Any]:
    """Percentile bootstrap CI of positive-class F1 over resampled (y_true, y_pred) pairs."""
    yt = _to_1d_array(y_true, dtype=int)
    yp = _to_1d_array(y_pred, dtype=int)
    if len(yt) != len(yp):
        raise ValueError(f"y_true ({len(yt)}) and y_pred ({len(yp)}) must have equal length.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot!r}")
    n = int(len(yt))
    point = compute_binary_metrics(yt, yp, positive=positive)["f1"] if n else 0.0
    if n == 0:
        return {"f1": 0.0, "ci_low": 0.0, "ci_high": 0.0, "alpha": float(alpha), "n_boot": int(n_boot), "count": 0}

    rng = np.random.default_rng(seed)
    t = (yt == positive).astype(np.int64)
    p = (yp == positive).astype(np.int64)
    tp_i = t * p
    fp_i = (1 - t) * p
    fn_i = t * (1 - p)
    f1s = np.empty(n_boot, dtype=float)
    chunk = max(1, min(n_boot, 2_000_000 // max(n, 1)))
    for start in range(0, n_boot, chunk):
        stop = min(n_boot, start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        tp = tp_i[idx].sum(axis=1)
        fp = fp_i[idx].sum(axis=1)
        fn = fn_i[idx].sum(axis=1)
        denom = 2 * tp + fp + fn
        f1s[start:stop] = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    lo, hi = np.quantile(f1s, [alpha / 2.0, 1.0 - alpha / 2.0])
    lo = float(min(lo, point))
    hi = float(max(hi, point))
    return {
        "f1": float(point),
        "ci_low": max(0.0, lo),
        "ci_high": min(1.0, hi),
        "alpha": float(alpha),
        "n_boot": int(n_boot),
        "count": n,
    }


def mcnemar_test(y_true: Any, pred_a: Any, pred_b: Any) -> dict[str, Any]:
    """McNemar test on paired correctness (exact binomial if b+c < 25, else chi2 w/ continuity)."""
    yt = _to_1d_array(y_true, dtype=int)
    pa = _to_1d_array(pred_a, dtype=int)
    pb = _to_1d_array(pred_b, dtype=int)
    if not (len(yt) == len(pa) == len(pb)):
        raise ValueError(f"Length mismatch: y_true={len(yt)}, pred_a={len(pa)}, pred_b={len(pb)}")
    b = int(((pa == yt) & (pb != yt)).sum())
    c = int(((pa != yt) & (pb == yt)).sum())
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "statistic": 0.0, "p_value": 1.0, "exact": True}
    if n < 25:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
        return {"b": b, "c": c, "statistic": float(k), "p_value": float(min(1.0, 2.0 * tail)), "exact": True}
    stat = (abs(b - c) - 1) ** 2 / n
    return {"b": b, "c": c, "statistic": float(stat), "p_value": float(math.erfc(math.sqrt(stat / 2.0))), "exact": False}

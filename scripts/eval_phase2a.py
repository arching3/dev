"""Stage 2A (D12): Zero-training Post-hoc Temperature Scaling, Multi-Scale TTA & Ensembles.

Fits a scalar temperature T on DS-02 val logits ONLY (zero OOD leakage), evaluates
Raw vs Temp-Scaled vs 4-View Multi-Scale TTA vs Complementary Heterogeneous Ensembles
on both DS-02 Test (n=9,443) and the frozen External OOD set (images/, n=93).

Examples:
    python scripts/eval_phase2a.py --device cuda --dataset-id a8fb76ea07fe125dd5ba6c1b864585b280a7f57ff5b457d65423c25b0806955e
    python scripts/eval_phase2a.py --device cuda --keys swin_base_ood_full vit_b16_384_ood_full yolo11m_seg_ood_full --output-dir docs/research/phase2b_post
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roadcls.config import POSITIVE_LABEL, get_device
from roadcls.metrics import (
    bootstrap_f1_ci,
    compute_binary_metrics,
    compute_prob_metrics,
    select_threshold_on_val,
)
from roadcls.predict import Predictor, load_predictor
from scripts.eval_ood import SUBGROUP_ORDER, apply_portrait_road_crop, load_ood_manifest
from scripts.generate_figures import discover_runs

DEFAULT_PHASE2A_KEYS = ("swin_base_full", "vit_b16_384", "yolo11m_seg_full")
TTA_VIEW_NAMES = ("full", "hflip", "road_square", "center_zoom")


def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Pure calibration & TTA math (fully unit-testable offline)
# ---------------------------------------------------------------------------


def binary_nll_from_logits(logits: np.ndarray, y_true: np.ndarray, temperature: float = 1.0) -> float:
    """Exact mean cross-entropy NLL for (N, 2) logits scaled by temperature > 0."""
    t = max(float(temperature), 1e-6)
    z = np.asarray(logits, dtype=np.float64) / t
    y = np.asarray(y_true, dtype=np.int64)
    z_max = np.max(z, axis=1, keepdims=True)
    log_sum_exp = z_max[:, 0] + np.log(np.sum(np.exp(z - z_max), axis=1))
    correct_logit = z[np.arange(len(y)), y]
    return float(np.mean(log_sum_exp - correct_logit))


def fit_temperature(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    t_min: float = 0.05,
    t_max: float = 25.0,
) -> dict[str, float]:
    """Deterministically minimize NLL over T in [t_min, t_max] (log-grid + golden-section)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if z.ndim != 2 or z.shape[1] != 2 or len(z) != len(y) or len(y) == 0:
        raise ValueError(f"Expected logits (N, 2) and matching y_true (N,), got {z.shape}, {y.shape}")

    nll_before = binary_nll_from_logits(z, y, 1.0)
    log_grid = np.linspace(math.log(t_min), math.log(t_max), 241)
    losses = [binary_nll_from_logits(z, y, math.exp(float(lv))) for lv in log_grid]
    bi = int(np.argmin(losses))
    lo = float(log_grid[max(0, bi - 1)])
    hi = float(log_grid[min(len(log_grid) - 1, bi + 1)])

    # Golden-section refinement on log(T) for sub-1e-5 precision without SciPy.
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = binary_nll_from_logits(z, y, math.exp(c))
    fd = binary_nll_from_logits(z, y, math.exp(d))
    for _ in range(45):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = binary_nll_from_logits(z, y, math.exp(c))
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = binary_nll_from_logits(z, y, math.exp(d))

    best_t = math.exp(0.5 * (lo + hi))
    nll_after = binary_nll_from_logits(z, y, best_t)
    return {
        "temperature": float(best_t),
        "val_nll_raw": float(nll_before),
        "val_nll_calibrated": float(nll_after),
    }


def softmax_pos_prob(logits: np.ndarray, temperature: float = 1.0, pos_idx: int = POSITIVE_LABEL) -> np.ndarray:
    """Return positive-class probability vector from (N, 2) logits at given temperature."""
    t = max(float(temperature), 1e-6)
    z = np.asarray(logits, dtype=np.float64) / t
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
    return probs[:, int(pos_idx)]


def make_tta_views(img: Image.Image) -> dict[str, Image.Image]:
    """Generate 4 deterministic EXIF-corrected multi-scale views for TTA."""
    w, h = img.size
    hflip = ImageOps.mirror(img)

    # Lower-road square crop: portrait keeps W x W at 65% down; landscape keeps 0.75H x 0.75H lower-center.
    if h > w:
        road_sq = apply_portrait_road_crop(img)
    else:
        side = max(16, int(round(min(w, h) * 0.75)))
        left = max(0, (w - side) // 2)
        top = max(0, min(h - side, int(round((h - side) * 0.85))))
        road_sq = img.crop((left, top, left + side, top + side))

    # Central 0.70 zoom crop preserving aspect ratio (helps distant small potholes).
    cw, ch = max(16, int(round(w * 0.70))), max(16, int(round(h * 0.70)))
    cl = max(0, (w - cw) // 2)
    ct = max(0, min(h - ch, int(round((h - ch) * 0.60))))
    center_zoom = img.crop((cl, ct, cl + cw, ct + ch))

    return {
        "full": img,
        "hflip": hflip,
        "road_square": road_sq,
        "center_zoom": center_zoom,
    }


def fuse_tta_logits(
    view_logits: Mapping[str, np.ndarray],
    *,
    temperature: float = 1.0,
    pos_idx: int = POSITIVE_LABEL,
) -> dict[str, np.ndarray]:
    """Fuse multi-view logits into calibrated mean-logit probability and hybrid full+max probability."""
    names = [n for n in TTA_VIEW_NAMES if n in view_logits] or list(view_logits.keys())
    stacked = np.stack([np.asarray(view_logits[n], dtype=np.float64) for n in names], axis=0)  # (V, N, 2)
    mean_logits = np.mean(stacked, axis=0)
    p_mean = softmax_pos_prob(mean_logits, temperature=temperature, pos_idx=pos_idx)

    view_probs = np.stack(
        [softmax_pos_prob(view_logits[n], temperature=temperature, pos_idx=pos_idx) for n in names],
        axis=0,
    )
    p_full = softmax_pos_prob(view_logits[names[0]], temperature=temperature, pos_idx=pos_idx)
    p_max = np.max(view_probs, axis=0)
    p_hybrid = 0.5 * p_full + 0.5 * p_max
    return {
        "mean_logits": mean_logits,
        "prob_tta_mean": p_mean,
        "prob_tta_hybrid": p_hybrid,
    }


def evaluate_prob_vector(
    y_true: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.5,
    subgroups: Sequence[str] | None = None,
    bootstrap_n: int = 1000,
    seed: int = 123,
) -> dict[str, Any]:
    """Compute binary metrics, prob metrics, bootstrap F1 CI, and optional OOD subgroup metrics."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    preds = (p >= float(threshold)).astype(np.int64)

    out: dict[str, Any] = {
        "count": int(len(y)),
        "threshold": float(threshold),
        "overall": compute_binary_metrics(y, preds),
        "prob_metrics": compute_prob_metrics(y, p),
        "bootstrap_f1_ci": bootstrap_f1_ci(y, preds, n_boot=bootstrap_n, seed=seed),
    }
    if subgroups is not None:
        sg_arr = np.asarray(subgroups)
        by_sg: dict[str, dict[str, Any]] = {}
        for grp in SUBGROUP_ORDER:
            mask = sg_arr == grp
            if not mask.any():
                continue
            m = compute_binary_metrics(y[mask], preds[mask])
            (tn, fp), (fn, tp) = m["confusion_matrix"]
            nc, pc = tn + fp, fn + tp
            by_sg[grp] = {
                "count": int(mask.sum()),
                "f1": m["f1"],
                "accuracy": m["accuracy"],
                "normal_fpr": float(fp / nc) if nc > 0 else None,
                "pothole_recall": float(tp / pc) if pc > 0 else None,
                "confusion_matrix": m["confusion_matrix"],
            }
        out["by_subgroup"] = by_sg
    return out


# ---------------------------------------------------------------------------
# Model inference helpers
# ---------------------------------------------------------------------------


def collect_dataset_logits(
    predictor: Predictor,
    dataset: Any,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect raw (N, 2) logits and integer labels from a PyTorch dataset."""
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(predictor.device.type == "cuda"),
    )
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    predictor.model.eval()
    with torch.no_grad():
        for batch in loader:
            imgs, labels = batch[0], batch[1]
            logits = predictor.model(imgs.to(predictor.device, non_blocking=(predictor.device.type == "cuda")))
            all_logits.append(logits.float().cpu().numpy())
            all_labels.append(labels.numpy().astype(np.int64))
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def collect_ood_view_logits(
    predictor: Predictor,
    records: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Run batched inference for all 4 deterministic TTA views on OOD records."""
    import torch

    by_view: dict[str, list[np.ndarray]] = {v: [] for v in TTA_VIEW_NAMES}
    predictor.model.eval()
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            view_tensors: dict[str, list[torch.Tensor]] = {v: [] for v in TTA_VIEW_NAMES}
            for rec in chunk:
                with Image.open(rec["path"]) as handle:
                    rgb = ImageOps.exif_transpose(handle).convert("RGB")
                views = make_tta_views(rgb)
                for vname in TTA_VIEW_NAMES:
                    view_tensors[vname].append(predictor.transform(views[vname]))
            for vname in TTA_VIEW_NAMES:
                batch = torch.stack(view_tensors[vname], dim=0).to(predictor.device)
                logits = predictor.model(batch)
                by_view[vname].append(logits.float().cpu().numpy())
    return {v: np.concatenate(chunks, axis=0) for v, chunks in by_view.items()}


# ---------------------------------------------------------------------------
# Visualization (fig13)
# ---------------------------------------------------------------------------


def plot_phase2a_figure(
    entries: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    dpi: int = 300,
) -> Path | None:
    """Render 4-panel Suite 13 comparing Raw, Temp-Scaled, TTA, and Ensembles on ID + OOD."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from roadcls.viz import _SUITE_RC

    if not entries:
        return None

    ordered = sorted(entries, key=lambda e: float(e["ood_f1"]), reverse=True)
    names = [str(e["name"]) for e in ordered]
    kind_colors = {
        "raw": "#94a3b8",
        "temp": "#2563eb",
        "tta_mean": "#0d9488",
        "tta_hybrid": "#059669",
        "ensemble": "#d97706",
    }
    bar_colors = [kind_colors.get(str(e.get("kind", "raw")), "#64748b") for e in ordered]

    with plt.rc_context(_SUITE_RC):
        fig = plt.figure(figsize=(20, 13.5), constrained_layout=True)
        fig.suptitle(
            "Suite 13 · Phase 2A Zero-Training Calibration (Temp Scaling), 4-View TTA & Ensembles",
            fontsize=15,
            fontweight="bold",
        )
        gs = fig.add_gridspec(2, 2)

        # (a) External OOD F1 bar chart
        ax_a = fig.add_subplot(gs[0, 0])
        y = np.arange(len(ordered))
        f1s = [float(e["ood_f1"]) for e in ordered]
        lo = [max(0.0, float(e["ood_f1"]) - float(e["ood_f1_ci_low"])) for e in ordered]
        hi = [max(0.0, float(e["ood_f1_ci_high"]) - float(e["ood_f1"])) for e in ordered]
        ax_a.barh(y, f1s, color=bar_colors, alpha=0.9)
        ax_a.errorbar(f1s, y, xerr=[lo, hi], fmt="none", ecolor="#334155", elinewidth=1.0, capsize=2.5)
        for i, val in enumerate(f1s):
            ax_a.text(val + 0.01, i, f"{val:.3f}", va="center", fontsize=8)
        ax_a.set_yticks(y)
        ax_a.set_yticklabels(names, fontsize=8.5)
        ax_a.invert_yaxis()
        ax_a.set_xlim(0.0, 1.05)
        ax_a.set_xlabel("External OOD F1 (n=93, t=0.5)")
        ax_a.set_title("(a) External OOD F1 Progression (Raw → Temp → TTA → Ensemble)", loc="left")
        ax_a.grid(axis="x", alpha=0.3)

        # (b) Calibration ECE (lower=better) & OOD PR-AUC
        ax_b = fig.add_subplot(gs[0, 1])
        ece = [float(e["ood_ece"]) for e in ordered]
        pr = [float(e["ood_pr_auc"]) for e in ordered]
        h = 0.36
        ax_b.barh(y - h / 2, pr, height=h, color="#0284c7", alpha=0.85, label="OOD PR-AUC (↑)")
        ax_b.barh(y + h / 2, ece, height=h, color="#e11d48", alpha=0.8, label="OOD ECE (↓)")
        for i in range(len(ordered)):
            ax_b.text(pr[i] + 0.01, i - h / 2, f"{pr[i]:.3f}", va="center", fontsize=7.5)
            ax_b.text(ece[i] + 0.01, i + h / 2, f"{ece[i]:.3f}", va="center", fontsize=7.5)
        ax_b.set_yticks(y)
        ax_b.set_yticklabels(names, fontsize=8.5)
        ax_b.invert_yaxis()
        ax_b.set_xlim(0.0, 1.05)
        ax_b.set_xlabel("Score")
        ax_b.legend(loc="lower right")
        ax_b.set_title("(b) OOD Ranking Quality (PR-AUC) vs Probability Calibration (ECE)", loc="left")
        ax_b.grid(axis="x", alpha=0.3)

        # (c) Korean Campus (school_phone n=28) F1 & FPR
        ax_c = fig.add_subplot(gs[1, 0])
        sch_f1 = [float(e.get("school_f1") or 0.0) for e in ordered]
        sch_fpr = [float(e.get("school_fpr") or 0.0) for e in ordered]
        ax_c.barh(y - h / 2, sch_f1, height=h, color="#16a34a", alpha=0.85, label="School Phone F1 (↑)")
        ax_c.barh(y + h / 2, sch_fpr, height=h, color="#f97316", alpha=0.8, label="School Normal FPR (↓)")
        for i in range(len(ordered)):
            ax_c.text(sch_f1[i] + 0.01, i - h / 2, f"{sch_f1[i]:.3f}", va="center", fontsize=7.5)
            ax_c.text(sch_fpr[i] + 0.01, i + h / 2, f"{sch_fpr[i]:.1%}", va="center", fontsize=7.5)
        ax_c.set_yticks(y)
        ax_c.set_yticklabels(names, fontsize=8.5)
        ax_c.invert_yaxis()
        ax_c.set_xlim(0.0, 1.05)
        ax_c.set_xlabel("Score / Rate")
        ax_c.legend(loc="lower right")
        ax_c.set_title("(c) Korean Campus Rainy Phone Set (n=28: 21 Normal, 7 Pothole)", loc="left")
        ax_c.grid(axis="x", alpha=0.3)

        # (d) DS-02 Test F1 vs External OOD F1 Pareto scatter
        ax_d = fig.add_subplot(gs[1, 1])
        pts = [e for e in ordered if e.get("ds02_f1") is not None]
        if pts:
            for e in pts:
                col = kind_colors.get(str(e.get("kind", "raw")), "#64748b")
                ax_d.scatter([e["ds02_f1"]], [e["ood_f1"]], s=95, color=col, edgecolor="white", linewidth=0.9, zorder=3)
                ax_d.annotate(
                    str(e["name"]),
                    (e["ds02_f1"], e["ood_f1"]),
                    textcoords="offset points",
                    xytext=(6, 3),
                    fontsize=7.5,
                )
            ax_d.set_xlabel("DS-02 Independent Test F1 (n=9,443)")
            ax_d.set_ylabel("External OOD F1 (n=93, t=0.5)")
            ax_d.grid(alpha=0.3)
            ax_d.set_title("(d) In-Domain (DS-02) vs External OOD Trade-off", loc="left")
        else:
            ax_d.text(0.5, 0.5, "DS-02 test skipped (--skip-ds02)", ha="center", va="center", transform=ax_d.transAxes)
            ax_d.set_axis_off()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=int(dpi), bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--images-dir", type=Path, default=Path("images"))
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--research-dir", type=Path, default=Path("docs/research"))
    p.add_argument("--output-dir", type=Path, default=Path("docs/research/phase2a"))
    p.add_argument("--figure-path", type=Path, default=Path("docs/research/figures/fig13_phase2a_calibration_tta_ensemble.png"))
    p.add_argument("--keys", nargs="+", default=list(DEFAULT_PHASE2A_KEYS), help="Experiment keys to evaluate.")
    p.add_argument("--run-ids", nargs="*", default=None, help="Explicit run IDs (overrides --keys).")
    p.add_argument("--dataset-id", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--ood-batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--bootstrap-n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--skip-ds02-test", action="store_true", help="Skip DS-02 test pass (still uses DS-02 val for T).")
    p.add_argument("--no-figure", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    import torch
    from roadcls.data import CombinedRoadDataset

    args = build_parser().parse_args(argv)
    manifest_path = args.manifest or (args.data_dir / "manifest.csv")
    if not manifest_path.is_file():
        _log(f"[phase2a] ERROR: DS-02 manifest not found: {manifest_path}")
        return 1

    ood_records = load_ood_manifest(args.images_dir)
    ood_y = np.asarray([int(r["label"]) for r in ood_records], dtype=np.int64)
    ood_sg = [str(r["subgroup"]) for r in ood_records]
    _log(f"[phase2a] loaded {len(ood_records)} OOD images from {args.images_dir}")

    all_runs = discover_runs(args.runs_dir, args.research_dir, run_ids=args.run_ids, dataset_id=args.dataset_id)
    if args.run_ids:
        selected = [r for r in all_runs if r.get("checkpoint_path")]
    else:
        by_key = {r["experiment_key"]: r for r in all_runs if r.get("checkpoint_path")}
        selected = [by_key[k] for k in args.keys if k in by_key]
        missing = [k for k in args.keys if k not in by_key]
        if missing:
            _log(f"[phase2a] WARNING: checkpoints not found for key(s): {missing}")
    if not selected:
        _log("[phase2a] ERROR: no runs with best.pth available.")
        return 1

    device = get_device(args.device)
    _log(f"[phase2a] evaluating {len(selected)} model(s) on device={device}")

    per_model_cache: dict[str, dict[str, Any]] = {}
    temperatures: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    detailed: dict[str, Any] = {"models": {}, "ensembles": {}}

    ds_test_y: np.ndarray | None = None

    for run in selected:
        t0 = time.perf_counter()
        key = run["experiment_key"]
        label = run["label"]
        predictor = load_predictor(run["checkpoint_path"], device=device)
        pos_idx = predictor.classes.index("pothole") if "pothole" in predictor.classes else POSITIVE_LABEL
        try:
            val_ds = CombinedRoadDataset(manifest_path, args.data_dir, "val", transform=predictor.transform, return_meta=False)
            val_logits, val_y = collect_dataset_logits(predictor, val_ds, batch_size=args.batch_size, num_workers=args.num_workers)
            temp_info = fit_temperature(val_logits, val_y)
            T = temp_info["temperature"]
            val_p_cal = softmax_pos_prob(val_logits, temperature=T, pos_idx=pos_idx)
            t_star_cal, val_cal_m = select_threshold_on_val(val_y, val_p_cal)
            temp_info["t_star_calibrated"] = float(t_star_cal)
            temp_info["val_f1_calibrated_at_t_star"] = float(val_cal_m["f1"])
            temperatures[key] = {"run_id": run["run_id"], "label": label, **temp_info}

            ds_test_logits = None
            if not args.skip_ds02_test:
                test_ds = CombinedRoadDataset(manifest_path, args.data_dir, "test", transform=predictor.transform, return_meta=False)
                ds_test_logits, ds_test_y = collect_dataset_logits(predictor, test_ds, batch_size=args.batch_size, num_workers=args.num_workers)

            ood_views = collect_ood_view_logits(predictor, ood_records, batch_size=args.ood_batch_size)
        finally:
            del predictor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        ood_raw_p = softmax_pos_prob(ood_views["full"], temperature=1.0, pos_idx=pos_idx)
        ood_temp_p = softmax_pos_prob(ood_views["full"], temperature=T, pos_idx=pos_idx)
        tta = fuse_tta_logits(ood_views, temperature=T, pos_idx=pos_idx)

        ds_raw_p = softmax_pos_prob(ds_test_logits, temperature=1.0, pos_idx=pos_idx) if ds_test_logits is not None else None
        ds_temp_p = softmax_pos_prob(ds_test_logits, temperature=T, pos_idx=pos_idx) if ds_test_logits is not None else None

        per_model_cache[key] = {
            "label": label,
            "run_id": run["run_id"],
            "T": T,
            "pos_idx": pos_idx,
            "val_logits": val_logits,
            "val_y": val_y,
            "ds_test_logits": ds_test_logits,
            "ood_views": ood_views,
            "ood_raw_p": ood_raw_p,
            "ood_temp_p": ood_temp_p,
            "ood_tta_mean_logits": tta["mean_logits"],
            "ood_tta_mean_p": tta["prob_tta_mean"],
            "ood_tta_hybrid_p": tta["prob_tta_hybrid"],
        }

        variants = [
            ("raw", f"{label} (Raw)", ood_raw_p, ds_raw_p, 0.5),
            ("temp", f"{label} + Temp(T={T:.2f})", ood_temp_p, ds_temp_p, 0.5),
            ("tta_mean", f"{label} + Temp+TTA(Mean)", tta["prob_tta_mean"], ds_temp_p, 0.5),
            ("tta_hybrid", f"{label} + Temp+TTA(Hybrid)", tta["prob_tta_hybrid"], ds_temp_p, 0.5),
        ]
        model_detail: dict[str, Any] = {"run_id": run["run_id"], "label": label, "temperature": temp_info, "variants": {}}
        for kind, disp, ood_p, ds_p, thr in variants:
            ood_m = evaluate_prob_vector(ood_y, ood_p, threshold=thr, subgroups=ood_sg, bootstrap_n=args.bootstrap_n, seed=args.seed)
            ood_m_tstar = evaluate_prob_vector(ood_y, ood_p, threshold=t_star_cal, subgroups=ood_sg, bootstrap_n=args.bootstrap_n, seed=args.seed)
            ds_m = (
                evaluate_prob_vector(ds_test_y, ds_p, threshold=thr, bootstrap_n=args.bootstrap_n, seed=args.seed)
                if (ds_p is not None and ds_test_y is not None)
                else None
            )
            model_detail["variants"][kind] = {"ood": ood_m, "ood_at_t_star_cal": ood_m_tstar, "ds02_test": ds_m}
            sg = ood_m.get("by_subgroup") or {}
            summary_rows.append(
                {
                    "name": disp,
                    "kind": kind,
                    "keys": key,
                    "temperature": T,
                    "t_star_cal": t_star_cal,
                    "ds02_f1": ds_m["overall"]["f1"] if ds_m else None,
                    "ds02_ece": ds_m["prob_metrics"]["ece"] if ds_m else None,
                    "ood_f1": ood_m["overall"]["f1"],
                    "ood_f1_ci_low": ood_m["bootstrap_f1_ci"]["ci_low"],
                    "ood_f1_ci_high": ood_m["bootstrap_f1_ci"]["ci_high"],
                    "ood_f1_tstar_cal": ood_m_tstar["overall"]["f1"],
                    "ood_pr_auc": ood_m["prob_metrics"]["pr_auc"],
                    "ood_roc_auc": ood_m["prob_metrics"]["roc_auc"],
                    "ood_ece": ood_m["prob_metrics"]["ece"],
                    "dashcam_fpr": (sg.get("dashcam_digits") or {}).get("normal_fpr"),
                    "school_f1": (sg.get("school_phone") or {}).get("f1"),
                    "school_fpr": (sg.get("school_phone") or {}).get("normal_fpr"),
                    "school_rec": (sg.get("school_phone") or {}).get("pothole_recall"),
                    "web_rec": (sg.get("web_commons") or {}).get("pothole_recall"),
                }
            )
        detailed["models"][key] = model_detail
        _log(
            f"[phase2a] {label:<18} T={T:.2f} (val NLL {temp_info['val_nll_raw']:.4f}->{temp_info['val_nll_calibrated']:.4f}) "
            f"OOD F1: raw={model_detail['variants']['raw']['ood']['overall']['f1']:.4f} "
            f"temp={model_detail['variants']['temp']['ood']['overall']['f1']:.4f} "
            f"tta_mean={model_detail['variants']['tta_mean']['ood']['overall']['f1']:.4f} "
            f"tta_hyb={model_detail['variants']['tta_hybrid']['ood']['overall']['f1']:.4f} "
            f"({time.perf_counter() - t0:.1f}s)"
        )

    # Complementary heterogeneous ensembles (all available pairs + full group)
    avail = list(per_model_cache.keys())
    ens_specs: list[tuple[str, list[str]]] = []
    if len(avail) >= 2:
        # Pairwise combinations of the first 3 models + all-3 ensemble
        for i in range(len(avail)):
            for j in range(i + 1, len(avail)):
                ens_specs.append((f"{per_model_cache[avail[i]]['label']} + {per_model_cache[avail[j]]['label']}", [avail[i], avail[j]]))
        if len(avail) >= 3:
            ens_specs.append(("All-3 Ensemble (" + " + ".join(per_model_cache[k]["label"] for k in avail) + ")", avail))

    for ens_name, members in ens_specs:
        # Calibrated logit average (val + test + OOD full + OOD TTA-mean)
        val_cal_logits = np.mean([per_model_cache[k]["val_logits"] / per_model_cache[k]["T"] for k in members], axis=0)
        val_y_ref = per_model_cache[members[0]]["val_y"]
        ens_t_star, _ = select_threshold_on_val(val_y_ref, softmax_pos_prob(val_cal_logits, 1.0))

        ds_p_ens = None
        if ds_test_y is not None and all(per_model_cache[k]["ds_test_logits"] is not None for k in members):
            ds_cal_logits = np.mean([per_model_cache[k]["ds_test_logits"] / per_model_cache[k]["T"] for k in members], axis=0)
            ds_p_ens = softmax_pos_prob(ds_cal_logits, 1.0)

        ood_cal_logits = np.mean([per_model_cache[k]["ood_views"]["full"] / per_model_cache[k]["T"] for k in members], axis=0)
        ood_p_cal = softmax_pos_prob(ood_cal_logits, 1.0)
        ood_tta_logits = np.mean([per_model_cache[k]["ood_tta_mean_logits"] / per_model_cache[k]["T"] for k in members], axis=0)
        ood_p_tta = softmax_pos_prob(ood_tta_logits, 1.0)

        for suffix, ood_p in (("Cal", ood_p_cal), ("Cal+TTA", ood_p_tta)):
            disp = f"Ens[{suffix}]: {ens_name}"
            ood_m = evaluate_prob_vector(ood_y, ood_p, threshold=0.5, subgroups=ood_sg, bootstrap_n=args.bootstrap_n, seed=args.seed)
            ood_mt = evaluate_prob_vector(ood_y, ood_p, threshold=ens_t_star, subgroups=ood_sg, bootstrap_n=args.bootstrap_n, seed=args.seed)
            ds_m = (
                evaluate_prob_vector(ds_test_y, ds_p_ens, threshold=0.5, bootstrap_n=args.bootstrap_n, seed=args.seed)
                if (ds_p_ens is not None and ds_test_y is not None)
                else None
            )
            detailed["ensembles"][disp] = {"members": members, "t_star_cal": float(ens_t_star), "ood": ood_m, "ood_at_t_star_cal": ood_mt, "ds02_test": ds_m}
            sg = ood_m.get("by_subgroup") or {}
            summary_rows.append(
                {
                    "name": disp,
                    "kind": "ensemble",
                    "keys": "+".join(members),
                    "temperature": None,
                    "t_star_cal": float(ens_t_star),
                    "ds02_f1": ds_m["overall"]["f1"] if ds_m else None,
                    "ds02_ece": ds_m["prob_metrics"]["ece"] if ds_m else None,
                    "ood_f1": ood_m["overall"]["f1"],
                    "ood_f1_ci_low": ood_m["bootstrap_f1_ci"]["ci_low"],
                    "ood_f1_ci_high": ood_m["bootstrap_f1_ci"]["ci_high"],
                    "ood_f1_tstar_cal": ood_mt["overall"]["f1"],
                    "ood_pr_auc": ood_m["prob_metrics"]["pr_auc"],
                    "ood_roc_auc": ood_m["prob_metrics"]["roc_auc"],
                    "ood_ece": ood_m["prob_metrics"]["ece"],
                    "dashcam_fpr": (sg.get("dashcam_digits") or {}).get("normal_fpr"),
                    "school_f1": (sg.get("school_phone") or {}).get("f1"),
                    "school_fpr": (sg.get("school_phone") or {}).get("normal_fpr"),
                    "school_rec": (sg.get("school_phone") or {}).get("pothole_recall"),
                    "web_rec": (sg.get("web_commons") or {}).get("pothole_recall"),
                }
            )
            _log(
                f"[phase2a] {disp:<48} DS02={(ds_m['overall']['f1'] if ds_m else float('nan')):.4f} "
                f"OOD_F1={ood_m['overall']['f1']:.4f} (t*={ood_mt['overall']['f1']:.4f}) "
                f"PR-AUC={ood_m['prob_metrics']['pr_auc']:.4f} SchF1={(sg.get('school_phone') or {}).get('f1', 0):.4f}"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "phase2a_temperatures.json").write_text(json.dumps(temperatures, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output_dir / "phase2a_summary.json").write_text(
        json.dumps({"temperatures": temperatures, "rows": summary_rows, "details": detailed}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_fields = [
        "name", "kind", "keys", "temperature", "t_star_cal",
        "ds02_f1", "ds02_ece", "ood_f1", "ood_f1_ci_low", "ood_f1_ci_high", "ood_f1_tstar_cal",
        "ood_pr_auc", "ood_roc_auc", "ood_ece", "dashcam_fpr", "school_f1", "school_fpr", "school_rec", "web_rec",
    ]
    with (args.output_dir / "phase2a_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in sorted(summary_rows, key=lambda r: float(r["ood_f1"]), reverse=True):
            writer.writerow({k: ("" if row.get(k) is None else (f"{row[k]:.6f}" if isinstance(row[k], float) else row[k])) for k in csv_fields})

    _log(f"[phase2a] saved outputs under {args.output_dir}")
    if not args.no_figure:
        fig_path = plot_phase2a_figure(summary_rows, args.figure_path, dpi=args.dpi)
        if fig_path is not None:
            _log(f"[phase2a] saved {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

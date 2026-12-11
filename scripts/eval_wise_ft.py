"""Stage 2B Post-Hoc: WiSE-FT Weight-Space Interpolation & best_valloss.pth Evaluation.

Implements Wortsman et al. (CVPR 2022) WiSE-FT:
    theta(alpha) = (1 - alpha) * theta_pretrained + alpha * theta_finetuned
for shared backbone parameters while keeping the fine-tuned CommonHead intact,
and evaluates each alpha (plus best_valloss.pth when present) on DS-02 Test and
the frozen External OOD set (images/, n=93).

Examples:
    python scripts/eval_wise_ft.py --device cuda --keys swin_base_ood_full vit_b16_384_ood_full yolo11m_seg_ood_full
    python scripts/eval_wise_ft.py --device cuda --keys swin_base_full vit_b16_384 yolo11m_seg_full --alphas 0.3 0.5 0.7 0.85 1.0
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roadcls.config import POSITIVE_LABEL, get_device
from roadcls.model import build_model_from_spec
from roadcls.predict import Predictor, load_predictor
from scripts.eval_ood import load_ood_manifest, predict_ood_records, summarize_ood_predictions
from scripts.eval_phase2a import collect_dataset_logits, evaluate_prob_vector, softmax_pos_prob
from scripts.generate_figures import discover_runs

DEFAULT_WISE_FT_KEYS = (
    "swin_base_ood_aug",
    "swin_base_ood_full",
    "vit_b16_384_ood_full",
    "yolo11m_seg_ood_full",
)
DEFAULT_ALPHAS = (0.3, 0.5, 0.7, 0.85, 1.0)
_HEAD_TOKENS = (".classifier.", "classifier.", ".head.", "head.")


def _log(msg: str) -> None:
    print(msg, flush=True)


def is_classifier_head_key(param_name: str) -> bool:
    """Return True if state_dict key belongs to the task-specific classification head."""
    return param_name.startswith(("head.", "classifier.", "model.classifier."))


def interpolate_state_dict(
    pretrained_sd: Mapping[str, torch.Tensor],
    finetuned_sd: Mapping[str, torch.Tensor],
    alpha: float,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Interpolate floating-point backbone weights: (1 - alpha) * theta_0 + alpha * theta_ft.

    Task-specific classification head weights, integer buffers (e.g. num_batches_tracked),
    BatchNorm running statistics, and any shape-mismatched keys are preserved from theta_ft.
    """
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"alpha must satisfy 0.0 <= alpha <= 1.0, got {alpha!r}")

    merged: dict[str, torch.Tensor] = {}
    stats = {"interpolated": 0, "kept_head": 0, "kept_buffer_or_unmatched": 0}

    for key, ft_val in finetuned_sd.items():
        if is_classifier_head_key(key):
            merged[key] = ft_val.detach().clone()
            stats["kept_head"] += 1
            continue
        # Keep BatchNorm running stats & non-floating buffers from finetuned model.
        if (
            key not in pretrained_sd
            or not torch.is_floating_point(ft_val)
            or key.endswith(("running_mean", "running_var", "num_batches_tracked"))
        ):
            merged[key] = ft_val.detach().clone()
            stats["kept_buffer_or_unmatched"] += 1
            continue
        pre_val = pretrained_sd[key]
        if pre_val.shape != ft_val.shape or not torch.is_floating_point(pre_val):
            merged[key] = ft_val.detach().clone()
            stats["kept_buffer_or_unmatched"] += 1
            continue
        blended = ((1.0 - a) * pre_val.detach().float() + a * ft_val.detach().float()).to(dtype=ft_val.dtype)
        merged[key] = blended
        stats["interpolated"] += 1

    return merged, stats


def plot_wise_ft_figure(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    dpi: int = 300,
) -> Path | None:
    """Render 2-panel Suite 14: ID vs OOD Pareto trajectory across WiSE-FT alpha + best_valloss."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from roadcls.viz import _SUITE_RC, _model_colors

    if not rows:
        return None

    labels = list(dict.fromkeys(str(r["label"]) for r in rows))
    colors = _model_colors(labels)

    with plt.rc_context(_SUITE_RC):
        fig = plt.figure(figsize=(18, 7.5), constrained_layout=True)
        fig.suptitle(
            "Suite 14 · WiSE-FT Weight-Space Interpolation (ID vs External OOD Pareto Trajectory)",
            fontsize=15,
            fontweight="bold",
        )
        ax_a, ax_b = fig.subplots(1, 2)

        # (a) ID vs OOD Pareto curve
        has_id = any(r.get("ds02_f1") is not None for r in rows)
        for lbl in labels:
            sub = [r for r in rows if r["label"] == lbl and r["variant"] == "wise_ft"]
            sub.sort(key=lambda r: float(r["alpha"]))
            col = colors[lbl]
            if has_id and sub and all(r.get("ds02_f1") is not None for r in sub):
                xs = [float(r["ds02_f1"]) for r in sub]
                ys = [float(r["ood_f1"]) for r in sub]
                ax_a.plot(xs, ys, "-o", color=col, lw=2.0, ms=6, label=lbl)
                for r in sub:
                    ax_a.annotate(f"α={r['alpha']:.2g}", (r["ds02_f1"], r["ood_f1"]),
                                  textcoords="offset points", xytext=(4, 3), fontsize=7, color=col)
            # Mark best_valloss.pth if evaluated
            vl = [r for r in rows if r["label"] == lbl and r["variant"] == "best_valloss"]
            for r in vl:
                if has_id and r.get("ds02_f1") is not None:
                    ax_a.scatter([r["ds02_f1"]], [r["ood_f1"]], marker="*", s=160, color=col, edgecolor="black", zorder=5)
                    ax_a.annotate("val_loss", (r["ds02_f1"], r["ood_f1"]),
                                  textcoords="offset points", xytext=(5, -8), fontsize=7, color=col)

        if has_id:
            ax_a.set_xlabel("DS-02 Independent Test F1 (n=9,443)")
            ax_a.set_ylabel("External OOD F1 (n=93, t=0.5)")
            ax_a.legend(loc="lower left")
            ax_a.grid(alpha=0.3)
            ax_a.set_title("(a) In-Domain vs External OOD Trajectory (★ = best_valloss.pth)", loc="left")
        else:
            ax_a.text(0.5, 0.5, "DS-02 test skipped (--skip-ds02)", ha="center", va="center", transform=ax_a.transAxes)
            ax_a.set_axis_off()

        # (b) OOD F1 & Campus F1 vs alpha
        for lbl in labels:
            sub = [r for r in rows if r["label"] == lbl and r["variant"] == "wise_ft"]
            sub.sort(key=lambda r: float(r["alpha"]))
            if not sub:
                continue
            col = colors[lbl]
            alphas = [float(r["alpha"]) for r in sub]
            ax_b.plot(alphas, [float(r["ood_f1"]) for r in sub], "-o", color=col, lw=2.0, label=f"{lbl} (OOD F1)")
            ax_b.plot(alphas, [float(r.get("school_f1") or 0.0) for r in sub], "--s", color=col, lw=1.2, alpha=0.65,
                      ms=4.5, label=f"{lbl} (Campus F1)")
        ax_b.set_xlabel("WiSE-FT Interpolation Weight α (0 = pretrained, 1 = fine-tuned)")
        ax_b.set_ylabel("F1 Score (t = 0.5)")
        ax_b.set_ylim(0.0, 1.0)
        ax_b.legend(loc="best", fontsize=7.5, ncol=2)
        ax_b.grid(alpha=0.3)
        ax_b.set_title("(b) External OOD F1 (solid) & Korean Campus F1 (dashed) vs α", loc="left")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=int(dpi), bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return output_path


def _eval_loaded_predictor(
    predictor: Predictor,
    ood_records: Sequence[Mapping[str, Any]],
    *,
    ds_test_ds: Any | None = None,
    batch_size: int = 32,
    ood_batch_size: int = 16,
    num_workers: int = 0,
    bootstrap_n: int = 1000,
    seed: int = 123,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    pos_idx = predictor.classes.index("pothole") if "pothole" in predictor.classes else POSITIVE_LABEL
    ood_preds = predict_ood_records(predictor, ood_records, mode="full_frame", batch_size=ood_batch_size)
    ood_m = summarize_ood_predictions(ood_preds, bootstrap_n=bootstrap_n, seed=seed)
    ds_m = None
    if ds_test_ds is not None:
        logits, labels = collect_dataset_logits(predictor, ds_test_ds, batch_size=batch_size, num_workers=num_workers)
        probs = softmax_pos_prob(logits, temperature=1.0, pos_idx=pos_idx)
        ds_m = evaluate_prob_vector(labels, probs, threshold=0.5, bootstrap_n=bootstrap_n, seed=seed)
    return ood_m, ds_m


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--images-dir", type=Path, default=Path("images"))
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--research-dir", type=Path, default=Path("docs/research"))
    p.add_argument("--output-dir", type=Path, default=Path("docs/research/phase2b"))
    p.add_argument("--figure-path", type=Path, default=Path("docs/research/figures/fig14_wise_ft_pareto.png"))
    p.add_argument("--keys", nargs="+", default=list(DEFAULT_WISE_FT_KEYS))
    p.add_argument("--run-ids", nargs="*", default=None)
    p.add_argument("--dataset-id", default=None)
    p.add_argument("--alphas", nargs="+", type=float, default=list(DEFAULT_ALPHAS))
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--ood-batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--bootstrap-n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--skip-ds02", action="store_true", help="Evaluate OOD only (skip DS-02 test pass).")
    p.add_argument("--no-valloss", action="store_true", help="Skip evaluating best_valloss.pth checkpoints.")
    p.add_argument("--no-figure", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    from roadcls.data import CombinedRoadDataset

    args = build_parser().parse_args(argv)
    manifest_path = args.manifest or (args.data_dir / "manifest.csv")
    ood_records = load_ood_manifest(args.images_dir)
    _log(f"[wise-ft] loaded {len(ood_records)} OOD images from {args.images_dir}")

    all_runs = discover_runs(args.runs_dir, args.research_dir, run_ids=args.run_ids, dataset_id=args.dataset_id)
    if args.run_ids:
        selected = [r for r in all_runs if r.get("checkpoint_path")]
    else:
        by_key = {r["experiment_key"]: r for r in all_runs if r.get("checkpoint_path")}
        selected = [by_key[k] for k in args.keys if k in by_key]
        missing = [k for k in args.keys if k not in by_key]
        if missing:
            _log(f"[wise-ft] WARNING: checkpoints not found for key(s): {missing}")
    if not selected:
        _log("[wise-ft] ERROR: no runs with best.pth available.")
        return 1

    device = get_device(args.device)
    alphas = sorted(dict.fromkeys(float(a) for a in args.alphas))
    rows: list[dict[str, Any]] = []

    for run in selected:
        key = run["experiment_key"]
        label = run["label"]
        ckpt_path = Path(run["checkpoint_path"])
        run_dir = ckpt_path.parent
        _log(f"\n[wise-ft] === {label} ({run['run_id']}) ===")

        predictor = load_predictor(ckpt_path, device=device)
        ft_sd = {k: v.detach().cpu().clone() for k, v in predictor.model.state_dict().items()}

        ds_test_ds = None
        if not args.skip_ds02 and manifest_path.is_file():
            ds_test_ds = CombinedRoadDataset(manifest_path, args.data_dir, "test", transform=predictor.transform, return_meta=False)

        # Build matching pretrained base model on CPU for interpolation.
        base_spec = dict(predictor.metadata.get("model_spec") or {})
        base_spec.setdefault("arch", getattr(predictor.model, "arch", "vit_b16"))
        base_spec.setdefault("num_classes", len(predictor.classes))
        base_spec["image_size"] = int(getattr(predictor.model, "image_size", 224))
        base_spec["pretrained"] = True
        pre_model = build_model_from_spec(base_spec, pretrained=True)
        pre_sd = {k: v.detach().cpu().clone() for k, v in pre_model.state_dict().items()}
        del pre_model
        gc.collect()

        try:
            for alpha in alphas:
                t0 = time.perf_counter()
                blended, stats = interpolate_state_dict(pre_sd, ft_sd, alpha)
                predictor.model.load_state_dict(blended)
                predictor.model.to(device).eval()
                ood_m, ds_m = _eval_loaded_predictor(
                    predictor, ood_records, ds_test_ds=ds_test_ds,
                    batch_size=args.batch_size, ood_batch_size=args.ood_batch_size,
                    num_workers=args.num_workers, bootstrap_n=args.bootstrap_n, seed=args.seed,
                )
                sg = ood_m["by_subgroup"]
                row = {
                    "experiment_key": key,
                    "label": label,
                    "run_id": run["run_id"],
                    "variant": "wise_ft",
                    "alpha": alpha,
                    "interpolated_tensors": stats["interpolated"],
                    "ds02_f1": ds_m["overall"]["f1"] if ds_m else None,
                    "ds02_ece": ds_m["prob_metrics"]["ece"] if ds_m else None,
                    "ood_f1": ood_m["overall"]["f1"],
                    "ood_f1_ci_low": ood_m["bootstrap_f1_ci"]["ci_low"],
                    "ood_f1_ci_high": ood_m["bootstrap_f1_ci"]["ci_high"],
                    "ood_pr_auc": ood_m["prob_metrics"]["pr_auc"],
                    "ood_roc_auc": ood_m["prob_metrics"]["roc_auc"],
                    "ood_ece": ood_m["prob_metrics"]["ece"],
                    "dashcam_fpr": (sg.get("dashcam_digits") or {}).get("normal_fpr"),
                    "school_f1": (sg.get("school_phone") or {}).get("f1"),
                    "school_fpr": (sg.get("school_phone") or {}).get("normal_fpr"),
                    "school_rec": (sg.get("school_phone") or {}).get("pothole_recall"),
                    "web_rec": (sg.get("web_commons") or {}).get("pothole_recall"),
                }
                rows.append(row)
                _log(
                    f"  alpha={alpha:.2f} (blended={stats['interpolated']}) "
                    f"DS02={(row['ds02_f1'] if row['ds02_f1'] is not None else float('nan')):.4f} "
                    f"OOD_F1={row['ood_f1']:.4f} PR-AUC={row['ood_pr_auc']:.4f} "
                    f"ECE={row['ood_ece']:.3f} SchF1={row['school_f1'] or 0:.4f} ({time.perf_counter() - t0:.1f}s)"
                )

            valloss_path = run_dir / "best_valloss.pth"
            if not args.no_valloss and valloss_path.is_file():
                t0 = time.perf_counter()
                vl_pred = load_predictor(valloss_path, device=device)
                try:
                    ood_m, ds_m = _eval_loaded_predictor(
                        vl_pred, ood_records, ds_test_ds=ds_test_ds,
                        batch_size=args.batch_size, ood_batch_size=args.ood_batch_size,
                        num_workers=args.num_workers, bootstrap_n=args.bootstrap_n, seed=args.seed,
                    )
                finally:
                    del vl_pred
                sg = ood_m["by_subgroup"]
                row = {
                    "experiment_key": key,
                    "label": label,
                    "run_id": run["run_id"],
                    "variant": "best_valloss",
                    "alpha": 1.0,
                    "interpolated_tensors": 0,
                    "ds02_f1": ds_m["overall"]["f1"] if ds_m else None,
                    "ds02_ece": ds_m["prob_metrics"]["ece"] if ds_m else None,
                    "ood_f1": ood_m["overall"]["f1"],
                    "ood_f1_ci_low": ood_m["bootstrap_f1_ci"]["ci_low"],
                    "ood_f1_ci_high": ood_m["bootstrap_f1_ci"]["ci_high"],
                    "ood_pr_auc": ood_m["prob_metrics"]["pr_auc"],
                    "ood_roc_auc": ood_m["prob_metrics"]["roc_auc"],
                    "ood_ece": ood_m["prob_metrics"]["ece"],
                    "dashcam_fpr": (sg.get("dashcam_digits") or {}).get("normal_fpr"),
                    "school_f1": (sg.get("school_phone") or {}).get("f1"),
                    "school_fpr": (sg.get("school_phone") or {}).get("normal_fpr"),
                    "school_rec": (sg.get("school_phone") or {}).get("pothole_recall"),
                    "web_rec": (sg.get("web_commons") or {}).get("pothole_recall"),
                }
                rows.append(row)
                _log(
                    f"  best_valloss.pth DS02={(row['ds02_f1'] if row['ds02_f1'] is not None else float('nan')):.4f} "
                    f"OOD_F1={row['ood_f1']:.4f} PR-AUC={row['ood_pr_auc']:.4f} "
                    f"ECE={row['ood_ece']:.3f} SchF1={row['school_f1'] or 0:.4f} ({time.perf_counter() - t0:.1f}s)"
                )
        finally:
            del predictor, ft_sd, pre_sd
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "wise_ft_summary.json").write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_fields = [
        "experiment_key", "label", "run_id", "variant", "alpha", "interpolated_tensors",
        "ds02_f1", "ds02_ece", "ood_f1", "ood_f1_ci_low", "ood_f1_ci_high",
        "ood_pr_auc", "ood_roc_auc", "ood_ece", "dashcam_fpr", "school_f1", "school_fpr", "school_rec", "web_rec",
    ]
    with (args.output_dir / "wise_ft_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else (f"{row[k]:.6f}" if isinstance(row[k], float) else row[k])) for k in csv_fields})

    _log(f"[wise-ft] saved outputs under {args.output_dir}")
    if not args.no_figure:
        fig_path = plot_wise_ft_figure(rows, args.figure_path, dpi=args.dpi)
        if fig_path is not None:
            _log(f"[wise-ft] saved {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

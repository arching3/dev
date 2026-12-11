"""Evaluate trained RoadCls checkpoints on the external field OOD dataset (images/).

Reads ``images/labels.json`` (and optional ``images/sources.json``), runs every discovered
run's ``best.pth`` on the OOD images with EXIF-corrected loading, compares DS-02 Test F1
against OOD F1 (overall, per-subgroup, at t=0.5 and val-tuned t*, full-frame vs
portrait-road-crop), and exports lightweight summaries + a 4-panel figure.

Examples:
    python scripts/eval_ood.py --device cuda --dataset-id a8fb76ea07fe125dd5ba6c1b864585b280a7f57ff5b457d65423c25b0806955e
    python scripts/eval_ood.py --device cpu --run-ids vit_b16_full_20261211_013136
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
from roadcls.metrics import bootstrap_f1_ci, compute_binary_metrics, compute_prob_metrics
from roadcls.predict import Predictor, load_predictor
from scripts.generate_figures import discover_runs, results_row

SUBGROUP_ORDER = ("dashcam_digits", "school_phone", "web_commons", "other")
SUBGROUP_TITLES = {
    "dashcam_digits": "Dashcam Normal",
    "school_phone": "School Phone (Rain)",
    "web_commons": "Web Pothole (CC)",
    "other": "Other OOD",
}


def _log(msg: str) -> None:
    print(msg, flush=True)


def infer_ood_subgroup(filename: str, source_meta: Mapping[str, Any] | None = None) -> str:
    """Classify an OOD filename into its acquisition domain subgroup."""
    stem = Path(filename).stem
    if stem.isdigit():
        return "dashcam_digits"
    if stem.startswith("IMG_"):
        return "school_phone"
    if stem.startswith("web_") or (source_meta and "wikimedia" in str(source_meta.get("source", "")).lower()):
        return "web_commons"
    return "other"


def load_ood_manifest(images_dir: Path, labels_path: Path | None = None) -> list[dict[str, Any]]:
    """Load OOD image records from labels.json (plus optional sources.json)."""
    lbl_file = labels_path or (images_dir / "labels.json")
    if not lbl_file.is_file():
        raise FileNotFoundError(f"OOD labels file not found: {lbl_file}")

    raw_labels = json.loads(lbl_file.read_text(encoding="utf-8"))
    if not isinstance(raw_labels, Mapping):
        raise ValueError(f"Expected JSON object in {lbl_file}, got {type(raw_labels).__name__}")

    sources_file = images_dir / "sources.json"
    sources_map: Mapping[str, Any] = {}
    if sources_file.is_file():
        raw_sources = json.loads(sources_file.read_text(encoding="utf-8"))
        if isinstance(raw_sources, Mapping):
            sources_map = raw_sources.get("images", raw_sources) if isinstance(raw_sources.get("images", raw_sources), Mapping) else {}

    records: list[dict[str, Any]] = []
    missing: list[str] = []
    for filename in sorted(raw_labels):
        label_str = str(raw_labels[filename]).strip().lower()
        if label_str not in ("normal", "pothole"):
            raise ValueError(f"Invalid label {label_str!r} for {filename} in {lbl_file}")
        img_path = images_dir / filename
        if not img_path.is_file():
            missing.append(filename)
            continue
        meta = sources_map.get(filename) if isinstance(sources_map, Mapping) else None
        with Image.open(img_path) as handle:
            raw_w, raw_h = handle.size
            exif_orient = handle.getexif().get(274)
            transposed = ImageOps.exif_transpose(handle)
            disp_w, disp_h = transposed.size
        records.append(
            {
                "filename": filename,
                "path": str(img_path),
                "label": 1 if label_str == "pothole" else 0,
                "label_name": label_str,
                "subgroup": infer_ood_subgroup(filename, meta if isinstance(meta, Mapping) else None),
                "width": int(disp_w),
                "height": int(disp_h),
                "raw_width": int(raw_w),
                "raw_height": int(raw_h),
                "exif_orientation": int(exif_orient) if exif_orient is not None else None,
                "is_portrait": bool(disp_h > disp_w),
            }
        )
    if missing:
        raise FileNotFoundError(f"{len(missing)} image(s) listed in {lbl_file} missing from {images_dir}: {missing[:5]}")
    return records


def apply_portrait_road_crop(img: Image.Image) -> Image.Image:
    """For portrait images (H > W), crop a lower-center square focused on road pavement.

    Landscape images (W >= H) are returned unchanged. For vertical smartphone shots (e.g. 3:4
    rainy campus photos), dropping the top sky/building margin and keeping a W x W square
    anchored at the lower 85% avoids severe vertical aspect-ratio squashing during square resize.
    """
    w, h = img.size
    if h <= w:
        return img
    # Center the W x W crop slightly toward the lower road region (65% down the excess height)
    excess = h - w
    top = int(round(excess * 0.65))
    top = max(0, min(top, excess))
    return img.crop((0, top, w, top + w))


def predict_ood_records(
    predictor: Predictor,
    records: Sequence[Mapping[str, Any]],
    *,
    mode: str = "full_frame",
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Run deterministic EXIF-transposed batched inference over OOD records."""
    import torch

    if mode not in ("full_frame", "portrait_road_crop"):
        raise ValueError(f"Unsupported OOD eval mode: {mode!r}")

    normal_idx = predictor.classes.index("normal") if "normal" in predictor.classes else 0
    pothole_idx = predictor.classes.index("pothole") if "pothole" in predictor.classes else POSITIVE_LABEL

    rows: list[dict[str, Any]] = []
    predictor.model.eval()
    t0 = time.perf_counter()

    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            tensors = []
            for rec in chunk:
                with Image.open(rec["path"]) as handle:
                    rgb = ImageOps.exif_transpose(handle).convert("RGB")
                if mode == "portrait_road_crop":
                    rgb = apply_portrait_road_crop(rgb)
                tensors.append(predictor.transform(rgb))
            batch = torch.stack(tensors, dim=0).to(predictor.device)
            logits = predictor.model(batch)
            probs = torch.softmax(logits.float(), dim=1).detach().cpu()

            for idx, rec in enumerate(chunk):
                p_norm = float(probs[idx, normal_idx].item())
                p_pot = float(probs[idx, pothole_idx].item())
                rows.append(
                    {
                        "filename": rec["filename"],
                        "label": int(rec["label"]),
                        "label_name": rec["label_name"],
                        "subgroup": rec["subgroup"],
                        "is_portrait": bool(rec["is_portrait"]),
                        "prob_normal": p_norm,
                        "prob_pothole": p_pot,
                        "pred_05": int(p_pot >= 0.5),
                    }
                )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(records))
    for row in rows:
        row["infer_ms_per_img"] = elapsed_ms
    return rows


def summarize_ood_predictions(
    pred_rows: Sequence[Mapping[str, Any]],
    *,
    t_star: float | None = None,
    bootstrap_n: int = 1000,
    seed: int = 123,
) -> dict[str, Any]:
    """Compute overall, val-tuned t*, probability, bootstrap CI, and per-subgroup metrics."""
    y_true = [int(r["label"]) for r in pred_rows]
    probs = [float(r["prob_pothole"]) for r in pred_rows]
    preds_05 = [int(p >= 0.5) for p in probs]

    overall = compute_binary_metrics(y_true, preds_05)
    prob_metrics = compute_prob_metrics(y_true, probs)
    ci = bootstrap_f1_ci(y_true, preds_05, n_boot=bootstrap_n, seed=seed)

    tuned: dict[str, Any] | None = None
    if t_star is not None and math.isfinite(float(t_star)):
        preds_t = [int(p >= float(t_star)) for p in probs]
        tuned = {"threshold": float(t_star), **compute_binary_metrics(y_true, preds_t)}

    by_subgroup: dict[str, dict[str, Any]] = {}
    present_groups = [g for g in SUBGROUP_ORDER if any(r["subgroup"] == g for r in pred_rows)]
    for grp in present_groups:
        sub = [r for r in pred_rows if r["subgroup"] == grp]
        sy = [int(r["label"]) for r in sub]
        sp = [float(r["prob_pothole"]) for r in sub]
        spred = [int(p >= 0.5) for p in sp]
        m = compute_binary_metrics(sy, spred)
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        normal_count = tn + fp
        pothole_count = fn + tp
        by_subgroup[grp] = {
            "count": len(sub),
            "normal_count": int(normal_count),
            "pothole_count": int(pothole_count),
            "accuracy": m["accuracy"],
            "f1": m["f1"],
            "precision": m["precision"],
            "recall": m["recall"],
            "normal_fpr": float(fp / normal_count) if normal_count > 0 else None,
            "pothole_recall": float(tp / pothole_count) if pothole_count > 0 else None,
            "mean_prob": float(np.mean(sp)) if sp else None,
            "confusion_matrix": m["confusion_matrix"],
        }

    return {
        "count": len(pred_rows),
        "overall": overall,
        "prob_metrics": prob_metrics,
        "bootstrap_f1_ci": ci,
        "tuned_at_t_star": tuned,
        "by_subgroup": by_subgroup,
    }


def plot_ood_summary_figure(
    summary_models: Sequence[Mapping[str, Any]],
    pred_rows_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    images_dir: Path,
    output_path: Path,
    *,
    dpi: int = 300,
) -> Path | None:
    """Render 4-panel Suite 12 figure: DS-02 vs OOD gap, subgroup heatmap, crop A/B, hard errors."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from roadcls.viz import _MODEL_COLOR_RULES, _SUITE_RC, _model_colors

    if not summary_models:
        return None

    ordered = sorted(summary_models, key=lambda m: float(m["full_frame"]["overall"]["f1"]), reverse=True)
    labels = [str(m["label"]) for m in ordered]
    colors = _model_colors(labels)

    with plt.rc_context(_SUITE_RC):
        fig = plt.figure(figsize=(21, 14.5), constrained_layout=True)
        sg0 = ordered[0]["full_frame"].get("by_subgroup") or {}
        sg_parts = [
            f"{sg0[k]['count']} {SUBGROUP_TITLES.get(k, k)}"
            for k in SUBGROUP_ORDER
            if k in sg0 and sg0[k].get("count")
        ]
        sg_desc = " + ".join(sg_parts) if sg_parts else "External OOD"
        fig.suptitle(
            f"Suite 12 · External Field OOD Evaluation (n={ordered[0]['full_frame']['count']}: {sg_desc})",
            fontsize=15,
            fontweight="bold",
        )
        gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

        # (a) DS-02 Test F1 vs OOD F1 Dumbbell
        ax_a = fig.add_subplot(gs[0, 0])
        yv = np.arange(len(ordered))
        ds_f1s = [m.get("ds02_test_f1") for m in ordered]
        ood_f1s = [float(m["full_frame"]["overall"]["f1"]) for m in ordered]
        ci_lo = [float(m["full_frame"]["bootstrap_f1_ci"]["ci_low"]) for m in ordered]
        ci_hi = [float(m["full_frame"]["bootstrap_f1_ci"]["ci_high"]) for m in ordered]
        for i, m in enumerate(ordered):
            o = ood_f1s[i]
            d = ds_f1s[i]
            if d is not None:
                ax_a.plot([d, o], [i, i], color="#cbd5e1", lw=3.0, zorder=1)
                ax_a.scatter([d], [i], color="#64748b", s=52, marker="o", zorder=3, label="DS-02 Test F1" if i == 0 else None)
            ax_a.errorbar(
                [o], [i],
                xerr=[[max(0.0, o - ci_lo[i])], [max(0.0, ci_hi[i] - o)]],
                fmt="D", color=colors[labels[i]], ecolor="#94a3b8", elinewidth=1.1, capsize=2.5,
                markersize=6, zorder=4, label="External OOD F1 (95% CI)" if i == 0 else None,
            )
            delta_txt = f" ({o - d:+.3f})" if d is not None else ""
            ax_a.text(max(o, d or o) + 0.012, i, f"{o:.3f}{delta_txt}", va="center", fontsize=8)
        ax_a.set_yticks(yv)
        ax_a.set_yticklabels(labels)
        ax_a.invert_yaxis()
        ax_a.set_xlim(0.35, 1.12)
        ax_a.set_xlabel("F1 Score (t = 0.5)")
        ax_a.set_title("(a) Domain Generalization Gap: DS-02 Test vs External OOD", loc="left")
        ax_a.legend(loc="lower left")
        ax_a.grid(axis="x", alpha=0.3)

        # (b) Subgroup breakdown heatmap
        ax_b = fig.add_subplot(gs[0, 1])
        cols = ["OOD F1", "OOD PR-AUC", "Dashcam FPR↓", "School FPR↓", "School Rec↑", "Web Rec↑"]
        mat = np.full((len(ordered), len(cols)), np.nan)
        ann = [["" for _ in cols] for _ in ordered]
        for i, m in enumerate(ordered):
            ff = m["full_frame"]
            sg = ff["by_subgroup"]
            vals = [
                ff["overall"]["f1"],
                ff["prob_metrics"]["pr_auc"],
                (sg.get("dashcam_digits") or {}).get("normal_fpr"),
                (sg.get("school_phone") or {}).get("normal_fpr"),
                (sg.get("school_phone") or {}).get("pothole_recall"),
                (sg.get("web_commons") or {}).get("pothole_recall"),
            ]
            for j, v in enumerate(vals):
                if v is not None and math.isfinite(float(v)):
                    # Invert FPR so higher color always means better performance
                    mat[i, j] = (1.0 - float(v)) if j in (2, 3) else float(v)
                    ann[i][j] = f"{float(v) * 100:.1f}%" if j in (2, 3, 4, 5) else f"{float(v):.3f}"
                else:
                    ann[i][j] = "–"
        im = ax_b.imshow(np.ma.masked_invalid(mat), cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax_b.set_xticks(np.arange(len(cols)))
        ax_b.set_xticklabels(cols, rotation=18, ha="right")
        ax_b.set_yticks(np.arange(len(labels)))
        ax_b.set_yticklabels(labels)
        for i in range(len(ordered)):
            for j in range(len(cols)):
                val = mat[i, j]
                txt_col = "white" if (np.isfinite(val) and val > 0.55) else "#111827"
                ax_b.text(j, i, ann[i][j], ha="center", va="center", fontsize=8, color=txt_col)
        cbar = fig.colorbar(im, ax=ax_b, fraction=0.04, pad=0.02)
        cbar.set_label("Quality (higher = better; FPR shown as 1−FPR)")
        ax_b.set_title("(b) External OOD Subgroup Performance Breakdown", loc="left")

        # (c) Full-frame vs Portrait-Road-Crop comparison (if available)
        ax_c = fig.add_subplot(gs[1, 0])
        has_crop = any(m.get("portrait_road_crop") is not None for m in ordered)
        if has_crop:
            x = np.arange(len(ordered))
            w = 0.36
            ff_f1 = [float(m["full_frame"]["overall"]["f1"]) for m in ordered]
            cr_f1 = [float((m.get("portrait_road_crop") or m["full_frame"])["overall"]["f1"]) for m in ordered]
            ax_c.bar(x - w / 2, ff_f1, width=w, color="#2563eb", alpha=0.85, label="Full-frame resize")
            ax_c.bar(x + w / 2, cr_f1, width=w, color="#0d9488", alpha=0.85, label="Portrait road-center crop")
            for i in range(len(ordered)):
                diff = cr_f1[i] - ff_f1[i]
                ax_c.text(i, max(ff_f1[i], cr_f1[i]) + 0.012, f"{diff:+.2f}", ha="center", va="bottom", fontsize=7)
            ax_c.set_xticks(x)
            ax_c.set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
            ax_c.set_ylim(0.0, 1.08)
            ax_c.set_ylabel("External OOD F1 (t = 0.5)")
            ax_c.legend(loc="lower left")
            ax_c.grid(axis="y", alpha=0.3)
            ax_c.set_title("(c) Portrait Aspect-Ratio Mitigation: Full-Frame vs Road Crop", loc="left")
        else:
            ax_c.text(0.5, 0.5, "Portrait crop comparison disabled (--no-crop-compare)", ha="center", va="center", transform=ax_c.transAxes)
            ax_c.set_axis_off()

        # (d) Hardest OOD images across all models (lowest mean agreement with ground truth)
        sub_gs = gs[1, 1].subgridspec(2, 4, hspace=0.35, wspace=0.12)
        if pred_rows_by_model:
            model_list = list(pred_rows_by_model.keys())
            by_file: dict[str, list[Mapping[str, Any]]] = {}
            for mname in model_list:
                for row in pred_rows_by_model[mname]:
                    by_file.setdefault(str(row["filename"]), []).append(row)
            ranked_hard = []
            for fname, rlist in by_file.items():
                y = int(rlist[0]["label"])
                n_correct = sum(int(int(r["pred_05"]) == y) for r in rlist)
                mean_p = float(np.mean([float(r["prob_pothole"]) for r in rlist]))
                ranked_hard.append((n_correct, abs(mean_p - y), fname, y, str(rlist[0]["subgroup"]), mean_p, len(rlist)))
            ranked_hard.sort(key=lambda t: (t[0], -t[1], t[2]))
            for idx in range(8):
                ax = fig.add_subplot(sub_gs[idx // 4, idx % 4])
                if idx >= len(ranked_hard):
                    ax.set_axis_off()
                    continue
                n_ok, _err, fname, y, sgrp, mean_p, n_tot = ranked_hard[idx]
                img_path = images_dir / fname
                try:
                    with Image.open(img_path) as handle:
                        rgb = ImageOps.exif_transpose(handle).convert("RGB")
                        rgb.thumbnail((360, 360))
                        ax.imshow(np.asarray(rgb))
                except Exception:
                    ax.set_facecolor("#f3f4f6")
                ttl_col = "#b91c1c" if y == 1 else "#1d4ed8"
                short_name = fname if len(fname) <= 20 else f"…{fname[-19:]}"
                ax.set_title(
                    f"{'(d) ' if idx == 0 else ''}{'Pothole' if y == 1 else 'Normal'} ({n_ok}/{n_tot} ok)\n"
                    f"p̄={mean_p:.2f} · {sgrp[:7]} · {short_name}",
                    fontsize=7,
                    color=ttl_col,
                    loc="left",
                )
                ax.set_xticks([])
                ax.set_yticks([])

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=int(dpi), bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images-dir", type=Path, default=Path("images"))
    p.add_argument("--labels-path", type=Path, default=None, help="Default: <images-dir>/labels.json")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--research-dir", type=Path, default=Path("docs/research"))
    p.add_argument("--output-dir", type=Path, default=Path("docs/research/ood"))
    p.add_argument("--figure-path", type=Path, default=Path("docs/research/figures/fig12_ood_evaluation.png"))
    p.add_argument("--run-ids", nargs="*", default=None, help="Restrict to specific run IDs.")
    p.add_argument("--dataset-id", default=None, help="Filter runs to a specific dataset_id.")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--bootstrap-n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--no-crop-compare", action="store_true", help="Skip portrait_road_crop comparison mode.")
    p.add_argument("--no-figure", action="store_true", help="Skip saving fig12_ood_evaluation.png.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    import torch

    args = build_parser().parse_args(argv)
    records = load_ood_manifest(args.images_dir, args.labels_path)
    n_pos = sum(r["label"] == 1 for r in records)
    n_neg = len(records) - n_pos
    n_port = sum(r["is_portrait"] for r in records)
    _log(f"[ood] loaded {len(records)} images from {args.images_dir} (normal={n_neg}, pothole={n_pos}, portrait={n_port})")

    runs = discover_runs(args.runs_dir, args.research_dir, run_ids=args.run_ids, dataset_id=args.dataset_id)
    runs_with_ckpt = [r for r in runs if r.get("checkpoint_path")]
    if not runs_with_ckpt:
        _log(f"[ood] ERROR: no runs with best.pth found under {args.runs_dir}")
        return 1

    device = get_device(args.device)
    _log(f"[ood] evaluating {len(runs_with_ckpt)} model(s) on device={device}")

    modes = ["full_frame"] if args.no_crop_compare else ["full_frame", "portrait_road_crop"]
    summary_models: list[dict[str, Any]] = []
    full_preds_by_model: dict[str, list[dict[str, Any]]] = {}
    all_pred_csv_rows: list[dict[str, Any]] = []

    for idx, run in enumerate(runs_with_ckpt, 1):
        t0 = time.perf_counter()
        row_info = results_row(run)
        ds_f1 = row_info.get("test_f1")
        t_star = row_info.get("t_star")
        predictor = load_predictor(run["checkpoint_path"], device=device)
        try:
            mode_results: dict[str, Any] = {}
            for mode in modes:
                preds = predict_ood_records(predictor, records, mode=mode, batch_size=args.batch_size)
                metrics = summarize_ood_predictions(preds, t_star=t_star, bootstrap_n=args.bootstrap_n, seed=args.seed)
                mode_results[mode] = metrics
                if mode == "full_frame":
                    full_preds_by_model[run["label"]] = preds
                for pr in preds:
                    all_pred_csv_rows.append(
                        {
                            "run_id": run["run_id"],
                            "experiment_key": run["experiment_key"],
                            "label_display": run["label"],
                            "mode": mode,
                            "filename": pr["filename"],
                            "subgroup": pr["subgroup"],
                            "is_portrait": int(pr["is_portrait"]),
                            "y_true": pr["label"],
                            "prob_pothole": f"{pr['prob_pothole']:.6f}",
                            "pred_05": pr["pred_05"],
                            "pred_tuned": int(pr["prob_pothole"] >= float(t_star)) if t_star is not None else "",
                        }
                    )
        finally:
            del predictor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        ff = mode_results["full_frame"]
        cr = mode_results.get("portrait_road_crop")
        entry = {
            "run_id": run["run_id"],
            "experiment_key": run["experiment_key"],
            "label": run["label"],
            "dataset_id": run.get("dataset_id"),
            "ds02_test_f1": float(ds_f1) if ds_f1 is not None else None,
            "t_star": float(t_star) if t_star is not None else None,
            "ood_f1_delta_vs_ds02": (float(ff["overall"]["f1"]) - float(ds_f1)) if ds_f1 is not None else None,
            "full_frame": ff,
            "portrait_road_crop": cr,
        }
        summary_models.append(entry)
        sg = ff["by_subgroup"]
        dash_fpr = (sg.get("dashcam_digits") or {}).get("normal_fpr")
        sch_fpr = (sg.get("school_phone") or {}).get("normal_fpr")
        web_rec = (sg.get("web_commons") or {}).get("pothole_recall")
        crop_str = f" crop_f1={cr['overall']['f1']:.4f}" if cr else ""
        _log(
            f"[{idx:02d}/{len(runs_with_ckpt):02d}] {run['label']:<20} "
            f"OOD_F1={ff['overall']['f1']:.4f} (DS02={ds_f1 or 0:.4f}, Δ={(ff['overall']['f1'] - (ds_f1 or 0)):+.4f}) "
            f"PR-AUC={ff['prob_metrics']['pr_auc']:.4f} "
            f"DashFPR={dash_fpr if dash_fpr is not None else float('nan'):.1%} "
            f"SchFPR={sch_fpr if sch_fpr is not None else float('nan'):.1%} "
            f"WebRec={web_rec if web_rec is not None else float('nan'):.1%}"
            f"{crop_str} ({time.perf_counter() - t0:.1f}s)"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = args.output_dir / "ood_summary.json"
    summary_payload = {
        "images_dir": str(args.images_dir),
        "dataset_count": len(records),
        "class_counts": {"normal": n_neg, "pothole": n_pos},
        "portrait_count": n_port,
        "subgroup_counts": {
            g: sum(r["subgroup"] == g for r in records)
            for g in SUBGROUP_ORDER
            if any(r["subgroup"] == g for r in records)
        },
        "models": summary_models,
    }
    summary_json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_csv_path = args.output_dir / "ood_summary.csv"
    csv_fields = [
        "experiment_key", "label", "run_id", "ds02_test_f1",
        "ood_f1", "ood_f1_ci_low", "ood_f1_ci_high", "ood_f1_delta",
        "ood_acc", "ood_prec", "ood_rec", "ood_pr_auc", "ood_roc_auc", "ood_ece",
        "t_star", "ood_f1_tuned",
        "dashcam_normal_fpr", "school_normal_fpr", "school_pothole_rec", "web_pothole_rec",
        "crop_ood_f1", "crop_school_normal_fpr", "crop_web_pothole_rec",
    ]
    with summary_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for m in sorted(summary_models, key=lambda x: float(x["full_frame"]["overall"]["f1"]), reverse=True):
            ff = m["full_frame"]
            sg = ff["by_subgroup"]
            cr = m.get("portrait_road_crop") or {}
            cr_sg = cr.get("by_subgroup") or {}
            writer.writerow(
                {
                    "experiment_key": m["experiment_key"],
                    "label": m["label"],
                    "run_id": m["run_id"],
                    "ds02_test_f1": f"{m['ds02_test_f1']:.6f}" if m["ds02_test_f1"] is not None else "",
                    "ood_f1": f"{ff['overall']['f1']:.6f}",
                    "ood_f1_ci_low": f"{ff['bootstrap_f1_ci']['ci_low']:.6f}",
                    "ood_f1_ci_high": f"{ff['bootstrap_f1_ci']['ci_high']:.6f}",
                    "ood_f1_delta": f"{m['ood_f1_delta_vs_ds02']:+.6f}" if m["ood_f1_delta_vs_ds02"] is not None else "",
                    "ood_acc": f"{ff['overall']['accuracy']:.6f}",
                    "ood_prec": f"{ff['overall']['precision']:.6f}",
                    "ood_rec": f"{ff['overall']['recall']:.6f}",
                    "ood_pr_auc": f"{ff['prob_metrics']['pr_auc']:.6f}",
                    "ood_roc_auc": f"{ff['prob_metrics']['roc_auc']:.6f}",
                    "ood_ece": f"{ff['prob_metrics']['ece']:.6f}",
                    "t_star": f"{m['t_star']:.4f}" if m["t_star"] is not None else "",
                    "ood_f1_tuned": f"{ff['tuned_at_t_star']['f1']:.6f}" if ff.get("tuned_at_t_star") else "",
                    "dashcam_normal_fpr": f"{sg['dashcam_digits']['normal_fpr']:.6f}" if "dashcam_digits" in sg and sg["dashcam_digits"]["normal_fpr"] is not None else "",
                    "school_normal_fpr": f"{sg['school_phone']['normal_fpr']:.6f}" if "school_phone" in sg and sg["school_phone"]["normal_fpr"] is not None else "",
                    "school_pothole_rec": f"{sg['school_phone']['pothole_recall']:.6f}" if "school_phone" in sg and sg["school_phone"]["pothole_recall"] is not None else "",
                    "web_pothole_rec": f"{sg['web_commons']['pothole_recall']:.6f}" if "web_commons" in sg and sg["web_commons"]["pothole_recall"] is not None else "",
                    "crop_ood_f1": f"{cr['overall']['f1']:.6f}" if cr else "",
                    "crop_school_normal_fpr": f"{cr_sg['school_phone']['normal_fpr']:.6f}" if "school_phone" in cr_sg and cr_sg["school_phone"]["normal_fpr"] is not None else "",
                    "crop_web_pothole_rec": f"{cr_sg['web_commons']['pothole_recall']:.6f}" if "web_commons" in cr_sg and cr_sg["web_commons"]["pothole_recall"] is not None else "",
                }
            )

    preds_csv_path = args.output_dir / "ood_predictions.csv"
    with preds_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "run_id", "experiment_key", "label_display", "mode", "filename",
                "subgroup", "is_portrait", "y_true", "prob_pothole", "pred_05", "pred_tuned",
            ],
        )
        writer.writeheader()
        writer.writerows(all_pred_csv_rows)

    _log(f"[ood] saved {summary_json_path}")
    _log(f"[ood] saved {summary_csv_path}")
    _log(f"[ood] saved {preds_csv_path}")

    if not args.no_figure:
        fig_path = plot_ood_summary_figure(
            summary_models, full_preds_by_model, args.images_dir, args.figure_path, dpi=args.dpi
        )
        if fig_path is not None:
            _log(f"[ood] saved {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

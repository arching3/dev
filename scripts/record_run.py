"""Record completed training runs from runs/<run_id> into Git-tracked docs/research/.

Copies only lightweight metadata and metrics (config.json, host.json, metrics.json,
history.csv) — never .pth checkpoints — and upserts a summary row in
docs/research/results.csv.

Zero external dependencies (Python standard library only).

Examples:
  python scripts/record_run.py vit_b16_linear_probe_20261208_002822 --phase pilot --backbone vit_b16 --head linear
  python scripts/record_run.py --all
  python scripts/record_run.py --list
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = ROOT / "runs"
DEFAULT_RESEARCH_DIR = ROOT / "docs" / "research"
LIGHTWEIGHT_FILES = ("config.json", "host.json", "metrics.json", "history.csv")
PREDICTIONS_FILE = "test_predictions.csv"  # copied only with --include-predictions
KNOWN_BACKBONES = (
    "deeplabv3_resnet50",
    "unet_resnet50",
    "yolo11m_seg",
    "swin_base",
    "dinov2_vitb14",
    "vgg16_bn",
    "vgg16",
    "resnet50",
    "mixer_b16",
    "vit_b16",
    "vit_tiny_smoke",
)
COMMON_HEAD_BACKBONES = frozenset(
    {
        "deeplabv3_resnet50",
        "unet_resnet50",
        "yolo11m_seg",
        "swin_base",
        "dinov2_vitb14",
        "vgg16_bn",
        "resnet50",
        "mixer_b16",
        "vit_b16",
        "vit_tiny_smoke",
    }
)

CSV_COLUMNS = [
    "run_id",
    "recorded_at",
    "phase",
    "experiment_key",
    "backbone",
    "head",
    "dataset_id",
    "best_epoch",
    "history_epochs",
    "image_size",
    "batch_size",
    "lr",
    "seed",
    "threshold",
    "test_acc",
    "test_prec",
    "test_rec",
    "test_f1",
    "aihub_acc",
    "aihub_prec",
    "aihub_rec",
    "aihub_f1",
    "aihub_fpr",
    "rdd_acc",
    "rdd_prec",
    "rdd_rec",
    "rdd_f1",
    "rdd_fpr",
    "best_val_f1",
    "best_val_loss",
    "total_sec",
    "gpu",
    "note",
    "lr_scheduler",
    "bbox_crop_prob",
    "trainable_params",
    "total_params",
    "pr_auc",
    "roc_auc",
    "ece",
    "t_star",
    "test_f1_tuned",
    "infer_ms",
]

KST = timezone(timedelta(hours=9))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _fmt_float(value: Any, digits: int = 4) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return ""


def _compute_fpr(cm: Any) -> float | None:
    if not (isinstance(cm, list) and len(cm) == 2 and isinstance(cm[0], list) and len(cm[0]) == 2):
        return None
    tn, fp = cm[0][0], cm[0][1]
    denom = tn + fp
    if denom <= 0:
        return None
    return float(fp) / float(denom)


def _dig(data: Any, *keys: str) -> Any:
    """Safely walk nested dicts; returns None when any level is missing."""
    cur = data
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _str_val(value: Any) -> str:
    return "" if value is None else str(value)


def _first_present(*values: Any) -> Any:
    for v in values:
        if v is not None and v != "":
            return v
    return None


def _sum_history_seconds(history_csv: Path) -> float | None:
    if not history_csv.is_file():
        return None
    total = 0.0
    found = False
    with open(history_csv, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw = row.get("seconds") or row.get("epoch_sec") or row.get("elapsed_sec")
            if raw:
                try:
                    total += float(raw)
                    found = True
                except ValueError:
                    pass
    return total if found else None


def _extract_gpu_name(host: dict[str, Any]) -> str:
    for key in ("gpu_name", "device_name", "gpu"):
        val = host.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    devices = host.get("device_names") or host.get("gpus")
    if isinstance(devices, list) and devices:
        return str(devices[0])
    return ""


def _infer_backbone_and_head(config: dict[str, Any], metrics: dict[str, Any]) -> tuple[str, str]:
    spec = config.get("model_spec") if isinstance(config.get("model_spec"), dict) else {}
    backbone = str(spec.get("backbone") or spec.get("arch") or "")
    head = str(spec.get("head") or "")
    exp_key = str(metrics.get("experiment_key") or config.get("experiment_key") or "")
    if not backbone and exp_key:
        for cand in KNOWN_BACKBONES:
            if cand in exp_key:
                backbone = cand
                break
    if not head:
        # Legacy pilot runs used a plain linear head; the 6 comparison backbones share CommonHead.
        head = "common_head" if backbone in COMMON_HEAD_BACKBONES else "linear"
    return backbone, head


def build_summary_row(
    run_dir: Path,
    *,
    phase: str = "",
    backbone: str = "",
    head: str = "",
    note: str = "",
) -> dict[str, str]:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"metrics.json not found in {run_dir} (is the run completed?)")

    metrics = _read_json(metrics_path)
    config = _read_json(run_dir / "config.json")
    host = _read_json(run_dir / "host.json")

    run_id = str(metrics.get("run_id") or run_dir.name)
    exp_key = str(metrics.get("experiment_key") or config.get("experiment_key") or "")
    inferred_backbone, inferred_head = _infer_backbone_and_head(config, metrics)
    resolved_backbone = backbone or inferred_backbone
    resolved_head = head or inferred_head

    cfg_block = config.get("config") if isinstance(config.get("config"), dict) else config
    test_block = metrics.get("test") if isinstance(metrics.get("test"), dict) else {}
    overall = test_block.get("overall") if isinstance(test_block.get("overall"), dict) else {}
    by_source = test_block.get("by_source") if isinstance(test_block.get("by_source"), dict) else {}
    aihub = by_source.get("aihub") if isinstance(by_source.get("aihub"), dict) else {}
    rdd = by_source.get("rdd2022") if isinstance(by_source.get("rdd2022"), dict) else {}

    total_sec = _sum_history_seconds(run_dir / "history.csv")

    prob_overall = _dig(test_block, "prob_metrics", "overall")
    prob_overall = prob_overall if isinstance(prob_overall, dict) else {}
    tuned_f1 = _dig(test_block, "tuned_at_t_star", "overall", "f1")
    trainable = _first_present(metrics.get("trainable_params"), host.get("trainable_params"))
    total_params = _first_present(metrics.get("total_params"), host.get("total_params"))

    return {
        "run_id": run_id,
        "recorded_at": datetime.now(KST).strftime("%Y-%m-%d"),
        "phase": phase,
        "experiment_key": exp_key,
        "backbone": resolved_backbone,
        "head": resolved_head,
        "dataset_id": str(metrics.get("dataset_id") or ""),
        "best_epoch": str(metrics.get("best_epoch") if metrics.get("best_epoch") is not None else ""),
        "history_epochs": str(metrics.get("history_epochs") if metrics.get("history_epochs") is not None else ""),
        "image_size": str(cfg_block.get("image_size") if cfg_block.get("image_size") is not None else ""),
        "batch_size": str(cfg_block.get("batch_size") if cfg_block.get("batch_size") is not None else ""),
        "lr": str(cfg_block.get("lr") if cfg_block.get("lr") is not None else ""),
        "seed": str(cfg_block.get("seed") if cfg_block.get("seed") is not None else ""),
        "threshold": str(metrics.get("threshold") if metrics.get("threshold") is not None else ""),
        "test_acc": _fmt_float(overall.get("accuracy")),
        "test_prec": _fmt_float(overall.get("precision")),
        "test_rec": _fmt_float(overall.get("recall")),
        "test_f1": _fmt_float(overall.get("f1")),
        "aihub_acc": _fmt_float(aihub.get("accuracy")),
        "aihub_prec": _fmt_float(aihub.get("precision")),
        "aihub_rec": _fmt_float(aihub.get("recall")),
        "aihub_f1": _fmt_float(aihub.get("f1")),
        "aihub_fpr": _fmt_float(_compute_fpr(aihub.get("confusion_matrix"))),
        "rdd_acc": _fmt_float(rdd.get("accuracy")),
        "rdd_prec": _fmt_float(rdd.get("precision")),
        "rdd_rec": _fmt_float(rdd.get("recall")),
        "rdd_f1": _fmt_float(rdd.get("f1")),
        "rdd_fpr": _fmt_float(_compute_fpr(rdd.get("confusion_matrix"))),
        "best_val_f1": _fmt_float(metrics.get("best_val_f1")),
        "best_val_loss": _fmt_float(metrics.get("best_val_loss")),
        "total_sec": _fmt_float(total_sec, digits=1),
        "gpu": _extract_gpu_name(host),
        "note": note,
        "lr_scheduler": _str_val(cfg_block.get("lr_scheduler")),
        "bbox_crop_prob": _str_val(cfg_block.get("bbox_crop_prob")),
        "trainable_params": _str_val(trainable),
        "total_params": _str_val(total_params),
        "pr_auc": _fmt_float(prob_overall.get("pr_auc")),
        "roc_auc": _fmt_float(prob_overall.get("roc_auc")),
        "ece": _fmt_float(prob_overall.get("ece")),
        "t_star": _fmt_float(metrics.get("t_star")),
        "test_f1_tuned": _fmt_float(tuned_f1),
        "infer_ms": _fmt_float(metrics.get("infer_ms_per_img"), digits=3),
    }


def _load_results_csv(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        return []
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows: list[dict[str, str]] = []
        for row in reader:
            rows.append({col: str(row.get(col, "") or "") for col in CSV_COLUMNS})
        return rows


def _write_results_csv(csv_path: Path, rows: list[dict[str, str]]) -> None:
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})
    _atomic_write_text(csv_path, buf.getvalue())


def record_run(
    run_dir: Path,
    *,
    research_dir: Path = DEFAULT_RESEARCH_DIR,
    phase: str = "",
    backbone: str = "",
    head: str = "",
    note: str = "",
    include_predictions: bool = False,
) -> dict[str, str]:
    row = build_summary_row(run_dir, phase=phase, backbone=backbone, head=head, note=note)
    run_id = row["run_id"]

    dest_run_dir = research_dir / "runs" / run_id
    dest_run_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for fname in LIGHTWEIGHT_FILES:
        src = run_dir / fname
        if src.is_file():
            shutil.copy2(src, dest_run_dir / fname)
            copied.append(fname)

    if include_predictions:
        pred_src = run_dir / PREDICTIONS_FILE
        if pred_src.is_file():
            shutil.copy2(pred_src, dest_run_dir / PREDICTIONS_FILE)
            copied.append(PREDICTIONS_FILE)
        else:
            print(f"Warning: {PREDICTIONS_FILE} not found in {run_dir}; skipped.", file=sys.stderr)

    csv_path = research_dir / "results.csv"
    rows = _load_results_csv(csv_path)
    updated = False
    for idx, existing in enumerate(rows):
        if existing.get("run_id") == run_id:
            # Preserve existing manual annotations when CLI flags were omitted.
            merged = dict(row)
            for keep_key in ("phase", "backbone", "head", "note"):
                if not merged[keep_key] and existing.get(keep_key):
                    merged[keep_key] = existing[keep_key]
            rows[idx] = merged
            row = merged
            updated = True
            break
    if not updated:
        rows.append(row)

    _write_results_csv(csv_path, rows)
    print(f"Recorded {run_id} -> {dest_run_dir.relative_to(ROOT) if dest_run_dir.is_relative_to(ROOT) else dest_run_dir} ({', '.join(copied)})")
    print(
        f"| `{row['run_id']}` | {row['backbone'] or '-'} | {row['head'] or '-'} | "
        f"{row['test_f1'] or '-'} | {row['aihub_f1'] or '-'} (FPR {row['aihub_fpr'] or '-'}) | "
        f"{row['rdd_f1'] or '-'} (FPR {row['rdd_fpr'] or '-'}) | {row['total_sec'] or '-'}s |"
    )
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("run_ids", nargs="*", help="Run ID(s) or path(s) under runs/ to record.")
    parser.add_argument("--all", action="store_true", help="Record all completed runs containing metrics.json.")
    parser.add_argument("--list", action="store_true", help="List currently recorded runs from results.csv.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="Source runs directory.")
    parser.add_argument("--research-dir", type=Path, default=DEFAULT_RESEARCH_DIR, help="Target docs/research directory.")
    parser.add_argument("--phase", default="", help="Experiment phase label (e.g. phase0, phase1).")
    parser.add_argument("--backbone", default="", help="Override backbone name (e.g. vgg16_bn, resnet50, mixer_b16, vit_b16).")
    parser.add_argument("--head", default="", help="Override common head identifier (e.g. linear, ln_drop_linear).")
    parser.add_argument("--note", default="", help="Short note to record in results.csv.")
    parser.add_argument(
        "--include-predictions",
        action="store_true",
        default=False,
        help="Also copy test_predictions.csv into docs/research/runs/<run_id>/ (never copies .pth).",
    )
    args = parser.parse_args(argv)

    if args.list:
        rows = _load_results_csv(args.research_dir / "results.csv")
        if not rows:
            print("No recorded runs in results.csv.")
            return 0
        for r in rows:
            print(
                f"{r['run_id']}  phase={r['phase'] or '-'}  backbone={r['backbone'] or '-'}  "
                f"test_f1={r['test_f1'] or '-'}  aihub_f1={r['aihub_f1'] or '-'}  rdd_f1={r['rdd_f1'] or '-'}"
            )
        return 0

    targets: list[Path] = []
    if args.all:
        if args.runs_dir.is_dir():
            for child in sorted(args.runs_dir.iterdir()):
                if child.is_dir() and (child / "metrics.json").is_file():
                    targets.append(child)
    else:
        for item in args.run_ids:
            cand = Path(item)
            if not cand.is_dir():
                cand = args.runs_dir / item
            targets.append(cand)

    if not targets:
        parser.error("Specify one or more run_ids, --all, or --list.")

    for run_dir in targets:
        record_run(
            run_dir,
            research_dir=args.research_dir,
            phase=args.phase,
            backbone=args.backbone,
            head=args.head,
            note=args.note,
            include_predictions=args.include_predictions,
        )

    print("Next: update docs/research/EXPERIMENT_LOG.md if needed, then run:")
    print("  node scripts/document-sync.cjs sync")
    print("  node scripts/memory.cjs check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

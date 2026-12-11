"""Generate the 11 topic-grouped multi-panel Subplot suites (fig01..fig11) for the report / slides.

Reads recorded runs (``docs/research/results.csv`` + ``docs/research/runs/<run_id>``) and full
run folders (``runs/<run_id>``: ``metrics.json``, ``history.csv``, ``test_predictions.csv``,
``best.pth``), the dataset manifest and optional ``data/bboxes.json``. Every suite checks its own
prerequisites; missing inputs produce a clear SKIP line instead of an error.

Examples:
    python scripts/generate_figures.py
    python scripts/generate_figures.py --suites 1 2 7 --dpi 200
    python scripts/generate_figures.py --suites 4 8 11 --device cuda --max-embed-samples 800
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SUITE_TITLES = {
    1: "Learning curves & evaluation overview",
    2: "Slice metrics & confusion matrices",
    3: "Misclassified gallery",
    4: "Per-model XAI deep dive",
    5: "BBox crop preview",
    6: "Dataset EDA",
    7: "Calibration & thresholds",
    8: "Feature-space projection",
    9: "Model agreement & difficulty",
    10: "Environment & size sensitivity",
    11: "Same-image multi-model XAI & dynamics",
}
SUITE_FILES = {
    1: "fig01_learning_and_overview.png",
    2: "fig02_slices_and_confusion.png",
    3: "fig03_misclassified_gallery.png",
    4: "fig04_xai_{key}_{anchor}.png",
    5: "fig05_bbox_crop_preview.png",
    6: "fig06_dataset_eda.png",
    7: "fig07_calibration_and_thresholds.png",
    8: "fig08_feature_space_projection.png",
    9: "fig09_model_agreement_and_difficulty.png",
    10: "fig10_env_and_size_sensitivity.png",
    11: "fig11_six_model_xai_and_dynamics.png",
}
# Experiment order used for figure ordering (EXPERIMENT_PLAN.md numbering).
EXPERIMENT_ORDER = (
    "vit_b16_linear_probe",
    "vit_b16_last4",
    "vit_b16_full",
    "vgg16_bn_full",
    "resnet50_full",
    "mixer_b16_full",
    "swin_base_full",
    "dinov2_vitb14_full",
    "vit_b16_384",
    "vit_b16_full_bbox_crop",
    "unet_resnet50_full",
    "deeplabv3_resnet50_full",
    "yolo11m_seg_full",
    "swin_base_ood_aug",
    "swin_base_ood_full",
    "vit_b16_384_ood_full",
    "yolo11m_seg_ood_full",
)
# Preferred representative run per distinct architecture for XAI / embedding suites
# (Part 2: 6 classification backbones + Part 5: 3 segmentation/detection transfers).
REPRESENTATIVE_MODEL_KEYS = (
    "vgg16_bn_full",
    "resnet50_full",
    "mixer_b16_full",
    "vit_b16_full",
    "swin_base_full",
    "dinov2_vitb14_full",
    "unet_resnet50_full",
    "deeplabv3_resnet50_full",
    "yolo11m_seg_full",
)
SIX_MODEL_KEYS = REPRESENTATIVE_MODEL_KEYS


class SuiteSkipped(Exception):
    """Raised by a suite builder when a prerequisite is missing."""


def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Run discovery
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_results_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(r) for r in csv.DictReader(handle)]


def _first_existing(*paths: Path | None) -> Path | None:
    for p in paths:
        if p is not None and p.is_file():
            return p
    return None


def _sf(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _fpr(cm: Any) -> float | None:
    try:
        (tn, fp), _ = cm
        return float(fp) / float(tn + fp) if (tn + fp) > 0 else None
    except (TypeError, ValueError):
        return None


def discover_runs(
    runs_dir: Path,
    research_dir: Path,
    *,
    run_ids: Sequence[str] | None = None,
    dataset_id: str | None = None,
    latest_per_key: bool = True,
) -> list[dict[str, Any]]:
    """Collect runs from results.csv and runs_dir; keep the latest run per experiment_key."""
    from roadcls.viz import display_name

    csv_rows = {r.get("run_id", ""): r for r in _read_results_csv(research_dir / "results.csv") if r.get("run_id")}
    candidates: set[str] = set(csv_rows)
    if runs_dir.is_dir():
        for child in runs_dir.iterdir():
            if child.is_dir() and (child / "metrics.json").is_file():
                candidates.add(child.name)
    if run_ids:
        wanted = set(run_ids)
        candidates &= wanted
        missing = wanted - candidates
        for rid in sorted(missing):
            _log(f"[runs] requested run_id not found: {rid}")

    runs: list[dict[str, Any]] = []
    for rid in sorted(candidates):
        run_dir = runs_dir / rid
        rec_dir = research_dir / "runs" / rid
        metrics_path = _first_existing(run_dir / "metrics.json", rec_dir / "metrics.json")
        metrics = _read_json(metrics_path) if metrics_path else None
        row = csv_rows.get(rid, {})
        config_path = _first_existing(run_dir / "config.json", rec_dir / "config.json")
        config = (_read_json(config_path) if config_path else None) or {}
        key = str((metrics or {}).get("experiment_key") or row.get("experiment_key") or config.get("experiment_key") or rid)
        ds = str((metrics or {}).get("dataset_id") or row.get("dataset_id") or "")
        if dataset_id and ds and ds != dataset_id:
            continue
        runs.append({
            "run_id": rid,
            "experiment_key": key,
            "label": display_name(key),
            "dataset_id": ds,
            "phase": row.get("phase", ""),
            "recorded_at": row.get("recorded_at", ""),
            "csv_row": row,
            "metrics": metrics,
            "config": config,
            "history_path": _first_existing(run_dir / "history.csv", rec_dir / "history.csv"),
            "predictions_path": _first_existing(run_dir / "test_predictions.csv", rec_dir / "test_predictions.csv"),
            "checkpoint_path": _first_existing(run_dir / "best.pth"),
        })

    if latest_per_key:
        latest: dict[str, dict[str, Any]] = {}
        for run in sorted(runs, key=lambda r: (r["recorded_at"], r["run_id"])):
            latest[run["experiment_key"]] = run
        runs = list(latest.values())

    order = {k: i for i, k in enumerate(EXPERIMENT_ORDER)}
    runs.sort(key=lambda r: (order.get(r["experiment_key"], len(order)), r["experiment_key"], r["run_id"]))
    seen: dict[str, int] = {}
    for run in runs:
        seen[run["label"]] = seen.get(run["label"], 0) + 1
    for run in runs:
        if seen[run["label"]] > 1:
            run["label"] = f"{run['label']} [{run['experiment_key']}]"
    return runs


def results_row(run: Mapping[str, Any]) -> dict[str, Any]:
    """results.csv row enriched with metrics.json (CI, AUCs, per-source F1/FPR, params, latency)."""
    row: dict[str, Any] = dict(run.get("csv_row") or {})
    row["label"] = run["label"]
    row["experiment_key"] = run["experiment_key"]
    met = run.get("metrics") or {}
    test = met.get("test") or {}
    overall = test.get("overall") or {}
    by_source = test.get("by_source") or {}
    prob = (test.get("prob_metrics") or {}).get("overall") or {}
    ci = test.get("bootstrap_f1_ci") or {}

    def put(key: str, value: Any) -> None:
        if value is not None:
            row[key] = value

    put("test_f1", _sf(overall.get("f1")))
    put("test_f1_ci_low", _sf(ci.get("ci_low")))
    put("test_f1_ci_high", _sf(ci.get("ci_high")))
    put("pr_auc", _sf(prob.get("pr_auc")))
    put("roc_auc", _sf(prob.get("roc_auc")))
    put("ece", _sf(prob.get("ece")))
    for src, prefix in (("aihub", "aihub"), ("rdd2022", "rdd")):
        block = by_source.get(src) or {}
        put(f"{prefix}_f1", _sf(block.get("f1")))
        put(f"{prefix}_fpr", _fpr(block.get("confusion_matrix")))
    put("total_params", _sf(met.get("total_params")))
    put("trainable_params", _sf(met.get("trainable_params")))
    put("infer_ms", _sf(met.get("infer_ms_per_img")))
    put("t_star", _sf(met.get("t_star")))
    return row


# ---------------------------------------------------------------------------
# Shared context (lazy loading)
# ---------------------------------------------------------------------------


class Context:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.data_dir: Path = args.data_dir
        self.output_dir: Path = args.output_dir
        self.manifest_path: Path = args.manifest or (args.data_dir / "manifest.csv")
        self.runs = discover_runs(args.runs_dir, args.research_dir, run_ids=args.run_ids, dataset_id=args.dataset_id)
        self._manifest: list[Any] | None = None
        self._manifest_loaded = False
        self._predictions: dict[str, list[dict[str, Any]]] | None = None
        self._anchors: dict[str, Any] | None = None
        self._model_cache: dict[str, dict[str, Any]] = {}
        self._device = None

    # --- data -------------------------------------------------------------
    @property
    def manifest(self) -> list[Any] | None:
        if not self._manifest_loaded:
            self._manifest_loaded = True
            if self.manifest_path.is_file():
                from roadcls.data import load_manifest

                try:
                    self._manifest = load_manifest(self.manifest_path)
                except (OSError, ValueError) as exc:
                    _log(f"[data] failed to load manifest {self.manifest_path}: {exc}")
        return self._manifest

    def require_manifest(self) -> list[Any]:
        if not self.manifest:
            raise SuiteSkipped(f"manifest not found: {self.manifest_path}")
        return self.manifest

    @property
    def data_available(self) -> bool:
        return self.data_dir.is_dir()

    def metrics_by_run(self) -> dict[str, dict[str, Any]]:
        return {r["label"]: r["metrics"] for r in self.runs if r.get("metrics")}

    def histories_by_run(self) -> dict[str, Path]:
        return {r["label"]: r["history_path"] for r in self.runs if r.get("history_path")}

    def predictions_by_run(self) -> dict[str, list[dict[str, Any]]]:
        if self._predictions is None:
            from roadcls.viz import _normalize_pred_rows

            index = {str(r.path): r for r in self.manifest} if self.manifest else None
            self._predictions = {}
            for run in self.runs:
                path = run.get("predictions_path")
                if path is None:
                    continue
                try:
                    rows = _normalize_pred_rows(path, index)
                except (OSError, ValueError) as exc:
                    _log(f"[data] unreadable predictions for {run['run_id']}: {exc}")
                    continue
                if rows:
                    self._predictions[run["label"]] = rows
        return self._predictions

    def primary_run(self) -> dict[str, Any] | None:
        scored = []
        for run in self.runs:
            f1 = _sf(results_row(run).get("test_f1"))
            if f1 is not None:
                scored.append((f1, run))
        return max(scored, key=lambda t: t[0])[1] if scored else None

    # --- models / XAI -------------------------------------------------------
    @property
    def device(self):
        if self._device is None:
            from roadcls.config import get_device

            self._device = get_device(self.args.device)
        return self._device

    def six_model_runs(self) -> list[dict[str, Any]]:
        with_ckpt = [r for r in self.runs if r.get("checkpoint_path")]
        by_key = {r["experiment_key"]: r for r in with_ckpt}
        chosen = [by_key[k] for k in REPRESENTATIVE_MODEL_KEYS if k in by_key]
        if len(chosen) < 6:
            for r in with_ckpt:
                if r not in chosen and len(chosen) < 6:
                    chosen.append(r)
        return chosen[: len(REPRESENTATIVE_MODEL_KEYS)]

    def anchors(self) -> dict[str, Any]:
        if self._anchors is None:
            from roadcls.xai import load_anchor_samples, select_anchor_samples

            path: Path = self.args.anchors_path
            if path.is_file() and not self.args.refresh_anchors:
                self._anchors = load_anchor_samples(path)
                _log(f"[anchors] loaded {path} ({len(self._anchors['anchors'])} anchors)")
            else:
                self.require_manifest()
                self._anchors = select_anchor_samples(self.manifest_path, self.data_dir, split="test",
                                                      output_path=path, seed=self.args.seed)
                _log(f"[anchors] selected {len(self._anchors['anchors'])} anchors -> {path}")
        return self._anchors

    def anchor_image(self, rel_path: str):
        from PIL import Image
        from roadcls.data import safe_rel_path

        with Image.open(safe_rel_path(rel_path, self.data_dir)) as handle:
            return handle.convert("RGB")

    def model_outputs(self, run: Mapping[str, Any], *, need_xai: bool, need_embeddings: bool) -> dict[str, Any]:
        """Load best.pth once per run and compute anchor XAI and/or embeddings (cached)."""
        cache = self._model_cache.setdefault(run["run_id"], {})
        want_xai = need_xai and "xai" not in cache
        want_emb = need_embeddings and "embeddings" not in cache
        if not (want_xai or want_emb):
            return cache
        import numpy as np
        import torch
        from roadcls.predict import load_predictor
        from roadcls.xai import explain_image, extract_embeddings

        t0 = time.time()
        predictor = load_predictor(run["checkpoint_path"], device=self.device)
        model = predictor.model
        arch = str(getattr(model, "arch", "") or ((run.get("config") or {}).get("model_spec") or {}).get("arch", ""))
        cache["arch"] = arch
        try:
            if want_xai:
                xai_by_cat: dict[str, Any] = {}
                images: dict[str, Any] = {}
                for cat, rel in self.anchors()["anchors"].items():
                    try:
                        img = self.anchor_image(rel)
                    except (OSError, ValueError) as exc:
                        _log(f"    [xai] anchor image unavailable ({cat}: {rel}): {exc}")
                        continue
                    tensor = predictor.transform(img)
                    res = explain_image(model, tensor, arch, device=self.device)
                    xai_by_cat[cat] = res
                    disp = img.copy()
                    disp.thumbnail((512, 512))
                    images[cat] = np.asarray(disp, dtype=np.float32) / 255.0
                cache["xai"] = xai_by_cat
                cache["images"] = images
            if want_emb:
                from roadcls.data import CombinedRoadDataset

                self.require_manifest()
                dataset = CombinedRoadDataset(self.manifest_path, self.data_dir, "test",
                                              transform=predictor.transform, return_meta=True)
                cache["embeddings"] = extract_embeddings(
                    model, dataset, batch_size=self.args.embed_batch_size, num_workers=self.args.num_workers,
                    device=self.device, max_samples=self.args.max_embed_samples or None, seed=self.args.seed,
                )
        finally:
            del model, predictor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _log(f"    [model] {run['label']} ({arch}) processed in {time.time() - t0:.1f}s")
        return cache


# ---------------------------------------------------------------------------
# Suite builders
# ---------------------------------------------------------------------------


def _out(ctx: Context, suite: int, **fmt: str) -> Path:
    return ctx.output_dir / SUITE_FILES[suite].format(**fmt)


def suite01(ctx: Context) -> list[Path]:
    from roadcls.viz import plot_suite01_learning_and_overview

    rows = [results_row(r) for r in ctx.runs]
    if not any(_sf(r.get("test_f1")) is not None for r in rows) and not ctx.histories_by_run():
        raise SuiteSkipped("no recorded runs with test metrics or history.csv")
    return [plot_suite01_learning_and_overview(rows, ctx.histories_by_run(), _out(ctx, 1), dpi=ctx.args.dpi)]


def suite02(ctx: Context) -> list[Path]:
    from roadcls.viz import plot_suite02_slices_and_confusion

    metrics = ctx.metrics_by_run()
    if not metrics and not ctx.predictions_by_run():
        raise SuiteSkipped("no metrics.json / test_predictions.csv found")
    return [plot_suite02_slices_and_confusion(metrics, ctx.predictions_by_run(), _out(ctx, 2), dpi=ctx.args.dpi)]


def suite03(ctx: Context) -> list[Path]:
    from roadcls.viz import plot_suite03_misclassified_gallery

    preds = ctx.predictions_by_run()
    if not preds:
        raise SuiteSkipped("no test_predictions.csv found")
    if not ctx.data_available:
        raise SuiteSkipped(f"data dir not found: {ctx.data_dir}")
    targets = list(preds) if ctx.args.gallery_all else []
    if not targets:
        primary = ctx.primary_run()
        targets = [primary["label"]] if primary and primary["label"] in preds else [next(iter(preds))]
    outputs = []
    key_of = {r["label"]: r["experiment_key"] for r in ctx.runs}
    for label in targets:
        out = _out(ctx, 3) if len(targets) == 1 else ctx.output_dir / f"fig03_misclassified_gallery_{key_of.get(label, label)}.png"
        outputs.append(plot_suite03_misclassified_gallery(
            preds[label], ctx.data_dir, out, top_k=ctx.args.top_k,
            title=f"High-Confidence Misclassified Samples — {label}", dpi=ctx.args.dpi))
    return outputs


def suite04(ctx: Context) -> list[Path]:
    from roadcls.viz import plot_suite04_model_xai_detail
    from roadcls.xai import ANCHOR_CATEGORIES

    runs = ctx.six_model_runs()
    if not runs:
        raise SuiteSkipped("no best.pth checkpoints found under runs_dir")
    if not ctx.args.anchors_path.is_file():
        ctx.require_manifest()
    cats = [c for c in ctx.args.detail_anchors if c in ANCHOR_CATEGORIES]
    outputs = []
    for run in runs:
        cache = ctx.model_outputs(run, need_xai=True, need_embeddings=False)
        for cat in cats:
            res = (cache.get("xai") or {}).get(cat)
            if res is None:
                _log(f"    [fig04] {run['label']}: no XAI for anchor {cat}")
                continue
            out = _out(ctx, 4, key=run["experiment_key"], anchor=cat)
            outputs.append(plot_suite04_model_xai_detail(
                cache["images"][cat], res, out, title=f"{run['label']} · {cat}", dpi=ctx.args.dpi))
    if not outputs:
        raise SuiteSkipped("no anchor images could be explained (check data_dir / anchors)")
    return outputs


def _bbox_preview_items(ctx: Context) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np
    from PIL import Image
    from roadcls.bboxes import SymmetricBBoxCropper, load_bboxes_index
    from roadcls.data import safe_rel_path

    path = ctx.args.bboxes_path or (ctx.data_dir / "bboxes.json")
    if not path.is_file():
        raise SuiteSkipped(f"bboxes index not found: {path} (run scripts/extract_bboxes.py)")
    if not ctx.data_available:
        raise SuiteSkipped(f"data dir not found: {ctx.data_dir}")
    index = load_bboxes_index(path)
    seed = ctx.args.seed
    rng = random.Random(seed)
    cropper = SymmetricBBoxCropper(index, prob=1.0, seed=seed)
    samples = index.get("samples", {})
    pothole = [p for p, s in sorted(samples.items()) if s.get("split") == "train" and s.get("label") == 1 and s.get("pothole_boxes")]
    normal_buckets: dict[str, list[str]] = {"Manhole": [], "Filled pothole": [], "Crack": [], "Road pseudo": []}
    for p, s in sorted(samples.items()):
        if s.get("split") != "train" or s.get("label") != 0:
            continue
        types = s.get("normal_box_types") or []
        key = next((t for t in types if t in ("Manhole", "Filled pothole")), None) or ("Crack" if types else "Road pseudo")
        normal_buckets[key].append(p)
    rng.shuffle(pothole)
    for bucket in normal_buckets.values():
        rng.shuffle(bucket)
    normal: list[tuple[str, str]] = []
    for offset in range(8):
        for name, bucket in normal_buckets.items():
            if offset < len(bucket) and len(normal) < 8:
                normal.append((bucket[offset], name))

    def build(paths: list[tuple[str, str]], label: int) -> list[dict[str, Any]]:
        items = []
        for rel, name in paths:
            if len(items) >= 8:
                break
            try:
                with Image.open(safe_rel_path(rel, ctx.data_dir)) as handle:
                    img = handle.convert("RGB")
            except (OSError, ValueError):
                continue
            result = cropper.sample_crop_box(rel, img.width, img.height, label=label, rng=random.Random(f"{seed}:{rel}"))
            if result is None:
                continue
            crop, mode = result
            orig_size = (img.width, img.height)
            img.thumbnail((640, 640))
            items.append({
                "image": np.asarray(img, dtype=np.float32) / 255.0,
                "orig_size": orig_size,
                "bbox": list(getattr(cropper, "last_sample_box", ()) or []) or None,
                "crop": list(crop),
                "title": f"{name or mode}\n{Path(rel).name[-26:]}",
            })
        return items

    return build([(p, "Pothole") for p in pothole[:40]], 1), build(normal, 0)


def suite05(ctx: Context) -> list[Path]:
    from roadcls.viz import plot_suite05_bbox_crop_preview

    try:
        pothole_items, normal_items = _bbox_preview_items(ctx)
    except ImportError as exc:
        raise SuiteSkipped(f"roadcls.bboxes unavailable: {exc}") from exc
    if not pothole_items and not normal_items:
        raise SuiteSkipped("no train samples with readable images in bboxes index")
    return [plot_suite05_bbox_crop_preview(pothole_items, normal_items, _out(ctx, 5), dpi=ctx.args.dpi)]


def suite06(ctx: Context) -> list[Path]:
    from roadcls.viz import plot_suite06_dataset_eda

    records = ctx.require_manifest()
    data_dir = ctx.data_dir if ctx.data_available else None
    return [plot_suite06_dataset_eda(records, data_dir, _out(ctx, 6), seed=ctx.args.seed, dpi=ctx.args.dpi)]


def suite07(ctx: Context) -> list[Path]:
    from roadcls.viz import plot_suite07_calibration_and_thresholds

    preds = ctx.predictions_by_run()
    if not preds:
        raise SuiteSkipped("no test_predictions.csv found")
    return [plot_suite07_calibration_and_thresholds(preds, None, _out(ctx, 7), dpi=ctx.args.dpi)]


def suite08(ctx: Context) -> list[Path]:
    from roadcls.viz import plot_suite08_feature_space_projection

    runs = ctx.six_model_runs()
    if not runs:
        raise SuiteSkipped("no best.pth checkpoints found under runs_dir")
    ctx.require_manifest()
    if not ctx.data_available:
        raise SuiteSkipped(f"data dir not found: {ctx.data_dir}")
    embeddings = {}
    for run in runs:
        cache = ctx.model_outputs(run, need_xai=False, need_embeddings=True)
        if cache.get("embeddings") is not None:
            embeddings[run["label"]] = cache["embeddings"]
    if not embeddings:
        raise SuiteSkipped("embedding extraction produced no data")
    return [plot_suite08_feature_space_projection(embeddings, _out(ctx, 8), method=ctx.args.projection,
                                                  seed=ctx.args.seed, dpi=ctx.args.dpi)]


def suite09(ctx: Context) -> list[Path]:
    from roadcls.viz import plot_suite09_model_agreement_and_difficulty

    preds = ctx.predictions_by_run()
    if len(preds) < 2:
        raise SuiteSkipped(f"need test_predictions.csv for >= 2 runs (found {len(preds)})")
    data_dir = ctx.data_dir if ctx.data_available else None
    return [plot_suite09_model_agreement_and_difficulty(preds, data_dir, _out(ctx, 9), dpi=ctx.args.dpi)]


def suite10(ctx: Context) -> list[Path]:
    from roadcls.viz import plot_suite10_env_and_size_sensitivity

    metrics = ctx.metrics_by_run()
    preds = ctx.predictions_by_run()
    if not metrics and not preds:
        raise SuiteSkipped("no metrics.json / test_predictions.csv found")
    primary = ctx.primary_run()
    return [plot_suite10_env_and_size_sensitivity(metrics, _out(ctx, 10), predictions_by_run=preds,
                                                  primary=primary["label"] if primary else None, dpi=ctx.args.dpi)]


def suite11(ctx: Context) -> list[Path]:
    from roadcls.viz import plot_suite11_six_model_xai_and_dynamics

    runs = ctx.six_model_runs()
    histories = ctx.histories_by_run()
    rows: list[dict[str, Any]] = []
    if runs and (ctx.args.anchors_path.is_file() or ctx.manifest):
        anchors = ctx.anchors()["anchors"]
        per_model = {run["label"]: ctx.model_outputs(run, need_xai=True, need_embeddings=False) for run in runs}
        for cat in ctx.args.compare_anchors:
            if cat not in anchors:
                continue
            image = next((c["images"][cat] for c in per_model.values() if cat in (c.get("images") or {})), None)
            models = {label: c["xai"][cat] for label, c in per_model.items() if cat in (c.get("xai") or {})}
            if image is not None and models:
                rows.append({"category": cat, "path": anchors[cat], "image": image, "models": models})
    if not rows and not histories:
        raise SuiteSkipped("no best.pth/anchor images for XAI and no history.csv for dynamics")
    six_labels = {r["label"] for r in runs}
    dyn = {k: v for k, v in histories.items() if not six_labels or k in six_labels} or histories
    return [plot_suite11_six_model_xai_and_dynamics(
        rows, dyn, _out(ctx, 11), max_models=max(6, len(runs)), dpi=ctx.args.dpi
    )]


SUITES: dict[int, Callable[[Context], list[Path]]] = {
    1: suite01, 2: suite02, 3: suite03, 4: suite04, 5: suite05, 6: suite06,
    7: suite07, 8: suite08, 9: suite09, 10: suite10, 11: suite11,
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_suites(values: Sequence[str]) -> list[int]:
    out: list[int] = []
    for raw in values:
        for token in str(raw).replace(",", " ").split():
            if token.lower() == "all":
                return list(SUITES)
            if "-" in token:
                lo, hi = token.split("-", 1)
                out.extend(range(int(lo), int(hi) + 1))
            else:
                out.append(int(token))
    bad = [s for s in out if s not in SUITES]
    if bad:
        raise argparse.ArgumentTypeError(f"Unknown suite number(s): {bad} (valid: 1..11)")
    return sorted(dict.fromkeys(out))


def _csv_list(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--research-dir", type=Path, default=Path("docs/research"))
    p.add_argument("--output-dir", type=Path, default=Path("docs/research/figures"))
    p.add_argument("--suites", nargs="+", default=["all"], help="'all' or suite numbers, e.g. 1 2 7 or 1-3,9")
    p.add_argument("--anchors-path", type=Path, default=Path("docs/research/figures/viz_anchors.json"))
    p.add_argument("--refresh-anchors", action="store_true", help="Re-select anchors even if the JSON exists.")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-embed-samples", type=int, default=1200)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--manifest", type=Path, default=None, help="Default: <data-dir>/manifest.csv")
    p.add_argument("--bboxes-path", type=Path, default=None, help="Default: <data-dir>/bboxes.json")
    p.add_argument("--run-ids", nargs="*", default=None, help="Restrict to these run ids.")
    p.add_argument("--dataset-id", default=None, help="Only use runs recorded on this dataset_id.")
    p.add_argument("--projection", choices=("tsne", "umap"), default="tsne")
    p.add_argument("--embed-batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--top-k", type=int, default=8, help="Samples per FP/FN group in suite 3.")
    p.add_argument("--gallery-all", action="store_true", help="Suite 3 for every run instead of the best one.")
    p.add_argument("--detail-anchors", type=_csv_list, default=["pothole_aihub", "normal_manhole"],
                   help="Comma-separated anchor categories for suite 4 deep dives.")
    p.add_argument("--compare-anchors", type=_csv_list, default=["pothole_aihub", "normal_manhole"],
                   help="Comma-separated anchor categories (rows) for suite 11.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        suites = _parse_suites(args.suites)
    except (argparse.ArgumentTypeError, ValueError) as exc:
        _log(f"error: {exc}")
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ctx = Context(args)
    _log(f"[runs] {len(ctx.runs)} run(s): " + ", ".join(f"{r['label']} ({r['run_id']})" for r in ctx.runs))
    for r in ctx.runs:
        have = [n for n, k in (("metrics", "metrics"), ("history", "history_path"),
                               ("predictions", "predictions_path"), ("best.pth", "checkpoint_path")) if r.get(k)]
        _log(f"       - {r['label']:<24} {', '.join(have) or 'nothing usable'}")

    summary: list[tuple[int, str, str]] = []
    for num in suites:
        tag = f"fig{num:02d}"
        _log(f"[{tag}] {SUITE_TITLES[num]} ...")
        t0 = time.time()
        try:
            paths = [p for p in SUITES[num](ctx) if p is not None]
            if not paths:
                raise SuiteSkipped("builder produced no output")
            for p in paths:
                _log(f"[{tag}]   saved {p}")
            summary.append((num, "generated", f"{len(paths)} file(s) in {time.time() - t0:.1f}s"))
        except SuiteSkipped as exc:
            _log(f"[{tag}]   SKIP: {exc}")
            summary.append((num, "skipped", str(exc)))
        except Exception as exc:  # keep generating the remaining suites
            _log(f"[{tag}]   FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            summary.append((num, "failed", f"{type(exc).__name__}: {exc}"))

    _log("\n=== Figure generation summary ===")
    for num, status, detail in summary:
        _log(f"  fig{num:02d} {SUITE_TITLES[num]:<40} {status.upper():<9} {detail}")
    counts = {s: sum(1 for _, st, _ in summary if st == s) for s in ("generated", "skipped", "failed")}
    _log(f"  generated={counts['generated']} skipped={counts['skipped']} failed={counts['failed']} -> {args.output_dir}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

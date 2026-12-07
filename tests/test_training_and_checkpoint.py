"""Tests for model training, mid-epoch checkpoint/resume, recovery, inference, and visualization."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image, ImageDraw
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roadcls.checkpoint import ResumeCompatibilityError
from roadcls.config import CLASSES, Config, atomic_write_json
from roadcls.data import ManifestRecord, compute_dataset_id, write_manifest
from roadcls.experiments import make_smoke_experiment
import roadcls.predict as predict_mod
from roadcls.predict import load_predictor, predict_images
from roadcls.trainer import HISTORY_COLUMNS, TrainResult, train_experiment
from roadcls.viz import plot_confusion_matrix, plot_history, plot_misclassified


def _make_synthetic_image(path: Path, *, label: int, seed_offset: int, size: int = 72) -> None:
    """Create a valid RGB JPEG image on disk with class-distinctive contrast."""
    path.parent.mkdir(parents=True, exist_ok=True)
    base_rgb = (110 + (seed_offset * 7) % 40, 115, 120) if label == 0 else (75, 70, 65)
    img = Image.new("RGB", (size, size), color=base_rgb)
    if label == 1:
        draw = ImageDraw.Draw(img)
        draw.rectangle([size // 4, size // 4, (3 * size) // 4, (3 * size) // 4], fill=(20, 20, 20))
    img.save(path, format="JPEG", quality=90)


def _build_synthetic_dataset(
    data_dir: Path,
    *,
    policy: dict[str, Any] | None = None,
    group_prefix: str = "grp",
) -> tuple[Path, str, dict[str, list[Path]]]:
    """Create a synthetic prepared dataset (12 train / 6 val / 6 test) with both sources & classes."""
    data_dir.mkdir(parents=True, exist_ok=True)

    # Exact (split, source, label) counts ensuring every (split, source) has both 0 and 1:
    # train=12 (6 aihub + 6 rdd2022), val=6 (3 aihub + 3 rdd2022), test=6 (3 aihub + 3 rdd2022).
    plan: dict[str, list[tuple[str, int]]] = {
        "train": [
            ("aihub", 0), ("aihub", 0), ("aihub", 0),
            ("aihub", 1), ("aihub", 1), ("aihub", 1),
            ("rdd2022", 0), ("rdd2022", 0), ("rdd2022", 0),
            ("rdd2022", 1), ("rdd2022", 1), ("rdd2022", 1),
        ],
        "val": [
            ("aihub", 0), ("aihub", 0), ("aihub", 1),
            ("rdd2022", 0), ("rdd2022", 1), ("rdd2022", 1),
        ],
        "test": [
            ("aihub", 0), ("aihub", 0), ("aihub", 1),
            ("rdd2022", 0), ("rdd2022", 1), ("rdd2022", 1),
        ],
    }

    records: list[ManifestRecord] = []
    split_paths: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    idx = 0
    for split, entries in plan.items():
        for local_i, (source, label) in enumerate(entries):
            rel = f"images/{split}/{source}_{local_i:02d}_lbl{label}.jpg"
            abs_path = data_dir / rel
            _make_synthetic_image(abs_path, label=label, seed_offset=idx)
            records.append(
                ManifestRecord(
                    path=rel,
                    label=label,
                    split=split,
                    source=source,
                    group=f"{group_prefix}_{split}_{source}_{local_i:02d}",
                )
            )
            split_paths[split].append(abs_path)
            idx += 1

    manifest_path = data_dir / "manifest.csv"
    manifest_sha256 = write_manifest(manifest_path, records)
    effective_policy = dict(policy) if policy is not None else {"synthetic": True}
    dataset_id = compute_dataset_id(records, policy=effective_policy)
    atomic_write_json(
        data_dir / "dataset_meta.json",
        {
            "dataset_id": dataset_id,
            "manifest_sha256": manifest_sha256,
            "classes": list(CLASSES),
            "policy": effective_policy,
        },
    )
    return data_dir, dataset_id, split_paths


def _make_test_config(tmp_path: Path, data_dir: Path, *, epochs: int = 2) -> Config:
    """Create a fast offline CPU-friendly smoke training Config rooted in tmp_path."""
    exp = make_smoke_experiment(train_blocks=1, image_size=64)
    base_cfg = Config(
        epochs=epochs,
        batch_size=4,
        lr=1e-3,
        seed=42,
        num_workers=0,
        max_workers=0,
        image_size=64,
        amp="off",
        pretrained=False,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs",
        jobs_dir=tmp_path / "jobs",
        logs_dir=tmp_path / "logs",
    )
    return exp.config(base_cfg)


def _read_history_rows(history_path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    """Read history.csv header tuple and parsed row dicts."""
    with history_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None
        return tuple(reader.fieldnames), list(reader)


def test_train_experiment_smoke_outputs_and_grouped_metrics(tmp_path: Path) -> None:
    data_dir, dataset_id, _ = _build_synthetic_dataset(tmp_path / "data")
    exp = make_smoke_experiment(train_blocks=1, image_size=64)
    cfg = _make_test_config(tmp_path, data_dir, epochs=2)

    result = train_experiment(exp, cfg, run_id="smoke_complete", resume=False)

    assert isinstance(result, TrainResult)
    assert result.status == "completed"
    assert result.recovered_from_prev is False
    assert result.best_epoch in (1, 2)

    run_dir = result.run_dir
    for fname in ("best.pth", "last.pth", "config.json", "host.json", "metrics.json", "history.csv"):
        assert (run_dir / fname).is_file(), f"Missing expected artifact: {fname}"

    columns, rows = _read_history_rows(run_dir / "history.csv")
    assert columns == HISTORY_COLUMNS
    assert len(rows) == 2
    assert [int(r["epoch"]) for r in rows] == [1, 2]

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["best_epoch"] in (1, 2)
    assert metrics["dataset_id"] == dataset_id
    assert metrics["config_hash"] == cfg.config_hash()

    test_metrics = metrics["test"]
    assert "overall" in test_metrics
    assert test_metrics["overall"]["count"] == 6
    assert "by_source" in test_metrics
    for src in ("aihub", "rdd2022"):
        assert src in test_metrics["by_source"]
        cm = test_metrics["by_source"][src]["confusion_matrix"]
        assert isinstance(cm, list) and len(cm) == 2
        assert all(isinstance(row, list) and len(row) == 2 for row in cm)
        assert sum(sum(row) for row in cm) == 3


def test_forced_mid_epoch_stop_and_batch_position_resume(tmp_path: Path) -> None:
    data_dir, _, _ = _build_synthetic_dataset(tmp_path / "data")
    exp = make_smoke_experiment(train_blocks=1, image_size=64)
    cfg = _make_test_config(tmp_path, data_dir, epochs=2)
    run_id = "mid_epoch_stop_resume"

    stop_flag = False
    batches_run1: list[tuple[int, int]] = []

    def hook_stop(epoch: int, batch_idx: int, _info: dict[str, Any]) -> None:
        nonlocal stop_flag
        batches_run1.append((epoch, batch_idx))
        if epoch == 1 and batch_idx == 1:
            stop_flag = True

    stopped_res = train_experiment(
        exp,
        cfg,
        run_id=run_id,
        resume=False,
        batch_hook=hook_stop,
        stop_requested=lambda: stop_flag,
    )

    assert stopped_res.status == "stopped"
    assert batches_run1 == [(1, 0), (1, 1)]
    last_path = stopped_res.run_dir / "last.pth"
    assert last_path.is_file()
    assert not (stopped_res.run_dir / "metrics.json").exists()

    ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 1
    assert ckpt["next_batch_idx"] > 0
    assert ckpt["next_batch_idx"] == 2
    assert len(ckpt["history"]) == 0

    batches_run2: list[tuple[int, int]] = []

    def hook_resume(epoch: int, batch_idx: int, _info: dict[str, Any]) -> None:
        batches_run2.append((epoch, batch_idx))

    resumed_res = train_experiment(
        exp,
        cfg,
        run_id=run_id,
        resume=True,
        batch_hook=hook_resume,
    )

    assert resumed_res.status == "completed"
    assert resumed_res.recovered_from_prev is False
    # Batch 2 completes epoch 1, followed by full epoch 2 (batches 0, 1, 2).
    assert batches_run2 == [(1, 2), (2, 0), (2, 1), (2, 2)]

    columns, rows = _read_history_rows(resumed_res.run_dir / "history.csv")
    assert columns == HISTORY_COLUMNS
    assert [int(r["epoch"]) for r in rows] == [1, 2]

    metrics_path = resumed_res.run_dir / "metrics.json"
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["test"]["overall"]["count"] == 6
    assert set(metrics["test"]["by_source"]) == {"aihub", "rdd2022"}


def test_last_prev_corruption_fallback_recovery(tmp_path: Path) -> None:
    data_dir, _, _ = _build_synthetic_dataset(tmp_path / "data")
    exp = make_smoke_experiment(train_blocks=1, image_size=64)
    cfg = _make_test_config(tmp_path, data_dir, epochs=2)
    run_id = "prev_fallback_run"

    stop_flag = False

    def stop_in_epoch2(epoch: int, batch_idx: int, _info: dict[str, Any]) -> None:
        nonlocal stop_flag
        if epoch == 2 and batch_idx == 0:
            stop_flag = True

    stopped_res = train_experiment(
        exp,
        cfg,
        run_id=run_id,
        resume=False,
        batch_hook=stop_in_epoch2,
        stop_requested=lambda: stop_flag,
    )

    assert stopped_res.status == "stopped"
    last_path = stopped_res.run_dir / "last.pth"
    prev_path = stopped_res.run_dir / "last.prev.pth"
    assert last_path.is_file()
    assert prev_path.is_file()

    # Corrupt primary checkpoint so trainer must recover from last.prev.pth.
    last_path.write_bytes(b"CORRUPT_CKPT")

    resumed_res = train_experiment(exp, cfg, run_id=run_id, resume=True)

    assert resumed_res.recovered_from_prev is True
    assert resumed_res.status == "completed"
    columns, rows = _read_history_rows(resumed_res.run_dir / "history.csv")
    assert columns == HISTORY_COLUMNS
    assert [int(r["epoch"]) for r in rows] == [1, 2]
    assert (resumed_res.run_dir / "metrics.json").is_file()


def test_resume_compatibility_abort_on_mismatch(tmp_path: Path) -> None:
    data_dir_a, _, _ = _build_synthetic_dataset(tmp_path / "data_a", policy={"variant": "a"})
    data_dir_b, _, _ = _build_synthetic_dataset(tmp_path / "data_b", policy={"variant": "b"})

    exp = make_smoke_experiment(train_blocks=1, image_size=64)
    cfg = _make_test_config(tmp_path, data_dir_a, epochs=1)
    run_id = "compat_abort_run"

    initial = train_experiment(exp, cfg, run_id=run_id, resume=False)
    assert initial.status == "completed"

    # 1) Changed learning rate
    with pytest.raises(ResumeCompatibilityError, match="lr"):
        train_experiment(exp, cfg.updated(lr=cfg.lr * 10.0), run_id=run_id, resume=True)

    # 2) Changed experiment_key
    other_exp = make_smoke_experiment(number=99, key="vit_tiny_other_smoke", train_blocks=1, image_size=64)
    with pytest.raises(ResumeCompatibilityError, match="experiment_key"):
        train_experiment(other_exp, cfg, run_id=run_id, resume=True)

    # 3) Changed dataset_id
    with pytest.raises(ResumeCompatibilityError, match="dataset_id"):
        train_experiment(exp, cfg.updated(data_dir=data_dir_b), run_id=run_id, resume=True)


def test_predict_and_viz_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_dir, _, split_paths = _build_synthetic_dataset(tmp_path / "data")
    exp = make_smoke_experiment(train_blocks=1, image_size=64)
    cfg = _make_test_config(tmp_path, data_dir, epochs=2)

    result = train_experiment(exp, cfg, run_id="predict_viz_run", resume=False)
    assert result.status == "completed"

    best_path = result.run_dir / "best.pth"
    test_paths = split_paths["test"]
    predictor = load_predictor(best_path)
    preds = predict_images(predictor, test_paths)

    assert len(preds) == len(test_paths)
    for item in preds:
        assert item["pred_label"] in (0, 1)
        assert item["pred_class"] in CLASSES
        assert item["prob_normal"] + item["prob_pothole"] == pytest.approx(1.0, abs=1e-5)

    capsys.readouterr()
    rc = predict_mod.main(["--checkpoint", str(best_path), "--json", str(test_paths[0])])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert isinstance(out_json, list) and len(out_json) == 1
    assert out_json[0]["pred_label"] in (0, 1)
    assert out_json[0]["pred_class"] in CLASSES
    assert out_json[0]["prob_normal"] + out_json[0]["prob_pothole"] == pytest.approx(1.0, abs=1e-5)

    metrics = json.loads((result.run_dir / "metrics.json").read_text(encoding="utf-8"))
    hist_png = plot_history(result.run_dir / "history.csv", tmp_path / "plots" / "history.png", show=False)
    cm_png = plot_confusion_matrix(
        metrics["test"]["overall"],
        output_path=tmp_path / "plots" / "cm.png",
        show=False,
    )
    mis_samples = [
        {"path": str(test_paths[0]), "true": 0, "pred": 1, "source": "aihub", "prob": 0.88},
        {
            "image": Image.new("RGB", (64, 64), color=(30, 40, 50)),
            "true": 1,
            "pred": 0,
            "source": "rdd2022",
            "prob": 0.35,
        },
    ]
    mis_png = plot_misclassified(
        mis_samples,
        output_path=tmp_path / "plots" / "misclassified.png",
        show=False,
    )
    empty_mis_png = plot_misclassified(
        [],
        output_path=tmp_path / "plots" / "misclassified_empty.png",
        show=False,
    )

    for png_path in (hist_png, cm_png, mis_png, empty_mis_png):
        assert png_path is not None
        assert png_path.is_file()
        assert png_path.read_bytes().startswith(b"\x89PNG")

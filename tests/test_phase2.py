"""Offline tests for Phase 2 (D12): Stage 2A calibration/TTA/ensemble & Stage 2B OOD training/WiSE-FT."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from roadcls.config import Config
from roadcls.experiments import (
    EXPERIMENTS,
    make_smoke_experiment,
    ood_augment_transform,
    ood_bbox_post_transform,
)
import scripts.eval_phase2a as phase2a
import scripts.eval_wise_ft as wise_ft


def test_config_label_smoothing_validation_and_roundtrip():
    c0 = Config()
    assert c0.label_smoothing == 0.0
    c1 = c0.updated(label_smoothing=0.1)
    assert c1.label_smoothing == pytest.approx(0.1)
    assert c1.config_hash() != c0.config_hash()
    assert Config.from_dict(c1.to_dict()).label_smoothing == pytest.approx(0.1)

    for bad in (-0.01, 1.0, 1.5, float("nan"), True):
        with pytest.raises(ValueError):
            Config(label_smoothing=bad)  # type: ignore[arg-type]


def test_phase2_experiments_14_to_17_registry_and_transforms():
    expected = {
        14: ("swin_base_ood_aug", "swin_base", 224, 32, 1, 0.0),
        15: ("swin_base_ood_full", "swin_base", 224, 32, 1, 0.25),
        16: ("vit_b16_384_ood_full", "vit_b16", 384, 16, 2, 0.25),
        17: ("yolo11m_seg_ood_full", "yolo11m_seg", 224, 32, 1, 0.25),
    }
    for num, (key, arch, img_sz, bs, accum, crop_p) in expected.items():
        exp = EXPERIMENTS[num]
        cfg = exp.config()
        assert exp.key == key
        assert exp.model_spec["arch"] == arch
        assert exp.model_spec["head_dropout"] == pytest.approx(0.2)
        assert exp.train_transform_name == "ood_augment"
        assert cfg.image_size == img_sz
        assert cfg.batch_size == bs
        assert cfg.grad_accum_steps == accum
        assert cfg.bbox_crop_prob == pytest.approx(crop_p)
        assert cfg.label_smoothing == pytest.approx(0.1)
        assert cfg.optimizer_params["weight_decay"] == pytest.approx(0.05)
        crit = exp.criterion(cfg)
        assert crit.label_smoothing == pytest.approx(0.1)

    for size in (64, 224):
        tf_main = ood_augment_transform(size=size)
        tf_bbox = ood_bbox_post_transform(size=size)
        for img_wh in ((320, 200), (200, 320)):
            img = Image.new("RGB", img_wh, color=(90, 100, 110))
            t1 = tf_main(img)
            t2 = tf_bbox(img)
            assert tuple(t1.shape) == (3, size, size)
            assert tuple(t2.shape) == (3, size, size)
            assert torch.isfinite(t1).all() and torch.isfinite(t2).all()


def test_trainer_saves_best_valloss_and_supports_label_smoothing(tmp_path: Path):
    from roadcls.data import ManifestRecord, write_manifest
    from roadcls.trainer import train_experiment

    data_dir = tmp_path / "data"
    records = []
    for split, count in (("train", 8), ("val", 4), ("test", 4)):
        for i in range(count):
            lbl = i % 2
            rel = f"images/aihub/{split}_{i}.jpg"
            p = data_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            color = (220, 40, 40) if lbl == 1 else (40, 80, 200)
            Image.new("RGB", (64, 64), color=color).save(p, format="JPEG")
            records.append(ManifestRecord(path=rel, label=lbl, split=split, source="aihub", group=f"g_{split}_{i}"))
    manifest_path = data_dir / "manifest.csv"
    write_manifest(manifest_path, records)

    exp = make_smoke_experiment(number=99, key="vit_tiny_phase2_smoke", train_blocks=None, image_size=64)
    cfg = exp.config(
        Config(
            epochs=2,
            batch_size=4,
            lr=1e-3,
            label_smoothing=0.1,
            num_workers=0,
            max_workers=0,
            amp="off",
            data_dir=data_dir,
            manifest_path=manifest_path,
            runs_dir=tmp_path / "runs",
            jobs_dir=tmp_path / "jobs",
            logs_dir=tmp_path / "logs",
        )
    )
    res = train_experiment(exp, cfg, run_id="smoke_phase2", resume=False, device=torch.device("cpu"))
    assert res.status == "completed"
    assert (res.run_dir / "best.pth").is_file()
    assert (res.run_dir / "best_valloss.pth").is_file()
    assert res.metrics is not None
    assert res.metrics["best_valloss_epoch"] in (1, 2)
    assert res.metrics["min_val_loss"] >= 0.0


def test_temperature_scaling_reduces_nll_on_overconfident_logits():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=400)
    # Overconfident logits (scale=8) with 15% flipped errors -> optimal T should be > 1.5
    sign = np.where(y == 1, 1.0, -1.0)
    flips = rng.random(size=400) < 0.15
    sign[flips] *= -1.0
    raw_margin = sign * 8.0 + rng.normal(0.0, 1.0, size=400)
    logits = np.stack([-0.5 * raw_margin, 0.5 * raw_margin], axis=1)

    res = phase2a.fit_temperature(logits, y)
    assert res["temperature"] > 1.5
    assert res["val_nll_calibrated"] < res["val_nll_raw"]
    probs = phase2a.softmax_pos_prob(logits, temperature=res["temperature"])
    assert probs.shape == (400,) and np.all((probs >= 0.0) & (probs <= 1.0))


def test_tta_views_fusion_and_phase2a_plot(tmp_path: Path):
    for wh in ((400, 300), (300, 400)):
        views = phase2a.make_tta_views(Image.new("RGB", wh, color=(70, 70, 70)))
        assert tuple(views.keys()) == phase2a.TTA_VIEW_NAMES
        assert views["full"].size == wh
        assert views["hflip"].size == wh
        assert views["road_square"].size[0] == views["road_square"].size[1]

    view_logits = {
        "full": np.array([[2.0, -2.0], [-1.0, 1.0]]),
        "hflip": np.array([[2.0, -2.0], [-1.0, 1.0]]),
        "road_square": np.array([[1.0, -1.0], [-3.0, 3.0]]),
        "center_zoom": np.array([[1.0, -1.0], [-2.0, 2.0]]),
    }
    fused = phase2a.fuse_tta_logits(view_logits, temperature=2.0)
    p_full = phase2a.softmax_pos_prob(view_logits["full"], temperature=2.0)
    assert fused["prob_tta_mean"].shape == (2,)
    assert fused["prob_tta_hybrid"][1] > p_full[1]

    out = tmp_path / "fig13.png"
    rows = [
        {
            "name": "Swin-B (Raw)",
            "kind": "raw",
            "ds02_f1": 0.8527,
            "ood_f1": 0.5634,
            "ood_f1_ci_low": 0.41,
            "ood_f1_ci_high": 0.70,
            "ood_pr_auc": 0.815,
            "ood_ece": 0.318,
            "school_f1": 0.462,
            "school_fpr": 0.143,
        },
        {
            "name": "Swin-B + Temp(T=3.20)",
            "kind": "temp",
            "ds02_f1": 0.8520,
            "ood_f1": 0.7100,
            "ood_f1_ci_low": 0.59,
            "ood_f1_ci_high": 0.81,
            "ood_pr_auc": 0.815,
            "ood_ece": 0.140,
            "school_f1": 0.550,
            "school_fpr": 0.143,
        },
    ]
    saved = phase2a.plot_phase2a_figure(rows, out, dpi=90)
    assert saved == out and out.is_file() and out.stat().st_size > 0


def test_wise_ft_interpolate_state_dict_and_plot(tmp_path: Path):
    pre = {
        "backbone.conv.weight": torch.zeros(4, 3, 3, 3),
        "backbone.bn.running_mean": torch.zeros(4),
        "backbone.bn.num_batches_tracked": torch.tensor(0, dtype=torch.long),
        "head.2.weight": torch.full((2, 4), 99.0),
    }
    ft = {
        "backbone.conv.weight": torch.ones(4, 3, 3, 3) * 2.0,
        "backbone.bn.running_mean": torch.ones(4) * 5.0,
        "backbone.bn.num_batches_tracked": torch.tensor(100, dtype=torch.long),
        "head.2.weight": torch.ones(2, 4) * 3.0,
    }
    merged, stats = wise_ft.interpolate_state_dict(pre, ft, alpha=0.25)
    assert stats["interpolated"] == 1
    assert stats["kept_head"] == 1
    assert stats["kept_buffer_or_unmatched"] == 2
    assert torch.allclose(merged["backbone.conv.weight"], torch.full((4, 3, 3, 3), 0.5))
    # Head and BN running stats must come strictly from fine-tuned checkpoint
    assert torch.allclose(merged["head.2.weight"], ft["head.2.weight"])
    assert torch.allclose(merged["backbone.bn.running_mean"], ft["backbone.bn.running_mean"])
    assert int(merged["backbone.bn.num_batches_tracked"].item()) == 100

    out = tmp_path / "fig14.png"
    rows = [
        {"label": "Swin-B OOD-Full", "variant": "wise_ft", "alpha": 0.5, "ds02_f1": 0.84, "ood_f1": 0.72, "school_f1": 0.55},
        {"label": "Swin-B OOD-Full", "variant": "wise_ft", "alpha": 1.0, "ds02_f1": 0.85, "ood_f1": 0.68, "school_f1": 0.50},
        {"label": "Swin-B OOD-Full", "variant": "best_valloss", "alpha": 1.0, "ds02_f1": 0.83, "ood_f1": 0.74, "school_f1": 0.58},
    ]
    saved = wise_ft.plot_wise_ft_figure(rows, out, dpi=90)
    assert saved == out and out.is_file() and out.stat().st_size > 0

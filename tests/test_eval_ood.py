"""Offline tests for scripts/eval_ood.py."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
import pytest

import scripts.eval_ood as eval_ood


def _write_jpeg(path: Path, size: tuple[int, int], *, orientation: int | None = None) -> None:
    img = Image.new("RGB", size, color=(80, 90, 100))
    if orientation is not None:
        exif = img.getexif()
        exif[274] = orientation
        img.save(path, format="JPEG", exif=exif)
    else:
        img.save(path, format="JPEG")


def test_infer_ood_subgroup():
    assert eval_ood.infer_ood_subgroup("1000040254792788.jpg") == "dashcam_digits"
    assert eval_ood.infer_ood_subgroup("IMG_20261208_085436.jpg") == "school_phone"
    assert eval_ood.infer_ood_subgroup("web_pothole_main_001.jpg") == "web_commons"
    assert eval_ood.infer_ood_subgroup("custom_road.jpg") == "other"


def test_load_ood_manifest_respects_exif_portrait(tmp_path: Path):
    _write_jpeg(tmp_path / "100001.jpg", (120, 80))
    _write_jpeg(tmp_path / "IMG_20261208_085749.jpg", (160, 120), orientation=6)
    _write_jpeg(tmp_path / "web_pothole_main_001.jpg", (100, 80))

    labels = {
        "100001.jpg": "normal",
        "IMG_20261208_085749.jpg": "pothole",
        "web_pothole_main_001.jpg": "pothole",
    }
    (tmp_path / "labels.json").write_text(json.dumps(labels), encoding="utf-8")

    records = eval_ood.load_ood_manifest(tmp_path)
    by_name = {r["filename"]: r for r in records}
    assert len(records) == 3
    assert by_name["100001.jpg"]["subgroup"] == "dashcam_digits"
    assert by_name["100001.jpg"]["is_portrait"] is False
    # EXIF orientation 6 rotates 160x120 into 120x160 portrait
    assert by_name["IMG_20261208_085749.jpg"]["width"] == 120
    assert by_name["IMG_20261208_085749.jpg"]["height"] == 160
    assert by_name["IMG_20261208_085749.jpg"]["is_portrait"] is True
    assert by_name["web_pothole_main_001.jpg"]["subgroup"] == "web_commons"


def test_apply_portrait_road_crop_geometry():
    landscape = Image.new("RGB", (320, 200))
    out_land = eval_ood.apply_portrait_road_crop(landscape)
    assert out_land.size == (320, 200)

    portrait = Image.new("RGB", (300, 400))
    out_port = eval_ood.apply_portrait_road_crop(portrait)
    assert out_port.size == (300, 300)


def test_summarize_ood_predictions_and_plot(tmp_path: Path):
    _write_jpeg(tmp_path / "100001.jpg", (100, 80))
    _write_jpeg(tmp_path / "IMG_20261208_001.jpg", (100, 140))
    _write_jpeg(tmp_path / "web_pothole_001.jpg", (100, 80))

    preds = [
        {"filename": "100001.jpg", "label": 0, "label_name": "normal", "subgroup": "dashcam_digits", "is_portrait": False, "prob_pothole": 0.10, "pred_05": 0},
        {"filename": "IMG_20261208_001.jpg", "label": 0, "label_name": "normal", "subgroup": "school_phone", "is_portrait": True, "prob_pothole": 0.70, "pred_05": 1},
        {"filename": "web_pothole_001.jpg", "label": 1, "label_name": "pothole", "subgroup": "web_commons", "is_portrait": False, "prob_pothole": 0.92, "pred_05": 1},
    ]
    summary = eval_ood.summarize_ood_predictions(preds, t_star=0.6, bootstrap_n=100, seed=7)
    assert summary["count"] == 3
    assert summary["by_subgroup"]["dashcam_digits"]["normal_fpr"] == pytest.approx(0.0)
    assert summary["by_subgroup"]["school_phone"]["normal_fpr"] == pytest.approx(1.0)
    assert summary["by_subgroup"]["web_commons"]["pothole_recall"] == pytest.approx(1.0)
    assert summary["tuned_at_t_star"]["threshold"] == pytest.approx(0.6)

    fig_out = tmp_path / "fig12.png"
    models = [
        {
            "run_id": "resnet50_full_test",
            "experiment_key": "resnet50_full",
            "label": "ResNet-50",
            "ds02_test_f1": 0.7982,
            "full_frame": summary,
            "portrait_road_crop": summary,
        }
    ]
    saved = eval_ood.plot_ood_summary_figure(models, {"ResNet-50": preds}, tmp_path, fig_out, dpi=90)
    assert saved == fig_out and fig_out.is_file() and fig_out.stat().st_size > 0

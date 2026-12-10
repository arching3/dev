"""Offline tests for bbox extraction, symmetric bbox cropping, and CombinedRoadDataset (WS 1 contracts)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import zipfile

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roadcls.bboxes import (
    SymmetricBBoxCropper,
    compute_symmetric_crop_box,
    extract_manifest_bboxes,
    load_bboxes_index,
)
from roadcls.data import CombinedRoadDataset, ManifestDataset, ManifestRecord, write_manifest


# ---------------------------------------------------------------------------
# compute_symmetric_crop_box
# ---------------------------------------------------------------------------


def _pixel_box(w, h, nb):
    return math.floor(nb[0] * w), math.floor(nb[1] * h), math.ceil(nb[2] * w), math.ceil(nb[3] * h)


def _contains(crop, inner):
    return crop[0] <= inner[0] and crop[1] <= inner[1] and crop[2] >= inner[2] and crop[3] >= inner[3]


def test_crop_box_always_contains_bbox_over_200_random_trials():
    meta = random.Random(2024)
    for trial in range(200):
        w = meta.choice([320, 448, 640, 1280])
        h = meta.choice([240, 448, 480, 720])
        bw, bh = meta.uniform(0.01, 0.9), meta.uniform(0.01, 0.9)
        x1 = meta.uniform(0.0, 1.0 - bw)
        y1 = meta.uniform(0.0, 1.0 - bh)
        nb = (x1, y1, x1 + bw, y1 + bh)
        crop = compute_symmetric_crop_box(w, h, nb, rng=random.Random(trial))
        assert 0 <= crop[0] < crop[2] <= w and 0 <= crop[1] < crop[3] <= h, (trial, crop)
        assert _contains(crop, _pixel_box(w, h, nb)), (trial, crop, nb)


@pytest.mark.parametrize(
    "nb",
    [(0.0, 0.0, 0.05, 0.05), (0.95, 0.95, 1.0, 1.0), (0.0, 0.9, 0.1, 1.0), (0.95, 0.0, 1.0, 0.1), (0.0, 0.0, 1.0, 1.0)],
)
def test_crop_box_clamps_at_image_boundaries(nb):
    for seed in range(30):
        crop = compute_symmetric_crop_box(448, 448, nb, rng=random.Random(seed))
        assert 0 <= crop[0] < crop[2] <= 448 and 0 <= crop[1] < crop[3] <= 448
        assert _contains(crop, _pixel_box(448, 448, nb))


def test_crop_box_respects_min_crop_px_and_scale():
    nb = (0.5, 0.5, 0.52, 0.52)  # ~9px bbox in a 448px frame
    for seed in range(50):
        c = compute_symmetric_crop_box(448, 448, nb, min_crop_px=64, rng=random.Random(seed))
        assert max(c[2] - c[0], c[3] - c[1]) >= 64
    for seed in range(20):
        c = compute_symmetric_crop_box(448, 448, nb, min_crop_px=128, rng=random.Random(seed))
        assert max(c[2] - c[0], c[3] - c[1]) >= 128
    # min_crop_px never exceeds the image itself
    c = compute_symmetric_crop_box(48, 48, (0.4, 0.4, 0.5, 0.5), min_crop_px=64, rng=random.Random(0))
    assert c[2] - c[0] <= 48 and c[3] - c[1] <= 48


def test_crop_box_aspect_ratio_within_bounds_when_unconstrained():
    for seed in range(100):
        c = compute_symmetric_crop_box(1280, 1280, (0.45, 0.45, 0.50, 0.50), rng=random.Random(seed))
        ratio = (c[2] - c[0]) / (c[3] - c[1])
        assert 0.85 - 0.03 <= ratio <= 1.18 + 0.03, (seed, ratio)


def test_crop_box_scale_range_enforced_for_large_frames():
    # 100px bbox in a 2000px frame: long side of crop ~ scale * 100 (aspect adds <= ~9%).
    nb = (0.4, 0.4, 0.45, 0.45)
    longs = [max(compute_symmetric_crop_box(2000, 2000, nb, scale_range=(2.0, 2.0), rng=random.Random(s))[i + 2]
                 - compute_symmetric_crop_box(2000, 2000, nb, scale_range=(2.0, 2.0), rng=random.Random(s))[i]
                 for i in (0, 1)) for s in range(20)]
    assert all(190 <= v <= 230 for v in longs), longs


def test_crop_box_is_deterministic_for_seeded_rng():
    nb = (0.2, 0.3, 0.3, 0.4)
    a = compute_symmetric_crop_box(448, 448, nb, rng=random.Random(5))
    b = compute_symmetric_crop_box(448, 448, nb, rng=random.Random(5))
    assert a == b


@pytest.mark.parametrize("bad", [(0.5, 0.5, 0.4, 0.6), (-0.1, 0.0, 0.5, 0.5), (0.0, 0.0, 1.2, 0.5), (0.1, 0.1, 0.1, 0.5)])
def test_crop_box_rejects_invalid_boxes(bad):
    with pytest.raises(ValueError):
        compute_symmetric_crop_box(448, 448, bad)


def test_crop_box_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        compute_symmetric_crop_box(448, 448, (0.1, 0.1, 0.2, 0.2), scale_range=(0.5, 2.0))
    with pytest.raises(ValueError):
        compute_symmetric_crop_box(0, 448, (0.1, 0.1, 0.2, 0.2))


# ---------------------------------------------------------------------------
# extract_manifest_bboxes on synthetic AIHub (JSON + ZIP) and RDD2022 (VOC XML + YOLO TXT)
# ---------------------------------------------------------------------------

IMG_W, IMG_H = 1000, 500


def _aihub_json(file_name, anns):
    cats = [{"id": 1, "name": "Pothole"}, {"id": 2, "name": "Manhole"}, {"id": 3, "name": "Filled pothole"}, {"id": 9, "name": "Other"}]
    return {
        "images": {"file_name": file_name, "width": IMG_W, "height": IMG_H},
        "categories": cats,
        "annotations": [{"category_id": cid, "bbox": bbox} for cid, bbox in anns],
    }


def _voc_xml(objects):
    body = "".join(
        f"<object><name>{n}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"
        for n, (x1, y1, x2, y2) in objects
    )
    return f"<annotation><size><width>{IMG_W}</width><height>{IMG_H}</height><depth>3</depth></size>{body}</annotation>"


def _rec(path, label, split, source, orig, **kw):
    return ManifestRecord(path=path, label=label, split=split, source=source, group=path, orig_file=orig, **kw)


def _build_extraction_fixture(tmp_path, *, offsplit_side_px=450):
    """Train potholes: AIHub sides 0.10/0.20 (zip+json), RDD 0.30. val/test potholes use ``offsplit_side_px`` wide boxes."""
    data_dir = tmp_path / "data"
    labels = data_dir / "aihub_labels"
    rdd_raw = data_dir / "rdd2022_raw" / "Japan"
    labels.mkdir(parents=True)
    rdd_raw.mkdir(parents=True)

    big = offsplit_side_px
    # AIHub JSON bbox = [x, y, w, h] in pixels; w=100 on a 1000px frame -> 0.10; h=50 on 500px -> 0.10.
    (labels / "a_train_1.json").write_text(json.dumps(_aihub_json("a_train_1.jpg", [(1, [100, 100, 100, 50])])), encoding="utf-8")
    (labels / "a_man_1.json").write_text(json.dumps(_aihub_json("a_man_1.jpg", [(2, [300, 200, 80, 40])])), encoding="utf-8")
    (labels / "a_val_1.json").write_text(json.dumps(_aihub_json("a_val_1.jpg", [(1, [0, 0, big * 2, big])])), encoding="utf-8")
    with zipfile.ZipFile(labels / "pack.zip", "w") as zf:
        zf.writestr("inner/a_train_2.json", json.dumps(_aihub_json("a_train_2.jpg", [(1, [400, 100, 200, 100]), (9, [0, 0, 10, 10])])))
        zf.writestr("inner/a_fill_1.json", json.dumps(_aihub_json("a_fill_1.jpg", [(3, [500, 250, 100, 50])])))
        zf.writestr("inner/a_test_1.json", json.dumps(_aihub_json("a_test_1.jpg", [(1, [0, 0, big * 2, big])])))

    # RDD2022: VOC XML (D40 pothole, D00 crack, plain normal) and YOLO TXT (class 3 == D40, 1 == D10)
    (rdd_raw / "r_train_1.xml").write_text(_voc_xml([("D40", (100, 100, 400, 250))]), encoding="utf-8")  # 300/1000 = 0.30
    (rdd_raw / "r_crack_1.xml").write_text(_voc_xml([("D00", (10, 10, 110, 60)), ("D10", (200, 200, 300, 260))]), encoding="utf-8")
    (rdd_raw / "r_plain_1.xml").write_text(_voc_xml([]), encoding="utf-8")
    (rdd_raw / "r_val_1.xml").write_text(_voc_xml([("D40", (0, 0, big * 2, big))]), encoding="utf-8")
    (rdd_raw / "r_yolo_1.txt").write_text("3 0.5 0.5 0.3 0.6\n", encoding="utf-8")  # D40 train pothole, side 0.6 (h) -> counted
    (rdd_raw / "r_yolo_2.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")  # D10 normal

    records = [
        _rec("aihub/train/a_train_1.jpg", 1, "train", "aihub", "a_train_1.jpg"),
        _rec("aihub/train/a_train_2.jpg", 1, "train", "aihub", "a_train_2.jpg"),
        _rec("aihub/train/a_man_1.jpg", 0, "train", "aihub", "a_man_1.jpg", has_manhole=True),
        _rec("aihub/train/a_fill_1.jpg", 0, "train", "aihub", "a_fill_1.jpg", has_filled=True),
        _rec("aihub/val/a_val_1.jpg", 1, "val", "aihub", "a_val_1.jpg"),
        _rec("aihub/test/a_test_1.jpg", 1, "test", "aihub", "a_test_1.jpg"),
        _rec("rdd2022/train/r_train_1.jpg", 1, "train", "rdd2022", "r_train_1.jpg", country="Japan"),
        _rec("rdd2022/train/r_crack_1.jpg", 0, "train", "rdd2022", "r_crack_1.jpg", country="Japan"),
        _rec("rdd2022/train/r_plain_1.jpg", 0, "train", "rdd2022", "r_plain_1.jpg", country="Japan"),
        _rec("rdd2022/train/r_yolo_2.jpg", 0, "train", "rdd2022", "r_yolo_2.jpg", country="Japan"),
        _rec("rdd2022/val/r_val_1.jpg", 1, "val", "rdd2022", "r_val_1.jpg", country="Japan"),
        _rec("rdd2022/test/r_yolo_1.jpg", 1, "test", "rdd2022", "r_yolo_1.jpg", country="Japan"),
    ]
    manifest = data_dir / "manifest.csv"
    write_manifest(manifest, records)
    return manifest, data_dir, labels, data_dir / "rdd2022_raw", records


def test_extract_manifest_bboxes_parses_all_annotation_formats(tmp_path):
    manifest, data_dir, labels, rdd_raw, records = _build_extraction_fixture(tmp_path)
    out = tmp_path / "bboxes.json"
    payload = extract_manifest_bboxes(manifest, data_dir, aihub_labels_dir=labels, rdd_raw_dir=rdd_raw, output_path=out)
    samples = payload["samples"]
    assert set(samples) == {r.path for r in records}

    # AIHub (loose JSON + ZIP member): potholes land in pothole_boxes, 'Other' category ignored
    assert len(samples["aihub/train/a_train_1.jpg"]["pothole_boxes"]) == 1
    assert samples["aihub/train/a_train_1.jpg"]["pothole_boxes"][0] == pytest.approx([0.1, 0.2, 0.2, 0.3])
    assert len(samples["aihub/train/a_train_2.jpg"]["pothole_boxes"]) == 1
    assert samples["aihub/train/a_train_2.jpg"]["normal_boxes"] == []
    # Manhole / Filled pothole -> normal object boxes with type tags
    assert samples["aihub/train/a_man_1.jpg"]["normal_box_types"] == ["Manhole"]
    assert samples["aihub/train/a_fill_1.jpg"]["normal_box_types"] == ["Filled pothole"]
    assert samples["aihub/train/a_man_1.jpg"]["pothole_boxes"] == []

    # RDD VOC XML: D40 pothole, D00/D10 normal object boxes, plain normal has nothing
    assert len(samples["rdd2022/train/r_train_1.jpg"]["pothole_boxes"]) == 1
    assert sorted(samples["rdd2022/train/r_crack_1.jpg"]["normal_box_types"]) == ["D00", "D10"]
    assert samples["rdd2022/train/r_plain_1.jpg"]["normal_boxes"] == []
    assert samples["rdd2022/train/r_plain_1.jpg"]["pothole_boxes"] == []
    # RDD YOLO TXT (default class order D00,D10,D20,D40)
    assert samples["rdd2022/test/r_yolo_1.jpg"]["pothole_boxes"][0] == pytest.approx([0.35, 0.2, 0.65, 0.8])
    assert samples["rdd2022/train/r_yolo_2.jpg"]["normal_box_types"] == ["D10"]

    for s in samples.values():
        for b in s["pothole_boxes"] + s["normal_boxes"]:
            assert 0.0 <= b[0] < b[2] <= 1.0 and 0.0 <= b[1] < b[3] <= 1.0

    # Output is persisted and passes schema validation
    assert out.is_file()
    loaded = load_bboxes_index(out)
    assert loaded["schema_version"] == payload["schema_version"]
    assert payload["stats"]["total_records"] == len(records)


def test_train_pothole_side_quantiles_use_train_split_only(tmp_path):
    manifest, data_dir, labels, rdd_raw, _ = _build_extraction_fixture(tmp_path)
    payload = extract_manifest_bboxes(manifest, data_dir, aihub_labels_dir=labels, rdd_raw_dir=rdd_raw)
    q = payload["train_pothole_side_quantiles"]
    assert len(q) == 101
    assert q == sorted(q)
    # Train long sides: 0.10 (a_train_1), 0.20 (a_train_2), 0.30 (r_train_1)
    assert q[0] == pytest.approx(0.10)
    assert q[50] == pytest.approx(0.20)
    assert q[-1] == pytest.approx(0.30)
    assert payload["stats"]["train_pothole_box_count"] == 3  # val/test potholes (0.9 / 0.6 sides) excluded


def test_quantiles_are_unaffected_by_val_and_test_boxes(tmp_path):
    base = tmp_path / "big"
    tiny = tmp_path / "tiny"
    base.mkdir()
    tiny.mkdir()
    m1, d1, l1, r1, _ = _build_extraction_fixture(base, offsplit_side_px=450)
    m2, d2, l2, r2, _ = _build_extraction_fixture(tiny, offsplit_side_px=5)
    q1 = extract_manifest_bboxes(m1, d1, aihub_labels_dir=l1, rdd_raw_dir=r1)["train_pothole_side_quantiles"]
    q2 = extract_manifest_bboxes(m2, d2, aihub_labels_dir=l2, rdd_raw_dir=r2)["train_pothole_side_quantiles"]
    assert q1 == q2, "val/test annotations leaked into train pothole size distribution"


def test_extract_without_label_dirs_falls_back_to_default_quantiles(tmp_path):
    manifest, data_dir, _, _, records = _build_extraction_fixture(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    payload = extract_manifest_bboxes(manifest, data_dir, aihub_labels_dir=empty, rdd_raw_dir=empty)
    assert len(payload["train_pothole_side_quantiles"]) == 101
    assert all(0 < v <= 1 for v in payload["train_pothole_side_quantiles"])
    assert all(s["pothole_boxes"] == [] for s in payload["samples"].values())
    assert payload["stats"]["total_records"] == len(records)


def test_load_bboxes_index_rejects_bad_schema(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": 999, "samples": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_bboxes_index(bad)


# ---------------------------------------------------------------------------
# SymmetricBBoxCropper
# ---------------------------------------------------------------------------

SIZE = 320


def _rec_simple(path, label, source="aihub", split="train"):
    return ManifestRecord(path=path, label=label, split=split, source=source, group=path)


def _cropper_index():
    return {
        "schema_version": 1,
        "train_pothole_side_quantiles": [0.05 + 0.10 * i / 100 for i in range(101)],
        "samples": {
            "p.jpg": {"label": 1, "pothole_boxes": [[0.40, 0.40, 0.45, 0.45]], "normal_boxes": []},
            "n_obj.jpg": {"label": 0, "pothole_boxes": [], "normal_boxes": [[0.20, 0.50, 0.28, 0.58]], "normal_box_types": ["Manhole"]},
            "n_road.jpg": {"label": 0, "pothole_boxes": [], "normal_boxes": []},
            "p_nobox.jpg": {"label": 1, "pothole_boxes": [], "normal_boxes": []},
        },
    }


def test_cropper_pothole_mode_contains_box():
    cropper = SymmetricBBoxCropper(_cropper_index(), prob=1.0, seed=1)
    for _ in range(50):
        box, mode = cropper.sample_crop_box("p.jpg", SIZE, SIZE, label=1, source="aihub")
        assert mode == "pothole_bbox"
        assert _contains(box, _pixel_box(SIZE, SIZE, (0.40, 0.40, 0.45, 0.45)))
        assert max(box[2] - box[0], box[3] - box[1]) >= 64 or SIZE < 64


def test_cropper_normal_object_mode_uses_manhole_box():
    cropper = SymmetricBBoxCropper(_cropper_index(), prob=1.0, seed=2)
    for _ in range(50):
        box, mode = cropper.sample_crop_box("n_obj.jpg", SIZE, SIZE, label=0, source="aihub")
        assert mode == "normal_object_bbox"
        assert _contains(box, _pixel_box(SIZE, SIZE, (0.20, 0.50, 0.28, 0.58)))


def test_cropper_normal_road_pseudo_mode_samples_lower_road_band():
    cropper = SymmetricBBoxCropper(_cropper_index(), prob=1.0, seed=3, road_y_range=(0.35, 0.95))
    for _ in range(100):
        box, mode = cropper.sample_crop_box("n_road.jpg", SIZE, SIZE, label=0, source="rdd2022")
        assert mode == "normal_road_pseudo"
        x1, y1, x2, y2 = cropper.last_sample_box
        assert y1 >= 0.35 - 1e-9 and y2 <= 0.95 + 1e-9 and 0 <= x1 < x2 <= 1
        side = max(x2 - x1, y2 - y1)
        assert 0.05 - 1e-9 <= side <= 0.15 + 1e-9  # drawn from the supplied train pothole size quantiles
        assert 0 <= box[0] < box[2] <= SIZE and 0 <= box[1] < box[3] <= SIZE


def test_cropper_prob_zero_never_crops_and_prob_one_always_crops():
    img = Image.new("RGB", (SIZE, SIZE), (10, 20, 30))
    rec = _rec_simple("p.jpg", 1)
    never = SymmetricBBoxCropper(_cropper_index(), prob=0.0, seed=4)
    always = SymmetricBBoxCropper(_cropper_index(), prob=1.0, seed=4)
    for _ in range(40):
        out, did = never(img, rec)
        assert did is False and out is img
        out, did = always(img, rec)
        assert did is True
        assert out.size[0] < SIZE and out.size[1] < SIZE


def test_cropper_force_overrides_probability():
    img = Image.new("RGB", (SIZE, SIZE))
    out, did = SymmetricBBoxCropper(_cropper_index(), prob=0.0, seed=0)(img, _rec_simple("p.jpg", 1), force=True)
    assert did is True and out.size != img.size


def test_cropper_probability_is_roughly_respected():
    cropper = SymmetricBBoxCropper(_cropper_index(), prob=0.5, seed=7)
    img = Image.new("RGB", (SIZE, SIZE))
    hits = sum(cropper(img, _rec_simple("p.jpg", 1))[1] for _ in range(400))
    assert 140 <= hits <= 260


def test_cropper_skips_positive_without_boxes():
    img = Image.new("RGB", (SIZE, SIZE))
    out, did = SymmetricBBoxCropper(_cropper_index(), prob=1.0, seed=0)(img, _rec_simple("p_nobox.jpg", 1))
    assert did is False and out is img


def test_cropper_is_seed_deterministic():
    a = SymmetricBBoxCropper(_cropper_index(), prob=1.0, seed=99)
    b = SymmetricBBoxCropper(_cropper_index(), prob=1.0, seed=99)
    seq_a = [a.sample_crop_box("n_road.jpg", SIZE, SIZE, label=0) for _ in range(10)]
    seq_b = [b.sample_crop_box("n_road.jpg", SIZE, SIZE, label=0) for _ in range(10)]
    assert seq_a == seq_b


@pytest.mark.parametrize("kwargs", [{"prob": 1.5}, {"prob": -0.1}, {"scale_range": (0.5, 2.0)}, {"min_crop_px": 0}, {"road_y_range": (0.9, 0.1)}])
def test_cropper_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        SymmetricBBoxCropper(_cropper_index(), **kwargs)


# ---------------------------------------------------------------------------
# CombinedRoadDataset
# ---------------------------------------------------------------------------


def _build_dataset(tmp_path):
    data_dir = tmp_path / "ds"
    specs = [
        ("aihub", "train", 1), ("aihub", "train", 0), ("rdd2022", "train", 1), ("rdd2022", "train", 0),
        ("aihub", "train", 1), ("rdd2022", "train", 0),
        ("aihub", "val", 1), ("rdd2022", "val", 0), ("aihub", "val", 0), ("rdd2022", "val", 1),
        ("aihub", "test", 1), ("rdd2022", "test", 0), ("aihub", "test", 0), ("rdd2022", "test", 1),
    ]
    records = []
    for i, (source, split, label) in enumerate(specs):
        rel = f"{source}/{split}/img_{i:02d}.jpg"
        p = data_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (160, 160), (i * 10 % 255, 90, 120)).save(p, format="JPEG")
        records.append(ManifestRecord(path=rel, label=label, split=split, source=source, group=f"g{i}"))
    manifest = data_dir / "manifest.csv"
    write_manifest(manifest, records)
    return manifest, data_dir, records


def _crop_index_for(records):
    samples = {}
    for r in records:
        if r.label == 1:
            samples[r.path] = {"label": 1, "pothole_boxes": [[0.45, 0.45, 0.55, 0.55]], "normal_boxes": []}
        else:
            samples[r.path] = {"label": 0, "pothole_boxes": [], "normal_boxes": []}
    return {"schema_version": 1, "samples": samples, "train_pothole_side_quantiles": [0.1] * 101}


def test_combined_dataset_source_views(tmp_path):
    manifest, data_dir, records = _build_dataset(tmp_path)
    ds = CombinedRoadDataset(manifest, data_dir, "train", return_meta=True)
    train = [r for r in records if r.split == "train"]
    assert len(ds) == len(train) == 6
    assert len(ds.aihub) == sum(r.source == "aihub" for r in train) == 3
    assert len(ds.rdd) == sum(r.source == "rdd2022" for r in train) == 3
    assert isinstance(ds.aihub, ManifestDataset) and isinstance(ds.rdd, ManifestDataset)
    assert set(ds.aihub.sources) == {"aihub"} and set(ds.rdd.sources) == {"rdd2022"}
    assert ds.datasets["aihub"] is ds.aihub and ds.datasets["rdd2022"] is ds.rdd
    # Unified ordering preserves manifest order
    assert ds.paths == [r.path for r in train]
    assert ds.targets == [r.label for r in train]
    for idx, r in enumerate(train):
        _, label, meta = ds[idx]
        assert meta["path"] == r.path and label == r.label and meta["source"] == r.source


def test_combined_dataset_get_by_path_and_make_loader(tmp_path):
    torch = pytest.importorskip("torch")
    transforms = pytest.importorskip("torchvision.transforms")
    manifest, data_dir, records = _build_dataset(tmp_path)
    ds = CombinedRoadDataset(manifest, data_dir, "val", transform=transforms.ToTensor(), return_meta=True)
    target = [r for r in records if r.split == "val"][1]
    img, label, meta = ds.get_by_path(target.path)
    assert meta["path"] == target.path and label == target.label and tuple(img.shape) == (3, 160, 160)
    # Windows-style separators resolve to the same sample
    assert ds.get_by_path(target.path.replace("/", "\\"))[2]["path"] == target.path
    with pytest.raises(KeyError):
        ds.get_by_path("aihub/val/missing.jpg")

    for source, expected in (("aihub", len(ds.aihub)), ("rdd", len(ds.rdd)), ("rdd2022", len(ds.rdd))):
        loader = ds.make_loader(source=source, batch_size=2)
        seen = [p for _, _, m in loader for p in m["path"]]
        assert len(seen) == expected
        assert all(p.startswith("aihub/" if source == "aihub" else "rdd2022/") for p in seen)
    assert sum(len(b[1]) for b in ds.make_loader(batch_size=3)) == len(ds)
    assert isinstance(next(iter(ds.make_loader(batch_size=4, shuffle=False)))[0], torch.Tensor)


def test_combined_dataset_subset_by_paths_preserves_requested_order(tmp_path):
    manifest, data_dir, records = _build_dataset(tmp_path)
    ds = CombinedRoadDataset(manifest, data_dir, "test", return_meta=True)
    wanted = [r.path for r in records if r.split == "test"][::-1]
    sub = ds.subset_by_paths(wanted)
    assert len(sub) == len(wanted)
    assert sub.paths == wanted
    assert [sub[i][2]["path"] for i in range(len(sub))] == wanted
    pair = ds.subset_by_paths([wanted[2], wanted[0]])
    assert pair.paths == [wanted[2], wanted[0]]
    with pytest.raises(KeyError):
        ds.subset_by_paths(["nope.jpg"])


@pytest.mark.parametrize("split", ["val", "test"])
def test_bbox_cropper_is_blocked_outside_train(tmp_path, split):
    manifest, data_dir, records = _build_dataset(tmp_path)
    cropper = SymmetricBBoxCropper(_crop_index_for(records), prob=1.0, seed=0)
    with pytest.raises(ValueError):
        CombinedRoadDataset(manifest, data_dir, split, bbox_cropper=cropper)
    with pytest.raises(ValueError):
        ManifestDataset(manifest, data_dir, split, bbox_cropper=cropper)


def test_combined_dataset_train_applies_cropper(tmp_path):
    manifest, data_dir, records = _build_dataset(tmp_path)
    cropper = SymmetricBBoxCropper(_crop_index_for(records), prob=1.0, seed=0)
    ds = CombinedRoadDataset(manifest, data_dir, "train", bbox_cropper=cropper)
    pothole_idx = next(i for i, t in enumerate(ds.targets) if t == 1)
    img, label = ds[pothole_idx]
    assert label == 1 and img.size[0] < 160 and img.size[1] < 160

    plain = CombinedRoadDataset(manifest, data_dir, "train")
    assert plain[pothole_idx][0].size == (160, 160)
    # val/test stay full-frame
    assert CombinedRoadDataset(manifest, data_dir, "val")[0][0].size == (160, 160)


def test_bundle_round_trips_bboxes_json_and_detects_tampering(tmp_path):
    import hashlib
    import tarfile
    from roadcls.bundle import export_bundle, import_bundle, verify_dataset_integrity
    from roadcls.data import compute_dataset_id

    manifest, data_dir, records = _build_dataset(tmp_path)
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    dataset_id = compute_dataset_id(records, policy={})
    (data_dir / "dataset_meta.json").write_text(
        json.dumps({"dataset_id": dataset_id, "manifest_sha256": manifest_sha, "policy": {}}, indent=2),
        encoding="utf-8",
    )
    cs_lines = [f"{manifest_sha}  manifest.csv"]
    for r in records:
        sha = hashlib.sha256((data_dir / r.path).read_bytes()).hexdigest()
        cs_lines.append(f"{sha}  {r.path}")
    (data_dir / "checksums.sha256").write_text("\n".join(sorted(cs_lines)) + "\n", encoding="utf-8")

    bboxes_payload = _crop_index_for(records)
    (data_dir / "bboxes.json").write_text(json.dumps(bboxes_payload, indent=2), encoding="utf-8")

    tar_path = tmp_path / "ds_with_bboxes.tar"
    exported = export_bundle(data_dir, tar_path)
    assert exported["has_bboxes"] is True
    assert exported["dataset_id"] == dataset_id

    imported_dir = tmp_path / "imported_ds"
    imported = import_bundle(tar_path, imported_dir, expected_dataset_id=dataset_id)
    assert imported["has_bboxes"] is True
    assert (imported_dir / "bboxes.json").is_file()
    assert json.loads((imported_dir / "bboxes.json").read_text(encoding="utf-8")) == bboxes_payload
    verify = verify_dataset_integrity(imported_dir)
    assert verify["ok"] is True and verify["has_bboxes"] is True

    # Tampering with bboxes.json inside imported_dir must be caught by checksums.sha256.
    (imported_dir / "bboxes.json").write_text('{"tampered": true}', encoding="utf-8")
    tampered = verify_dataset_integrity(imported_dir)
    assert tampered["ok"] is False
    assert "bboxes.json" in tampered["mismatched_hashes"]

    # Confirm bboxes.json is inside tar archive.
    with tarfile.open(tar_path, "r") as tf:
        assert "bboxes.json" in tf.getnames()


def test_build_py_auto_imports_existing_tar_bundle(tmp_path):
    import hashlib
    import tarfile
    import build as build_mod
    from roadcls.bundle import export_bundle
    from roadcls.data import compute_dataset_id

    manifest, src_dir, records = _build_dataset(tmp_path)
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    dataset_id = compute_dataset_id(records, policy={})
    (src_dir / "dataset_meta.json").write_text(
        json.dumps({"dataset_id": dataset_id, "manifest_sha256": manifest_sha, "policy": {}}, indent=2),
        encoding="utf-8",
    )
    cs_lines = [f"{manifest_sha}  manifest.csv"]
    for r in records:
        sha = hashlib.sha256((src_dir / r.path).read_bytes()).hexdigest()
        cs_lines.append(f"{sha}  {r.path}")
    (src_dir / "checksums.sha256").write_text("\n".join(sorted(cs_lines)) + "\n", encoding="utf-8")

    # Place an unrelated tar and a real bundle tar inside fresh target data_dir.
    target_dir = tmp_path / "fresh_data"
    target_dir.mkdir(parents=True, exist_ok=True)
    dummy_file = tmp_path / "dummy.txt"
    dummy_file.write_text("not a dataset bundle", encoding="utf-8")
    with tarfile.open(target_dir / "unrelated.tar", "w") as tf:
        tf.add(dummy_file, arcname="dummy.txt")

    bundle_tar = target_dir / "roadcls_stage2.tar"
    export_bundle(src_dir, bundle_tar)

    rc = build_mod.main(["--data-only", "--in-process", "--data-dir", str(target_dir)])
    assert rc == 0
    assert (target_dir / "manifest.csv").is_file()
    assert (target_dir / "dataset_meta.json").is_file()
    assert json.loads((target_dir / "dataset_meta.json").read_text(encoding="utf-8"))["dataset_id"] == dataset_id

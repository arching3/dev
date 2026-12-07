"""Contract tests for roadcls.config, roadcls.data, roadcls.metrics, and roadcls.model."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest
import torch

import roadcls.data as data_mod
from roadcls.config import CLASSES, POSITIVE_CLASS, POSITIVE_LABEL, Config
from roadcls.data import (
    MANIFEST_COLUMNS,
    EpochSampler,
    ManifestRecord,
    assign_group_splits,
    compute_dataset_id,
    load_manifest,
    normalize_rel_path,
    safe_rel_path,
    validate_manifest,
    write_manifest,
)
from roadcls.metrics import compute_binary_metrics, compute_grouped_metrics, is_better_best
from roadcls.model import build_model_from_spec, count_parameters


def _write_rgb_jpeg(path: Path, color: tuple[int, int, int] = (120, 140, 160), size: tuple[int, int] = (32, 32)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG")


def _make_valid_record(
    path: str,
    label: int,
    split: str,
    source: str,
    group: str,
    **extra: object,
) -> ManifestRecord:
    return ManifestRecord(
        path=path,
        label=label,
        split=split,
        source=source,
        group=group,
        **extra,
    )


def _write_meta(meta_path: Path, records: list[ManifestRecord], manifest_sha256: str, policy: dict | None = None) -> str:
    dataset_id = compute_dataset_id(records, policy=policy)
    payload = {
        "dataset_id": dataset_id,
        "manifest_sha256": manifest_sha256,
        "policy": policy or {},
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dataset_id


def test_class_constants_contract() -> None:
    assert CLASSES == ("normal", "pothole")
    assert POSITIVE_LABEL == 1
    assert POSITIVE_CLASS == "pothole"
    assert CLASSES[POSITIVE_LABEL] == POSITIVE_CLASS


def test_config_updated_merge_replace_none_and_unknown() -> None:
    cfg = Config(optimizer="adamw", optimizer_params={"weight_decay": 0.01, "betas": (0.9, 0.999)})

    # Same optimizer (case-insensitive): merges optimizer_params.
    merged = cfg.updated(optimizer="AdamW", optimizer_params={"weight_decay": 0.05, "eps": 1e-7})
    assert merged.optimizer == "AdamW"
    assert merged.optimizer_params == {"weight_decay": 0.05, "betas": (0.9, 0.999), "eps": 1e-7}

    # Same optimizer omitted: preserves and merges optimizer_params.
    merged_implicit = cfg.updated(lr=1e-4, optimizer_params={"amsgrad": True})
    assert merged_implicit.lr == 1e-4
    assert merged_implicit.optimizer_params == {"weight_decay": 0.01, "betas": (0.9, 0.999), "amsgrad": True}

    # Optimizer changed without new params: replaces old params with {}.
    replaced_empty = cfg.updated(optimizer="sgd")
    assert replaced_empty.optimizer == "sgd"
    assert replaced_empty.optimizer_params == {}

    # Optimizer changed with new params: replaces old params completely.
    replaced_with = cfg.updated(optimizer="sgd", optimizer_params={"momentum": 0.9})
    assert replaced_with.optimizer == "sgd"
    assert replaced_with.optimizer_params == {"momentum": 0.9}

    # None updates are ignored.
    unchanged = cfg.updated(epochs=None, lr=None, optimizer=None, optimizer_params=None)
    assert unchanged == cfg

    # Unknown keys raise TypeError.
    with pytest.raises(TypeError, match="Unknown config field"):
        cfg.updated(nonexistent_field=42)


def test_config_hash_round_trip_and_effective_workers(tmp_path: Path) -> None:
    cfg1 = Config(
        epochs=5,
        batch_size=16,
        lr=3e-4,
        seed=7,
        num_workers=8,
        max_workers=4,
        image_size=224,
        amp="bf16",
        checkpoint_interval_sec=300,
        pretrained=False,
        threshold=0.45,
        data_dir=tmp_path / "data_a",
        manifest_path=tmp_path / "data_a" / "custom.csv",
        runs_dir=tmp_path / "runs_a",
        jobs_dir=tmp_path / "jobs_a",
        logs_dir=tmp_path / "logs_a",
        optimizer="adamw",
        optimizer_params={"weight_decay": 0.02},
    )
    cfg2 = Config(
        epochs=5,
        batch_size=16,
        lr=3e-4,
        seed=7,
        num_workers=2,
        max_workers=2,
        image_size=224,
        amp="bf16",
        checkpoint_interval_sec=120,
        pretrained=False,
        threshold=0.45,
        data_dir=tmp_path / "data_b",
        manifest_path=None,
        runs_dir=tmp_path / "runs_b",
        jobs_dir=tmp_path / "jobs_b",
        logs_dir=tmp_path / "logs_b",
        optimizer="adamw",
        optimizer_params={"weight_decay": 0.02},
    )

    # Stability across non-training path/worker fields.
    assert cfg1.config_hash() == cfg1.config_hash()
    assert cfg1.config_hash() == cfg2.config_hash()

    # Sensitivity across training-affecting fields.
    for changes in (
        {"epochs": 6},
        {"batch_size": 32},
        {"lr": 1e-4},
        {"seed": 99},
        {"image_size": 384},
        {"amp": "fp16"},
        {"pretrained": True},
        {"threshold": 0.6},
        {"optimizer": "sgd", "optimizer_params": {"momentum": 0.9}},
        {"optimizer_params": {"weight_decay": 0.1}},
    ):
        assert cfg1.updated(**changes).config_hash() != cfg1.config_hash()

    # to_dict / from_dict round-trip (with and without manifest_path, ignoring unknown keys).
    raw = cfg1.to_dict()
    raw["future_unknown_key"] = "ignore-me"
    reconstructed = Config.from_dict(raw)
    assert reconstructed == cfg1

    raw_none_manifest = cfg2.to_dict()
    assert raw_none_manifest["manifest_path"] is None
    assert Config.from_dict(raw_none_manifest) == cfg2

    # effective_num_workers caps num_workers by max_workers.
    assert cfg1.effective_num_workers() == 4
    assert Config(num_workers=2, max_workers=6).effective_num_workers() == 2
    assert Config(num_workers=0, max_workers=4).effective_num_workers() == 0


def test_normalize_and_safe_rel_path(tmp_path: Path) -> None:
    assert normalize_rel_path("images\\a.jpg") == "images/a.jpg"
    assert normalize_rel_path("images/sub/./frame_01.jpg") == "images/sub/frame_01.jpg"
    assert normalize_rel_path("frame.jpg") == "frame.jpg"

    resolved = safe_rel_path("images\\a.jpg", tmp_path)
    assert resolved == (tmp_path.resolve() / "images" / "a.jpg")
    assert resolved.is_relative_to(tmp_path.resolve())

    invalid_paths = [
        "",
        "   ",
        "/abs/path.jpg",
        "\\abs\\path.jpg",
        "C:\\abs.jpg",
        "C:/abs.jpg",
        "../escape.jpg",
        "images/../../escape.jpg",
        "images/",
    ]
    for bad in invalid_paths:
        with pytest.raises(ValueError):
            normalize_rel_path(bad)
        with pytest.raises(ValueError):
            safe_rel_path(bad, tmp_path)


def test_write_and_load_manifest_preserves_none_aux_fields(tmp_path: Path) -> None:
    rec_unknown = _make_valid_record(
        path="images\\rdd2022\\Japan\\0001.jpg",
        label=1,
        split="train",
        source="rdd2022",
        group="rdd2022:Japan:train:0001",
        weather=None,
        daytime=None,
        road_type=None,
        drive=None,
        has_crack=None,
        has_manhole=None,
        has_filled=None,
        max_pothole_area_ratio=None,
        pothole_count=None,
    )
    rec_explicit_false_zero = _make_valid_record(
        path="images/aihub/0002.jpg",
        label=0,
        split="val",
        source="aihub",
        group="aihub:V2F_20210128_075105",
        drive="V2F_20210128_075105",
        weather="Sun",
        daytime="Day",
        road_type="Highway",
        has_crack=False,
        has_manhole=False,
        has_filled=True,
        max_pothole_area_ratio=0.0,
        pothole_count=0,
    )

    manifest_path = tmp_path / "manifest.csv"
    digest = write_manifest(manifest_path, [rec_unknown, rec_explicit_false_zero])
    assert digest == hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    # Check raw CSV cells directly so None is serialized as "" and never "0"/"False".
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0].keys()) == MANIFEST_COLUMNS
    assert rows[0]["path"] == "images/rdd2022/Japan/0001.jpg"
    for col in (
        "weather",
        "daytime",
        "road_type",
        "drive",
        "has_crack",
        "has_manhole",
        "has_filled",
        "max_pothole_area_ratio",
        "pothole_count",
    ):
        assert rows[0][col] == ""

    loaded = load_manifest(manifest_path)
    assert len(loaded) == 2

    u = loaded[0]
    assert u.path == "images/rdd2022/Japan/0001.jpg"
    assert u.weather is None
    assert u.daytime is None
    assert u.road_type is None
    assert u.drive is None
    assert u.has_crack is None
    assert u.has_manhole is None
    assert u.has_filled is None
    assert u.max_pothole_area_ratio is None
    assert u.pothole_count is None

    e = loaded[1]
    assert e.weather == "Sun"
    assert e.daytime == "Day"
    assert e.road_type == "Highway"
    assert e.drive == "V2F_20210128_075105"
    assert e.has_crack is False
    assert e.has_manhole is False
    assert e.has_filled is True
    assert e.max_pothole_area_ratio == 0.0
    assert e.pothole_count == 0


def _build_balanced_dataset(tmp_path: Path) -> tuple[Path, Path, list[ManifestRecord], str]:
    records: list[ManifestRecord] = []
    idx = 0
    for split in ("train", "val", "test"):
        for source in ("aihub", "rdd2022"):
            for label in (0, 1):
                rel = f"images/{source}/{split}_{label}_{idx}.jpg"
                _write_rgb_jpeg(tmp_path / rel, color=(idx * 17 % 255, 80, 120))
                records.append(
                    _make_valid_record(
                        path=rel,
                        label=label,
                        split=split,
                        source=source,
                        group=f"{source}:grp_{split}_{label}_{idx}",
                        max_pothole_area_ratio=0.12 if label == 1 else 0.0,
                        pothole_count=1 if label == 1 else 0,
                    )
                )
                idx += 1
    manifest_path = tmp_path / "manifest.csv"
    manifest_sha = write_manifest(manifest_path, records)
    meta_path = tmp_path / "dataset_meta.json"
    _write_meta(meta_path, records, manifest_sha)
    return manifest_path, meta_path, records, manifest_sha


def test_validate_manifest_valid_and_failure_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Valid manifest + dataset_meta.json passes with no warnings.
    valid_dir = tmp_path / "valid"
    manifest_path, meta_path, base_records, _ = _build_balanced_dataset(valid_dir)
    report = validate_manifest(
        manifest_path,
        valid_dir,
        check_files=True,
        check_readable=True,
        meta_path=meta_path,
    )
    assert report.valid is True
    assert report.errors == []
    assert report.warnings == []
    assert report.total == len(base_records)

    # 2. Duplicate path rejected.
    dup_dir = tmp_path / "dup"
    mp_dup, _, recs_dup, _ = _build_balanced_dataset(dup_dir)
    recs_dup.append(_make_valid_record(
        path=recs_dup[0].path,
        label=recs_dup[0].label,
        split=recs_dup[0].split,
        source=recs_dup[0].source,
        group="aihub:dup_other_group",
    ))
    write_manifest(mp_dup, recs_dup)
    r_dup = validate_manifest(mp_dup, dup_dir, check_files=True)
    assert not r_dup.valid
    assert any("Duplicate path" in err for err in r_dup.errors)

    # 3. Missing image rejected when check_files=True.
    miss_dir = tmp_path / "missing"
    mp_miss, _, recs_miss, _ = _build_balanced_dataset(miss_dir)
    (miss_dir / recs_miss[0].path).unlink()
    r_miss = validate_manifest(mp_miss, miss_dir, check_files=True)
    assert not r_miss.valid
    assert any("missing" in err.lower() for err in r_miss.errors)
    assert validate_manifest(mp_miss, miss_dir, check_files=False, check_readable=False).valid is True

    # 4. Corrupt/unreadable image and 0x0 image rejected when check_readable=True.
    bad_img_dir = tmp_path / "bad_img"
    mp_bad, _, recs_bad, _ = _build_balanced_dataset(bad_img_dir)
    corrupt_path = bad_img_dir / recs_bad[0].path
    corrupt_path.write_bytes(b"not-a-valid-jpeg")
    r_corrupt = validate_manifest(mp_bad, bad_img_dir, check_files=True, check_readable=True)
    assert not r_corrupt.valid
    assert any("unreadable image" in err.lower() for err in r_corrupt.errors)

    # Simulate a 0x0 image decoded by PIL.Image.open.
    _write_rgb_jpeg(corrupt_path)
    orig_open = data_mod.Image.open

    class _ZeroImg:
        size = (0, 0)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def verify(self):
            return None

        def load(self):
            return None

    def _fake_open(fp, *args, **kwargs):
        if Path(fp).resolve() == corrupt_path.resolve():
            return _ZeroImg()
        return orig_open(fp, *args, **kwargs)

    monkeypatch.setattr(data_mod.Image, "open", _fake_open)
    r_zero = validate_manifest(mp_bad, bad_img_dir, check_files=True, check_readable=True)
    assert not r_zero.valid
    assert any("0x0" in err for err in r_zero.errors)
    monkeypatch.undo()

    # 5. Invalid label, split, source, and max_pothole_area_ratio > 1.0 rejected.
    bad_vals_dir = tmp_path / "bad_vals"
    mp_vals, _, recs_vals, _ = _build_balanced_dataset(bad_vals_dir)
    recs_vals[0].label = 2
    recs_vals[1].split = "validation"
    recs_vals[2].source = "unknown_src"
    recs_vals[3].max_pothole_area_ratio = 1.25
    write_manifest(mp_vals, recs_vals)
    r_vals = validate_manifest(mp_vals, bad_vals_dir, check_files=True)
    assert not r_vals.valid
    joined = "\n".join(r_vals.errors)
    assert "invalid label" in joined.lower()
    assert "invalid split" in joined.lower()
    assert "invalid source" in joined.lower()
    assert "max_pothole_area_ratio" in joined

    # 6. Split path leakage and split group leakage rejected.
    leak_dir = tmp_path / "leak"
    mp_leak, _, recs_leak, _ = _build_balanced_dataset(leak_dir)
    extra_path_file = leak_dir / "images/aihub/extra_group_leak.jpg"
    _write_rgb_jpeg(extra_path_file)
    # Path leakage: same path across train and val.
    recs_leak.append(_make_valid_record(
        path=recs_leak[0].path,
        label=recs_leak[0].label,
        split="val" if recs_leak[0].split != "val" else "train",
        source=recs_leak[0].source,
        group="aihub:unique_for_path_leak",
    ))
    # Group leakage: different path, same group as recs_leak[1] in another split.
    recs_leak.append(_make_valid_record(
        path="images/aihub/extra_group_leak.jpg",
        label=recs_leak[1].label,
        split="test" if recs_leak[1].split != "test" else "train",
        source=recs_leak[1].source,
        group=recs_leak[1].group,
    ))
    write_manifest(mp_leak, recs_leak)
    r_leak = validate_manifest(mp_leak, leak_dir, check_files=True)
    assert not r_leak.valid
    assert any("Path leakage" in err for err in r_leak.errors)
    assert any("Group leakage" in err for err in r_leak.errors)

    # 7. dataset_meta.json manifest_sha256 and dataset_id mismatches detected.
    bad_sha_meta = tmp_path / "bad_sha_meta.json"
    bad_sha_meta.write_text(
        json.dumps({"dataset_id": report.dataset_id, "manifest_sha256": "0" * 64, "policy": {}}),
        encoding="utf-8",
    )
    r_sha = validate_manifest(manifest_path, valid_dir, check_files=True, meta_path=bad_sha_meta)
    assert not r_sha.valid
    assert any("manifest_sha256 mismatch" in err for err in r_sha.errors)

    bad_id_meta = tmp_path / "bad_id_meta.json"
    actual_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    bad_id_meta.write_text(
        json.dumps({"dataset_id": "bad_dataset_id", "manifest_sha256": actual_sha, "policy": {}}),
        encoding="utf-8",
    )
    r_id = validate_manifest(manifest_path, valid_dir, check_files=True, meta_path=bad_id_meta)
    assert not r_id.valid
    assert any("dataset_id mismatch" in err for err in r_id.errors)


def test_validate_manifest_emits_class_imbalance_warnings(tmp_path: Path) -> None:
    warn_dir = tmp_path / "warn"
    records: list[ManifestRecord] = []
    # train: both classes for aihub, val: only class 0, test: aihub has both, rdd2022 only class 1
    specs = [
        ("images/aihub/tr_0.jpg", 0, "train", "aihub", "aihub:g1"),
        ("images/aihub/tr_1.jpg", 1, "train", "aihub", "aihub:g2"),
        ("images/aihub/va_0.jpg", 0, "val", "aihub", "aihub:g3"),
        ("images/aihub/te_0.jpg", 0, "test", "aihub", "aihub:g4"),
        ("images/aihub/te_1.jpg", 1, "test", "aihub", "aihub:g5"),
        ("images/rdd2022/te_r1.jpg", 1, "test", "rdd2022", "rdd2022:g6"),
    ]
    for i, (rel, lbl, sp, src, grp) in enumerate(specs):
        _write_rgb_jpeg(warn_dir / rel, color=(i * 30, 50, 100))
        records.append(_make_valid_record(rel, lbl, sp, src, grp))

    mp = warn_dir / "manifest.csv"
    write_manifest(mp, records)
    report = validate_manifest(mp, warn_dir, check_files=True)
    assert report.valid is True
    warn_text = "\n".join(report.warnings)
    assert "Split 'val' is missing class 'pothole'." in warn_text
    assert "(split='val', source='aihub') is missing class 'pothole'." in warn_text
    assert "(split='test', source='rdd2022') is missing class 'normal'." in warn_text


def test_assign_group_splits_deterministic_and_atomic() -> None:
    records: list[ManifestRecord] = []
    for src in ("aihub", "rdd2022"):
        for lbl in (0, 1):
            for grp_idx in range(8):
                n_frames = 3 if grp_idx < 3 else 1
                grp = f"{src}:g_{lbl}_{grp_idx}"
                for f_idx in range(n_frames):
                    records.append(
                        _make_valid_record(
                            path=f"images/{src}/{lbl}_{grp_idx}_{f_idx}.jpg",
                            label=lbl,
                            split="",
                            source=src,
                            group=grp,
                        )
                    )

    assigned_a, map_a = assign_group_splits(records, ratios=(0.70, 0.15, 0.15), seed=123)
    assigned_b, map_b = assign_group_splits(records, ratios=(0.70, 0.15, 0.15), seed=123)

    assert map_a == map_b
    assert [(r.path, r.split) for r in assigned_a] == [(r.path, r.split) for r in assigned_b]

    # Multi-record groups must stay atomic and have zero overlap across splits.
    split_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    group_seen_splits: dict[str, set[str]] = {}
    for r in assigned_a:
        assert r.split in split_groups
        assert r.split == map_a[r.group]
        split_groups[r.split].add(r.group)
        group_seen_splits.setdefault(r.group, set()).add(r.split)

    assert all(len(s) == 1 for s in group_seen_splits.values())
    assert split_groups["train"].isdisjoint(split_groups["val"])
    assert split_groups["train"].isdisjoint(split_groups["test"])
    assert split_groups["val"].isdisjoint(split_groups["test"])
    assert all(len(split_groups[s]) > 0 for s in ("train", "val", "test"))


def test_epoch_sampler_deterministic_and_resumable() -> None:
    n = 17
    full = list(EpochSampler(n, seed=123, epoch=2, start_index=0))
    full_repeat = list(EpochSampler(n, seed=123, epoch=2, start_index=0))
    other_epoch = list(EpochSampler(n, seed=123, epoch=3, start_index=0))
    other_seed = list(EpochSampler(n, seed=999, epoch=2, start_index=0))

    assert full == full_repeat
    assert sorted(full) == list(range(n))
    assert full != other_epoch
    assert full != other_seed

    for start_idx in (0, 1, 5, 16, 17, 25):
        resumed_sampler = EpochSampler(n, seed=123, epoch=2, start_index=start_idx)
        resumed = list(resumed_sampler)
        assert len(resumed_sampler) == max(0, n - start_idx)
        assert resumed == full[start_idx:]
        combined = full[:start_idx] + resumed
        assert combined == full
        assert len(set(combined)) == n


def test_metrics_and_best_model_selection() -> None:
    # rows=true [normal(0), pothole(1)], cols=pred [normal(0), pothole(1)]
    # TN=3, FP=1, FN=2, TP=4 -> acc=7/10, prec=4/5, rec=4/6, f1=2*(4/5)*(4/6)/(4/5+4/6)=8/11
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 0, 0, 1, 1, 1, 1]
    m = compute_binary_metrics(y_true, y_pred)
    assert m["confusion_matrix"] == [[3, 1], [2, 4]]
    assert m["classes"] == ["normal", "pothole"]
    assert m["positive"] == "pothole"
    assert m["count"] == 10
    assert m["class_counts"] == {"normal": 4, "pothole": 6}
    assert m["accuracy"] == pytest.approx(0.7)
    assert m["precision"] == pytest.approx(0.8)
    assert m["recall"] == pytest.approx(4.0 / 6.0)
    assert m["f1"] == pytest.approx(8.0 / 11.0)

    sources = [
        "aihub", "aihub", "rdd2022", "rdd2022",
        "aihub", "rdd2022", "aihub", "aihub", "rdd2022", "rdd2022",
    ]
    grouped = compute_grouped_metrics(y_true, y_pred, sources)
    assert grouped["overall"]["confusion_matrix"] == [[3, 1], [2, 4]]
    # aihub: true=[0,0,1,1,1], pred=[0,0,0,1,1] -> TN=2, FP=0, FN=1, TP=2
    assert grouped["by_source"]["aihub"]["confusion_matrix"] == [[2, 0], [1, 2]]
    # rdd2022: true=[0,0,1,1,1], pred=[0,1,0,1,1] -> TN=1, FP=1, FN=1, TP=2
    assert grouped["by_source"]["rdd2022"]["confusion_matrix"] == [[1, 1], [1, 2]]

    assert is_better_best(0.5, 0.4, None, None) is True
    assert is_better_best(0.8, 0.9, 0.75, 0.1) is True
    assert is_better_best(0.8, 0.3, 0.8, 0.5) is True
    assert is_better_best(0.8, 0.5, 0.8, 0.5) is False
    assert is_better_best(0.8, 0.6, 0.8, 0.5) is False
    assert is_better_best(0.7, 0.1, 0.8, 0.9) is False
    assert is_better_best(float("nan"), 0.1, 0.8, 0.5) is False


def test_vit_tiny_smoke_train_blocks_and_pos_interp() -> None:
    m0 = build_model_from_spec({"arch": "vit_tiny_smoke", "train_blocks": 0, "image_size": 64}, pretrained=False)
    m1 = build_model_from_spec({"arch": "vit_tiny_smoke", "train_blocks": 1, "image_size": 64}, pretrained=False)
    mall = build_model_from_spec({"arch": "vit_tiny_smoke", "train_blocks": None, "image_size": 64}, pretrained=False)

    tr0, tot0 = count_parameters(m0)
    tr1, tot1 = count_parameters(m1)
    tr_all, tot_all = count_parameters(mall)

    assert tot0 == tot1 == tot_all
    assert 0 < tr0 < tr1 < tr_all == tot_all

    m1.eval()
    with torch.no_grad():
        out_default = m1(torch.randn(2, 3, 64, 64))
        out_interp = m1(torch.randn(2, 3, 96, 96))

    assert out_default.shape == (2, 2)
    assert out_interp.shape == (2, 2)

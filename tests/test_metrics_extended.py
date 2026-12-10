"""Offline tests for auxiliary metrics (prob/slice/bootstrap/McNemar) and scripts/record_run.py.

These utilities are measurement/visualization helpers only: model selection stays on overall F1
through ``is_better_best``.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roadcls.data import ManifestRecord
from roadcls.metrics import (
    bootstrap_f1_ci,
    compute_binary_metrics,
    compute_prob_metrics,
    compute_slice_metrics,
    is_better_best,
    mcnemar_test,
)

_spec = importlib.util.spec_from_file_location("record_run_under_test", ROOT / "scripts" / "record_run.py")
record_run = importlib.util.module_from_spec(_spec)
sys.modules["record_run_under_test"] = record_run
_spec.loader.exec_module(record_run)


# ---------------------------------------------------------------------------
# is_better_best remains the sole selection rule
# ---------------------------------------------------------------------------


def test_is_better_best_unchanged_f1_then_loss():
    assert is_better_best(0.5, 1.0, None, None)
    assert is_better_best(0.6, 2.0, 0.5, 0.1)  # higher F1 wins regardless of loss
    assert not is_better_best(0.4, 0.01, 0.5, 1.0)
    assert is_better_best(0.5, 0.4, 0.5, 0.5)  # tie -> lower loss
    assert not is_better_best(0.5, 0.6, 0.5, 0.5)
    assert not is_better_best(float("nan"), 0.1, 0.5, 0.5)


# ---------------------------------------------------------------------------
# compute_prob_metrics
# ---------------------------------------------------------------------------


def test_prob_metrics_perfect_ranking():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    m = compute_prob_metrics(y, p)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["count"] == 4
    assert m["warnings"] == []


def test_prob_metrics_known_values():
    # sklearn reference: y=[0,0,1,1], s=[.1,.4,.35,.8] -> ROC-AUC 0.75, AP 0.8333...
    y = [0, 0, 1, 1]
    s = [0.1, 0.4, 0.35, 0.8]
    m = compute_prob_metrics(y, s)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["pr_auc"] == pytest.approx(0.8333333333, abs=1e-6)


def test_prob_metrics_ties_use_average_rank():
    m = compute_prob_metrics([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])
    assert m["roc_auc"] == pytest.approx(0.5)
    assert m["pr_auc"] == pytest.approx(0.5)


def test_prob_metrics_inverted_ranking():
    m = compute_prob_metrics([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9])
    assert m["roc_auc"] == pytest.approx(0.0)


def test_prob_metrics_ece_and_reliability_bins():
    # Always-confident and always-wrong -> ECE ~ 1.
    m = compute_prob_metrics([0, 0, 0, 0], [1.0, 1.0, 1.0, 1.0], n_bins=10)
    assert m["ece"] == pytest.approx(1.0)
    bins = m["reliability_bins"]
    assert len(bins) == 10
    assert bins[0]["lower"] == pytest.approx(0.0) and bins[-1]["upper"] == pytest.approx(1.0)
    assert sum(b["count"] for b in bins) == 4
    last = bins[-1]  # p == 1.0 lands in the final bin
    assert last["count"] == 4 and last["avg_confidence"] == pytest.approx(1.0)
    assert last["avg_accuracy"] == pytest.approx(0.0) and last["gap"] == pytest.approx(1.0)
    assert set(last) == {"bin_idx", "lower", "upper", "count", "avg_confidence", "avg_accuracy", "gap"}


def test_prob_metrics_well_calibrated_has_low_ece():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    m = compute_prob_metrics(y, p)
    assert 0.0 <= m["ece"] < 0.03
    assert len(m["reliability_bins"]) == 15


@pytest.mark.parametrize("y", [[0, 0, 0], [1, 1, 1]])
def test_prob_metrics_single_class_graceful(y):
    m = compute_prob_metrics(y, [0.2, 0.5, 0.9])
    assert m["roc_auc"] is None
    assert m["warnings"], "single-class input must warn"
    if sum(y) == 0:
        assert m["pr_auc"] is None
    assert isinstance(m["ece"], float)


def test_prob_metrics_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_prob_metrics([0, 1], [0.5])


# ---------------------------------------------------------------------------
# compute_slice_metrics
# ---------------------------------------------------------------------------


def _rec(i, label, source, **kw):
    return ManifestRecord(path=f"{source}/{i}.jpg", label=label, split="test", source=source, group=f"g{i}", **kw)


def _slice_fixture():
    recs, yt, yp = [], [], []

    def add(label, pred, source, **kw):
        recs.append(_rec(len(recs), label, source, **kw))
        yt.append(label)
        yp.append(pred)

    # AIHub hard negatives: 4 manhole normals (1 FP), 2 filled (2 FP), 3 crack (0 FP)
    for pred in (1, 0, 0, 0):
        add(0, pred, "aihub", has_manhole=True, has_filled=False, has_crack=False)
    for pred in (1, 1):
        add(0, pred, "aihub", has_manhole=False, has_filled=True, has_crack=False)
    for pred in (0, 0, 0):
        add(0, pred, "aihub", has_manhole=False, has_filled=False, has_crack=True)
    add(0, 1, "aihub", has_manhole=None, has_filled=None, has_crack=None)  # unknown -> excluded
    add(1, 1, "aihub", has_manhole=True)  # positive -> excluded from hard negatives
    # Pothole area/count (AIHub positives)
    for area, cnt, pred in [(0.0005, 1, 0), (0.0008, 1, 1), (0.002, 2, 1), (0.004, 2, 0), (0.006, 3, 1), (0.02, 5, 1)]:
        add(1, pred, "aihub", max_pothole_area_ratio=area, pothole_count=cnt)
    add(1, 0, "aihub", max_pothole_area_ratio=None, pothole_count=None)  # unknown size -> excluded
    # Environment (AIHub)
    add(0, 0, "aihub", weather="sunny", daytime="day", road_type="asphalt")
    add(0, 1, "aihub", weather="rain", daytime="night", road_type="asphalt")
    # RDD countries
    for c in ("Japan", "India", "Czech", "Norway", "USA", "China_MotorBike", "China_Drone"):
        add(1, 1, "rdd2022", country=c)
        add(0, 0, "rdd2022", country=c)
    add(0, 1, "rdd2022", country="Japan")
    return recs, np.array(yt), np.array(yp)


def test_slice_hard_negatives():
    recs, yt, yp = _slice_fixture()
    s = compute_slice_metrics(recs, yt, yp)
    hn = s["aihub_hard_negatives"]
    assert set(hn) == {"manhole", "filled", "crack"}
    assert hn["manhole"] == {"count": 4, "fp": 1, "tn": 3, "fpr": pytest.approx(0.25)}
    assert hn["filled"] == {"count": 2, "fp": 2, "tn": 0, "fpr": pytest.approx(1.0)}
    assert hn["crack"] == {"count": 3, "fp": 0, "tn": 3, "fpr": pytest.approx(0.0)}


def test_slice_area_bins_and_quintiles():
    recs, yt, yp = _slice_fixture()
    s = compute_slice_metrics(recs, yt, yp)
    bins = s["pothole_area_bins"]
    assert set(bins) == {"<0.001", "0.001_0.005", ">=0.005"}
    assert bins["<0.001"]["count"] == 2 and bins["<0.001"]["tp"] == 1 and bins["<0.001"]["recall"] == pytest.approx(0.5)
    assert bins["0.001_0.005"]["count"] == 2 and bins["0.001_0.005"]["recall"] == pytest.approx(0.5)
    assert bins[">=0.005"]["count"] == 2 and bins[">=0.005"]["fn"] == 0 and bins[">=0.005"]["recall"] == pytest.approx(1.0)

    q = s["pothole_area_quintiles"]
    assert list(q) == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    total = sum(v["count"] for v in q.values())
    assert total == 6  # only the 6 AIHub positives carry an area ratio
    mins = [v["min"] for v in q.values() if v["count"]]
    assert mins == sorted(mins)
    for v in q.values():
        assert v["tp"] + v["fn"] == v["count"]
        assert {"min", "max", "count", "tp", "fn", "recall"} <= set(v)


def test_slice_quintiles_with_few_samples_is_graceful():
    recs = [_rec(i, 1, "aihub", max_pothole_area_ratio=0.001 * (i + 1)) for i in range(3)]
    s = compute_slice_metrics(recs, [1, 1, 1], [1, 0, 1])
    q = s["pothole_area_quintiles"]
    assert sum(v["count"] for v in q.values()) == 3
    assert all(v["count"] <= 1 for v in q.values())
    empty = [v for v in q.values() if v["count"] == 0]
    assert all(v["recall"] is None for v in empty)


def test_slice_pothole_count_bins():
    recs, yt, yp = _slice_fixture()
    c = compute_slice_metrics(recs, yt, yp)["pothole_count_bins"]
    assert set(c) == {"1", "2", "3+"}
    assert c["1"]["count"] == 2 and c["1"]["recall"] == pytest.approx(0.5)
    assert c["2"]["count"] == 2 and c["2"]["recall"] == pytest.approx(0.5)
    assert c["3+"]["count"] == 2 and c["3+"]["recall"] == pytest.approx(1.0)


def test_slice_env_and_rdd_countries():
    recs, yt, yp = _slice_fixture()
    s = compute_slice_metrics(recs, yt, yp)
    env = s["aihub_env"]
    assert set(env) == {"weather", "daytime", "road_type"}
    assert set(env["weather"]) == {"sunny", "rain"}
    assert set(env["daytime"]) == {"day", "night"}
    assert env["road_type"]["asphalt"]["count"] == 2
    assert env["weather"]["rain"]["normal_fpr"] == pytest.approx(1.0)
    assert env["weather"]["sunny"]["normal_fpr"] == pytest.approx(0.0)
    assert "f1" in env["weather"]["sunny"]

    rdd = s["rdd_by_country"]
    assert set(rdd) == {"Japan", "India", "Czech", "Norway", "USA", "China_MotorBike", "China_Drone"}
    assert len(rdd) == 7
    assert rdd["Japan"]["count"] == 3 and rdd["Japan"]["normal_fpr"] == pytest.approx(0.5)
    assert rdd["India"]["f1"] == pytest.approx(1.0)


def test_slice_accepts_dict_records():
    recs, yt, yp = _slice_fixture()
    dict_recs = [r.__dict__ if hasattr(r, "__dict__") else dict(r) for r in recs]
    a = compute_slice_metrics(recs, yt, yp)
    b = compute_slice_metrics(dict_recs, yt, yp, probs_pos=np.linspace(0, 1, len(yt)))
    assert a == b


def test_slice_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_slice_metrics([_rec(0, 0, "aihub")], [0, 1], [0, 1])


# ---------------------------------------------------------------------------
# bootstrap_f1_ci
# ---------------------------------------------------------------------------


def _noisy_preds(n=400, seed=7):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    flip = rng.uniform(size=n) < 0.15
    return y, np.where(flip, 1 - y, y)


def test_bootstrap_is_deterministic_and_bounded():
    y, p = _noisy_preds()
    a = bootstrap_f1_ci(y, p, n_boot=300, seed=11)
    b = bootstrap_f1_ci(y, p, n_boot=300, seed=11)
    assert a == b
    assert 0.0 <= a["ci_low"] <= a["f1"] <= a["ci_high"] <= 1.0
    assert a["f1"] == pytest.approx(compute_binary_metrics(y, p)["f1"])
    assert a["count"] == len(y) and a["n_boot"] == 300 and a["alpha"] == pytest.approx(0.05)
    assert a["ci_high"] - a["ci_low"] > 0.0
    c = bootstrap_f1_ci(y, p, n_boot=300, seed=12)
    assert (c["ci_low"], c["ci_high"]) != (a["ci_low"], a["ci_high"])


def test_bootstrap_perfect_predictions_collapse():
    y = np.array([0, 1] * 50)
    r = bootstrap_f1_ci(y, y, n_boot=100)
    assert r["f1"] == r["ci_low"] == r["ci_high"] == pytest.approx(1.0)


def test_bootstrap_wider_alpha_gives_narrower_interval():
    y, p = _noisy_preds()
    wide = bootstrap_f1_ci(y, p, n_boot=500, alpha=0.05)
    narrow = bootstrap_f1_ci(y, p, n_boot=500, alpha=0.5)
    assert (narrow["ci_high"] - narrow["ci_low"]) <= (wide["ci_high"] - wide["ci_low"])


# ---------------------------------------------------------------------------
# mcnemar_test
# ---------------------------------------------------------------------------


def test_mcnemar_identical_predictions():
    y = [0, 1, 0, 1, 1]
    r = mcnemar_test(y, y, y)
    assert r == {"b": 0, "c": 0, "statistic": 0.0, "p_value": 1.0, "exact": True}


def test_mcnemar_exact_binomial_small_sample():
    # b=8 (A right, B wrong), c=2 -> two-sided exact p = 2 * P(X<=2 | n=10) = 2*56/1024
    y = np.ones(10, dtype=int)
    a = np.array([1] * 8 + [0] * 2)
    b = np.array([0] * 8 + [1] * 2)
    r = mcnemar_test(y, a, b)
    assert (r["b"], r["c"]) == (8, 2)
    assert r["exact"] is True
    assert r["p_value"] == pytest.approx(2 * (1 + 10 + 45) / 1024)


def test_mcnemar_exact_p_capped_at_one():
    y = np.ones(2, dtype=int)
    r = mcnemar_test(y, [1, 0], [0, 1])
    assert (r["b"], r["c"]) == (1, 1)
    assert r["p_value"] == pytest.approx(1.0)


def test_mcnemar_chi2_large_sample():
    y = np.ones(40, dtype=int)
    a = np.array([1] * 30 + [0] * 10)
    b = np.array([0] * 30 + [1] * 10)
    r = mcnemar_test(y, a, b)
    assert (r["b"], r["c"]) == (30, 10)
    assert r["exact"] is False
    expected_stat = (abs(30 - 10) - 1) ** 2 / 40
    assert r["statistic"] == pytest.approx(expected_stat)
    assert r["p_value"] == pytest.approx(math.erfc(math.sqrt(expected_stat / 2.0)))
    assert r["p_value"] < 0.01


def test_mcnemar_boundary_24_exact_25_chi2():
    y24 = np.ones(24, dtype=int)
    r24 = mcnemar_test(y24, [1] * 24, [0] * 24)
    assert r24["exact"] is True and r24["p_value"] == pytest.approx(2 / 2**24)
    y25 = np.ones(25, dtype=int)
    r25 = mcnemar_test(y25, [1] * 25, [0] * 25)
    assert r25["exact"] is False


def test_mcnemar_is_symmetric_in_p_value():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 200)
    a = np.where(rng.uniform(size=200) < 0.1, 1 - y, y)
    b = np.where(rng.uniform(size=200) < 0.2, 1 - y, y)
    r1, r2 = mcnemar_test(y, a, b), mcnemar_test(y, b, a)
    assert (r1["b"], r1["c"]) == (r2["c"], r2["b"])
    assert r1["p_value"] == pytest.approx(r2["p_value"])


# ---------------------------------------------------------------------------
# scripts/record_run.py (standard library only)
# ---------------------------------------------------------------------------


def _write_run(run_dir: Path, *, extended: bool, backbone: str = "swin_base", with_head: bool = True) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    cm = [[90, 10], [5, 95]]
    test_block = {
        "overall": {"accuracy": 0.925, "precision": 0.9, "recall": 0.95, "f1": 0.9243, "confusion_matrix": cm},
        "by_source": {
            "aihub": {"accuracy": 0.9, "precision": 0.9, "recall": 0.9, "f1": 0.9, "confusion_matrix": [[80, 20], [10, 90]]},
            "rdd2022": {"accuracy": 0.8, "precision": 0.8, "recall": 0.8, "f1": 0.8, "confusion_matrix": [[70, 30], [20, 80]]},
        },
    }
    metrics = {"run_id": run_dir.name, "experiment_key": f"{backbone}_full", "best_epoch": 7, "history_epochs": 15,
               "dataset_id": "abc", "threshold": 0.5, "best_val_f1": 0.91, "best_val_loss": 0.2}
    spec = {"arch": backbone}
    if with_head:
        spec["head"] = "common_head"
    config = {"experiment_key": metrics["experiment_key"], "model_spec": spec,
              "config": {"image_size": 224, "batch_size": 32, "lr": 3e-5, "seed": 42}}
    host = {"gpu_name": "RTX 3060"}
    if extended:
        test_block["prob_metrics"] = {"overall": {"pr_auc": 0.97123, "roc_auc": 0.98123, "ece": 0.0123}}
        test_block["tuned_at_t_star"] = {"overall": {"f1": 0.9301}}
        metrics.update({"t_star": 0.35, "infer_ms_per_img": 4.5678, "trainable_params": 1000, "total_params": 2000})
        config["config"].update({"lr_scheduler": "warmup_cosine", "bbox_crop_prob": 0.5})
        host["total_params"] = 9999  # metrics value must win over host fallback
    metrics["test"] = test_block
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "host.json").write_text(json.dumps(host), encoding="utf-8")
    (run_dir / "history.csv").write_text("epoch,seconds\n1,10.5\n2,11.5\n", encoding="utf-8")
    (run_dir / "best.pth").write_bytes(b"weights")
    (run_dir / "test_predictions.csv").write_text("path,label,pred,prob_pothole\na.jpg,1,1,0.9\n", encoding="utf-8")


def test_record_run_extended_fields(tmp_path):
    run = tmp_path / "runs" / "swin_run"
    _write_run(run, extended=True)
    research = tmp_path / "research"
    row = record_run.record_run(run, research_dir=research, phase="phase1")
    assert row["backbone"] == "swin_base" and row["head"] == "common_head"
    assert row["pr_auc"] == "0.9712" and row["roc_auc"] == "0.9812" and row["ece"] == "0.0123"
    assert row["t_star"] == "0.3500" and row["test_f1_tuned"] == "0.9301"
    assert row["infer_ms"] != "" and float(row["infer_ms"]) == pytest.approx(4.568, abs=1e-3)
    assert row["trainable_params"] == "1000" and row["total_params"] == "2000"
    assert row["lr_scheduler"] == "warmup_cosine" and row["bbox_crop_prob"] == "0.5"
    assert row["aihub_fpr"] == "0.2000" and row["rdd_fpr"] == "0.3000"

    with open(research / "results.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == record_run.CSV_COLUMNS
    assert rows[0]["pr_auc"] == "0.9712"

    dest = research / "runs" / "swin_run"
    assert (dest / "metrics.json").is_file() and (dest / "history.csv").is_file()
    assert not list(dest.glob("*.pth"))
    assert not (dest / "test_predictions.csv").exists()


def test_record_run_include_predictions_never_copies_pth(tmp_path):
    run = tmp_path / "runs" / "r1"
    _write_run(run, extended=True)
    research = tmp_path / "research"
    rc = record_run.main(["r1", "--runs-dir", str(run.parent), "--research-dir", str(research), "--include-predictions"])
    assert rc == 0
    dest = research / "runs" / "r1"
    assert (dest / "test_predictions.csv").is_file()
    assert not list(dest.glob("*.pth"))


def test_record_run_missing_extended_fields_are_blank(tmp_path):
    run = tmp_path / "runs" / "plain"
    _write_run(run, extended=False)
    row = record_run.build_summary_row(run)
    for col in ("pr_auc", "roc_auc", "ece", "t_star", "test_f1_tuned", "infer_ms",
                "trainable_params", "total_params", "lr_scheduler", "bbox_crop_prob"):
        assert row[col] == "", col
    assert row["test_f1"] == "0.9243"


@pytest.mark.parametrize("backbone", ["swin_base", "dinov2_vitb14", "vgg16_bn", "resnet50", "mixer_b16", "vit_b16", "vit_tiny_smoke"])
def test_infer_backbone_and_default_common_head(backbone):
    bb, head = record_run._infer_backbone_and_head({"model_spec": {"arch": backbone}}, {})
    assert (bb, head) == (backbone, "common_head")
    bb2, head2 = record_run._infer_backbone_and_head({}, {"experiment_key": f"{backbone}_full"})
    assert bb2 == backbone and head2 == "common_head"
    _, explicit = record_run._infer_backbone_and_head({"model_spec": {"arch": backbone, "head": "custom"}}, {})
    assert explicit == "custom"


def test_infer_backbone_legacy_pilot_defaults_to_linear():
    assert record_run._infer_backbone_and_head({}, {}) == ("", "linear")


def test_legacy_results_csv_loads_and_upgrades(tmp_path):
    research = tmp_path / "research"
    research.mkdir()
    legacy_cols = record_run.CSV_COLUMNS[: record_run.CSV_COLUMNS.index("note") + 1]
    legacy = dict.fromkeys(legacy_cols, "")
    legacy.update({"run_id": "old_pilot", "phase": "pilot", "backbone": "vit_b16", "head": "linear", "test_f1": "0.9000", "note": "keep me"})
    with open(research / "results.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=legacy_cols, lineterminator="\n")
        w.writeheader()
        w.writerow(legacy)

    loaded = record_run._load_results_csv(research / "results.csv")
    assert loaded[0]["run_id"] == "old_pilot" and loaded[0]["pr_auc"] == "" and loaded[0]["note"] == "keep me"

    run = tmp_path / "runs" / "new_run"
    _write_run(run, extended=True)
    record_run.record_run(run, research_dir=research)
    rows = record_run._load_results_csv(research / "results.csv")
    assert [r["run_id"] for r in rows] == ["old_pilot", "new_run"]
    assert rows[0]["test_f1"] == "0.9000" and rows[0]["ece"] == ""
    assert rows[1]["ece"] == "0.0123"

    # Re-recording preserves manual annotations on the existing row.
    record_run.record_run(run, research_dir=research, note="first")
    record_run.record_run(run, research_dir=research)
    rows = record_run._load_results_csv(research / "results.csv")
    assert len(rows) == 2 and rows[1]["note"] == "first"


def test_existing_repo_results_csv_loads_cleanly():
    path = ROOT / "docs" / "research" / "results.csv"
    if not path.is_file():
        pytest.skip("no results.csv")
    rows = record_run._load_results_csv(path)
    assert all(set(r) == set(record_run.CSV_COLUMNS) for r in rows)

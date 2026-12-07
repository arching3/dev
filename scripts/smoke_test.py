"""End-to-end synthetic verification runner for the roadcls pipeline.

Designed to run inside the project `.venv` using isolated temporary directories
so the repository workspace and `data/aihub/` remain completely untouched.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw

from roadcls.bundle import export_bundle, import_bundle, verify_dataset_integrity
from roadcls.checkpoint import load_checkpoint_with_fallback
from roadcls.config import CONFIG, atomic_write_text
from roadcls.data import load_manifest, validate_manifest
from roadcls.env import venv_python_path
from roadcls.experiments import make_smoke_experiment
from roadcls.jobs_runner import (
    RunnerLock,
    get_status,
    is_run_completed_for_item,
    resume_pending_jobs,
    start_jobs,
)
from roadcls.model import vit_tiny_smoke
from roadcls.predict import load_predictor, predict_images
from roadcls.prepare import PrepareConfig, prepare_dataset
from roadcls.trainer import HISTORY_COLUMNS, resolve_amp, train_experiment
from roadcls.win_ops import (
    install_logon_task,
    is_pid_alive,
    is_windows,
    query_logon_task,
    terminate_pid,
    uninstall_logon_task,
)


def _make_rgb_image(seed_idx: int, size: tuple[int, int] = (640, 480)) -> Image.Image:
    w, h = size
    r = (seed_idx * 53 + 29) % 255
    g = (seed_idx * 97 + 71) % 255
    b = (seed_idx * 139 + 113) % 255
    img = Image.new("RGB", (w, h), (r, g, b))
    draw = ImageDraw.Draw(img)
    for k in range(5):
        x0 = (seed_idx * 19 + k * 41) % max(1, w - 40)
        y0 = (seed_idx * 23 + k * 37) % max(1, h - 40)
        c = ((r + k * 47) % 255, (g + k * 67) % 255, (b + k * 89) % 255)
        draw.rectangle([x0, y0, min(w - 1, x0 + 35 + k * 4), min(h - 1, y0 + 30 + k * 6)], fill=c)
    return img


def _image_bytes(seed_idx: int, size: tuple[int, int] = (640, 480), fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    _make_rgb_image(seed_idx, size=size).save(buf, format=fmt)
    return buf.getvalue()


def _write_image(path: Path, seed_idx: int, size: tuple[int, int] = (640, 480)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _make_rgb_image(seed_idx, size=size).save(path, format="JPEG")


def _coco_toa_json(file_name: str, w: int, h: int, objects: list[tuple[str, list[float]]]) -> bytes:
    cats = sorted({name for name, _ in objects})
    cat_map = {name: i + 1 for i, name in enumerate(cats)}
    return json.dumps(
        {
            "info": {"description": "TOA_BBOX"},
            "images": {"file_name": file_name, "width": w, "height": h},
            "categories": [{"id": cid, "name": name} for name, cid in cat_map.items()],
            "annotations": [
                {"id": i + 1, "category_id": cat_map[name], "bbox": bbox}
                for i, (name, bbox) in enumerate(objects)
            ],
        }
    ).encode("utf-8")


def _coco_crack_json(file_name: str, w: int, h: int, polylines: list[list[float]]) -> bytes:
    return json.dumps(
        {
            "info": {"description": "CRACK_PLINE"},
            "images": {"file_name": file_name, "width": w, "height": h},
            "categories": [{"id": 1, "name": "Crack"}],
            "annotations": [
                {"id": i + 1, "category_id": 1, "polyline": [poly]}
                for i, poly in enumerate(polylines)
            ],
        }
    ).encode("utf-8")


def _write_voc_xml(path: Path, filename: str, w: int, h: int, objects: list[tuple[str, tuple[int, int, int, int]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    objs = "\n".join(
        f"  <object><name>{name}</name><bndbox>"
        f"<xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax>"
        f"</bndbox></object>"
        for name, (x1, y1, x2, y2) in objects
    )
    path.write_text(
        f"<annotation><filename>{filename}</filename><size><width>{w}</width><height>{h}</height></size>\n{objs}\n</annotation>",
        encoding="utf-8",
    )


def _build_synthetic_sources(src_root: Path) -> tuple[Path, Path, Path]:
    labels_dir = src_root / "aihub_labels"
    zips_dir = src_root / "aihub_zips"
    rdd_dir = src_root / "rdd2022"

    toa_zip = labels_dir / "1.Training" / "1.TOA" / "Mainroad_F01.zip"
    crack_zip = labels_dir / "1.Training" / "2.CRACK" / "C_Mainroad_F01.zip"
    img_zip = zips_dir / "1.Training" / "2.Images" / "Mainroad_F01.zip"
    toa_zip.parent.mkdir(parents=True, exist_ok=True)
    crack_zip.parent.mkdir(parents=True, exist_ok=True)
    img_zip.parent.mkdir(parents=True, exist_ok=True)

    seed_counter = 1
    with (
        zipfile.ZipFile(toa_zip, "w") as tz,
        zipfile.ZipFile(crack_zip, "w") as cz,
        zipfile.ZipFile(img_zip, "w") as iz,
    ):
        # 10 drives (5 pothole, 5 normal), 2 frames per drive = 20 kept AIHub images
        for drive_idx in range(10):
            is_pos = drive_idx < 5
            hhmmss = f"07{drive_idx:02d}05"
            for frame_idx in range(2):
                w, h = (320, 240) if (drive_idx == 0 and frame_idx == 0) else (640, 480)
                fname = f"V2F_HY_1237_20210128_{hhmmss}_E_CH2_Seoul_Sun_Highway_Day_{frame_idx + 1:05d}.png"
                objs = [("Pothole on road", [40, 40, 120, 100])] if is_pos else [("Manhole", [40, 40, 80, 80])]
                tz.writestr(f"frame_{drive_idx}_{frame_idx}.json", _coco_toa_json(fname, w, h, objs))
                iz.writestr(fname, _image_bytes(seed_counter, size=(w, h)))
                if drive_idx == 0 and frame_idx == 0:
                    cz.writestr("c_match.json", _coco_crack_json(fname, w, h, [[10.0, 10.0, 60.0, 60.0]]))
                seed_counter += 1

        # Exclusion cases: obstacle, mixed marker, empty annotation, small pothole, crack-only
        excl_specs = [
            ("obs", [("Pothole on road", [20, 20, 100, 100]), ("Person", [200, 200, 80, 120])]),
            ("mixed", [("Pothole on road", [20, 20, 100, 100]), ("Manhole", [200, 200, 80, 80])]),
            ("empty", []),
            ("small", [("Pothole on road", [10, 10, 12, 12])]),
        ]
        for idx_e, (tag, objs) in enumerate(excl_specs):
            fname = f"V2F_HY_1237_20210128_09{idx_e:02d}05_E_CH2_Seoul_Sun_Highway_Day_00099.png"
            tz.writestr(f"excl_{tag}.json", _coco_toa_json(fname, 1000, 1000, objs))
            iz.writestr(fname, _image_bytes(seed_counter, size=(640, 480)))
            seed_counter += 1

        crack_only_fn = "V2F_HY_1237_20210128_095505_E_CH2_Seoul_Sun_Highway_Day_00100.png"
        cz.writestr("c_only.json", _coco_crack_json(crack_only_fn, 640, 480, [[20.0, 20.0, 100.0, 120.0]]))

    # RDD2022: 12 kept samples (6 D40, 6 D00/D10) across Japan VOC XML and Czech YOLO TXT
    jp_img = rdd_dir / "Japan" / "train" / "images"
    jp_xml = rdd_dir / "Japan" / "train" / "annotations" / "xmls"
    dup_seed = seed_counter
    for j in range(8):
        is_pos = j < 4
        name = f"Japan_{j + 1:03d}.jpg"
        if j == 0:
            dup_seed = seed_counter
        _write_image(jp_img / name, seed_idx=seed_counter, size=(640, 480))
        _write_voc_xml(jp_xml / f"Japan_{j + 1:03d}.xml", name, 640, 480, [("D40" if is_pos else "D00", (40, 40, 220, 180))])
        seed_counter += 1

    cz_img = rdd_dir / "Czech" / "train" / "images"
    cz_lbl = rdd_dir / "Czech" / "train" / "labels"
    cz_lbl.mkdir(parents=True, exist_ok=True)
    for k in range(4):
        is_pos = k < 2
        name = f"Czech_{k + 1:03d}.jpg"
        _write_image(cz_img / name, seed_idx=seed_counter, size=(640, 480))
        cls_id = 3 if is_pos else 1  # 3=D40, 1=D10
        (cz_lbl / f"Czech_{k + 1:03d}.txt").write_text(f"{cls_id} 0.5 0.5 0.35 0.35\n", encoding="utf-8")
        seed_counter += 1

    # Duplicate image (matches Japan_001.jpg pixels)
    _write_image(jp_img / "Japan_dup.jpg", seed_idx=dup_seed, size=(640, 480))
    _write_voc_xml(jp_xml / "Japan_dup.xml", "Japan_dup.jpg", 640, 480, [("D40", (40, 40, 220, 180))])

    # Excluded RDD2022 entries: missing label, corrupt image, malformed XML
    _write_image(rdd_dir / "Czech" / "test" / "images" / "Czech_unlabeled.jpg", seed_idx=seed_counter + 1, size=(640, 480))
    jp_img.mkdir(parents=True, exist_ok=True)
    (jp_img / "Japan_corrupt.jpg").write_bytes(b"corrupt-jpeg-data")
    _write_voc_xml(jp_xml / "Japan_corrupt.xml", "Japan_corrupt.jpg", 640, 480, [("D40", (0, 0, 100, 100))])
    _write_image(jp_img / "Japan_badxml.jpg", seed_idx=seed_counter + 2, size=(640, 480))
    (jp_xml / "Japan_badxml.xml").write_text("<annotation><object><name>", encoding="utf-8")

    return labels_dir, zips_dir, rdd_dir


def _run_check(name: str, fn: Callable[[], None], results: list[tuple[str, bool, str]]) -> bool:
    try:
        fn()
    except Exception as exc:
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)
        results.append((name, False, f"{type(exc).__name__}: {exc}"))
        return False
    print(f"[PASS] {name}", flush=True)
    results.append((name, True, ""))
    return True


def _run_default_suite(tmp_root: Path, results: list[tuple[str, bool, str]]) -> Path:
    data_dir = tmp_root / "data"
    imported_dir = tmp_root / "imported_data"
    runs_dir = tmp_root / "runs"

    # 1. Synthetic dataset preparation & validation
    def check_prepare() -> None:
        labels_dir, zips_dir, rdd_dir = _build_synthetic_sources(tmp_root / "sources")
        prep_cfg = PrepareConfig(
            data_dir=data_dir,
            aihub_labels_dir=labels_dir,
            aihub_zips_dir=zips_dir,
            rdd_dir=rdd_dir,
            seed=123,
            ratios=(0.70, 0.15, 0.15),
            min_pothole_area=0.005,
            short_side=448,
            upscale_small=False,
        )
        res = prepare_dataset(prep_cfg)
        assert res["reused"] is False
        excl = res["excluded_stats"]
        assert excl.get("obstacle_present") == 1, excl
        assert excl.get("pothole_mixed_markers") == 1, excl
        assert excl.get("empty_annotation") == 1, excl
        assert excl.get("small_pothole_area") == 1, excl
        assert excl.get("crack_only") == 1, excl
        assert excl.get("excluded_missing_label") == 1, excl
        assert excl.get("excluded_unreadable_image") == 1, excl
        assert excl.get("excluded_invalid_label") == 1, excl
        assert excl.get("duplicate_image_sha256") == 1, excl

        records = load_manifest(data_dir / "manifest.csv")
        assert len(records) == 32
        small_rec = next(r for r in records if r.orig_width == 320)
        with Image.open(data_dir / small_rec.path) as im_s:
            assert im_s.size == (320, 240)
        large_rec = next(r for r in records if r.orig_width == 640)
        with Image.open(data_dir / large_rec.path) as im_l:
            assert min(im_l.size) == 448

        report = validate_manifest(
            data_dir / "manifest.csv",
            data_dir,
            check_files=True,
            check_readable=True,
            meta_path=data_dir / "dataset_meta.json",
        )
        assert report.valid is True, report.errors
        assert report.dataset_id == res["dataset_id"]

    # 2. Bundle export, import, and tamper rejection
    def check_bundle() -> None:
        bundle_path = tmp_root / "dataset_bundle.tar.gz"
        exp_res = export_bundle(data_dir, bundle_path)
        keep_marker = imported_dir / "aihub" / "preserved.txt"
        keep_marker.parent.mkdir(parents=True, exist_ok=True)
        keep_marker.write_text("do-not-touch", encoding="utf-8")

        imp_res = import_bundle(bundle_path, imported_dir, expected_dataset_id=exp_res["dataset_id"])
        assert imp_res["verified"] is True
        assert imp_res["dataset_id"] == exp_res["dataset_id"]
        assert keep_marker.read_text(encoding="utf-8") == "do-not-touch"

        # Tamper rejection on an isolated copy
        tamper_dir = tmp_root / "tampered_copy"
        import_bundle(bundle_path, tamper_dir, expected_dataset_id=exp_res["dataset_id"])
        first_img = tamper_dir / load_manifest(tamper_dir / "manifest.csv")[0].path
        first_img.write_bytes(b"corrupted-bytes")
        tamper_report = verify_dataset_integrity(tamper_dir, check_hashes=True, check_readable=True)
        assert tamper_report["ok"] is False

    # 3. Train smoke experiment with mid-epoch stop, last.pth corruption, and last.prev.pth recovery
    best_ckpt_holder: list[Path] = []

    def check_train_and_resume() -> None:
        exp = make_smoke_experiment()
        cfg = exp.config(
            CONFIG.updated(
                data_dir=imported_dir,
                runs_dir=runs_dir,
                epochs=2,
                batch_size=4,
                num_workers=0,
                amp="off",
                seed=123,
            )
        )
        stop_flag = [False]
        saw_epoch2_mid = [False]

        def _hook(epoch: int, batch_idx: int, step_info: dict[str, Any]) -> None:
            if epoch == 2 and batch_idx == 1:
                saw_epoch2_mid[0] = True
                stop_flag[0] = True

        res_stop = train_experiment(
            exp,
            cfg,
            run_id="smoke_resume_run",
            resume=False,
            stop_requested=lambda: stop_flag[0],
            batch_hook=_hook,
        )
        assert saw_epoch2_mid[0], "Expected mid-epoch stop during epoch 2"
        assert res_stop.status == "stopped"
        last_pth = res_stop.run_dir / "last.pth"
        prev_pth = res_stop.run_dir / "last.prev.pth"
        assert last_pth.is_file() and prev_pth.is_file()

        # Corrupt last.pth to verify recovery via last.prev.pth.
        last_pth.write_bytes(b"corrupted-primary-checkpoint")

        res_done = train_experiment(
            exp,
            cfg,
            run_id="smoke_resume_run",
            resume=True,
        )
        assert res_done.status == "completed"
        assert res_done.recovered_from_prev is True

        history_path = res_done.run_dir / "history.csv"
        best_path = res_done.run_dir / "best.pth"
        metrics_path = res_done.run_dir / "metrics.json"
        assert history_path.is_file() and best_path.is_file() and metrics_path.is_file()

        with history_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            assert tuple(reader.fieldnames or ()) == HISTORY_COLUMNS
            rows = list(reader)
        assert [int(r["epoch"]) for r in rows] == [1, 2]

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert "overall" in metrics["test"]
        assert "by_source" in metrics["test"]
        assert "aihub" in metrics["test"]["by_source"]
        assert "rdd2022" in metrics["test"]["by_source"]
        best_ckpt_holder.append(best_path)

    # 4. Predictor inference on test images from best.pth
    def check_predictor() -> None:
        assert best_ckpt_holder, "best.pth was not produced by training step"
        best_path = best_ckpt_holder[0]
        test_recs = [r for r in load_manifest(imported_dir / "manifest.csv") if r.split == "test"]
        assert test_recs
        test_paths = [imported_dir / r.path for r in test_recs]
        predictor = load_predictor(best_path, device="cpu")
        preds = predict_images(predictor, test_paths, batch_size=4)
        assert len(preds) == len(test_paths)
        for item in preds:
            assert item["pred_class"] in ("normal", "pothole")
            assert abs(item["prob_normal"] + item["prob_pothole"] - 1.0) < 1e-4

    # 5. jobs_runner (start_jobs, RunnerLock contention, stop.flag + resume_pending_jobs, build.py --help)
    def check_jobs_runner_and_build_cli() -> None:
        j_proj = tmp_root / "jobs_proj"
        j_runs1 = tmp_root / "jobs_runs_1"
        j_jobs1 = tmp_root / "jobs_dir_1"
        j_logs1 = tmp_root / "jobs_logs_1"
        j_cfg1 = CONFIG.updated(
            data_dir=imported_dir,
            runs_dir=j_runs1,
            jobs_dir=j_jobs1,
            logs_dir=j_logs1,
            epochs=1,
            batch_size=4,
            num_workers=0,
            amp="off",
        )
        q1 = start_jobs(
            [1],
            project_root=j_proj,
            cfg=j_cfg1,
            smoke=True,
            detach=False,
            python_exe=Path(sys.executable),
            jobs_dir=j_jobs1,
            logs_dir=j_logs1,
            overrides={"epochs": 1, "batch_size": 4, "num_workers": 0, "amp": "off"},
        )
        assert q1["worker"]["status"] == "idle"
        assert q1["items"][0]["status"] == "completed"
        st1 = get_status(jobs_dir=j_jobs1, runs_dir=j_runs1)
        assert st1["counts"]["completed"] == 1
        done_ok, done_id = is_run_completed_for_item(
            q1["items"][0],
            j_runs1,
            q1["items"][0]["config_hash"],
            q1["items"][0]["dataset_id"],
        )
        assert done_ok is True and done_id == q1["items"][0]["run_id"]

        # RunnerLock cross-process contention
        lock_jobs_dir = tmp_root / "lock_test_jobs"
        holder_code = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(ROOT)!r})",
                "from pathlib import Path",
                "from roadcls.jobs_runner import RunnerLock",
                f"with RunnerLock(Path({str(lock_jobs_dir)!r})):",
                "    print('LOCKED', flush=True)",
                "    sys.stdin.read()",
            ]
        )
        holder = subprocess.Popen(
            [sys.executable, "-c", holder_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert holder.stdout is not None
            line = holder.stdout.readline().strip()
            if line != "LOCKED":
                stderr_text = holder.stderr.read().strip() if holder.stderr is not None else ""
                raise AssertionError(f"Unexpected lock holder output: {line!r} (stderr={stderr_text!r})")
            try:
                RunnerLock(lock_jobs_dir).acquire()
                raise AssertionError("Expected RunnerLock contention to raise RuntimeError")
            except RuntimeError:
                pass
            try:
                start_jobs(
                    [1],
                    project_root=j_proj,
                    cfg=j_cfg1,
                    smoke=True,
                    detach=False,
                    python_exe=Path(sys.executable),
                    jobs_dir=lock_jobs_dir,
                    logs_dir=j_logs1,
                )
                raise AssertionError("Expected start_jobs contention to raise RuntimeError")
            except RuntimeError:
                pass
        finally:
            holder.communicate(input="")
        with RunnerLock(lock_jobs_dir):
            pass

        # Graceful stop.flag + resume_pending_jobs
        j_runs2 = tmp_root / "jobs_runs_2"
        j_jobs2 = tmp_root / "jobs_dir_2"
        j_logs2 = tmp_root / "jobs_logs_2"
        j_cfg2 = CONFIG.updated(
            data_dir=imported_dir,
            runs_dir=j_runs2,
            jobs_dir=j_jobs2,
            logs_dir=j_logs2,
            epochs=3,
            batch_size=1,
            num_workers=0,
            amp="off",
        )
        done_watch = threading.Event()
        stop_written = threading.Event()

        def _watch_and_stop() -> None:
            progress_file = j_jobs2 / "progress.json"
            while not done_watch.is_set():
                if progress_file.is_file():
                    atomic_write_text(j_jobs2 / "stop.flag", '{"requested_by": "smoke_test"}\n')
                    stop_written.set()
                    return
                time.sleep(0.005)

        watcher = threading.Thread(target=_watch_and_stop, daemon=True)
        watcher.start()
        try:
            q_stopped = start_jobs(
                [1, 2],
                project_root=j_proj,
                cfg=j_cfg2,
                smoke=True,
                detach=False,
                python_exe=Path(sys.executable),
                jobs_dir=j_jobs2,
                logs_dir=j_logs2,
                overrides={"epochs": 3, "batch_size": 1, "num_workers": 0, "amp": "off"},
            )
        finally:
            done_watch.set()
            watcher.join(timeout=5.0)

        assert stop_written.is_set(), "Watcher did not observe progress.json before queue ended"
        assert q_stopped["worker"]["status"] == "stopped"
        st_stopped = get_status(jobs_dir=j_jobs2, runs_dir=j_runs2)
        assert st_stopped["stop_requested"] is True
        assert st_stopped["counts"]["stopped"] >= 1

        resumed = resume_pending_jobs(
            project_root=j_proj,
            jobs_dir=j_jobs2,
            detach=False,
            python_exe=Path(sys.executable),
        )
        assert resumed["resumed"] is True
        assert resumed["queue"]["worker"]["status"] == "idle"
        st_finished = get_status(jobs_dir=j_jobs2, runs_dir=j_runs2)
        assert st_finished["counts"]["completed"] == 2
        for item in st_finished["items"]:
            ok, run_id = is_run_completed_for_item(
                item, j_runs2, item["config_hash"], item["dataset_id"]
            )
            assert ok is True and run_id == item["run_id"]

        # Verify build.py --help from another CWD never triggers training
        other_cwd = tmp_root / "other_cwd"
        other_cwd.mkdir(parents=True)
        proc_help = subprocess.run(
            [sys.executable, str(ROOT / "build.py"), "--help"],
            cwd=str(other_cwd),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc_help.returncode == 0, proc_help.stderr
        assert "--prepare" in proc_help.stdout and "--env-only" in proc_help.stdout
        assert not (other_cwd / "runs").exists()
        assert not (other_cwd / "jobs").exists()

    _run_check("1. prepare_dataset (synthetic AIHub + RDD2022)", check_prepare, results)
    if results[-1][1]:
        _run_check("2. export_bundle / import_bundle / tamper rejection", check_bundle, results)
    if results[-1][1]:
        _run_check("3. train_experiment mid-epoch stop + last.prev.pth recovery", check_train_and_resume, results)
    if results[-1][1]:
        _run_check("4. load_predictor + predict_images", check_predictor, results)
    if results[-1][1]:
        _run_check("5. jobs_runner + RunnerLock + stop/resume + build.py --help", check_jobs_runner_and_build_cli, results)

    return imported_dir


def _run_gpu_check(tmp_root: Path, data_dir: Path, results: list[tuple[str, bool, str]]) -> None:
    import torch
    import torch.nn as nn

    def check_gpu() -> None:
        assert torch.cuda.is_available(), "CUDA is not available on this machine"
        device = torch.device("cuda:0")
        use_amp, amp_dtype, use_scaler = resolve_amp("auto", device)
        assert use_amp and amp_dtype in (torch.bfloat16, torch.float16)

        net = vit_tiny_smoke(num_classes=2, train_blocks=1, image_size=64).to(device)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        x = torch.randn(4, 3, 64, 64, device=device)
        y = torch.tensor([0, 1, 0, 1], device=device)
        criterion = nn.CrossEntropyLoss()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
            logits = net(x)
            loss = criterion(logits, y)
        assert logits.shape == (4, 2)
        assert torch.isfinite(loss).item()

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

        exp = make_smoke_experiment()
        gpu_runs = tmp_root / "gpu_runs"
        cfg = exp.config(
            CONFIG.updated(
                data_dir=data_dir,
                runs_dir=gpu_runs,
                epochs=1,
                batch_size=4,
                num_workers=0,
                amp="auto",
                seed=123,
            )
        )
        res = train_experiment(exp, cfg, run_id="smoke_cuda_run", resume=False, device=device)
        assert res.status == "completed"
        host_info = json.loads((res.run_dir / "host.json").read_text(encoding="utf-8"))
        assert host_info["cuda_available"] is True
        assert "cuda" in host_info["device"]

    _run_check("GPU: CUDA vit_tiny_smoke AMP + 1-epoch train_experiment", check_gpu, results)


def _run_detached_check(tmp_root: Path, data_dir: Path, results: list[tuple[str, bool, str]]) -> None:
    def check_detached() -> None:
        venv_py = venv_python_path(ROOT)
        assert venv_py.is_file(), f"Detached test requires .venv Python at {venv_py}"

        det_runs = tmp_root / "detached_runs"
        det_jobs = tmp_root / "detached_jobs"
        det_logs = tmp_root / "detached_logs"
        start_cmd = [
            str(venv_py),
            str(ROOT / "jobs.py"),
            "start",
            "1",
            "--smoke",
            "--data-dir",
            str(data_dir),
            "--runs-dir",
            str(det_runs),
            "--jobs-dir",
            str(det_jobs),
            "--logs-dir",
            str(det_logs),
            "--epochs",
            "200",
            "--batch-size",
            "1",
            "--num-workers",
            "0",
            "--amp",
            "off",
        ]

        if is_windows():
            shell_cmd = ["cmd", "/c", subprocess.list2cmdline(start_cmd)]
        else:
            shell_cmd = ["sh", "-c", " ".join(shlex.quote(arg) for arg in start_cmd)]

        launch = subprocess.run(shell_cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=30, check=False)
        assert launch.returncode == 0, f"Detached launch failed: {launch.stderr or launch.stdout}"

        worker_pid: int | None = None
        try:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                st_proc = subprocess.run(
                    [
                        str(venv_py),
                        str(ROOT / "jobs.py"),
                        "status",
                        "--jobs-dir",
                        str(det_jobs),
                        "--runs-dir",
                        str(det_runs),
                        "--json",
                    ],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=True,
                )
                status = json.loads(st_proc.stdout)
                worker = status.get("worker") or {}
                pid = worker.get("pid")
                if isinstance(pid, int) and worker.get("alive") and is_pid_alive(pid):
                    worker_pid = pid
                    break
                time.sleep(0.1)

            assert worker_pid is not None and is_pid_alive(worker_pid), "Background worker did not stay alive"

            # Wait briefly until run directory & progress appear before issuing graceful stop.
            prog_deadline = time.monotonic() + 10.0
            while time.monotonic() < prog_deadline and not (det_jobs / "progress.json").is_file():
                time.sleep(0.1)

            stop_proc = subprocess.run(
                [
                    str(venv_py),
                    str(ROOT / "jobs.py"),
                    "stop",
                    "--jobs-dir",
                    str(det_jobs),
                    "--timeout",
                    "30",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=35,
                check=False,
            )
            assert stop_proc.returncode == 0, f"jobs.py stop failed: {stop_proc.stderr or stop_proc.stdout}"
            assert not is_pid_alive(worker_pid), f"Worker PID {worker_pid} still alive after stop"

            after_proc = subprocess.run(
                [
                    str(venv_py),
                    str(ROOT / "jobs.py"),
                    "status",
                    "--jobs-dir",
                    str(det_jobs),
                    "--runs-dir",
                    str(det_runs),
                    "--json",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            after = json.loads(after_proc.stdout)
            assert (after.get("worker") or {}).get("alive") is False
            assert (after.get("worker") or {}).get("status") == "stopped"

            last_files = list(det_runs.glob("*/last.pth"))
            assert last_files, f"Expected last.pth under {det_runs} after graceful stop"
            ckpt, _ = load_checkpoint_with_fallback(last_files[0], map_location="cpu")
            assert ckpt["done"] is False
        finally:
            if worker_pid is not None and is_pid_alive(worker_pid):
                terminate_pid(worker_pid)

    _run_check("Detached worker survives child shell exit and stops cleanly", check_detached, results)


def _run_schtasks_check(tmp_root: Path, results: list[tuple[str, bool, str]]) -> None:
    if not is_windows():
        print("[SKIP] Windows Task Scheduler check (--test-schtasks) only applies to Windows.", flush=True)
        return

    def check_schtasks() -> None:
        schtasks_proj = tmp_root / "schtasks_proj"
        schtasks_proj.mkdir(parents=True, exist_ok=True)
        try:
            installed = install_logon_task(schtasks_proj, Path(sys.executable), ROOT / "jobs.py")
            assert installed["installed"] is True
            queried = query_logon_task(schtasks_proj)
            assert queried["exists"] is True
            assert "_resume-if-pending" in queried["output"]
            print(
                f"  Logon auto-resume verified via backend={installed.get('backend')} "
                f"(task={installed.get('task_name')})",
                flush=True,
            )
        finally:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "jobs.py"),
                    "uninstall",
                    "--project-root",
                    str(schtasks_proj),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
            uninstall_logon_task(schtasks_proj)
            after = query_logon_task(schtasks_proj)
            assert after["exists"] is False, f"Scheduled task cleanup failed: {after}"

    _run_check("Windows logon auto-resume install/query/uninstall cleanup", check_schtasks, results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run isolated end-to-end smoke checks for roadcls.")
    parser.add_argument("--gpu", action="store_true", help="Run CUDA forward/backward + AMP + 1-epoch CUDA smoke.")
    parser.add_argument(
        "--test-detached",
        action="store_true",
        help="Verify detached worker survives child shell exit and shuts down cleanly via jobs.py stop.",
    )
    parser.add_argument(
        "--test-schtasks",
        action="store_true",
        help="On Windows, verify Task Scheduler install/query/uninstall in a temporary project root.",
    )
    args = parser.parse_args(argv)

    results: list[tuple[str, bool, str]] = []
    with tempfile.TemporaryDirectory(prefix="roadcls_smoke_") as tmp:
        tmp_root = Path(tmp)
        data_dir = _run_default_suite(tmp_root, results)

        if all(ok for _, ok, _ in results):
            if args.gpu:
                _run_gpu_check(tmp_root, data_dir, results)
            if args.test_detached:
                _run_detached_check(tmp_root, data_dir, results)
            if args.test_schtasks:
                _run_schtasks_check(tmp_root, results)

    passed = sum(1 for _, ok, _ in results if ok)
    failed = sum(1 for _, ok, _ in results if not ok)
    print(f"\nSmoke test summary: {passed} passed, {failed} failed.", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

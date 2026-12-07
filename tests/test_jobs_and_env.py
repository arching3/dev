"""Tests for environment discovery/build, Windows job ops, locking, OOM retry, and queue execution."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build
import jobs
from roadcls.config import CLASSES, Config, atomic_write_json
from roadcls.data import ManifestRecord, compute_dataset_id, write_manifest
import roadcls.env as env_mod
import roadcls.jobs_runner as jobs_runner
from roadcls.jobs_runner import (
    RunnerLock,
    is_run_completed_for_item,
    resume_pending_jobs,
    start_jobs,
)
import roadcls.win_ops as win_ops
from roadcls.win_ops import (
    SleepInhibitor,
    apply_low_priority,
    build_schtasks_create_command,
    install_logon_task,
    is_pid_alive,
    query_logon_task,
    spawn_detached_worker,
    terminate_pid,
    uninstall_logon_task,
)


def _build_synthetic_dataset(data_dir: Path) -> tuple[Path, str]:
    """Create a minimal valid prepared dataset inside data_dir for job runner tests."""
    data_dir.mkdir(parents=True, exist_ok=True)
    plan: dict[str, list[tuple[str, int]]] = {
        "train": [
            ("aihub", 0), ("aihub", 0), ("aihub", 1), ("aihub", 1),
            ("rdd2022", 0), ("rdd2022", 0), ("rdd2022", 1), ("rdd2022", 1),
            ("aihub", 0), ("aihub", 1), ("rdd2022", 0), ("rdd2022", 1),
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
    for split, entries in plan.items():
        for idx, (source, label) in enumerate(entries):
            rel = f"images/{split}/{source}_{idx:02d}_lbl{label}.jpg"
            img_path = data_dir / rel
            img_path.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (64, 64), color=(120, 120, 120) if label == 0 else (60, 60, 60))
            if label == 1:
                ImageDraw.Draw(img).rectangle([16, 16, 48, 48], fill=(15, 15, 15))
            img.save(img_path, format="JPEG", quality=90)
            records.append(
                ManifestRecord(
                    path=rel,
                    label=label,
                    split=split,
                    source=source,
                    group=f"grp_{split}_{source}_{idx:02d}",
                )
            )

    manifest_sha256 = write_manifest(data_dir / "manifest.csv", records)
    policy = {"synthetic": True}
    dataset_id = compute_dataset_id(records, policy=policy)
    atomic_write_json(
        data_dir / "dataset_meta.json",
        {
            "dataset_id": dataset_id,
            "manifest_sha256": manifest_sha256,
            "classes": list(CLASSES),
            "policy": policy,
        },
    )
    return data_dir, dataset_id


def _make_jobs_config(tmp_path: Path, data_dir: Path, *, epochs: int = 1) -> Config:
    return Config(
        epochs=epochs,
        batch_size=4,
        lr=1e-3,
        seed=123,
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


def test_find_pythons_discovers_valid_64bit_cpython() -> None:
    pythons = env_mod.find_pythons()
    assert len(pythons) >= 1
    assert any(
        info.get("bits") == 64
        and info.get("impl") == "cpython"
        and info.get("venv") is True
        and Path(info["executable"]).is_file()
        for info in pythons
    )


def test_is_backend_compatible_matrix() -> None:
    cpu_torch = {
        "torch_version": "2.6.0+cpu",
        "cuda_version": None,
        "cuda_available": False,
        "local_tag": "cpu",
    }
    cuda_124_torch = {
        "torch_version": "2.6.0+cu124",
        "cuda_version": "12.4",
        "cuda_available": True,
        "local_tag": "cu124",
    }
    cuda_128_torch = {
        "torch_version": "2.6.0+cu128",
        "cuda_version": "12.8",
        "cuda_available": False,
        "local_tag": "cu128",
    }

    ok_cpu, _ = env_mod.is_backend_compatible(cpu_torch, "cpu", (12, 6))
    assert ok_cpu is True

    if sys.platform != "darwin":
        ok_cpu_auto, msg_cpu_auto = env_mod.is_backend_compatible(cpu_torch, "auto", (12, 6))
        assert ok_cpu_auto is False
        assert "--torch-backend" in msg_cpu_auto

    ok_cuda_vs_cpu, msg_cuda_vs_cpu = env_mod.is_backend_compatible(cuda_124_torch, "cpu", (12, 6))
    assert ok_cuda_vs_cpu is False
    assert "--torch-backend cpu" in msg_cuda_vs_cpu

    ok_exceed_auto, msg_exceed_auto = env_mod.is_backend_compatible(cuda_128_torch, "auto", (12, 4))
    assert ok_exceed_auto is False
    assert "12.4" in msg_exceed_auto

    ok_exceed_tag, _ = env_mod.is_backend_compatible(cuda_128_torch, "cu128", (12, 4))
    assert ok_exceed_tag is False

    ok_match_auto, _ = env_mod.is_backend_compatible(cuda_124_torch, "auto", (12, 6))
    ok_match_tag, _ = env_mod.is_backend_compatible(cuda_124_torch, "cu124", (12, 6))
    assert ok_match_auto is True
    assert ok_match_tag is True


def test_setup_environment_check_only_raises_when_venv_absent(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("torch\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Virtual environment not found"):
        env_mod.setup_environment(tmp_path, check_only=True)


def test_build_cli_bad_python_help_from_other_cwd_and_no_training(tmp_path: Path) -> None:
    rc = build.main(["--env-only", "--python", "nonexistent_python_xyz"])
    assert rc != 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "build.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--env-only" in proc.stdout

    build_src = (ROOT / "build.py").read_text(encoding="utf-8")
    tree = ast.parse(build_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "roadcls.trainer"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "roadcls.trainer"
            assert all(alias.name != "train_experiment" for alias in node.names)
        elif isinstance(node, ast.Name):
            assert node.id != "train_experiment"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "train_experiment"


def test_runner_lock_active_and_stale_reclaim(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    lock1 = RunnerLock(jobs_dir).acquire()
    try:
        with pytest.raises(RuntimeError, match="already active"):
            RunnerLock(jobs_dir).acquire()
    finally:
        lock1.release()

    assert not (jobs_dir / "runner.lock").exists()

    # Stale lock containing a non-existent PID is reclaimed cleanly.
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "runner.lock").write_text(
        json.dumps({"pid": 99999999, "started_at": "2020-01-01T00:00:00Z"}),
        encoding="utf-8",
    )
    with RunnerLock(jobs_dir) as lock2:
        assert lock2.lock_path.is_file()
        lock_data = json.loads(lock2.lock_path.read_text(encoding="utf-8"))
        assert lock_data["pid"] == os.getpid()
    assert not (jobs_dir / "runner.lock").exists()


def test_is_run_completed_for_item_validation(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_id = "vit_b16_linear_probe_smoke_20261207_000001"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)

    exp_key = "vit_b16_linear_probe_smoke"
    cfg_hash = "cfg_hash_abc"
    ds_id = "dataset_id_xyz"
    item = {"experiment_key": exp_key, "run_id": run_id}

    # Missing config.json -> False even when metrics.json matches.
    atomic_write_json(
        run_dir / "metrics.json",
        {"experiment_key": exp_key, "config_hash": cfg_hash, "dataset_id": ds_id},
    )
    assert is_run_completed_for_item(item, runs_dir, cfg_hash, ds_id) == (False, None)

    atomic_write_json(
        run_dir / "config.json",
        {"experiment_key": exp_key, "config_hash": cfg_hash, "dataset_id": ds_id},
    )

    # Mismatched config_hash -> False.
    atomic_write_json(
        run_dir / "metrics.json",
        {"experiment_key": exp_key, "config_hash": "wrong_hash", "dataset_id": ds_id},
    )
    assert is_run_completed_for_item(item, runs_dir, cfg_hash, ds_id) == (False, None)

    # Mismatched dataset_id -> False.
    atomic_write_json(
        run_dir / "metrics.json",
        {"experiment_key": exp_key, "config_hash": cfg_hash, "dataset_id": "wrong_ds"},
    )
    assert is_run_completed_for_item(item, runs_dir, cfg_hash, ds_id) == (False, None)

    # Mismatched experiment_key -> False.
    atomic_write_json(
        run_dir / "metrics.json",
        {"experiment_key": "other_exp", "config_hash": cfg_hash, "dataset_id": ds_id},
    )
    assert is_run_completed_for_item(item, runs_dir, cfg_hash, ds_id) == (False, None)

    # Exact match -> True.
    atomic_write_json(
        run_dir / "metrics.json",
        {"experiment_key": exp_key, "config_hash": cfg_hash, "dataset_id": ds_id},
    )
    assert is_run_completed_for_item(item, runs_dir, cfg_hash, ds_id) == (True, run_id)
    assert is_run_completed_for_item({"experiment_key": exp_key}, runs_dir, cfg_hash, ds_id) == (
        True,
        run_id,
    )


def test_start_jobs_smoke_sequential_updates_queue_and_progress(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir, _ = _build_synthetic_dataset(tmp_path / "data")
    cfg = _make_jobs_config(tmp_path, data_dir, epochs=1)

    queue = start_jobs(
        [1],
        project_root=tmp_path,
        cfg=cfg,
        smoke=True,
        detach=False,
        python_exe=Path(sys.executable),
    )

    assert queue["worker"]["status"] == "idle"
    assert queue["worker"]["pid"] is None
    assert len(queue["items"]) == 1
    item = queue["items"][0]
    assert item["status"] == "completed"
    assert item["experiment_key"] == "vit_b16_linear_probe_smoke"
    assert item["run_id"]

    queue_file = cfg.jobs_dir / "queue.json"
    progress_file = cfg.jobs_dir / "progress.json"
    assert queue_file.is_file()
    assert progress_file.is_file()

    persisted_queue = json.loads(queue_file.read_text(encoding="utf-8"))
    persisted_progress = json.loads(progress_file.read_text(encoding="utf-8"))
    assert persisted_queue["items"][0]["status"] == "completed"
    assert persisted_progress["experiment_key"] == "vit_b16_linear_probe_smoke"
    assert persisted_progress["run_id"] == item["run_id"]
    assert persisted_progress["epoch"] == 1
    assert (cfg.runs_dir / item["run_id"] / "metrics.json").is_file()

    capsys.readouterr()
    rc = jobs.main(["status", "--jobs-dir", str(cfg.jobs_dir), "--runs-dir", str(cfg.runs_dir), "--json"])
    assert rc == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["has_queue"] is True
    assert status_payload["counts"]["completed"] == 1


def test_graceful_stop_and_resume_two_experiments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir, dataset_id = _build_synthetic_dataset(tmp_path / "data")
    cfg = _make_jobs_config(tmp_path, data_dir, epochs=2)
    calls: list[tuple[str, str, bool]] = []

    def fake_train_fn(
        exp: Any,
        exp_cfg: Config,
        *,
        run_id: str,
        resume: bool,
        stop_requested: Any,
        progress_callback: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        calls.append((exp.key, run_id, resume))
        if exp.number == 1 and not resume:
            progress_callback(
                {
                    "epoch": 1,
                    "total_epochs": exp_cfg.epochs,
                    "batch_idx": 1,
                    "total_batches": 3,
                    "train_loss": 0.65,
                }
            )
            (cfg.jobs_dir / "stop.flag").write_text('{"requested": true}', encoding="utf-8")
            assert stop_requested() is True
            return {"status": "stopped", "run_id": run_id}

        progress_callback(
            {
                "epoch": exp_cfg.epochs,
                "total_epochs": exp_cfg.epochs,
                "batch_idx": 3,
                "total_batches": 3,
                "train_loss": 0.25,
                "val_loss": 0.30,
                "val_f1": 0.85,
            }
        )
        run_dir = exp_cfg.runs_dir / run_id
        atomic_write_json(
            run_dir / "config.json",
            {
                "experiment_key": exp.key,
                "config_hash": exp_cfg.config_hash(),
                "dataset_id": dataset_id,
            },
        )
        atomic_write_json(
            run_dir / "metrics.json",
            {
                "experiment_key": exp.key,
                "run_id": run_id,
                "config_hash": exp_cfg.config_hash(),
                "dataset_id": dataset_id,
            },
        )
        return {"status": "completed", "run_id": run_id}

    monkeypatch.setattr(jobs_runner, "_get_default_train_fn", lambda: fake_train_fn)

    stopped_queue = start_jobs(
        [1, 2],
        project_root=tmp_path,
        cfg=cfg,
        smoke=True,
        detach=False,
        python_exe=Path(sys.executable),
    )

    assert stopped_queue["worker"]["status"] == "stopped"
    assert stopped_queue["worker"]["pid"] is None
    item0, item1 = stopped_queue["items"]
    assert item0["status"] == "stopped"
    assert item0["run_id"]
    assert item1["status"] == "pending"
    assert item1["run_id"] is None
    assert calls == [("vit_b16_linear_probe_smoke", item0["run_id"], False)]

    saved_run0_id = item0["run_id"]
    resumed = resume_pending_jobs(
        project_root=tmp_path,
        jobs_dir=cfg.jobs_dir,
        detach=False,
    )

    assert resumed["resumed"] is True
    final_queue = resumed["queue"]
    assert final_queue["worker"]["status"] == "idle"
    assert final_queue["items"][0]["status"] == "completed"
    assert final_queue["items"][0]["run_id"] == saved_run0_id
    assert final_queue["items"][1]["status"] == "completed"
    assert final_queue["items"][1]["experiment_key"] == "vit_b16_last4_smoke"
    assert final_queue["items"][1]["run_id"]

    assert len(calls) == 3
    assert calls[1] == ("vit_b16_linear_probe_smoke", saved_run0_id, True)
    assert calls[2][0] == "vit_b16_last4_smoke"
    assert calls[2][2] is False


def test_oom_retry_succeeds_then_exhausted_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir, _ = _build_synthetic_dataset(tmp_path / "data")

    # 1) Single OOM then succeeds with resume=True on the same run_id.
    cfg_ok = Config(
        epochs=1,
        batch_size=4,
        lr=1e-3,
        seed=123,
        num_workers=0,
        max_workers=0,
        image_size=64,
        amp="off",
        pretrained=False,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs_ok",
        jobs_dir=tmp_path / "jobs_ok",
        logs_dir=tmp_path / "logs_ok",
    )
    ok_calls: list[tuple[str, bool]] = []

    def oom_once_train_fn(
        _exp: Any,
        _exp_cfg: Config,
        *,
        run_id: str,
        resume: bool,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        ok_calls.append((run_id, resume))
        if len(ok_calls) == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 128.00 MiB")
        return {"status": "completed", "run_id": run_id}

    monkeypatch.setattr(jobs_runner, "_get_default_train_fn", lambda: oom_once_train_fn)
    q_ok = start_jobs(
        [1],
        project_root=tmp_path,
        cfg=cfg_ok,
        smoke=True,
        max_oom_retries=1,
        oom_wait_sec=0.0,
        detach=False,
        python_exe=Path(sys.executable),
    )

    assert q_ok["worker"]["status"] == "idle"
    assert q_ok["items"][0]["status"] == "completed"
    assert q_ok["items"][0]["retries"] == 1
    assert q_ok["items"][0]["error"] is None
    assert len(ok_calls) == 2
    assert ok_calls[0][1] is False
    assert ok_calls[1] == (ok_calls[0][0], True)

    # 2) Persistent OOM past max_oom_retries=1 marks item and worker failed.
    cfg_fail = Config(
        epochs=1,
        batch_size=4,
        lr=1e-3,
        seed=123,
        num_workers=0,
        max_workers=0,
        image_size=64,
        amp="off",
        pretrained=False,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs_fail",
        jobs_dir=tmp_path / "jobs_fail",
        logs_dir=tmp_path / "logs_fail",
    )
    fail_calls: list[tuple[str, bool]] = []

    def always_oom_train_fn(
        _exp: Any,
        _exp_cfg: Config,
        *,
        run_id: str,
        resume: bool,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        fail_calls.append((run_id, resume))
        raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")

    monkeypatch.setattr(jobs_runner, "_get_default_train_fn", lambda: always_oom_train_fn)
    q_fail = start_jobs(
        [1],
        project_root=tmp_path,
        cfg=cfg_fail,
        smoke=True,
        max_oom_retries=1,
        oom_wait_sec=0.0,
        detach=False,
        python_exe=Path(sys.executable),
    )

    assert len(fail_calls) == 2
    assert q_fail["items"][0]["status"] == "failed"
    assert q_fail["items"][0]["retries"] == 1
    assert "out of memory" in (q_fail["items"][0]["error"] or "").lower()
    assert q_fail["worker"]["status"] == "failed"
    assert q_fail["worker"]["pid"] is None


def test_win_ops_primitives_and_mocked_schtasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with SleepInhibitor() as inhibitor:
        assert isinstance(inhibitor, SleepInhibitor)
    assert inhibitor.active is False

    low_prio_ok = apply_low_priority()
    assert isinstance(low_prio_ok, bool)

    assert is_pid_alive(os.getpid()) is True
    assert is_pid_alive(99999999) is False

    scripts_dir = tmp_path / ".venv" / "Scripts"
    scripts_dir.mkdir(parents=True)
    py_exe = scripts_dir / "python.exe"
    pyw_exe = scripts_dir / "pythonw.exe"
    jobs_py = tmp_path / "jobs.py"
    py_exe.write_text("", encoding="utf-8")
    pyw_exe.write_text("", encoding="utf-8")
    jobs_py.write_text("# stub\n", encoding="utf-8")

    cmd = build_schtasks_create_command("RoadClsTestTask", py_exe, jobs_py, tmp_path)
    assert cmd[0] == "schtasks"
    assert "/Create" in cmd
    assert cmd[cmd.index("/SC") + 1] == "ONLOGON"
    tr_arg = cmd[cmd.index("/TR") + 1]
    assert "_resume-if-pending" in tr_arg
    if win_ops.is_windows():
        assert "pythonw.exe" in tr_arg

    # Without pythonw.exe present, falls back to python.exe.
    no_pyw_dir = tmp_path / "no_pyw"
    no_pyw_dir.mkdir()
    py_only = no_pyw_dir / "python.exe"
    py_only.write_text("", encoding="utf-8")
    cmd_no_pyw = build_schtasks_create_command("RoadClsTestTask2", py_only, jobs_py, tmp_path)
    assert "python.exe" in cmd_no_pyw[cmd_no_pyw.index("/TR") + 1]

    # Mock schtasks subprocess.run and HKCU Run registry so live Windows state is never touched.
    installed_tasks: dict[str, list[str]] = {}
    registry_run: dict[str, str] = {}

    def fake_run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        action = command[1]
        task_name = command[command.index("/TN") + 1]
        if action == "/Query":
            if task_name in installed_tasks:
                return subprocess.CompletedProcess(command, 0, stdout="<Task/>", stderr="")
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="Task not found")
        if action == "/Create":
            installed_tasks[task_name] = list(command)
            return subprocess.CompletedProcess(command, 0, stdout="SUCCESS", stderr="")
        if action == "/Delete":
            if task_name in installed_tasks:
                installed_tasks.pop(task_name)
                return subprocess.CompletedProcess(command, 0, stdout="SUCCESS", stderr="")
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="Task not found")
        raise AssertionError(f"Unexpected schtasks action: {command}")

    monkeypatch.setattr(win_ops, "is_windows", lambda: True)
    monkeypatch.setattr(win_ops.subprocess, "run", fake_run)
    monkeypatch.setattr(win_ops, "_read_registry_run_value", lambda name: registry_run.get(name))
    monkeypatch.setattr(
        win_ops,
        "_write_registry_run_value",
        lambda name, cmdline: registry_run.__setitem__(name, cmdline),
    )
    monkeypatch.setattr(
        win_ops,
        "_delete_registry_run_value",
        lambda name: registry_run.pop(name, None) is not None,
    )

    assert query_logon_task(tmp_path)["exists"] is False

    install_res = install_logon_task(tmp_path, py_exe, jobs_py)
    assert install_res["installed"] is True
    assert install_res["backend"] == "schtasks"
    assert query_logon_task(tmp_path)["exists"] is True

    uninstall_res = uninstall_logon_task(tmp_path)
    assert uninstall_res["uninstalled"] is True
    assert uninstall_res["existed"] is True
    assert uninstall_res["removed_backends"] == ["schtasks"]
    assert query_logon_task(tmp_path)["exists"] is False

    second_uninstall = uninstall_logon_task(tmp_path)
    assert second_uninstall["uninstalled"] is True
    assert second_uninstall["existed"] is False


def test_win_ops_registry_fallback_on_schtasks_access_denied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripts_dir = tmp_path / ".venv" / "Scripts"
    scripts_dir.mkdir(parents=True)
    py_exe = scripts_dir / "python.exe"
    pyw_exe = scripts_dir / "pythonw.exe"
    jobs_py = tmp_path / "jobs.py"
    py_exe.write_text("", encoding="utf-8")
    pyw_exe.write_text("", encoding="utf-8")
    jobs_py.write_text("# stub\n", encoding="utf-8")

    registry_run: dict[str, str] = {}
    monkeypatch.setattr(win_ops, "is_windows", lambda: True)
    monkeypatch.setattr(win_ops, "_read_registry_run_value", lambda name: registry_run.get(name))
    monkeypatch.setattr(
        win_ops,
        "_write_registry_run_value",
        lambda name, cmdline: registry_run.__setitem__(name, cmdline),
    )
    monkeypatch.setattr(
        win_ops,
        "_delete_registry_run_value",
        lambda name: registry_run.pop(name, None) is not None,
    )

    for denied_msg in ("ERROR: Access is denied.", "오류: 액세스가 거부되었습니다."):
        def fake_denied_run(
            command: list[str],
            _msg: str = denied_msg,
            **_kwargs: Any,
        ) -> subprocess.CompletedProcess[str]:
            action = command[1]
            if action == "/Query":
                return subprocess.CompletedProcess(command, 1, stdout="", stderr="Task not found")
            if action == "/Create":
                return subprocess.CompletedProcess(command, 1, stdout="", stderr=_msg)
            raise AssertionError(f"Unexpected schtasks action: {command}")

        monkeypatch.setattr(win_ops.subprocess, "run", fake_denied_run)

        res = install_logon_task(tmp_path, py_exe, jobs_py, backend="auto")
        assert res["installed"] is True
        assert res["backend"] == "registry_run"
        assert res["fallback_from"] == "schtasks"

        queried = query_logon_task(tmp_path)
        assert queried["exists"] is True
        assert queried["backend"] == "registry_run"
        assert "_resume-if-pending" in queried["output"]
        assert "pythonw.exe" in queried["output"]

        with pytest.raises(RuntimeError, match="Failed to install scheduled task"):
            install_logon_task(tmp_path, py_exe, jobs_py, backend="schtasks")

        removed = uninstall_logon_task(tmp_path)
        assert removed["existed"] is True
        assert removed["removed_backends"] == ["registry_run"]
        assert query_logon_task(tmp_path)["exists"] is False

    # Direct registry backend works even without attempting schtasks.
    direct = install_logon_task(tmp_path, py_exe, jobs_py, backend="registry")
    assert direct["backend"] == "registry_run"
    assert query_logon_task(tmp_path)["exists"] is True
    assert uninstall_logon_task(tmp_path)["removed_backends"] == ["registry_run"]
    assert query_logon_task(tmp_path)["exists"] is False


def test_spawn_detached_worker_lifecycle(tmp_path: Path) -> None:
    log_path = tmp_path / "worker.log"
    pid = spawn_detached_worker(
        Path(sys.executable),
        ["-c", "import time; time.sleep(5)"],
        tmp_path,
        log_path,
        prefer_pythonw=False,
    )
    terminated = False
    try:
        assert is_pid_alive(pid) is True
    finally:
        terminated = terminate_pid(pid)
        deadline = time.monotonic() + 3.0
        while is_pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)

    assert terminated is True
    assert is_pid_alive(pid) is False

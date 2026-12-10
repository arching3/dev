"""CLI entrypoint for managing background training jobs and Windows auto-resume."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import fields
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _ensure_stdio(log_path: Path | None = None) -> None:
    """Ensure stdout/stderr/stdin are writable even under windowless pythonw.exe."""
    needs_out = sys.stdout is None or not hasattr(sys.stdout, "write")
    needs_err = sys.stderr is None or not hasattr(sys.stderr, "write")
    if needs_out or needs_err:
        stream = None
        if log_path is not None:
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                stream = open(log_path, "a", encoding="utf-8", buffering=1)
            except OSError:
                stream = None
        if stream is None:
            stream = open(os.devnull, "a", encoding="utf-8", buffering=1)
        if needs_out:
            sys.stdout = stream
        if needs_err:
            sys.stderr = stream
    if sys.stdin is None:
        try:
            sys.stdin = open(os.devnull, "r", encoding="utf-8")
        except OSError:
            pass


def _build_parser(root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jobs.py",
        description="RoadCls training job queue manager.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # start
    p_start = sub.add_parser("start", help="Validate dataset/.venv and start queued experiments.")
    p_start.add_argument(
        "experiments",
        nargs="+",
        help="Experiment numbers (e.g., 2 3), keys, or 'all'.",
    )
    p_start.add_argument("--smoke", action="store_true", help="Run smoke variants of selected experiments.")
    p_start.add_argument("--data-dir", type=Path, help="Override dataset directory.")
    p_start.add_argument("--runs-dir", type=Path, help="Override runs output directory.")
    p_start.add_argument("--jobs-dir", type=Path, help="Override jobs state directory.")
    p_start.add_argument("--logs-dir", type=Path, help="Override logs directory.")
    p_start.add_argument("--epochs", type=int, help="Override epoch count.")
    p_start.add_argument("--batch-size", type=int, help="Override batch size.")
    p_start.add_argument("--lr", type=float, help="Override learning rate.")
    p_start.add_argument("--lr-scheduler", choices=("warmup_cosine", "cosine", "none"))
    p_start.add_argument("--warmup-epochs", type=float)
    p_start.add_argument("--min-lr", type=float)
    p_start.add_argument("--grad-clip-norm", type=float)
    p_start.add_argument("--grad-accum-steps", type=int)
    p_start.add_argument("--bbox-crop-prob", type=float)
    p_start.add_argument("--bboxes-path", type=Path)
    p_start.add_argument("--seed", type=int, help="Override random seed.")
    p_start.add_argument("--num-workers", type=int, help="Override DataLoader worker count.")
    p_start.add_argument("--amp", type=str, help="Override AMP mode (e.g., auto, bf16, fp16, off).")
    p_start.add_argument(
        "--checkpoint-interval-sec",
        type=int,
        help="Override periodic checkpoint interval in seconds.",
    )
    p_start.add_argument("--image-size", type=int, help="Override model input image size.")
    p_start.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable pretrained HuggingFace weights.",
    )
    p_start.add_argument("--max-oom-retries", type=int, default=2, help="Maximum OOM retry attempts.")
    p_start.add_argument("--oom-wait-sec", type=float, default=15.0, help="Wait seconds before OOM retry.")
    p_start.add_argument("--foreground", action="store_true", help="Run inline in foreground instead of detaching.")

    # status
    p_status = sub.add_parser("status", help="Show job queue, worker, metrics, ETA, and GPU status.")
    p_status.add_argument("--jobs-dir", type=Path, default=root / "jobs", help="Jobs state directory.")
    p_status.add_argument("--runs-dir", type=Path, default=root / "runs", help="Runs output directory.")
    p_status.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p_status.add_argument(
        "-w",
        "--watch",
        nargs="?",
        const=5.0,
        type=float,
        default=None,
        metavar="SEC",
        help="Refresh status every SEC seconds until Ctrl+C (default: 5s when flag is given).",
    )

    # logs
    p_logs = sub.add_parser("logs", help="Show or follow (`-f`) the active/latest worker log file.")
    p_logs.add_argument("-f", "--follow", action="store_true", help="Continuously follow appended log output (like tail -f).")
    p_logs.add_argument("-n", "--lines", type=int, default=40, help="Number of trailing lines to show initially (0 = all).")
    p_logs.add_argument("--log-file", type=Path, help="Explicit log file path to inspect.")
    p_logs.add_argument("--jobs-dir", type=Path, default=root / "jobs", help="Jobs state directory (used to find active queue log).")
    p_logs.add_argument("--logs-dir", type=Path, default=root / "logs", help="Logs directory fallback.")
    p_logs.add_argument("--interval", type=float, default=0.5, help="Poll interval in seconds while following (default: 0.5).")

    # stop
    p_stop = sub.add_parser("stop", help="Request safe checkpoint stop and halt the queue.")
    p_stop.add_argument("--jobs-dir", type=Path, default=root / "jobs", help="Jobs state directory.")
    p_stop.add_argument("--timeout", type=float, default=30.0, help="Seconds to wait for worker exit.")

    # resume
    p_resume = sub.add_parser("resume", help="Resume pending, stopped, or interrupted jobs.")
    p_resume.add_argument("--project-root", type=Path, default=root, help="Project root directory.")
    p_resume.add_argument("--jobs-dir", type=Path, help="Jobs state directory.")
    p_resume.add_argument("--max-oom-retries", type=int, help="Override maximum OOM retries.")
    p_resume.add_argument("--oom-wait-sec", type=float, help="Override OOM retry wait seconds.")
    p_resume.add_argument("--foreground", action="store_true", help="Run inline in foreground instead of detaching.")

    # install / uninstall
    p_install = sub.add_parser("install", help="Register Windows ONLOGON auto-resume task.")
    p_install.add_argument("--project-root", type=Path, default=root, help="Project root directory.")
    p_install.add_argument(
        "--backend",
        choices=("auto", "registry", "schtasks"),
        default="auto",
        help="Auto-resume backend (auto falls back to HKCU Run registry on schtasks access denied).",
    )

    p_uninstall = sub.add_parser("uninstall", help="Unregister Windows ONLOGON auto-resume task.")
    p_uninstall.add_argument("--project-root", type=Path, default=root, help="Project root directory.")

    # internal worker commands
    p_worker = sub.add_parser("_worker", help="Internal detached worker entrypoint.")
    p_worker.add_argument("--project-root", type=Path, default=root)
    p_worker.add_argument("--jobs-dir", type=Path)
    p_worker.add_argument("--max-oom-retries", type=int, default=2)
    p_worker.add_argument("--oom-wait-sec", type=float, default=15.0)

    p_auto = sub.add_parser("_resume-if-pending", help="Internal logon task resume entrypoint.")
    p_auto.add_argument("--project-root", type=Path, default=root)
    p_auto.add_argument("--jobs-dir", type=Path)

    return parser


def _print_status_human(status: dict[str, Any]) -> None:
    if not status.get("has_queue"):
        print("No job queue found.")
    else:
        worker = status.get("worker") or {}
        alive_text = "alive" if worker.get("alive") else "not running"
        interrupted = " (interrupted)" if worker.get("interrupted") else ""
        print(
            f"Queue: {status.get('queue_id')} | Worker: {worker.get('status')}{interrupted} "
            f"| PID: {worker.get('pid')} ({alive_text})"
        )
        counts = status.get("counts") or {}
        print(
            "Items: "
            + ", ".join(f"{k}={counts.get(k, 0)}" for k in ("pending", "running", "completed", "stopped", "failed"))
        )
        for idx, item in enumerate(status.get("items") or []):
            err = f" | error={item.get('error')}" if item.get("error") else ""
            run_id = item.get("run_id") or "-"
            print(
                f"  [{idx}] exp={item.get('experiment_number')} ({item.get('experiment_key')}) "
                f"status={item.get('status')} run_id={run_id} retries={item.get('retries', 0)}{err}"
            )

    progress = status.get("progress")
    if isinstance(progress, dict):
        parts = []
        if progress.get("epoch") is not None:
            tot = progress.get("total_epochs")
            parts.append(f"epoch={progress['epoch']}/{tot if tot is not None else '?'}")
        if progress.get("batch_idx") is not None:
            tot_b = progress.get("total_batches")
            parts.append(f"step={progress['batch_idx']}/{tot_b if tot_b is not None else '?'}")
        if progress.get("train_loss") is not None:
            parts.append(f"train_loss={progress['train_loss']:.4f}")
        if progress.get("val_loss") is not None:
            parts.append(f"val_loss={progress['val_loss']:.4f}")
        if progress.get("val_f1") is not None:
            parts.append(f"val_f1={progress['val_f1']:.4f}")
        if status.get("eta_formatted"):
            parts.append(f"eta={status['eta_formatted']}")
        if parts:
            print("Progress: " + " | ".join(parts))

    gpu = status.get("gpu")
    if isinstance(gpu, dict):
        print(
            f"GPU: {gpu.get('name')} | util={gpu.get('utilization_gpu')}% | "
            f"vram={gpu.get('memory_used_mb')}/{gpu.get('memory_total_mb')} MB"
        )


def _handle_start(args: argparse.Namespace) -> int:
    from roadcls.config import CONFIG
    from roadcls.jobs_runner import start_jobs

    raw_overrides: dict[str, Any] = {
        "data_dir": args.data_dir,
        "runs_dir": args.runs_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "lr_scheduler": getattr(args, "lr_scheduler", None),
        "warmup_epochs": getattr(args, "warmup_epochs", None),
        "min_lr": getattr(args, "min_lr", None),
        "grad_clip_norm": getattr(args, "grad_clip_norm", None),
        "grad_accum_steps": getattr(args, "grad_accum_steps", None),
        "bbox_crop_prob": getattr(args, "bbox_crop_prob", None),
        "bboxes_path": getattr(args, "bboxes_path", None),

        "seed": args.seed,
        "num_workers": args.num_workers,
        "amp": args.amp,
        "checkpoint_interval_sec": args.checkpoint_interval_sec,
        "image_size": args.image_size,
    }
    if args.no_pretrained:
        raw_overrides["pretrained"] = False

    overrides = {k: v for k, v in raw_overrides.items() if v is not None}

    valid_cfg_fields = {f.name for f in fields(CONFIG)}
    cfg_updates: dict[str, Any] = {}
    for key in ("data_dir", "runs_dir", "jobs_dir", "logs_dir"):
        val = getattr(args, key, None)
        if val is not None and key in valid_cfg_fields:
            cfg_updates[key] = val
    cfg = CONFIG.updated(**cfg_updates) if cfg_updates else CONFIG

    result = start_jobs(
        args.experiments,
        project_root=PROJECT_ROOT,
        cfg=cfg,
        smoke=args.smoke,
        max_oom_retries=args.max_oom_retries,
        oom_wait_sec=args.oom_wait_sec,
        detach=not args.foreground,
        jobs_script=Path(__file__).resolve(),
        jobs_dir=args.jobs_dir,
        logs_dir=args.logs_dir,
        overrides=overrides,
    )
    worker = result.get("worker") or {}
    if args.foreground:
        print(f"Queue {result.get('queue_id')} finished with worker status={worker.get('status')}.")
        if worker.get("status") == "failed":
            return 1
    else:
        print(
            f"Started queue {result.get('queue_id')} in background "
            f"(PID={worker.get('pid')}, log={worker.get('log_path')})."
        )
    return 0


def _handle_status(args: argparse.Namespace) -> int:
    from roadcls.jobs_runner import get_status

    watch_sec = getattr(args, "watch", None)
    if watch_sec is not None and watch_sec <= 0:
        raise ValueError(f"--watch interval must be > 0, got {watch_sec!r}")

    if watch_sec is None:
        status = get_status(jobs_dir=args.jobs_dir, runs_dir=args.runs_dir)
        if args.as_json:
            print(json.dumps(status, indent=2, ensure_ascii=False, default=str))
        else:
            _print_status_human(status)
        return 0

    try:
        while True:
            status = get_status(jobs_dir=args.jobs_dir, runs_dir=args.runs_dir)
            if args.as_json:
                print(json.dumps(status, ensure_ascii=False, default=str), flush=True)
            else:
                if sys.stdout is not None and getattr(sys.stdout, "isatty", lambda: False)():
                    os.system("cls" if os.name == "nt" else "clear")
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{now_str}] RoadCls Job Status (refresh={watch_sec:g}s, Ctrl+C to exit)")
                print("-" * 72)
                _print_status_human(status)
                sys.stdout.flush()
            time.sleep(watch_sec)
    except KeyboardInterrupt:
        print("\nStopped watching status.", flush=True)
        return 0


def _resolve_log_path(log_file: Path | None, jobs_dir: Path, logs_dir: Path) -> Path:
    if log_file is not None:
        target = Path(log_file)
        if not target.is_file():
            raise FileNotFoundError(f"Log file not found: {target}")
        return target

    queue_path = Path(jobs_dir) / "queue.json"
    if queue_path.is_file():
        try:
            qdata = json.loads(queue_path.read_text(encoding="utf-8"))
            raw_log = (qdata.get("worker") or {}).get("log_path") if isinstance(qdata, dict) else None
            if raw_log:
                cand = Path(raw_log)
                if cand.is_file():
                    return cand
        except (OSError, json.JSONDecodeError):
            pass

    ldir = Path(logs_dir)
    if ldir.is_dir():
        for pattern in ("jobs_q*.log", "jobs_*.log", "*.log"):
            matches = [p for p in ldir.glob(pattern) if p.is_file()]
            if matches:
                matches.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
                return matches[0]

    raise FileNotFoundError(f"No worker log files found under {ldir} (or active queue in {jobs_dir}).")


def _handle_logs(args: argparse.Namespace) -> int:
    if args.lines < 0:
        raise ValueError(f"--lines must be >= 0, got {args.lines!r}")
    if args.interval <= 0:
        raise ValueError(f"--interval must be > 0, got {args.interval!r}")

    log_path = _resolve_log_path(args.log_file, args.jobs_dir, args.logs_dir)
    print(f"==> {log_path}" + (" (following; Ctrl+C to exit)" if args.follow else ""), flush=True)

    with log_path.open("r", encoding="utf-8", errors="replace", newline=None) as fh:
        if args.lines == 0:
            content = fh.read()
            if content:
                sys.stdout.write(content)
                if not content.endswith("\n"):
                    sys.stdout.write("\n")
                sys.stdout.flush()
        else:
            tail: deque[str] = deque(maxlen=args.lines)
            for line in fh:
                tail.append(line)
            if tail:
                sys.stdout.writelines(tail)
                if not tail[-1].endswith("\n"):
                    sys.stdout.write("\n")
                sys.stdout.flush()

        if not args.follow:
            return 0

        try:
            while True:
                pos = fh.tell()
                chunk = fh.read()
                if chunk:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                else:
                    try:
                        size = log_path.stat().st_size
                        if size < pos:
                            fh.seek(0)
                    except OSError:
                        pass
                    time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped following log.", flush=True)
            return 0


def _handle_stop(args: argparse.Namespace) -> int:
    from roadcls.jobs_runner import stop_jobs

    res = stop_jobs(jobs_dir=args.jobs_dir, timeout_sec=args.timeout)
    if res.get("timed_out"):
        print(
            f"Stop flag written, but worker PID {res.get('pid')} is still running after "
            f"{args.timeout}s.",
            file=sys.stderr,
        )
        return 1
    print(f"Worker stopped cleanly (pid={res.get('pid')}).")
    return 0


def _handle_resume(args: argparse.Namespace) -> int:
    from roadcls.jobs_runner import resume_pending_jobs

    res = resume_pending_jobs(
        project_root=args.project_root,
        jobs_dir=args.jobs_dir,
        detach=not args.foreground,
        jobs_script=Path(__file__).resolve(),
        max_oom_retries=args.max_oom_retries,
        oom_wait_sec=args.oom_wait_sec,
    )
    if not res.get("resumed"):
        print("No pending, stopped, or interrupted jobs to resume.")
        return 0
    if args.foreground:
        status = (res.get("queue") or {}).get("worker", {}).get("status")
        print(f"Resumed queue finished with worker status={status}.")
        return 1 if status == "failed" else 0
    print(f"Resumed queue in background (PID={res.get('pid')}).")
    return 0


def _handle_install(args: argparse.Namespace) -> int:
    from roadcls.jobs_runner import _resolve_venv_python
    from roadcls.win_ops import install_logon_task

    root = Path(args.project_root).resolve()
    python_exe = _resolve_venv_python(root)
    if not python_exe.is_file():
        raise FileNotFoundError(
            f"Virtual environment Python not found: {python_exe}. Run `python build.py` first."
        )
    res = install_logon_task(root, python_exe, Path(__file__).resolve(), backend=args.backend)
    backend_info = res.get("backend", "schtasks")
    fallback_note = f", fallback from {res['fallback_from']}" if res.get("fallback_from") else ""
    print(f"Installed Windows logon auto-resume task: {res['task_name']} (backend={backend_info}{fallback_note})")
    return 0


def _handle_uninstall(args: argparse.Namespace) -> int:
    from roadcls.win_ops import uninstall_logon_task

    root = Path(args.project_root).resolve()
    res = uninstall_logon_task(root)
    if res.get("existed"):
        backends = ", ".join(res.get("removed_backends") or [])
        suffix = f" ({backends})" if backends else ""
        print(f"Uninstalled Windows logon auto-resume task: {res['task_name']}{suffix}")
    else:
        print(f"Task {res['task_name']} was not installed.")
    return 0


def _handle_worker(args: argparse.Namespace) -> int:
    root = Path(args.project_root).resolve()
    _ensure_stdio(root / "logs" / "worker_stdio.log")
    prev_cwd = Path.cwd()
    os.chdir(root)
    try:
        from roadcls.jobs_runner import run_worker_loop

        queue = run_worker_loop(
            project_root=root,
            jobs_dir=args.jobs_dir,
            max_oom_retries=args.max_oom_retries,
            oom_wait_sec=args.oom_wait_sec,
        )
        worker_status = (queue.get("worker") or {}).get("status")
        return 1 if worker_status == "failed" else 0
    finally:
        os.chdir(prev_cwd)


def _handle_resume_if_pending(args: argparse.Namespace) -> int:
    root = Path(args.project_root).resolve()
    _ensure_stdio(root / "logs" / "auto_resume.log")
    prev_cwd = Path.cwd()
    os.chdir(root)
    try:
        from roadcls.jobs_runner import resume_pending_jobs

        res = resume_pending_jobs(
            project_root=root,
            jobs_dir=args.jobs_dir,
            detach=True,
            jobs_script=Path(__file__).resolve(),
        )
        if not res.get("resumed"):
            return 0
        print(f"Auto-resumed pending queue (PID={res.get('pid')}).")
        return 0
    finally:
        os.chdir(prev_cwd)


def _resolve_root_from_argv(raw_argv: Sequence[str], default_root: Path) -> Path:
    for idx, token in enumerate(raw_argv):
        if token == "--project-root" and idx + 1 < len(raw_argv):
            return Path(raw_argv[idx + 1]).resolve()
        if token.startswith("--project-root="):
            return Path(token.split("=", 1)[1]).resolve()
    return default_root


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    subcmd = raw_argv[0] if raw_argv else ""
    log_root = _resolve_root_from_argv(raw_argv, PROJECT_ROOT)
    stdio_log = {
        "_worker": log_root / "logs" / "worker_stdio.log",
        "_resume-if-pending": log_root / "logs" / "auto_resume.log",
    }.get(subcmd, log_root / "logs" / "jobs_cli.log")
    _ensure_stdio(stdio_log)
    parser = _build_parser(PROJECT_ROOT)
    args = parser.parse_args(raw_argv)

    handlers = {
        "start": _handle_start,
        "status": _handle_status,
        "logs": _handle_logs,
        "stop": _handle_stop,
        "resume": _handle_resume,
        "install": _handle_install,
        "uninstall": _handle_uninstall,
        "_worker": _handle_worker,
        "_resume-if-pending": _handle_resume_if_pending,
    }
    try:
        return handlers[args.command](args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

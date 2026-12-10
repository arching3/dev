"""Sequential background job queue, locking, OOM retry, and status tracking."""

from __future__ import annotations

from dataclasses import asdict, fields, is_dataclass
from datetime import datetime, timezone
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

from roadcls.config import CONFIG, ROOT, Config, atomic_write_json, atomic_write_text
from roadcls.data import compute_dataset_id, load_manifest, validate_manifest
from roadcls.env import venv_python_path
from roadcls.experiments import EXPERIMENTS, make_smoke_experiment, select
from roadcls.win_ops import (
    SleepInhibitor,
    apply_low_priority,
    is_pid_alive,
    query_gpu_stats,
    spawn_detached_worker,
)

QUEUE_SCHEMA_VERSION = 1
_PATH_FIELDS = {"data_dir", "runs_dir", "jobs_dir", "logs_dir", "ckpt_dir", "history_dir", "bboxes_path"}
_INT_FIELDS = {
    "epochs",
    "batch_size",
    "seed",
    "num_workers",
    "max_workers",
    "image_size",
    "checkpoint_interval_sec",
    "grad_accum_steps",
}
_FLOAT_FIELDS = {"lr", "threshold", "warmup_epochs", "min_lr", "grad_clip_norm", "bbox_crop_prob"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _read_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(asdict(value))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _format_duration(seconds: float | int | None) -> str | None:
    if seconds is None:
        return None
    try:
        total = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        return None
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class RunnerLock:
    """Exclusive PID-validated file lock at `<jobs_dir>/runner.lock`."""

    def __init__(self, jobs_dir: Path) -> None:
        self.jobs_dir = Path(jobs_dir)
        self.lock_path = self.jobs_dir / "runner.lock"
        self._acquired = False

    def acquire(self) -> "RunnerLock":
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"pid": os.getpid(), "started_at": _utc_now_iso()}, indent=2)

        for _ in range(5):
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            except FileExistsError:
                data = _read_json_file(self.lock_path)
                if data is None:
                    # Wait briefly in case lock creator has not flushed PID payload yet.
                    time.sleep(0.05)
                    data = _read_json_file(self.lock_path)

                recorded_pid = data.get("pid") if isinstance(data, Mapping) else None
                if isinstance(recorded_pid, int) and is_pid_alive(recorded_pid):
                    if recorded_pid == os.getpid() and self._acquired:
                        return self
                    raise RuntimeError(f"Another job runner is already active (PID {recorded_pid}).")

                # Stale lock left behind by a dead process; reclaim cleanly.
                try:
                    self.lock_path.unlink(missing_ok=True)
                except OSError:
                    time.sleep(0.05)
                continue

            try:
                os.write(fd, payload.encode("utf-8"))
            finally:
                os.close(fd)
            self._acquired = True
            return self

        raise RuntimeError(f"Could not acquire runner lock: {self.lock_path}")

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            data = _read_json_file(self.lock_path)
            if data is None or data.get("pid") == os.getpid():
                self.lock_path.unlink(missing_ok=True)
        except OSError:
            pass
        finally:
            self._acquired = False

    def __enter__(self) -> "RunnerLock":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.release()
        return False


def _active_lock_pid(jobs_dir: Path) -> int | None:
    lock_path = Path(jobs_dir) / "runner.lock"
    if not lock_path.is_file():
        return None
    data = _read_json_file(lock_path)
    pid = data.get("pid") if isinstance(data, Mapping) else None
    if isinstance(pid, int) and is_pid_alive(pid):
        return pid
    return None


def _ensure_no_active_runner(jobs_dir: Path) -> None:
    lock_pid = _active_lock_pid(jobs_dir)
    if lock_pid is not None:
        raise RuntimeError(f"Another job runner is already active (PID {lock_pid}).")

    queue_data = _read_json_file(Path(jobs_dir) / "queue.json")
    if isinstance(queue_data, Mapping):
        worker = queue_data.get("worker")
        if isinstance(worker, Mapping):
            worker_pid = worker.get("pid")
            if isinstance(worker_pid, int) and is_pid_alive(worker_pid):
                raise RuntimeError(f"Another job runner is already active (PID {worker_pid}).")


def _update_queue_file(
    jobs_dir: Path,
    mutator: Callable[[dict[str, Any]], dict[str, Any] | None],
) -> dict[str, Any]:
    """Read-modify-write queue.json under a short file mutex to prevent parent/child races."""
    jobs_dir = Path(jobs_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    queue_path = jobs_dir / "queue.json"
    mutex_path = jobs_dir / "queue.lock"
    deadline = time.monotonic() + 5.0
    acquired_fd: int | None = None

    while True:
        try:
            acquired_fd = os.open(str(mutex_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            break
        except FileExistsError:
            try:
                if time.time() - mutex_path.stat().st_mtime > 5.0:
                    mutex_path.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                break
            time.sleep(0.02)

    try:
        current = _read_json_file(queue_path)
        if not isinstance(current, dict):
            current = {}
        updated = mutator(current)
        if updated is None:
            updated = current
        updated["updated_at"] = _utc_now_iso()
        atomic_write_json(queue_path, updated)
        return updated
    finally:
        if acquired_fd is not None:
            os.close(acquired_fd)
            try:
                mutex_path.unlink(missing_ok=True)
            except OSError:
                pass


def _resolve_venv_python(project_root: Path) -> Path:
    sig = inspect.signature(venv_python_path)
    params = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if params:
        return Path(venv_python_path(project_root))
    return Path(venv_python_path())


def _to_smoke_experiment(exp: Any) -> Any:
    raw_tb = (exp.model_spec or {}).get("train_blocks", 1) if hasattr(exp, "model_spec") else 1
    tb = min(2, int(raw_tb)) if isinstance(raw_tb, int) and not isinstance(raw_tb, bool) else raw_tb
    smoke_key = f"{exp.key}_smoke" if getattr(exp, "key", None) else "vit_tiny_smoke"
    return make_smoke_experiment(
        number=exp.number,
        key=smoke_key,
        train_blocks=tb,
    )


def _resolve_experiments(experiments: Sequence[int | str], *, smoke: bool = False) -> list[Any]:
    if not experiments:
        raise ValueError("At least one experiment number or key must be provided.")

    key_to_number = {exp.key: num for num, exp in EXPERIMENTS.items()}
    numbers: list[int] = []
    for entry in experiments:
        if isinstance(entry, str) and entry.strip().lower() == "all":
            numbers.extend(sorted(EXPERIMENTS))
            continue
        if isinstance(entry, int) and not isinstance(entry, bool):
            numbers.append(entry)
            continue
        if isinstance(entry, str):
            text = entry.strip()
            if text in key_to_number:
                numbers.append(key_to_number[text])
                continue
            try:
                numbers.append(int(text))
                continue
            except ValueError as exc:
                available = ", ".join(str(k) for k in sorted(EXPERIMENTS))
                raise KeyError(f"Unknown experiment '{entry}' (available: {available})") from exc
        raise TypeError(f"Unsupported experiment identifier: {entry!r}")

    try:
        selected = select(numbers)
    except KeyError as exc:
        available = ", ".join(str(k) for k in sorted(EXPERIMENTS))
        raise KeyError(f"Unknown experiment: {exc.args[0]} (available: {available})") from exc
    if smoke:
        return [_to_smoke_experiment(exp) for exp in selected]
    return selected


def _call_with_data_args(
    fn: Callable[..., Any],
    *,
    data_dir: Path,
    manifest_path: Path,
    records: Any = None,
    meta_path: Path | None = None,
) -> Any:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if not params:
        return fn()

    kwargs: dict[str, Any] = {}
    positional: list[Any] = []
    for idx, param in enumerate(params):
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        name = param.name.lower()
        if "data_dir" in name or name in ("root", "data_root"):
            val = data_dir
        elif "meta_path" in name:
            val = meta_path
        elif "manifest" in name and records is not None and name in ("manifest", "manifest_df", "manifest_rows"):
            val = records
        elif "manifest" in name or "path" in name or "csv" in name:
            val = manifest_path
        elif name in ("records", "rows", "entries", "df", "items", "samples") and records is not None:
            val = records
        elif idx == 0:
            val = records if records is not None and "manifest" not in fn.__name__ else manifest_path
        else:
            continue

        if param.kind == inspect.Parameter.KEYWORD_ONLY:
            kwargs[param.name] = val
        elif idx == len(positional):
            positional.append(val)
        else:
            kwargs[param.name] = val

    return fn(*positional, **kwargs)


def _validate_and_identify_dataset(data_dir: Path) -> str:
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    candidate_meta = data_dir / "dataset_meta.json"
    meta_path = candidate_meta if candidate_meta.is_file() else None

    try:
        records = _call_with_data_args(load_manifest, data_dir=data_dir, manifest_path=manifest_path)
    except (IsADirectoryError, FileNotFoundError):
        records = load_manifest(manifest_path)

    report = _call_with_data_args(
        validate_manifest,
        data_dir=data_dir,
        manifest_path=manifest_path,
        records=records,
        meta_path=meta_path,
    )
    if isinstance(report, Mapping):
        errors = report.get("errors")
        valid_flag = report.get("valid", report.get("ok"))
        report_dataset_id = report.get("dataset_id")
    else:
        errors = getattr(report, "errors", None)
        valid_attr = getattr(report, "valid", None)
        ok_attr = getattr(report, "ok", None)
        valid_flag = valid_attr if valid_attr is not None else ok_attr
        report_dataset_id = getattr(report, "dataset_id", None)

    if valid_flag is False or errors:
        raise ValueError(f"Manifest validation failed: {errors or report}")

    if report_dataset_id:
        return str(report_dataset_id)

    dataset_id = _call_with_data_args(
        compute_dataset_id,
        data_dir=data_dir,
        manifest_path=manifest_path,
        records=records,
    )
    if not dataset_id:
        raise ValueError("compute_dataset_id returned an empty dataset_id.")
    return str(dataset_id)


def _apply_config_updates(base_cfg: Config, updates: Mapping[str, Any]) -> Config:
    if not updates:
        return base_cfg
    valid_fields = {f.name: f for f in fields(base_cfg)}
    filtered: dict[str, Any] = {}
    for key, value in updates.items():
        if value is None or key not in valid_fields:
            continue
        if key in _PATH_FIELDS and not isinstance(value, Path):
            filtered[key] = Path(value)
        elif key in _INT_FIELDS and not isinstance(value, bool):
            filtered[key] = int(value)
        elif key in _FLOAT_FIELDS and not isinstance(value, bool):
            filtered[key] = float(value)
        else:
            filtered[key] = value
    if not filtered:
        return base_cfg
    return base_cfg.updated(**filtered)


def _diff_from_default_config(cfg: Config) -> dict[str, Any]:
    diffs: dict[str, Any] = {}
    default_fields = {f.name for f in fields(CONFIG)}
    for f in fields(cfg):
        if f.name not in default_fields:
            continue
        cur_val = getattr(cfg, f.name)
        def_val = getattr(CONFIG, f.name)
        if cur_val != def_val:
            diffs[f.name] = _to_jsonable(cur_val)
    return diffs


def _compute_config_hash(exp: Any, exp_cfg: Config) -> str:
    # Prefer shared hash helpers if Workers 1 or 4 expose one.
    import roadcls.config as cfg_mod

    for candidate in (
        getattr(exp_cfg, "config_hash", None),
        getattr(cfg_mod, "compute_config_hash", None),
    ):
        if callable(candidate):
            try:
                sig = inspect.signature(candidate)
                if len(sig.parameters) == 0:
                    return str(candidate())
                if len(sig.parameters) == 1:
                    return str(candidate(exp_cfg))
                return str(candidate(exp, exp_cfg))
            except Exception:
                pass

    try:
        import roadcls.trainer as trainer_mod

        trainer_hash_fn = getattr(trainer_mod, "compute_config_hash", None)
        if callable(trainer_hash_fn):
            sig = inspect.signature(trainer_hash_fn)
            if len(sig.parameters) == 1:
                return str(trainer_hash_fn(exp_cfg))
            return str(trainer_hash_fn(exp, exp_cfg))
    except Exception:
        pass

    payload = {
        "experiment_number": getattr(exp, "number", None),
        "experiment_key": getattr(exp, "key", None),
        "config": _to_jsonable(asdict(exp_cfg) if is_dataclass(exp_cfg) else vars(exp_cfg)),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def is_run_completed_for_item(
    item: Mapping[str, Any],
    runs_dir: Path,
    expected_config_hash: str,
    expected_dataset_id: str,
) -> tuple[bool, str | None]:
    """Return (True, run_id) only if a run matches experiment_key, config_hash, and dataset_id."""
    runs_path = Path(runs_dir)
    if not runs_path.is_dir() or not expected_config_hash or not expected_dataset_id:
        return False, None

    expected_key = item.get("experiment_key")
    if not expected_key:
        return False, None

    def _matches(run_dir: Path) -> bool:
        if not run_dir.is_dir():
            return False
        metrics_path = run_dir / "metrics.json"
        config_path = run_dir / "config.json"
        if not (metrics_path.is_file() and config_path.is_file()):
            return False

        metrics_data = _read_json_file(metrics_path)
        config_data = _read_json_file(config_path)
        if not isinstance(metrics_data, Mapping) or not isinstance(config_data, Mapping):
            return False

        if metrics_data.get("experiment_key") != expected_key:
            return False
        if metrics_data.get("config_hash") != expected_config_hash:
            return False
        if metrics_data.get("dataset_id") != expected_dataset_id:
            return False

        status_val = metrics_data.get("status")
        if status_val not in (None, "completed", "done", "ok"):
            return False

        if "experiment_key" in config_data and config_data["experiment_key"] != expected_key:
            return False
        if "config_hash" in config_data and config_data["config_hash"] != expected_config_hash:
            return False
        if "dataset_id" in config_data and config_data["dataset_id"] != expected_dataset_id:
            return False

        return True

    assigned_run_id = item.get("run_id")
    if assigned_run_id:
        candidate = runs_path / str(assigned_run_id)
        if _matches(candidate):
            return True, str(assigned_run_id)
        return False, None

    candidates = [p for p in runs_path.iterdir() if p.is_dir()]
    candidates.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    for run_dir in candidates:
        if _matches(run_dir):
            return True, run_dir.name
    return False, None


def is_oom_error(exc: BaseException) -> bool:
    """Detect CUDA / PyTorch out-of-memory exceptions across the cause chain."""
    try:
        import torch

        cuda_oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    except Exception:
        cuda_oom_cls = None

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if cuda_oom_cls is not None and isinstance(cur, cuda_oom_cls):
            return True
        if type(cur).__name__ == "OutOfMemoryError":
            return True
        msg = str(cur).lower()
        if any(
            needle in msg
            for needle in (
                "out of memory",
                "cudaerrormemoryallocation",
                "cudnn_status_alloc_failed",
            )
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _free_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _invoke_make_run_id(exp: Any, exp_cfg: Config) -> str:
    from roadcls.trainer import make_run_id

    sig = inspect.signature(make_run_id)
    params = list(sig.parameters.values())
    if not params:
        return str(make_run_id())
    first = params[0]
    arg1: Any = exp
    if "key" in first.name.lower() or first.annotation is str:
        arg1 = exp.key
    if len(params) >= 2 and params[1].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        try:
            return str(make_run_id(arg1, exp_cfg))
        except TypeError:
            return str(make_run_id(arg1))
    return str(make_run_id(arg1))


def _invoke_train_fn(
    train_fn: Callable[..., Any],
    exp: Any,
    exp_cfg: Config,
    *,
    run_id: str,
    resume: bool,
    stop_requested: Callable[[], bool],
    progress_callback: Callable[..., None],
    extra_overrides: Mapping[str, Any] | None = None,
) -> Any:
    sig = inspect.signature(train_fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    candidate_kwargs: dict[str, Any] = {
        "run_id": run_id,
        "resume": resume,
        "stop_requested": stop_requested,
        "progress_callback": progress_callback,
    }
    if extra_overrides:
        for k, v in extra_overrides.items():
            if k not in candidate_kwargs and k in params:
                candidate_kwargs[k] = v

    call_kwargs = {
        k: v for k, v in candidate_kwargs.items() if has_var_kw or k in params
    }

    positional_names = [
        p.name
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional_names) >= 2:
        return train_fn(exp, exp_cfg, **call_kwargs)
    if has_var_kw or ("experiment" in params and "cfg" in params):
        call_kwargs["experiment"] = exp
        call_kwargs["cfg"] = exp_cfg
        return train_fn(**call_kwargs)
    if "experiment" in params and "config" in params:
        call_kwargs["experiment"] = exp
        call_kwargs["config"] = exp_cfg
        return train_fn(**call_kwargs)
    return train_fn(exp, exp_cfg, **call_kwargs)


def _get_default_train_fn() -> Callable[..., Any]:
    from roadcls.trainer import train_experiment

    return train_experiment


def _reconstruct_experiment_and_config(
    item: Mapping[str, Any],
    queue: Mapping[str, Any],
) -> tuple[Any, Config, dict[str, Any]]:
    number = int(item["experiment_number"])
    exp = select([number])[0]
    if item.get("smoke"):
        exp = _to_smoke_experiment(exp)

    base_cfg = CONFIG
    exp_cfg = exp.config(base_cfg)

    raw_overrides = dict(item.get("overrides") or {})
    for path_key in ("data_dir", "runs_dir", "jobs_dir", "logs_dir"):
        if path_key not in raw_overrides and queue.get(path_key):
            raw_overrides[path_key] = queue[path_key]

    exp_cfg = _apply_config_updates(exp_cfg, raw_overrides)
    valid_fields = {f.name for f in fields(exp_cfg)}
    extra_overrides = {k: v for k, v in raw_overrides.items() if k not in valid_fields}
    return exp, exp_cfg, extra_overrides


def start_jobs(
    experiments: Sequence[int | str],
    *,
    project_root: Path = ROOT,
    cfg: Config = CONFIG,
    smoke: bool = False,
    max_oom_retries: int = 2,
    oom_wait_sec: float = 15.0,
    detach: bool = True,
    python_exe: Path | None = None,
    jobs_script: Path | None = None,
    jobs_dir: Path | None = None,
    logs_dir: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate prerequisites, write jobs/queue.json, and launch the background worker."""
    root_path = Path(project_root)
    resolved_jobs_dir = Path(jobs_dir) if jobs_dir is not None else Path(
        getattr(cfg, "jobs_dir", root_path / "jobs")
    )
    resolved_logs_dir = Path(logs_dir) if logs_dir is not None else Path(
        getattr(cfg, "logs_dir", root_path / "logs")
    )
    resolved_runs_dir = Path(getattr(cfg, "runs_dir", root_path / "runs"))
    resolved_data_dir = Path(getattr(cfg, "data_dir", root_path / "data"))

    # 1. Fail fast if a runner is already active.
    _ensure_no_active_runner(resolved_jobs_dir)

    # 2. Validate Python runtime (.venv unless explicitly provided).
    exe_path = Path(python_exe) if python_exe is not None else _resolve_venv_python(root_path)
    if not exe_path.is_file():
        raise FileNotFoundError(
            f"Virtual environment Python not found: {exe_path}. Run `python build.py` first."
        )

    # 3. Validate experiments and dataset manifest.
    selected_experiments = _resolve_experiments(experiments, smoke=smoke)
    dataset_id = _validate_and_identify_dataset(resolved_data_dir)

    cfg_diff = _diff_from_default_config(cfg)
    explicit_overrides = _to_jsonable(dict(overrides)) if overrides else {}
    merged_item_overrides = {**cfg_diff, **explicit_overrides}
    merged_item_overrides["data_dir"] = str(resolved_data_dir)
    merged_item_overrides["runs_dir"] = str(resolved_runs_dir)

    now = _utc_now_iso()
    queue_id = f"q_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    worker_log_path = resolved_logs_dir / f"jobs_{queue_id}.log"

    items: list[dict[str, Any]] = []
    for exp in selected_experiments:
        exp_cfg = _apply_config_updates(exp.config(CONFIG), merged_item_overrides)
        config_hash = _compute_config_hash(exp, exp_cfg)
        items.append(
            {
                "experiment_number": int(exp.number),
                "experiment_key": str(exp.key),
                "title": str(exp.title),
                "smoke": bool(smoke),
                "overrides": dict(merged_item_overrides),
                "status": "pending",
                "run_id": None,
                "config_hash": config_hash,
                "dataset_id": dataset_id,
                "retries": 0,
                "error": None,
                "updated_at": now,
            }
        )

    queue_data: dict[str, Any] = {
        "schema_version": QUEUE_SCHEMA_VERSION,
        "queue_id": queue_id,
        "updated_at": now,
        "project_root": str(root_path),
        "data_dir": str(resolved_data_dir),
        "runs_dir": str(resolved_runs_dir),
        "logs_dir": str(resolved_logs_dir),
        "max_oom_retries": int(max_oom_retries),
        "oom_wait_sec": float(oom_wait_sec),
        "items": items,
        "worker": {
            "pid": None,
            "status": "idle",
            "current_index": None,
            "started_at": None,
            "heartbeat_at": None,
            "log_path": str(worker_log_path),
        },
    }

    resolved_jobs_dir.mkdir(parents=True, exist_ok=True)
    resolved_logs_dir.mkdir(parents=True, exist_ok=True)
    (resolved_jobs_dir / "stop.flag").unlink(missing_ok=True)
    (resolved_jobs_dir / "progress.json").unlink(missing_ok=True)
    atomic_write_json(resolved_jobs_dir / "queue.json", queue_data)

    if not detach:
        return run_worker_loop(
            project_root=root_path,
            jobs_dir=resolved_jobs_dir,
            max_oom_retries=max_oom_retries,
            oom_wait_sec=oom_wait_sec,
        )

    script_path = Path(jobs_script) if jobs_script is not None else (root_path / "jobs.py")
    if not script_path.is_file():
        raise FileNotFoundError(f"jobs.py script not found: {script_path}")

    worker_args = [
        str(script_path),
        "_worker",
        "--jobs-dir",
        str(resolved_jobs_dir),
        "--project-root",
        str(root_path),
        "--max-oom-retries",
        str(int(max_oom_retries)),
        "--oom-wait-sec",
        str(float(oom_wait_sec)),
    ]
    pid = spawn_detached_worker(
        exe_path,
        worker_args,
        root_path,
        worker_log_path,
        prefer_pythonw=True,
    )

    # Wait briefly for the worker to claim the lock and update queue.json; if mocked or
    # still starting, record the PID safely without clobbering active worker state.
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        snapshot = _read_json_file(resolved_jobs_dir / "queue.json")
        if isinstance(snapshot, Mapping) and snapshot.get("worker", {}).get("pid"):
            return dict(snapshot)
        time.sleep(0.05)

    def _attach_pid(q: dict[str, Any]) -> dict[str, Any]:
        worker = q.setdefault("worker", {})
        if worker.get("pid") is None:
            worker["pid"] = pid
            if worker.get("status") == "idle":
                worker["status"] = "running"
            worker["started_at"] = worker.get("started_at") or _utc_now_iso()
            worker["heartbeat_at"] = _utc_now_iso()
        return q

    return _update_queue_file(resolved_jobs_dir, _attach_pid)


def run_worker_loop(
    *,
    project_root: Path = ROOT,
    jobs_dir: Path | None = None,
    max_oom_retries: int = 2,
    oom_wait_sec: float = 15.0,
    train_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Acquire RunnerLock and execute pending/stopped/interrupted queue items sequentially."""
    root_path = Path(project_root)
    resolved_jobs_dir = Path(jobs_dir) if jobs_dir is not None else (root_path / "jobs")
    queue_path = resolved_jobs_dir / "queue.json"
    stop_flag_path = resolved_jobs_dir / "stop.flag"
    progress_path = resolved_jobs_dir / "progress.json"

    with RunnerLock(resolved_jobs_dir):
        apply_low_priority()
        with SleepInhibitor():
            queue = _read_json_file(queue_path)
            if not isinstance(queue, dict) or not isinstance(queue.get("items"), list):
                raise FileNotFoundError(f"Valid queue.json not found at {queue_path}")

            def _save_queue(q: dict[str, Any]) -> dict[str, Any]:
                return _update_queue_file(resolved_jobs_dir, lambda _: q)

            worker = queue.setdefault("worker", {})
            worker["pid"] = os.getpid()
            worker["status"] = "running"
            worker["started_at"] = worker.get("started_at") or _utc_now_iso()
            worker["heartbeat_at"] = _utc_now_iso()
            queue = _save_queue(queue)

            runs_dir = Path(queue.get("runs_dir") or getattr(CONFIG, "runs_dir", root_path / "runs"))
            data_dir = Path(queue.get("data_dir") or getattr(CONFIG, "data_dir", root_path / "data"))
            active_train_fn = train_fn or _get_default_train_fn()
            halted_cleanly = False

            try:
                for idx, item in enumerate(queue["items"]):
                    if item.get("status") in ("completed", "failed"):
                        continue

                    if stop_flag_path.exists():
                        worker = queue.setdefault("worker", {})
                        worker["status"] = "stopped"
                        worker["current_index"] = idx
                        worker["pid"] = None
                        worker["heartbeat_at"] = _utc_now_iso()
                        queue = _save_queue(queue)
                        halted_cleanly = True
                        return queue

                    exp, exp_cfg, extra_overrides = _reconstruct_experiment_and_config(item, queue)
                    expected_dataset_id = item.get("dataset_id") or _validate_and_identify_dataset(data_dir)
                    expected_config_hash = item.get("config_hash") or _compute_config_hash(exp, exp_cfg)

                    completed, matched_run_id = is_run_completed_for_item(
                        item,
                        runs_dir,
                        expected_config_hash,
                        expected_dataset_id,
                    )
                    if completed:
                        item["status"] = "completed"
                        item["run_id"] = matched_run_id
                        item["error"] = None
                        item["updated_at"] = _utc_now_iso()
                        worker["current_index"] = idx
                        worker["heartbeat_at"] = _utc_now_iso()
                        queue = _save_queue(queue)
                        continue

                    was_resumable = item.get("status") in ("stopped", "running") and bool(item.get("run_id"))
                    if not item.get("run_id"):
                        item["run_id"] = _invoke_make_run_id(exp, exp_cfg)
                    resume_flag = bool(was_resumable or int(item.get("retries", 0)) > 0)

                    item["status"] = "running"
                    item["error"] = None
                    item["updated_at"] = _utc_now_iso()
                    worker["current_index"] = idx
                    worker["heartbeat_at"] = _utc_now_iso()
                    queue = _save_queue(queue)

                    last_heartbeat_write = time.monotonic()

                    def _make_progress_cb(item_ref: dict[str, Any], index: int) -> Callable[..., None]:
                        def _on_progress(payload: Any = None, **kwargs: Any) -> None:
                            nonlocal last_heartbeat_write, queue
                            data: dict[str, Any] = {}
                            if isinstance(payload, Mapping):
                                data.update(payload)
                            elif payload is not None and is_dataclass(payload):
                                data.update(asdict(payload))
                            elif payload is not None and hasattr(payload, "__dict__"):
                                data.update(vars(payload))
                            data.update(kwargs)

                            now_iso = _utc_now_iso()
                            progress_record = {
                                "experiment_number": item_ref.get("experiment_number"),
                                "experiment_key": item_ref.get("experiment_key"),
                                "run_id": item_ref.get("run_id"),
                                "epoch": data.get("epoch"),
                                "total_epochs": data.get("total_epochs"),
                                "batch_idx": data.get("batch_idx"),
                                "total_batches": data.get("total_batches"),
                                "train_loss": data.get("train_loss"),
                                "val_loss": data.get("val_loss"),
                                "val_f1": data.get("val_f1"),
                                "eta_seconds": data.get("eta_seconds"),
                                "updated_at": now_iso,
                            }
                            atomic_write_json(progress_path, progress_record)

                            now_mono = time.monotonic()
                            if (
                                data.get("val_loss") is not None
                                or now_mono - last_heartbeat_write >= 1.0
                            ):
                                queue["worker"]["current_index"] = index
                                queue["worker"]["heartbeat_at"] = now_iso
                                queue = _save_queue(queue)
                                last_heartbeat_write = now_mono

                        return _on_progress

                    progress_cb = _make_progress_cb(item, idx)

                    while True:
                        if stop_flag_path.exists():
                            item["status"] = "stopped"
                            item["updated_at"] = _utc_now_iso()
                            worker["status"] = "stopped"
                            worker["current_index"] = idx
                            worker["pid"] = None
                            worker["heartbeat_at"] = _utc_now_iso()
                            queue = _save_queue(queue)
                            halted_cleanly = True
                            return queue

                        try:
                            result = _invoke_train_fn(
                                active_train_fn,
                                exp,
                                exp_cfg,
                                run_id=str(item["run_id"]),
                                resume=resume_flag,
                                stop_requested=lambda: stop_flag_path.exists(),
                                progress_callback=progress_cb,
                                extra_overrides=extra_overrides,
                            )
                        except Exception as exc:
                            retries = int(item.get("retries", 0))
                            if is_oom_error(exc) and retries < max_oom_retries:
                                _free_cuda_cache()
                                item["retries"] = retries + 1
                                item["error"] = f"CUDA OOM (retry {retries + 1}/{max_oom_retries}): {exc}"
                                item["updated_at"] = _utc_now_iso()
                                worker["heartbeat_at"] = _utc_now_iso()
                                queue = _save_queue(queue)

                                wait_deadline = time.monotonic() + max(0.0, float(oom_wait_sec))
                                while time.monotonic() < wait_deadline:
                                    if stop_flag_path.exists():
                                        item["status"] = "stopped"
                                        item["updated_at"] = _utc_now_iso()
                                        worker["status"] = "stopped"
                                        worker["current_index"] = idx
                                        worker["pid"] = None
                                        worker["heartbeat_at"] = _utc_now_iso()
                                        queue = _save_queue(queue)
                                        halted_cleanly = True
                                        return queue
                                    time.sleep(min(0.5, max(0.0, wait_deadline - time.monotonic())))

                                resume_flag = True
                                continue

                            err_prefix = (
                                f"CUDA OOM retries exhausted ({retries}/{max_oom_retries}): "
                                if is_oom_error(exc)
                                else ""
                            )
                            item["status"] = "failed"
                            item["error"] = f"{err_prefix}{type(exc).__name__}: {exc}"
                            item["updated_at"] = _utc_now_iso()
                            worker["status"] = "failed"
                            worker["current_index"] = idx
                            worker["pid"] = None
                            worker["heartbeat_at"] = _utc_now_iso()
                            queue = _save_queue(queue)
                            halted_cleanly = True
                            return queue

                        res_status = (
                            result.get("status")
                            if isinstance(result, Mapping)
                            else getattr(result, "status", "completed")
                        )
                        res_run_id = (
                            result.get("run_id")
                            if isinstance(result, Mapping)
                            else getattr(result, "run_id", None)
                        )
                        if res_run_id:
                            item["run_id"] = str(res_run_id)

                        if res_status == "stopped":
                            item["status"] = "stopped"
                            item["updated_at"] = _utc_now_iso()
                            worker["status"] = "stopped"
                            worker["current_index"] = idx
                            worker["pid"] = None
                            worker["heartbeat_at"] = _utc_now_iso()
                            queue = _save_queue(queue)
                            halted_cleanly = True
                            return queue

                        if res_status == "failed":
                            err_msg = (
                                result.get("error")
                                if isinstance(result, Mapping)
                                else getattr(result, "error", None)
                            ) or "Training returned status='failed'"
                            item["status"] = "failed"
                            item["error"] = str(err_msg)
                            item["updated_at"] = _utc_now_iso()
                            worker["status"] = "failed"
                            worker["current_index"] = idx
                            worker["pid"] = None
                            worker["heartbeat_at"] = _utc_now_iso()
                            queue = _save_queue(queue)
                            halted_cleanly = True
                            return queue

                        # Completed: sync actual config_hash/dataset_id from metrics.json if present.
                        metrics_file = runs_dir / str(item["run_id"]) / "metrics.json"
                        metrics_data = _read_json_file(metrics_file)
                        if isinstance(metrics_data, Mapping):
                            if metrics_data.get("config_hash"):
                                item["config_hash"] = metrics_data["config_hash"]
                            if metrics_data.get("dataset_id"):
                                item["dataset_id"] = metrics_data["dataset_id"]

                        item["status"] = "completed"
                        item["error"] = None
                        item["updated_at"] = _utc_now_iso()
                        worker["heartbeat_at"] = _utc_now_iso()
                        queue = _save_queue(queue)
                        break

                worker = queue.setdefault("worker", {})
                has_failed = any(it.get("status") == "failed" for it in queue["items"])
                worker["status"] = "failed" if has_failed else "idle"
                worker["pid"] = None
                worker["current_index"] = None
                worker["heartbeat_at"] = _utc_now_iso()
                queue = _save_queue(queue)
                halted_cleanly = True
                return queue
            finally:
                if not halted_cleanly:
                    def _mark_aborted(q: dict[str, Any]) -> dict[str, Any]:
                        w = q.setdefault("worker", {})
                        if w.get("status") == "running":
                            w["status"] = "stopped"
                        w["pid"] = None
                        w["heartbeat_at"] = _utc_now_iso()
                        return q

                    try:
                        _update_queue_file(resolved_jobs_dir, _mark_aborted)
                    except Exception:
                        pass


def stop_jobs(
    *,
    jobs_dir: Path = ROOT / "jobs",
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Signal the active worker via jobs/stop.flag and wait for clean checkpoint exit."""
    resolved_jobs_dir = Path(jobs_dir)
    resolved_jobs_dir.mkdir(parents=True, exist_ok=True)
    stop_flag_path = resolved_jobs_dir / "stop.flag"
    atomic_write_text(
        stop_flag_path,
        json.dumps({"requested_at": _utc_now_iso()}, indent=2),
    )

    queue = _read_json_file(resolved_jobs_dir / "queue.json")
    worker_pid: int | None = None
    if isinstance(queue, Mapping):
        raw_pid = queue.get("worker", {}).get("pid")
        if isinstance(raw_pid, int):
            worker_pid = raw_pid
    if worker_pid is None or not is_pid_alive(worker_pid):
        worker_pid = _active_lock_pid(resolved_jobs_dir)

    if worker_pid is None or not is_pid_alive(worker_pid):
        if isinstance(queue, dict) and queue.get("worker", {}).get("status") == "running":
            def _clear_stale_running(q: dict[str, Any]) -> dict[str, Any]:
                w = q.setdefault("worker", {})
                if w.get("status") == "running":
                    w["status"] = "stopped"
                    w["pid"] = None
                return q

            queue = _update_queue_file(resolved_jobs_dir, _clear_stale_running)
        return {
            "stopped": True,
            "clean": True,
            "timed_out": False,
            "pid": None,
            "queue": queue,
        }

    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    while is_pid_alive(worker_pid) and time.monotonic() < deadline:
        time.sleep(0.2)

    still_alive = is_pid_alive(worker_pid)
    latest_queue = _read_json_file(resolved_jobs_dir / "queue.json")
    return {
        "stopped": not still_alive,
        "clean": not still_alive,
        "timed_out": still_alive,
        "pid": worker_pid,
        "queue": latest_queue,
    }


def _latest_metrics_for_status(
    queue: Mapping[str, Any] | None,
    progress: Mapping[str, Any] | None,
    runs_dir: Path,
) -> dict[str, Any] | None:
    metrics: dict[str, Any] = {}
    if isinstance(progress, Mapping):
        for key in ("epoch", "total_epochs", "batch_idx", "total_batches", "train_loss", "val_loss", "val_f1"):
            if progress.get(key) is not None:
                metrics[key] = progress[key]

    if isinstance(queue, Mapping):
        items = queue.get("items") or []
        idx = queue.get("worker", {}).get("current_index")
        target_item = items[idx] if isinstance(idx, int) and 0 <= idx < len(items) else None
        if target_item is None:
            for item in reversed(items):
                if item.get("run_id"):
                    target_item = item
                    break
        if isinstance(target_item, Mapping) and target_item.get("run_id"):
            run_metrics = _read_json_file(Path(runs_dir) / str(target_item["run_id"]) / "metrics.json")
            if isinstance(run_metrics, Mapping):
                metrics["test_metrics"] = run_metrics

    return metrics or None


def get_status(
    *,
    jobs_dir: Path = ROOT / "jobs",
    runs_dir: Path = ROOT / "runs",
) -> dict[str, Any]:
    """Return structured job queue, worker liveness, progress, recent metrics, ETA, and GPU stats."""
    resolved_jobs_dir = Path(jobs_dir)
    queue = _read_json_file(resolved_jobs_dir / "queue.json")
    progress = _read_json_file(resolved_jobs_dir / "progress.json")
    resolved_runs_dir = Path(
        queue.get("runs_dir") if isinstance(queue, Mapping) and queue.get("runs_dir") else runs_dir
    )

    worker_info: dict[str, Any] = {}
    items: list[dict[str, Any]] = []
    if isinstance(queue, Mapping):
        worker_info = dict(queue.get("worker") or {})
        items = list(queue.get("items") or [])

    pid = worker_info.get("pid")
    if not isinstance(pid, int):
        pid = _active_lock_pid(resolved_jobs_dir)
        if pid is not None:
            worker_info["pid"] = pid
    worker_alive = is_pid_alive(pid)
    worker_info["alive"] = worker_alive
    if worker_info.get("status") == "running" and not worker_alive:
        worker_info["interrupted"] = True

    active_item = None
    cur_idx = worker_info.get("current_index")
    if isinstance(cur_idx, int) and 0 <= cur_idx < len(items):
        active_item = items[cur_idx]

    counts = {
        status_name: sum(1 for item in items if item.get("status") == status_name)
        for status_name in ("pending", "running", "completed", "stopped", "failed")
    }

    eta_seconds = progress.get("eta_seconds") if isinstance(progress, Mapping) else None
    return {
        "has_queue": isinstance(queue, Mapping),
        "queue_id": queue.get("queue_id") if isinstance(queue, Mapping) else None,
        "updated_at": queue.get("updated_at") if isinstance(queue, Mapping) else None,
        "worker": worker_info,
        "active_item": active_item,
        "items": items,
        "counts": counts,
        "progress": progress if isinstance(progress, Mapping) else None,
        "recent_metrics": _latest_metrics_for_status(queue, progress, resolved_runs_dir),
        "eta_seconds": eta_seconds,
        "eta_formatted": _format_duration(eta_seconds),
        "gpu": query_gpu_stats(),
        "stop_requested": (resolved_jobs_dir / "stop.flag").is_file(),
        "queue": queue if isinstance(queue, Mapping) else None,
    }


def resume_pending_jobs(
    *,
    project_root: Path = ROOT,
    jobs_dir: Path | None = None,
    detach: bool = True,
    python_exe: Path | None = None,
    jobs_script: Path | None = None,
    max_oom_retries: int | None = None,
    oom_wait_sec: float | None = None,
) -> dict[str, Any]:
    """Resume any pending, stopped, or interrupted queue items if no runner is active."""
    root_path = Path(project_root)
    resolved_jobs_dir = Path(jobs_dir) if jobs_dir is not None else (root_path / "jobs")
    queue_path = resolved_jobs_dir / "queue.json"

    if not queue_path.is_file():
        return {"resumed": False, "reason": "no_pending_jobs", "queue_exists": False}

    _ensure_no_active_runner(resolved_jobs_dir)

    queue = _read_json_file(queue_path)
    if not isinstance(queue, Mapping) or not isinstance(queue.get("items"), list):
        return {"resumed": False, "reason": "no_pending_jobs", "queue_exists": False}

    resumable = [
        item for item in queue["items"]
        if item.get("status") in ("pending", "running", "stopped")
    ]
    if not resumable:
        return {"resumed": False, "reason": "no_pending_jobs", "queue_exists": True}

    retries_val = (
        int(max_oom_retries)
        if max_oom_retries is not None
        else int(queue.get("max_oom_retries", 2))
    )
    wait_val = (
        float(oom_wait_sec)
        if oom_wait_sec is not None
        else float(queue.get("oom_wait_sec", 15.0))
    )

    (resolved_jobs_dir / "stop.flag").unlink(missing_ok=True)

    if not detach:
        result_queue = run_worker_loop(
            project_root=root_path,
            jobs_dir=resolved_jobs_dir,
            max_oom_retries=retries_val,
            oom_wait_sec=wait_val,
        )
        return {"resumed": True, "pid": None, "queue": result_queue}

    exe_path = Path(python_exe) if python_exe is not None else _resolve_venv_python(root_path)
    if not exe_path.is_file():
        raise FileNotFoundError(
            f"Virtual environment Python not found: {exe_path}. Run `python build.py` first."
        )

    script_path = Path(jobs_script) if jobs_script is not None else (root_path / "jobs.py")
    if not script_path.is_file():
        raise FileNotFoundError(f"jobs.py script not found: {script_path}")

    log_path_raw = queue.get("worker", {}).get("log_path")
    logs_dir = Path(queue.get("logs_dir") or (root_path / "logs"))
    worker_log_path = Path(log_path_raw) if log_path_raw else (logs_dir / f"jobs_{queue.get('queue_id', 'resume')}.log")

    worker_args = [
        str(script_path),
        "_worker",
        "--jobs-dir",
        str(resolved_jobs_dir),
        "--project-root",
        str(root_path),
        "--max-oom-retries",
        str(retries_val),
        "--oom-wait-sec",
        str(wait_val),
    ]
    pid = spawn_detached_worker(
        exe_path,
        worker_args,
        root_path,
        worker_log_path,
        prefer_pythonw=True,
    )

    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        snapshot = _read_json_file(queue_path)
        if isinstance(snapshot, Mapping) and snapshot.get("worker", {}).get("pid"):
            return {"resumed": True, "pid": snapshot["worker"]["pid"], "queue": dict(snapshot)}
        time.sleep(0.05)

    def _attach_pid(q: dict[str, Any]) -> dict[str, Any]:
        w = q.setdefault("worker", {})
        if w.get("pid") is None:
            w["pid"] = pid
            if w.get("status") in ("idle", "stopped"):
                w["status"] = "running"
            w["heartbeat_at"] = _utc_now_iso()
        return q

    updated_queue = _update_queue_file(resolved_jobs_dir, _attach_pid)
    return {"resumed": True, "pid": pid, "queue": updated_queue}

"""Windows and POSIX OS utilities for background training jobs.

Covers process priority lowering, active-training sleep inhibition, reliable
PID liveness checks, detached windowless worker spawning, Task Scheduler
auto-resume registration, and GPU telemetry queries.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Sequence

from roadcls.config import ROOT

# Win32 constants
PROCESS_TERMINATE = 0x0001
PROCESS_SET_INFORMATION = 0x0200
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
STILL_ACTIVE = 259

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

_KERNEL32_CONFIGURED = False


def is_windows() -> bool:
    """Return True when running on Windows."""
    return sys.platform == "win32"


def _get_kernel32() -> Any:
    """Return ctypes.windll.kernel32 with safe 64-bit Win32 signatures."""
    global _KERNEL32_CONFIGURED
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        raise RuntimeError("ctypes.windll is unavailable on this platform.")
    kernel32 = windll.kernel32
    if not _KERNEL32_CONFIGURED:
        # Configure only real ctypes _FuncPtr objects so test mocks stay intact.
        specs: dict[str, tuple[list[Any], Any]] = {
            "GetCurrentProcess": ([], wintypes.HANDLE),
            "OpenProcess": ([wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
            "GetExitCodeProcess": ([wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
            "SetPriorityClass": ([wintypes.HANDLE, wintypes.DWORD], wintypes.BOOL),
            "TerminateProcess": ([wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
            "SetThreadExecutionState": ([wintypes.DWORD], wintypes.DWORD),
        }
        for name, (argtypes, restype) in specs.items():
            fn = getattr(kernel32, name, None)
            if fn is not None and hasattr(fn, "argtypes") and type(fn).__name__ == "_FuncPtr":
                fn.argtypes = argtypes
                fn.restype = restype
        _KERNEL32_CONFIGURED = True
    return kernel32


def apply_low_priority(pid: int | None = None) -> bool:
    """Lower process scheduling priority (BELOW_NORMAL on Windows, nice +10 on POSIX)."""
    try:
        if is_windows():
            kernel32 = _get_kernel32()
            target_pid = os.getpid() if pid is None else int(pid)
            if target_pid == os.getpid():
                handle = kernel32.GetCurrentProcess()
                if not handle:
                    return False
                return bool(kernel32.SetPriorityClass(handle, wintypes.DWORD(BELOW_NORMAL_PRIORITY_CLASS)))

            handle = kernel32.OpenProcess(
                wintypes.DWORD(PROCESS_SET_INFORMATION),
                wintypes.BOOL(False),
                wintypes.DWORD(target_pid),
            )
            if not handle:
                return False
            try:
                return bool(kernel32.SetPriorityClass(handle, wintypes.DWORD(BELOW_NORMAL_PRIORITY_CLASS)))
            finally:
                kernel32.CloseHandle(handle)

        # POSIX fallback
        if pid is None or int(pid) == os.getpid():
            os.nice(10)
            return True
        if hasattr(os, "setpriority") and hasattr(os, "PRIO_PROCESS"):
            os.setpriority(os.PRIO_PROCESS, int(pid), 10)
            return True
        return False
    except Exception:
        return False


class SleepInhibitor:
    """Context manager that inhibits system sleep only while active."""

    def __init__(self) -> None:
        self.active: bool = False

    def __enter__(self) -> "SleepInhibitor":
        if is_windows():
            try:
                kernel32 = _get_kernel32()
                prev = kernel32.SetThreadExecutionState(
                    wintypes.DWORD(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
                )
                self.active = bool(prev)
            except Exception:
                self.active = False
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if is_windows():
            try:
                kernel32 = _get_kernel32()
                kernel32.SetThreadExecutionState(wintypes.DWORD(ES_CONTINUOUS))
            except Exception:
                pass
        self.active = False
        return False


def is_pid_alive(pid: int | None) -> bool:
    """Check whether a process ID is currently running."""
    if pid is None or isinstance(pid, bool):
        return False
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False

    if is_windows():
        try:
            kernel32 = _get_kernel32()
            handle = kernel32.OpenProcess(
                wintypes.DWORD(PROCESS_QUERY_LIMITED_INFORMATION),
                wintypes.BOOL(False),
                wintypes.DWORD(pid_int),
            )
            if not handle:
                return False
            try:
                exit_code = wintypes.DWORD(0)
                ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                return bool(ok and exit_code.value == STILL_ACTIVE)
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False

    try:
        os.kill(pid_int, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def terminate_pid(pid: int) -> bool:
    """Best-effort termination helper for cleanup/testing."""
    if pid is None or isinstance(pid, bool) or int(pid) <= 0:
        return False
    pid_int = int(pid)
    if is_windows():
        try:
            kernel32 = _get_kernel32()
            handle = kernel32.OpenProcess(
                wintypes.DWORD(PROCESS_TERMINATE),
                wintypes.BOOL(False),
                wintypes.DWORD(pid_int),
            )
            if not handle:
                return False
            try:
                return bool(kernel32.TerminateProcess(handle, wintypes.UINT(1)))
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False

    try:
        os.kill(pid_int, signal.SIGTERM)
        return True
    except OSError:
        return False


def resolve_windowless_python(python_exe: Path, *, prefer_pythonw: bool = True) -> Path:
    """Prefer pythonw.exe beside python_exe on Windows when available."""
    exe = Path(python_exe)
    if prefer_pythonw and is_windows():
        candidate = exe.with_name("pythonw.exe")
        if candidate.is_file():
            return candidate
    return exe


def spawn_detached_worker(
    python_exe: Path,
    args: Sequence[str],
    cwd: Path,
    log_path: Path,
    *,
    prefer_pythonw: bool = True,
) -> int:
    """Spawn a detached, windowless background worker process and return its PID."""
    exe = resolve_windowless_python(Path(python_exe), prefer_pythonw=prefer_pythonw)
    cwd_path = Path(cwd)
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(exe), *(str(arg) for arg in args)]
    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd_path),
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
    }
    if is_windows():
        popen_kwargs["creationflags"] = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    log_fh = open(log_file, "a", encoding="utf-8")
    try:
        popen_kwargs["stdout"] = log_fh
        popen_kwargs["stderr"] = log_fh
        proc = subprocess.Popen(cmd, **popen_kwargs)
    finally:
        log_fh.close()

    time.sleep(0.2)
    exit_code = proc.poll()
    if exit_code is not None and exit_code != 0:
        raise RuntimeError(
            f"Detached worker exited immediately with code {exit_code}. "
            f"See log: {log_file}"
        )
    return int(proc.pid)


def task_name_for_project(project_root: Path = ROOT) -> str:
    """Return a deterministic project-scoped Windows Scheduled Task name."""
    resolved = str(Path(project_root).resolve())
    if is_windows():
        resolved = os.path.normcase(resolved)
    sha1_prefix = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]
    return f"RoadClsAutoResume_{sha1_prefix}"


def _quote_windows_arg(value: str) -> str:
    """Quote a single argument safely for Windows schtasks /TR command lines."""
    if not value:
        return '""'
    if any(ch in value for ch in (" ", "\t", '"', "&", "(", ")", "^")):
        return subprocess.list2cmdline([value])
    if ("\\" in value or "/" in value or ":" in value) and not value.endswith("\\"):
        return f'"{value}"'
    return value


RUN_REG_SUBKEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_ACCESS_DENIED_MARKERS = (
    "access is denied",
    "access denied",
    "permission denied",
    "액세스가 거부",
    "액세스 거부",
    "권한",
    "privilege",
    "0x80070005",
)


def build_logon_commandline(
    python_exe: Path,
    jobs_script: Path,
    project_root: Path,
) -> str:
    """Build windowless command line for auto-resuming pending jobs on user logon."""
    exe = resolve_windowless_python(Path(python_exe), prefer_pythonw=True)
    parts = [
        str(exe),
        str(Path(jobs_script)),
        "_resume-if-pending",
        "--project-root",
        str(Path(project_root)),
    ]
    return " ".join(_quote_windows_arg(part) for part in parts)


def build_schtasks_create_command(
    task_name: str,
    python_exe: Path,
    jobs_script: Path,
    project_root: Path,
) -> list[str]:
    """Build the schtasks /Create command for windowless ONLOGON auto-resume."""
    cmdline = build_logon_commandline(python_exe, jobs_script, project_root)
    return [
        "schtasks",
        "/Create",
        "/TN",
        task_name,
        "/SC",
        "ONLOGON",
        "/TR",
        cmdline,
        "/RL",
        "LIMITED",
        "/F",
    ]


def _require_windows_for_schtasks() -> None:
    if not is_windows():
        raise RuntimeError("Windows logon auto-resume tasks are only supported on Windows.")


def _is_access_denied(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _ACCESS_DENIED_MARKERS)


def _read_registry_run_value(task_name: str) -> str | None:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_REG_SUBKEY, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, task_name)
            return str(val) if val is not None else None
    except FileNotFoundError:
        return None


def _write_registry_run_value(task_name: str, command_line: str) -> None:
    import winreg

    with winreg.CreateKeyEx(
        winreg.HKEY_CURRENT_USER, RUN_REG_SUBKEY, 0, winreg.KEY_SET_VALUE
    ) as key:
        winreg.SetValueEx(key, task_name, 0, winreg.REG_SZ, str(command_line))


def _delete_registry_run_value(task_name: str) -> bool:
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, RUN_REG_SUBKEY, 0, winreg.KEY_SET_VALUE
        ) as key:
            winreg.DeleteValue(key, task_name)
            return True
    except FileNotFoundError:
        return False


def _query_schtasks_only(task_name: str) -> tuple[bool, int, str]:
    cmd = ["schtasks", "/Query", "/TN", task_name, "/XML"]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
    exists = proc.returncode == 0
    out = (proc.stdout if exists else proc.stderr or proc.stdout).strip()
    return exists, int(proc.returncode), out


def query_logon_task(project_root: Path = ROOT) -> dict[str, Any]:
    """Query whether the project's logon auto-resume entry exists (Task Scheduler or HKCU Run)."""
    _require_windows_for_schtasks()
    task_name = task_name_for_project(project_root)
    st_exists, st_rc, st_out = _query_schtasks_only(task_name)
    reg_value = _read_registry_run_value(task_name)
    reg_exists = reg_value is not None

    if st_exists and reg_exists:
        backend: str | None = "both"
    elif st_exists:
        backend = "schtasks"
    elif reg_exists:
        backend = "registry_run"
    else:
        backend = None

    exists = st_exists or reg_exists
    output = st_out if st_exists else (reg_value if reg_value is not None else st_out)
    return {
        "exists": exists,
        "backend": backend,
        "schtasks_exists": st_exists,
        "registry_exists": reg_exists,
        "task_name": task_name,
        "returncode": 0 if exists else st_rc,
        "output": output,
    }


def install_logon_task(
    project_root: Path,
    python_exe: Path,
    jobs_script: Path,
    *,
    backend: str = "auto",
) -> dict[str, Any]:
    """Register auto-resume on Windows logon (schtasks, falling back to HKCU Run on access denied)."""
    _require_windows_for_schtasks()
    if backend not in ("auto", "schtasks", "registry"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'schtasks', or 'registry'.")

    exe_path = Path(python_exe)
    script_path = Path(jobs_script)
    root_path = Path(project_root)
    if not exe_path.is_file():
        raise FileNotFoundError(f"Python executable not found: {exe_path}")
    if not script_path.is_file():
        raise FileNotFoundError(f"jobs.py script not found: {script_path}")

    task_name = task_name_for_project(root_path)
    cmdline = build_logon_commandline(exe_path, script_path, root_path)

    if backend == "registry":
        _write_registry_run_value(task_name, cmdline)
        return {
            "installed": True,
            "backend": "registry_run",
            "task_name": task_name,
            "command": cmdline,
            "output": f"HKCU\\{RUN_REG_SUBKEY}\\{task_name} = {cmdline}",
        }

    cmd = build_schtasks_create_command(task_name, exe_path, script_path, root_path)
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
    if proc.returncode == 0:
        return {
            "installed": True,
            "backend": "schtasks",
            "task_name": task_name,
            "command": cmd,
            "output": proc.stdout.strip(),
        }

    detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
    if backend == "auto" and _is_access_denied(detail):
        _write_registry_run_value(task_name, cmdline)
        return {
            "installed": True,
            "backend": "registry_run",
            "fallback_from": "schtasks",
            "task_name": task_name,
            "command": cmdline,
            "output": f"HKCU\\{RUN_REG_SUBKEY}\\{task_name} = {cmdline}",
        }
    raise RuntimeError(f"Failed to install scheduled task '{task_name}': {detail}")


def uninstall_logon_task(project_root: Path = ROOT) -> dict[str, Any]:
    """Remove the project's Windows logon auto-resume entry from schtasks and HKCU Run."""
    _require_windows_for_schtasks()
    task_name = task_name_for_project(project_root)
    st_exists, _, _ = _query_schtasks_only(task_name)
    removed_backends: list[str] = []
    outputs: list[str] = []

    if st_exists:
        cmd = ["schtasks", "/Delete", "/TN", task_name, "/F"]
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"Failed to uninstall scheduled task '{task_name}': {detail}")
        removed_backends.append("schtasks")
        if proc.stdout.strip():
            outputs.append(proc.stdout.strip())

    if _delete_registry_run_value(task_name):
        removed_backends.append("registry_run")
        outputs.append(f"Removed HKCU\\{RUN_REG_SUBKEY}\\{task_name}")

    existed = bool(removed_backends)
    return {
        "uninstalled": True,
        "existed": existed,
        "removed_backends": removed_backends,
        "task_name": task_name,
        "output": "; ".join(outputs) if existed else "Task was not installed.",
    }


def _parse_optional_float(raw: str) -> float | None:
    text = raw.strip()
    if not text or text.startswith("["):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def query_gpu_stats() -> dict[str, Any] | None:
    """Query GPU name, utilization, and VRAM usage via nvidia-smi, or None if unavailable."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=5, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        gpus.append(
            {
                "name": parts[0],
                "utilization_gpu": _parse_optional_float(parts[1]),
                "memory_used_mb": _parse_optional_float(parts[2]),
                "memory_total_mb": _parse_optional_float(parts[3]),
            }
        )
    if not gpus:
        return None
    primary = dict(gpus[0])
    if len(gpus) > 1:
        primary["gpus"] = gpus
    return primary

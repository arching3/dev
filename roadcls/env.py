"""Standard-library-only environment discovery, PyTorch wheel matching, and verification.

This module MUST stay strictly limited to Python standard library imports so `build.py`
can execute from a bare host Python interpreter before `.venv` exists.
"""

from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Sequence
from urllib.error import URLError
from urllib.parse import unquote
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
TORCH_INDEX = "https://download.pytorch.org/whl"
DEFAULT_REQUIRED_IMPORTS = (
    "torch",
    "torchvision",
    "transformers",
    "PIL",
    "sklearn",
    "pandas",
    "numpy",
    "tqdm",
    "pytest",
)
NOTEBOOK_REQUIRED_IMPORTS = ("torchinfo", "jupyterlab", "ipykernel")
VIT_PREFETCH_MODEL = "google/vit-base-patch16-224"

CUDA_VERSION_RE = re.compile(r"CUDA\s+Version\s*:\s*(\d+)\.(\d+)", re.IGNORECASE)
BACKEND_RE = re.compile(r"^cu\d{2,}$")
WHEEL_RE = re.compile(
    r"(?P<name>torch|torchvision)-(?P<version>\d+(?:\.\d+)*)(?:\+(?P<local>[\w.]+))?"
    r"-(?P<python>cp\d+)-(?P<abi>cp\d+t?)-(?P<platform>[\w.]+)\.whl"
)

PROBE = (
    "import importlib.util as u, json, os, struct, sys, sysconfig; "
    "print(json.dumps({"
    "'version': list(sys.version_info[:2]), "
    "'version_str': '.'.join(map(str, sys.version_info[:3])), "
    "'abi': 'cp%d%d' % sys.version_info[:2] + ('t' if sysconfig.get_config_var('Py_GIL_DISABLED') else ''), "
    "'bits': struct.calcsize('P') * 8, "
    "'impl': sys.implementation.name, "
    "'venv': bool(u.find_spec('venv') and u.find_spec('ensurepip')), "
    "'in_venv': sys.prefix != sys.base_prefix, "
    "'base_executable': getattr(sys, '_base_executable', sys.executable), "
    "'executable': os.path.abspath(sys.executable)"
    "}))"
)

INSPECT_TORCH_SCRIPT = (
    "import importlib.util as u, json; "
    "assert u.find_spec('torch') is not None; "
    "import torch; "
    "tv = None\n"
    "try:\n"
    "    import torchvision\n"
    "    tv = torchvision.__version__\n"
    "except Exception:\n"
    "    tv = None\n"
    "cuda_avail = bool(torch.cuda.is_available()); "
    "count = int(torch.cuda.device_count()) if cuda_avail else 0; "
    "names = [torch.cuda.get_device_name(i) for i in range(count)] if cuda_avail else []; "
    "cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None; "
    "bf16 = bool(torch.cuda.is_bf16_supported()) if (cuda_avail and hasattr(torch.cuda, 'is_bf16_supported')) else False; "
    "ver = str(torch.__version__); "
    "local_tag = ver.split('+', 1)[1] if '+' in ver else None; "
    "print(json.dumps({"
    "'torch_version': ver, "
    "'torchvision_version': tv, "
    "'cuda_version': torch.version.cuda, "
    "'cudnn_version': cudnn, "
    "'cuda_available': cuda_avail, "
    "'device_count': count, "
    "'device_names': names, "
    "'device_name': names[0] if names else None, "
    "'bf16_supported': bf16, "
    "'local_tag': local_tag"
    "}))"
)


def venv_python_path(project_root: Path = ROOT, *, windowless: bool = False) -> Path:
    """Return the expected `.venv` Python executable path for the current OS."""
    root = Path(project_root)
    if sys.platform == "win32":
        return root / ".venv" / ("Scripts/pythonw.exe" if windowless else "Scripts/python.exe")
    return root / ".venv" / "bin/python"


def validate_backend(backend: str) -> str:
    """Validate and return `--torch-backend` option."""
    if backend in ("auto", "cpu") or BACKEND_RE.fullmatch(backend):
        return backend
    raise ValueError("--torch-backend must be 'auto', 'cpu', or a CUDA tag such as 'cu128'")


def _parse_cuda_tag(tag: str) -> tuple[int, int]:
    digits = tag[2:]
    return int(digits[:-1]), int(digits[-1])


def _parse_cuda_version(version_text: str | None) -> tuple[int, int] | None:
    if not version_text:
        return None
    parts = re.findall(r"\d+", version_text)
    if len(parts) >= 2:
        return int(parts[0]), int(parts[1])
    return None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _norm_path_key(path: str | Path) -> str:
    resolved = str(Path(path).resolve())
    return os.path.normcase(resolved) if sys.platform == "win32" else resolved


def _is_inside_dir(target: Path, parent: Path) -> bool:
    try:
        Path(target).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


# ------------------------------------------------------------ CUDA / driver detection
def nvidia_smi_paths() -> list[str]:
    """Locate `nvidia-smi` on PATH or OS-specific default locations."""
    candidates: list[str | Path | None] = [shutil.which("nvidia-smi")]
    if sys.platform == "win32":
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        candidates += [
            Path(system_root) / "System32" / "nvidia-smi.exe",
            Path(program_files) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        ]
    else:
        candidates += [
            "/usr/bin/nvidia-smi",
            "/usr/lib/wsl/lib/nvidia-smi",
            "/usr/local/nvidia/bin/nvidia-smi",
        ]
    paths: list[str] = []
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            resolved = str(Path(candidate).resolve())
            if resolved not in paths:
                paths.append(resolved)
    return paths


def cuda_from_nvidia_smi(notes: list[str]) -> tuple[int, int] | None:
    """Detect maximum supported CUDA version via `nvidia-smi`."""
    paths = nvidia_smi_paths()
    if not paths:
        notes.append("nvidia-smi not found on PATH or default locations")
    for executable in paths:
        for extra in ([], ["-q"]):
            command = [executable, *extra]
            try:
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                notes.append(f"{subprocess.list2cmdline(command)}: {exc}")
                continue
            match = CUDA_VERSION_RE.search(result.stdout + result.stderr)
            if match:
                if result.returncode != 0:
                    print(
                        f"nvidia-smi exited with {result.returncode}, "
                        "but reported a CUDA version; using it.",
                        flush=True,
                    )
                return int(match.group(1)), int(match.group(2))
            output = (result.stdout + result.stderr).strip().splitlines()
            notes.append(
                f"{subprocess.list2cmdline(command)} (exit {result.returncode}): "
                f"{output[0] if output else 'no output'}"
            )
    return None


def cuda_from_driver_library(notes: list[str]) -> tuple[int, int] | None:
    """Fallback CUDA detection via `cuDriverGetVersion` in the driver library."""
    if sys.platform == "win32":
        names = ["nvcuda.dll"]
        loader = getattr(ctypes, "WinDLL", ctypes.CDLL)
    else:
        names = ["libcuda.so.1", "libcuda.so", "/usr/lib/wsl/lib/libcuda.so.1"]
        loader = ctypes.CDLL
    for name in names:
        try:
            library = loader(name)
        except OSError:
            continue
        version = ctypes.c_int()
        status = library.cuDriverGetVersion(ctypes.byref(version))
        if status == 0 and version.value > 0:
            return version.value // 1000, (version.value % 1000) // 10
        notes.append(f"{name}: cuDriverGetVersion returned {status}")
    notes.append(f"CUDA driver library not loadable ({', '.join(names)})")
    return None


def detect_cuda_limit(*, verbose: bool = True) -> tuple[int, int] | None:
    """Return the max CUDA `(major, minor)` supported by the NVIDIA driver, or `None`."""
    notes: list[str] = []
    limit = cuda_from_nvidia_smi(notes) or cuda_from_driver_library(notes)
    if limit is None and verbose:
        print("CUDA detection details:", *(f"  - {note}" for note in notes), sep="\n", flush=True)
    return limit


def cuda_tags_for_driver() -> list[str] | None:
    """Return compatible PyTorch CUDA wheel tags (newest first), or `None` if no driver."""
    limit = detect_cuda_limit()
    if limit is None:
        return None
    print(f"Driver supports CUDA up to {limit[0]}.{limit[1]}", flush=True)
    with urlopen(f"{TORCH_INDEX}/", timeout=30) as response:
        listing = response.read().decode("utf-8", errors="replace")
    tags = set(re.findall(r'href=[\"\'](?:[^\"\']*/)?(cu\d{2,})/?[\"\']', listing))
    tags_sorted = [
        tag
        for tag in sorted(tags, key=_parse_cuda_tag, reverse=True)
        if _parse_cuda_tag(tag) <= limit
    ]
    if not tags_sorted:
        raise RuntimeError(
            "No official PyTorch CUDA index matches the installed NVIDIA driver "
            f"(limit {limit[0]}.{limit[1]}). Update the GPU driver or pass --torch-backend cpu."
        )
    return tags_sorted


def torch_candidates(backend: str) -> list[tuple[str, str, str | None]]:
    """Return prioritized `(tag, index_url, wheel_local_tag)` candidates."""
    validate_backend(backend)
    if backend == "cpu":
        if sys.platform == "darwin":
            return [("cpu", "https://pypi.org/simple", None)]
        return [("cpu", f"{TORCH_INDEX}/cpu", "cpu")]
    if backend != "auto":
        return [(backend, f"{TORCH_INDEX}/{backend}", backend)]
    tags = cuda_tags_for_driver() if sys.platform != "darwin" else None
    if tags is None:
        print(
            "NVIDIA CUDA driver not detected; selecting CPU/default platform wheels. "
            "If a GPU is installed, install/verify the NVIDIA driver or pass --torch-backend cuXXX.",
            flush=True,
        )
        return torch_candidates("cpu")
    return [(tag, f"{TORCH_INDEX}/{tag}", tag) for tag in tags]


# ------------------------------------------------------------ platform / wheels
def version_key(text: str) -> tuple[int, ...]:
    """Convert version/ABI strings into comparable integer tuples."""
    return tuple(int(part) for part in re.findall(r"\d+", text))


def platform_supports(platform_tag: str) -> bool:
    """Check whether a wheel platform tag is installable on the current OS and arch."""
    machine = platform.machine().lower()
    if sys.platform == "win32":
        expected = {"amd64": "win_amd64", "x86_64": "win_amd64", "arm64": "win_arm64"}
        return platform_tag == expected.get(machine)
    if sys.platform.startswith("linux"):
        arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
        legacy = {"manylinux1": (2, 5), "manylinux2010": (2, 12), "manylinux2014": (2, 17)}
        match = re.fullmatch(rf"manylinux_(\d+)_(\d+)_{arch}", platform_tag)
        if match:
            required = (int(match.group(1)), int(match.group(2)))
        else:
            name, _, tag_arch = platform_tag.partition("_")
            if name not in legacy or tag_arch != arch:
                return False
            required = legacy[name]
        libc, glibc = platform.libc_ver()
        return libc == "glibc" and version_key(glibc)[:2] >= required
    if sys.platform == "darwin":
        match = re.fullmatch(r"macosx_(\d+)_(\d+)_(\w+)", platform_tag)
        if not match:
            return False
        arch = "arm64" if machine == "arm64" else "x86_64"
        current = version_key(platform.mac_ver()[0])[:2]
        return match.group(3) in (arch, "universal2") and current >= (
            int(match.group(1)),
            int(match.group(2)),
        )
    return False


def available_wheels(index: str, local: str | None) -> dict[str, dict[str, set[str]]]:
    """Collect `{package: {abi: {versions}}}` available for the current platform."""
    wheels: dict[str, dict[str, set[str]]] = {}
    for package in ("torch", "torchvision"):
        with urlopen(f"{index}/{package}/", timeout=60) as response:
            listing = unquote(response.read().decode("utf-8", errors="replace"))
        found: dict[str, set[str]] = {}
        for match in WHEEL_RE.finditer(listing):
            if (
                match.group("name") != package
                or match.group("local") != local
                or not any(platform_supports(tag) for tag in match.group("platform").split("."))
            ):
                continue
            found.setdefault(match.group("abi"), set()).add(match.group("version"))
        wheels[package] = found
    return wheels


def torch_pair(wheels: dict[str, dict[str, set[str]]], abi: str) -> tuple[str, str] | None:
    """Return newest compatible `(torch_version, torchvision_version)` pair for `abi`.

    `torchvision` 0.N pairs with `torch` 2.(N-15) (from 0.15 <-> 2.0 onward).
    """
    torch_versions = wheels["torch"].get(abi, set())
    for tv in sorted(wheels["torchvision"].get(abi, set()), key=version_key, reverse=True):
        parsed = version_key(tv)[:2]
        if len(parsed) < 2:
            continue
        major, minor = parsed
        if major != 0 or minor < 15:
            continue
        matches = [t for t in torch_versions if version_key(t)[:2] == (2, minor - 15)]
        if matches:
            return max(matches, key=version_key), tv
    return None


# ------------------------------------------------------------ Python interpreters
def probe_python(executable: str | Path) -> dict[str, Any] | None:
    """Probe a Python executable safely and return metadata, or `None` if unusable."""
    if not executable:
        return None
    try:
        result = subprocess.run(
            [str(executable), "-I", "-c", PROBE],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
        info = json.loads(result.stdout) if result.returncode == 0 and result.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None
    if not isinstance(info, dict) or "executable" not in info:
        return None
    if not info.get("in_venv"):
        info["executable"] = str(Path(info["executable"]).resolve())
    else:
        info["executable"] = os.path.abspath(info["executable"])
    return info


def _uv_python_candidates() -> list[str]:
    """Discover Python interpreters managed or listed by `uv`."""
    candidates: list[str] = []

    uv_dirs: list[Path] = []
    if os.environ.get("UV_PYTHON_INSTALL_DIR"):
        uv_dirs.append(Path(os.environ["UV_PYTHON_INSTALL_DIR"]))
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        uv_dirs.append(
            (Path(appdata) if appdata else Path.home() / "AppData" / "Roaming") / "uv" / "python"
        )
    uv_dirs.append(Path.home() / ".local" / "share" / "uv" / "python")

    for base_dir in uv_dirs:
        if not base_dir.is_dir():
            continue
        for exe in sorted(base_dir.glob("*/python.exe")):
            candidates.append(str(exe))
        for exe in sorted(base_dir.glob("*/bin/python")):
            candidates.append(str(exe))
        for exe in sorted(base_dir.glob("*/bin/python3*")):
            if exe.is_file():
                candidates.append(str(exe))

    uv_exe = shutil.which("uv")
    if uv_exe:
        try:
            proc = subprocess.run(
                [uv_exe, "python", "list", "--only-installed"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    parts = stripped.split(None, 1)
                    if len(parts) < 2:
                        continue
                    path_text = parts[1].strip()
                    if " -> " in path_text:
                        path_text = path_text.split(" -> ", 1)[0].strip()
                    if path_text and Path(path_text).exists():
                        candidates.append(path_text)
        except (OSError, subprocess.TimeoutExpired):
            pass

    return candidates


def _path_python_candidates() -> list[str]:
    names = ["python3", "python"] + [
        f"python3.{minor}{suffix}" for minor in range(8, 20) for suffix in ("", "t")
    ]
    candidates: list[str] = []
    for name in names:
        hit = shutil.which(name)
        if hit:
            candidates.append(hit)

    suffixes = (".exe",) if sys.platform == "win32" else ("",)
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        dir_path = Path(entry)
        if not dir_path.is_dir():
            continue
        for name in names:
            for ext in suffixes:
                cand = dir_path / f"{name}{ext}"
                if cand.is_file():
                    candidates.append(str(cand))
    return candidates


def find_pythons(preferred: str | Path | None = None) -> list[dict[str, Any]]:
    """Discover runnable 64-bit CPython interpreters with `venv` + `ensurepip`."""
    candidates: list[str] = []
    if preferred:
        candidates.append(str(preferred))
    else:
        if sys.prefix != sys.base_prefix:
            base_exe = getattr(sys, "_base_executable", None)
            if base_exe:
                candidates.append(str(base_exe))
        candidates.append(sys.executable)

    if sys.platform == "win32" and shutil.which("py"):
        try:
            listing = subprocess.run(
                ["py", "-0p"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
                check=False,
            ).stdout
            candidates += re.findall(
                r"([A-Za-z]:\\.*?python(?:\d+(?:\.\d+)?)?t?\.exe)",
                listing,
                flags=re.IGNORECASE,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass

    candidates.extend(_uv_python_candidates())
    candidates.extend(_path_python_candidates())

    pythons: list[dict[str, Any]] = []
    seen: set[str] = set()
    preferred_key = _norm_path_key(preferred) if preferred and Path(preferred).exists() else None
    for candidate in candidates:
        if not candidate:
            continue
        info = probe_python(candidate)
        if not info:
            continue
        if info.get("bits") != 64 or info.get("impl") != "cpython" or not info.get("venv"):
            continue
        key = _norm_path_key(info["executable"])
        if info.get("in_venv") and key != preferred_key:
            continue
        if key not in seen:
            seen.add(key)
            pythons.append(info)
    return pythons


def describe(info: dict[str, Any]) -> str:
    """Human-readable one-line interpreter description."""
    return f"Python {info['version'][0]}.{info['version'][1]} ({info['abi']}) {info['executable']}"


def _resolve_python_choice(python_choice: str) -> dict[str, Any]:
    """Resolve an explicit `--python` argument (version like `3.12` or executable path)."""
    candidate: str | None = None
    direct_path = Path(python_choice)
    if direct_path.exists():
        candidate = str(direct_path)
    else:
        candidate = shutil.which(python_choice)

    if candidate is None and re.fullmatch(r"\d+\.\d+t?", python_choice):
        candidate = shutil.which(f"python{python_choice}")
        if candidate is None and sys.platform == "win32" and shutil.which("py"):
            result = subprocess.run(
                ["py", f"-{python_choice}", "-c", "import sys; print(sys.executable)"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                candidate = result.stdout.strip()
        if candidate is None:
            want_t = python_choice.endswith("t")
            ver_text = python_choice[:-1] if want_t else python_choice
            matches = [
                info
                for info in find_pythons()
                if f"{info['version'][0]}.{info['version'][1]}" == ver_text
                and info["abi"].endswith("t") == want_t
            ]
            if matches:
                return matches[0]

    info = probe_python(candidate) if candidate else None
    if info is None:
        raise RuntimeError(
            f"--python {python_choice} is not a runnable Python interpreter. "
            "Pass a valid path or installed version (e.g. --python 3.12)."
        )
    if info.get("bits") != 64 or info.get("impl") != "cpython" or not info.get("venv"):
        raise RuntimeError(
            f"--python {python_choice} ({info['executable']}) is unsupported "
            f"(impl={info.get('impl')}, bits={info.get('bits')}, venv+ensurepip={info.get('venv')}). "
            "A 64-bit CPython interpreter with venv and ensurepip is required."
        )
    return info


def _python_matches_choice(info: dict[str, Any], python_choice: str) -> bool:
    """Check whether an existing `.venv` Python satisfies `--python <choice>`."""
    if re.fullmatch(r"\d+\.\d+t?", python_choice):
        want_t = python_choice.endswith("t")
        ver_text = python_choice[:-1] if want_t else python_choice
        return (
            f"{info['version'][0]}.{info['version'][1]}" == ver_text
            and info["abi"].endswith("t") == want_t
        )
    resolved = shutil.which(python_choice) or python_choice
    if Path(resolved).exists():
        probed = probe_python(resolved)
        if probed:
            base_exe = info.get("base_executable") or info["executable"]
            return _norm_path_key(base_exe) == _norm_path_key(probed["executable"]) or (
                _norm_path_key(info["executable"]) == _norm_path_key(probed["executable"])
            )
    return False


# ------------------------------------------------------------ verification & compatibility
def inspect_installed_torch(python_exe: Path) -> dict[str, Any] | None:
    """Inspect PyTorch/torchvision/CUDA availability inside `python_exe`."""
    exe = Path(python_exe)
    if not exe.is_file():
        return None
    try:
        proc = subprocess.run(
            [str(exe), "-c", INSPECT_TORCH_SCRIPT],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def is_backend_compatible(
    torch_info: dict[str, Any],
    backend: str,
    driver_cuda_limit: tuple[int, int] | None,
) -> tuple[bool, str]:
    """Verify whether installed PyTorch satisfies `backend` and `driver_cuda_limit`."""
    validate_backend(backend)
    torch_version = str(torch_info.get("torch_version") or "")
    cuda_runtime = torch_info.get("cuda_version")
    cuda_available = bool(torch_info.get("cuda_available", False))
    local_tag = torch_info.get("local_tag")
    if local_tag is None and "+" in torch_version:
        local_tag = torch_version.split("+", 1)[1]
    runtime_tuple = _parse_cuda_version(cuda_runtime)
    is_cuda_build = cuda_runtime is not None or (local_tag or "").startswith("cu")

    if backend == "cpu":
        if is_cuda_build:
            return (
                False,
                f"Installed PyTorch ({torch_version}, CUDA={cuda_runtime}) is a CUDA build, "
                "which does not match requested --torch-backend cpu. "
                "Rerun with `--upgrade --torch-backend cpu` or `--recreate-venv --torch-backend cpu`.",
            )
        return True, f"CPU PyTorch build ({torch_version}) matches requested backend 'cpu'."

    if backend.startswith("cu"):
        req_ver = _parse_cuda_tag(backend)
        if not is_cuda_build or cuda_runtime is None:
            return (
                False,
                f"Installed PyTorch ({torch_version}) is CPU-only, but --torch-backend {backend} "
                f"was requested. Rerun with `--upgrade --torch-backend {backend}` "
                f"or `--recreate-venv --torch-backend {backend}`.",
            )
        if local_tag != backend and runtime_tuple != req_ver:
            return (
                False,
                f"Installed PyTorch ({torch_version}, CUDA={cuda_runtime}) does not match "
                f"requested --torch-backend {backend}. Rerun with `--upgrade --torch-backend {backend}` "
                f"or `--recreate-venv --torch-backend {backend}`.",
            )
        if driver_cuda_limit is not None and req_ver > driver_cuda_limit:
            return (
                False,
                f"Requested CUDA {req_ver[0]}.{req_ver[1]} ({backend}) exceeds NVIDIA driver limit "
                f"{driver_cuda_limit[0]}.{driver_cuda_limit[1]}. Update the NVIDIA driver or rerun "
                "with `--upgrade --torch-backend auto` (or `cpu`).",
            )
        if driver_cuda_limit is not None and not cuda_available:
            return (
                False,
                f"PyTorch ({torch_version}) matches {backend} and NVIDIA driver "
                f"(CUDA {driver_cuda_limit[0]}.{driver_cuda_limit[1]}) was detected, "
                "but torch.cuda.is_available() returned False. Check GPU/driver status or pass `--torch-backend cpu`.",
            )
        return True, f"Installed PyTorch ({torch_version}) matches requested backend '{backend}'."

    # backend == "auto"
    if sys.platform == "darwin":
        if is_cuda_build:
            return (
                False,
                f"Unexpected CUDA PyTorch ({torch_version}) on macOS. "
                "Rerun with `--upgrade --torch-backend auto`.",
            )
        return True, f"Installed PyTorch ({torch_version}) is compatible with macOS."

    if driver_cuda_limit is None:
        if is_cuda_build:
            return (
                False,
                f"No NVIDIA CUDA driver detected, but .venv has CUDA PyTorch ({torch_version}). "
                "Install/verify the NVIDIA driver or rerun with `--upgrade --torch-backend cpu`.",
            )
        return True, f"No NVIDIA driver detected; CPU PyTorch ({torch_version}) matches auto backend."

    if not is_cuda_build or cuda_runtime is None:
        return (
            False,
            f"NVIDIA driver (CUDA {driver_cuda_limit[0]}.{driver_cuda_limit[1]}) detected, "
            f"but .venv has CPU-only PyTorch ({torch_version}). Rerun with `--upgrade --torch-backend auto` "
            "for CUDA acceleration, or pass `--torch-backend cpu` to keep CPU.",
        )
    if runtime_tuple is not None and runtime_tuple > driver_cuda_limit:
        return (
            False,
            f"Installed PyTorch ({torch_version}, CUDA={cuda_runtime}) requires newer CUDA than "
            f"driver limit {driver_cuda_limit[0]}.{driver_cuda_limit[1]}. Update the driver or "
            "rerun with `--upgrade --torch-backend auto`.",
        )
    if not cuda_available:
        return (
            False,
            f"NVIDIA driver (CUDA {driver_cuda_limit[0]}.{driver_cuda_limit[1]}) and CUDA PyTorch "
            f"({torch_version}) are installed, but torch.cuda.is_available() returned False. "
            "Verify GPU visibility/driver health, or pass `--torch-backend cpu`.",
        )
    return (
        True,
        f"Installed CUDA PyTorch ({torch_version}, CUDA {cuda_runtime}) is compatible with driver "
        f"CUDA {driver_cuda_limit[0]}.{driver_cuda_limit[1]}.",
    )


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_requirements_names(req_path: Path, seen: set[Path] | None = None) -> list[str]:
    """Extract normalized distribution names from a requirements file."""
    resolved = req_path.resolve()
    if seen is None:
        seen = set()
    if resolved in seen or not resolved.is_file():
        return []
    seen.add(resolved)

    names: list[str] = []
    for raw_line in resolved.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith(("-r ", "--requirement ")):
            nested = line.split(None, 1)[1].strip()
            names.extend(_parse_requirements_names(resolved.parent / nested, seen))
            continue
        if line.startswith("-"):
            continue
        pkg = re.split(r"[;@<>=!~\[\s]", line, maxsplit=1)[0].strip()
        if pkg:
            names.append(_normalize_dist_name(pkg))
    return list(dict.fromkeys(names))


def _missing_distributions(python_exe: Path, req_path: Path) -> list[str]:
    expected = _parse_requirements_names(req_path)
    if not expected:
        return []
    code = (
        "import importlib.metadata as m, json, re; "
        "dists = sorted({re.sub(r'[-_.]+', '-', d.metadata['Name']).lower() "
        "for d in m.distributions() if d.metadata and d.metadata.get('Name')}); "
        "print(json.dumps(dists))"
    )
    proc = subprocess.run(
        [str(python_exe), "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return expected
    installed = set(json.loads(proc.stdout))
    return [pkg for pkg in expected if pkg not in installed]


def _has_package_spec(python_exe: Path, module_name: str) -> bool:
    proc = subprocess.run(
        [
            str(python_exe),
            "-c",
            "import importlib.util as u, sys; "
            f"s = u.find_spec({module_name!r}); "
            "sys.exit(0 if (s is not None and s.loader is not None) else 1)",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
    )
    return proc.returncode == 0


def _check_imports(python_exe: Path, modules: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    if not modules:
        return [], {}
    code = (
        "import importlib, json, sys; "
        "mods = sys.argv[1:]; "
        "failed = {}; "
        "ok = [];\n"
        "for m in mods:\n"
        "    try:\n"
        "        importlib.import_module(m)\n"
        "        ok.append(m)\n"
        "    except Exception as exc:\n"
        "        failed[m] = f'{type(exc).__name__}: {exc}'\n"
        "print(json.dumps({'ok': ok, 'failed': failed}))"
    )
    proc = subprocess.run(
        [str(python_exe), "-c", code, *modules],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        detail = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
        raise RuntimeError(
            f"Import verification subprocess failed in {python_exe}: {detail}. "
            "Rerun with `--upgrade` or `--recreate-venv`."
        )
    payload = json.loads(proc.stdout)
    return payload["ok"], payload["failed"]


def _run_tensor_smoke(python_exe: Path, target_device: str) -> None:
    code = (
        "import sys, torch; "
        "device = torch.device(sys.argv[1]); "
        "a = torch.randn(8, 8, device=device); "
        "b = torch.randn(8, 8, device=device); "
        "c = a @ b; "
        "layer = torch.nn.Linear(8, 2).to(device); "
        "out = layer(c); "
        "out.sum().backward(); "
        "torch.cuda.synchronize(device) if device.type == 'cuda' else None; "
        "print(f'ok:{device.type}:{tuple(out.shape)}')"
    )
    proc = subprocess.run(
        [str(python_exe), "-c", code, target_device],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
        raise RuntimeError(
            f"PyTorch tensor smoke test on '{target_device}' failed in {python_exe}: {detail}. "
            "Verify your CUDA driver/PyTorch wheel match or rerun with `--recreate-venv` (or `--torch-backend cpu`)."
        )


def verify_environment(
    python_exe: Path,
    backend: str = "auto",
    requirements: Path | None = None,
    *,
    check_packages: bool = True,
    required_imports: Sequence[str] = DEFAULT_REQUIRED_IMPORTS,
) -> dict[str, Any]:
    """Verify `.venv` health: Python, `pip check`, required imports, backend, and tensor ops."""
    validate_backend(backend)
    exe = Path(python_exe)
    py_info = probe_python(exe)
    if py_info is None:
        raise RuntimeError(
            f"Virtual environment Python is missing or not runnable: {exe}. "
            "Run `python build.py --env-only --recreate-venv`."
        )

    pip_status = "skipped"
    if check_packages:
        pip_proc = subprocess.run(
            [str(exe), "-m", "pip", "check"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        if pip_proc.returncode != 0:
            detail = (pip_proc.stdout + "\n" + pip_proc.stderr).strip()
            raise RuntimeError(
                f"`pip check` reported dependency conflicts in {exe}:\n{detail}\n"
                "Rerun with `--upgrade` or `--recreate-venv` to repair dependencies."
            )
        if requirements is not None and Path(requirements).is_file():
            missing_reqs = _missing_distributions(exe, Path(requirements))
            if missing_reqs:
                raise RuntimeError(
                    f"Missing packages from {Path(requirements).name}: {', '.join(missing_reqs)}. "
                    "Rerun `python build.py --env-only` to install missing dependencies."
                )
        pip_status = "ok"

    _, failed_imports = _check_imports(exe, list(required_imports))
    if failed_imports:
        formatted = "; ".join(f"{mod} ({err})" for mod, err in failed_imports.items())
        raise RuntimeError(
            f"Required module import(s) failed in {exe}: {formatted}. "
            "Rerun `python build.py --env-only` (or `--upgrade` / `--recreate-venv`)."
        )

    torch_info = inspect_installed_torch(exe)
    if torch_info is None:
        raise RuntimeError(
            f"Failed to inspect PyTorch in {exe}. "
            f"Rerun with `--upgrade --torch-backend {backend}` or `--recreate-venv`."
        )

    driver_limit = None if sys.platform == "darwin" else detect_cuda_limit(verbose=False)
    compatible, reason = is_backend_compatible(torch_info, backend, driver_limit)
    if not compatible:
        raise RuntimeError(reason)

    target_device = "cuda:0" if (torch_info.get("cuda_available") and backend != "cpu") else "cpu"
    _run_tensor_smoke(exe, target_device)

    return {
        "ok": True,
        "python": {
            "version": f"{py_info['version'][0]}.{py_info['version'][1]}",
            "version_str": py_info.get("version_str"),
            "abi": py_info["abi"],
            "bits": py_info["bits"],
            "executable": py_info["executable"],
        },
        "torch": torch_info,
        "driver_cuda_limit": list(driver_limit) if driver_limit else None,
        "requested_backend": backend,
        "backend_compatible": True,
        "backend_reason": reason,
        "pip_check": pip_status,
        "required_imports": list(required_imports),
        "tensor_smoke": {
            "status": "ok",
            "device": target_device,
        },
    }


# ------------------------------------------------------------ planning & setup
def plan_install(
    backend: str,
    venv_python: Path,
    python_choice: str | None,
    recreate: bool,
    *,
    project_root: Path = ROOT,
) -> dict[str, Any]:
    """Select compatible `(CUDA/CPU tag, Python interpreter, torch, torchvision)`."""
    validate_backend(backend)
    venv_dir = Path(project_root) / ".venv"
    keep_venv = (venv_dir / "pyvenv.cfg").is_file() and venv_python.is_file() and not recreate
    if keep_venv:
        info = probe_python(venv_python)
        if info is None:
            raise RuntimeError(
                f"Cannot run existing virtual environment Python: {venv_python}. "
                "Rerun with `--recreate-venv` to rebuild it."
            )
        if python_choice and not _python_matches_choice(info, python_choice):
            raise RuntimeError(
                f"Existing .venv uses {describe(info)}, which does not match --python {python_choice}. "
                f"Rerun with `--recreate-venv --python {python_choice}`."
            )
        pythons = [info]
        print(f"Existing environment: {describe(info)}", flush=True)
    else:
        preferred_info = _resolve_python_choice(python_choice) if python_choice else None
        if preferred_info is not None:
            pythons = [preferred_info]
        else:
            pythons = find_pythons()
        if not pythons:
            raise RuntimeError(
                "No runnable 64-bit CPython interpreter with `venv` and `ensurepip` was found. "
                "Install Python 3.12 (e.g. via `uv python install 3.12`) and retry."
            )
        print("Python interpreters found:", *(f"  - {describe(i)}" for i in pythons), sep="\n", flush=True)

    supported_by_tag: dict[str, list[str]] = {}
    for tag, index, local in torch_candidates(backend):
        print(f"Checking {tag} wheels for this platform...", flush=True)
        wheels = available_wheels(index, local)
        compatible: list[tuple[int, dict[str, Any], tuple[str, str]]] = []
        for rank, info in enumerate(pythons):
            pair = torch_pair(wheels, info["abi"])
            if pair and (keep_venv or info["venv"]):
                compatible.append((rank, info, pair))
        supported_by_tag[tag] = sorted(
            {abi for abi in wheels["torch"] if torch_pair(wheels, abi)},
            key=version_key,
        )
        if not compatible:
            print(f"No usable torch/torchvision pair in {tag} for the Python(s) above.", flush=True)
            continue
        _, info, pair = min(
            compatible,
            key=lambda item: (item[0] != 0, item[1]["abi"].endswith("t"), [-n for n in item[1]["version"]]),
        )
        return {
            "tag": tag,
            "index": index,
            "python": info,
            "torch": pair[0],
            "torchvision": pair[1],
        }

    hints = "; ".join(f"{tag}: {', '.join(abis) or 'none'}" for tag, abis in supported_by_tag.items())
    if keep_venv:
        raise RuntimeError(
            "The existing .venv Python has no compatible torch/torchvision wheels "
            f"(supported per index -> {hints}). Rerun with `--recreate-venv` "
            "(optionally `--python 3.12`) to rebuild it with a compatible Python."
        )
    raise RuntimeError(
        f"No installed Python matches the available wheels (supported -> {hints}). "
        "Install one of those Python versions (e.g. `uv python install 3.12`), or use `--torch-backend cpu`."
    )


def _pip_cache_args(*, no_cache_dir: bool, pip_cache_dir: Path | None) -> list[str]:
    if no_cache_dir and pip_cache_dir is not None:
        raise ValueError("Cannot combine --no-cache-dir and --pip-cache-dir")
    if no_cache_dir:
        return ["--no-cache-dir"]
    if pip_cache_dir is not None:
        return ["--cache-dir", str(Path(pip_cache_dir))]
    return []


def _write_torch_constraints(python_exe: Path, directory: Path) -> tuple[Path, dict[str, str]]:
    versions_proc = subprocess.run(
        [
            str(python_exe),
            "-c",
            "import importlib.metadata as m, json; "
            "print(json.dumps({p: m.version(p) for p in ('torch', 'torchvision')}))",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    versions: dict[str, str] = json.loads(versions_proc.stdout)
    constraints = Path(directory) / "torch-constraints.txt"
    constraints.write_text(
        "".join(f"{name}=={version}\n" for name, version in versions.items()),
        encoding="utf-8",
    )
    return constraints, versions


def _install_from_plan(
    python_exe: Path,
    req_file: Path,
    plan: dict[str, Any],
    *,
    project_root: Path,
    cache_args: list[str],
    upgrade_mode: bool,
    current_torch: dict[str, Any] | None = None,
) -> None:
    tag, index = plan["tag"], plan["index"]
    pins = {"torch": plan["torch"], "torchvision": plan["torchvision"]}
    subprocess.run(
        [str(python_exe), "-m", "pip", "install", *cache_args, "--upgrade", "pip"],
        cwd=project_root,
        check=True,
    )
    print(
        f"Selected PyTorch backend: {tag} ({index}) "
        f"torch {pins['torch']}, torchvision {pins['torchvision']}",
        flush=True,
    )
    local = f"+{tag}" if "pytorch.org" in index else ""
    expected_torch = f"{pins['torch']}{local}"
    expected_tv = f"{pins['torchvision']}{local}"
    already_exact_torch = (
        current_torch is not None
        and current_torch.get("torch_version") == expected_torch
        and current_torch.get("torchvision_version") == expected_tv
    )
    if not already_exact_torch:
        pip_cmd = [
            str(python_exe),
            "-m",
            "pip",
            "install",
            *cache_args,
            "--no-deps",
            "--only-binary",
            ":all:",
        ]
        if upgrade_mode:
            pip_cmd.extend(["--upgrade", "--force-reinstall"])
        pip_cmd.extend(f"{name}=={version}{local}" for name, version in pins.items())
        pip_cmd.extend(["--index-url", index])
        subprocess.run(pip_cmd, cwd=project_root, check=True)

    with tempfile.TemporaryDirectory(prefix="roadcls-torch-") as tmpdir:
        constraints, _ = _write_torch_constraints(python_exe, Path(tmpdir))
        req_cmd = [str(python_exe), "-m", "pip", "install", *cache_args]
        if upgrade_mode:
            req_cmd.extend(["--upgrade", "--upgrade-strategy", "eager"])
        req_cmd.extend(["-r", str(req_file), "-c", str(constraints), "--extra-index-url", index])
        subprocess.run(req_cmd, cwd=project_root, check=True)


def _install_missing_only(
    python_exe: Path,
    req_file: Path,
    torch_info: dict[str, Any],
    *,
    project_root: Path,
    cache_args: list[str],
) -> None:
    local_tag = torch_info.get("local_tag")
    extra_index: list[str] = []
    if local_tag and sys.platform != "darwin":
        extra_index = ["--extra-index-url", f"{TORCH_INDEX}/{local_tag}"]
    with tempfile.TemporaryDirectory(prefix="roadcls-torch-") as tmpdir:
        constraints, _ = _write_torch_constraints(python_exe, Path(tmpdir))
        subprocess.run(
            [
                str(python_exe),
                "-m",
                "pip",
                "install",
                *cache_args,
                "-r",
                str(req_file),
                "-c",
                str(constraints),
                *extra_index,
            ],
            cwd=project_root,
            check=True,
        )


def _prefetch_vit_model(python_exe: Path, project_root: Path) -> None:
    print(f"Prefetching pretrained weights: {VIT_PREFETCH_MODEL}", flush=True)
    subprocess.run(
        [
            str(python_exe),
            "-c",
            "from transformers import ViTForImageClassification; "
            f"ViTForImageClassification.from_pretrained({VIT_PREFETCH_MODEL!r})",
        ],
        cwd=project_root,
        check=True,
    )


def setup_environment(
    project_root: Path = ROOT,
    *,
    backend: str = "auto",
    python_choice: str | None = None,
    recreate_venv: bool = False,
    upgrade: bool = False,
    with_jupyter: bool = False,
    no_cache_dir: bool = False,
    pip_cache_dir: Path | None = None,
    prefetch_model: bool = False,
    check_only: bool = False,
) -> dict[str, Any]:
    """Create, reuse, upgrade, and verify `.venv` and record `logs/env_state.json`."""
    validate_backend(backend)
    cache_args = _pip_cache_args(no_cache_dir=no_cache_dir, pip_cache_dir=pip_cache_dir)

    root = Path(project_root).resolve()
    env_dir = root / ".venv"
    venv_py = venv_python_path(root)
    requirements = root / "requirements.txt"
    nb_requirements = root / "requirements-notebooks.txt"
    if not requirements.is_file():
        raise RuntimeError(f"Requirements file not found: {requirements}")
    if with_jupyter and not nb_requirements.is_file():
        raise RuntimeError(f"Notebook requirements file not found: {nb_requirements}")

    active_req_file = nb_requirements if with_jupyter else requirements
    required_imports = (
        tuple(DEFAULT_REQUIRED_IMPORTS) + NOTEBOOK_REQUIRED_IMPORTS
        if with_jupyter
        else DEFAULT_REQUIRED_IMPORTS
    )

    if check_only:
        if not (env_dir / "pyvenv.cfg").is_file() or not venv_py.is_file():
            raise RuntimeError(
                f"Virtual environment not found at {env_dir}. Run `python build.py --env-only` first."
            )
        verification = verify_environment(
            venv_py,
            backend=backend,
            requirements=active_req_file,
            check_packages=True,
            required_imports=required_imports,
        )
        return {
            "action": "checked",
            "project_root": str(root),
            "venv_dir": str(env_dir),
            "verification": verification,
        }

    if recreate_venv and env_dir.exists():
        if _is_inside_dir(Path(sys.executable), env_dir):
            raise RuntimeError(
                f"Cannot recreate {env_dir} while running from inside it ({sys.executable}). "
                "Run `build.py --recreate-venv` using a host Python interpreter."
            )
        print(f"Removing environment: {env_dir}", flush=True)
        shutil.rmtree(env_dir)

    action: str
    if not env_dir.exists():
        plan = plan_install(backend, venv_py, python_choice, recreate=True, project_root=root)
        base = plan["python"]
        print(f"Selected {describe(base)}", flush=True)
        print(f"Creating environment: {env_dir}", flush=True)
        subprocess.run([base["executable"], "-m", "venv", str(env_dir)], cwd=root, check=True)
        if not (env_dir / "pyvenv.cfg").is_file() or not venv_py.is_file():
            raise RuntimeError(f"Incomplete virtual environment after creation: {env_dir}")
        _install_from_plan(
            venv_py,
            active_req_file,
            plan,
            project_root=root,
            cache_args=cache_args,
            upgrade_mode=False,
        )
        action = "recreated" if recreate_venv else "created"
    else:
        if not (env_dir / "pyvenv.cfg").is_file() or not venv_py.is_file():
            raise RuntimeError(
                f"Existing virtual environment is incomplete: {env_dir}. "
                "Rerun with `--recreate-venv` (optionally `--python 3.12`)."
            )
        py_info = probe_python(venv_py)
        if py_info is None:
            raise RuntimeError(
                f"Cannot run existing virtual environment Python: {venv_py}. "
                "Rerun with `--recreate-venv` (optionally `--python 3.12`)."
            )
        if python_choice and not _python_matches_choice(py_info, python_choice):
            raise RuntimeError(
                f"Existing .venv uses {describe(py_info)}, which does not match --python {python_choice}. "
                f"Rerun with `--recreate-venv --python {python_choice}`."
            )

        has_torch = _has_package_spec(venv_py, "torch")
        if upgrade or not has_torch:
            current_torch = inspect_installed_torch(venv_py) if has_torch else None
            plan = plan_install(backend, venv_py, python_choice, recreate=False, project_root=root)
            _install_from_plan(
                venv_py,
                active_req_file,
                plan,
                project_root=root,
                cache_args=cache_args,
                upgrade_mode=upgrade,
                current_torch=current_torch,
            )
            action = "upgraded" if upgrade else "created"
        else:
            torch_info = inspect_installed_torch(venv_py)
            if torch_info is None:
                raise RuntimeError(
                    f"PyTorch is present in {env_dir} but failed to import cleanly. "
                    f"Rerun with `--upgrade --torch-backend {backend}` or `--recreate-venv`."
                )
            driver_limit = None if sys.platform == "darwin" else detect_cuda_limit(verbose=False)
            compatible, reason = is_backend_compatible(torch_info, backend, driver_limit)
            if not compatible:
                raise RuntimeError(reason)

            missing_reqs = _missing_distributions(venv_py, active_req_file)
            _, failed_imports = _check_imports(venv_py, list(required_imports))
            if missing_reqs or failed_imports:
                print(
                    f"Installing missing dependencies into existing {env_dir}...",
                    flush=True,
                )
                _install_missing_only(
                    venv_py,
                    active_req_file,
                    torch_info,
                    project_root=root,
                    cache_args=cache_args,
                )
            else:
                print(f"Reusing existing valid environment: {env_dir} ({describe(py_info)})", flush=True)
            action = "reused"

    verification = verify_environment(
        venv_py,
        backend=backend,
        requirements=active_req_file,
        check_packages=True,
        required_imports=required_imports,
    )

    if prefetch_model:
        _prefetch_vit_model(venv_py, root)

    state = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "project_root": str(root),
        "venv_dir": str(env_dir),
        "options": {
            "backend": backend,
            "python_choice": python_choice,
            "recreate_venv": recreate_venv,
            "upgrade": upgrade,
            "with_jupyter": with_jupyter,
            "no_cache_dir": no_cache_dir,
            "pip_cache_dir": str(pip_cache_dir) if pip_cache_dir is not None else None,
            "prefetch_model": prefetch_model,
        },
        "verification": verification,
        "prefetch_model": {
            "enabled": prefetch_model,
            "model": VIT_PREFETCH_MODEL,
            "status": "ok" if prefetch_model else "skipped",
        },
    }
    _atomic_write_json(root / "logs" / "env_state.json", state)
    return state

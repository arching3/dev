"""Unified environment setup and dataset preparation/verification entrypoint.

Works regardless of current working directory and never starts training.
Use `jobs.py` to launch and manage training experiments.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any
from urllib.error import URLError


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roadcls.env import (  # noqa: E402
    ROOT as ENV_ROOT,
    setup_environment,
    validate_backend,
    venv_python_path,
)


def _parse_filekeys(raw_values: list[str] | None) -> tuple[int, ...] | None:
    if not raw_values:
        return None
    keys: list[int] = []
    for item in raw_values:
        for token in item.split(","):
            part = token.strip()
            if not part:
                continue
            try:
                key = int(part)
            except ValueError as exc:
                raise ValueError(f"Invalid filekey '{part}' in --aihub-filekeys (expected integer)") from exc
            if key <= 0:
                raise ValueError(f"Filekey must be positive, got {key}")
            if key not in keys:
                keys.append(key)
    if not keys:
        raise ValueError("--aihub-filekeys was provided without any valid integer keys")
    return tuple(keys)


def _resolve_optional_path(path: Path | None) -> Path | None:
    return path.resolve() if path is not None else None


def _norm_exe(path: Path) -> str:
    resolved = os.path.abspath(str(path))
    return os.path.normcase(resolved) if sys.platform == "win32" else resolved


def _running_in_venv(project_root: Path) -> bool:
    venv_py = venv_python_path(project_root)
    if _norm_exe(Path(sys.executable)) == _norm_exe(venv_py):
        return True
    venv_dir = os.path.abspath(str(project_root / ".venv"))
    prefix_dir = os.path.abspath(sys.prefix)
    if sys.platform == "win32":
        return os.path.normcase(prefix_dir) == os.path.normcase(venv_dir)
    return prefix_dir == venv_dir


def _has_data_source_options(args: argparse.Namespace) -> bool:
    return any(
        [
            args.aihub_labels_dir is not None,
            args.aihub_zips_dir is not None,
            args.aihub_filekeys is not None,
            args.aihub_stage is not None,
            args.rdd_dir is not None,
            args.rdd_download,
        ]
    )


def _has_explicit_data_action(args: argparse.Namespace) -> bool:
    return any(
        [
            args.import_dataset is not None,
            args.prepare,
            _has_data_source_options(args),
            args.export_bundle is not None,
            args.verify_data,
        ]
    )


def _build_delegated_data_args(args: argparse.Namespace) -> list[str]:
    forwarded = ["--data-only", "--in-process", "--data-dir", str(args.data_dir)]
    forwarded.extend(["--workers", str(args.workers)])
    if args.verbose:
        forwarded.append("--verbose")
    if args.quiet:
        forwarded.append("--quiet")
    if args.no_prefetch:
        forwarded.append("--no-prefetch")
    if args.verify_data:
        forwarded.append("--verify-data")
    if args.prepare:
        forwarded.append("--prepare")
    if args.export_bundle is not None:
        forwarded.extend(["--export-bundle", str(args.export_bundle)])
    if args.import_dataset is not None:
        forwarded.extend(["--import-dataset", str(args.import_dataset)])
    if args.expected_dataset_id is not None:
        forwarded.extend(["--expected-dataset-id", args.expected_dataset_id])
    if args.aihub_labels_dir is not None:
        forwarded.extend(["--aihub-labels-dir", str(args.aihub_labels_dir)])
    if args.aihub_zips_dir is not None:
        forwarded.extend(["--aihub-zips-dir", str(args.aihub_zips_dir)])
    if args.aihub_filekeys is not None:
        forwarded.extend(["--aihub-filekeys", ",".join(str(k) for k in args.aihub_filekeys)])
    if args.aihub_stage is not None:
        forwarded.extend(["--aihub-stage", str(args.aihub_stage)])
    if args.rdd_dir is not None:
        forwarded.extend(["--rdd-dir", str(args.rdd_dir)])
    if args.rdd_download:
        forwarded.append("--rdd-download")
    forwarded.extend(["--seed", str(args.seed)])
    if args.min_pothole_area is not None:
        forwarded.extend(["--min-pothole-area", str(args.min_pothole_area)])
    if args.max_per_drive is not None:
        forwarded.extend(["--max-per-drive", str(args.max_per_drive)])
    forwarded.extend(["--short-side", str(args.short_side)])
    forwarded.extend(["--jpeg-quality", str(args.jpeg_quality)])
    if args.upscale_small:
        forwarded.append("--upscale-small")
    if args.force_stage:
        forwarded.append("--force-stage")
    return forwarded


def _assert_result_ok(result: Any, step_name: str) -> None:
    if isinstance(result, dict):
        if result.get("ok") is False or result.get("valid") is False:
            detail = result.get("errors") or result.get("error") or result.get("reason") or result
            raise RuntimeError(f"Step '{step_name}' failed: {detail}")


def _print_env_summary(state: dict[str, Any]) -> None:
    ver = state["verification"]
    py = ver["python"]
    torch_info = ver["torch"]
    smoke = ver["tensor_smoke"]
    gpu_desc = ", ".join(torch_info.get("device_names") or []) or "CPU"
    print(
        f"Environment {state['action']}: Python {py['version']} ({py['abi']}), "
        f"PyTorch {torch_info['torch_version']}, CUDA={torch_info['cuda_version']}, "
        f"device={smoke['device']} ({gpu_desc})",
        flush=True,
    )
    print(f"Environment state written to: {Path(state['project_root']) / 'logs' / 'env_state.json'}", flush=True)


def _is_dataset_bundle_tar(path: Path, *, max_headers: int = 32) -> bool:
    """Fast header-only check (<1ms even on multi-GB tars) for a RoadCls dataset bundle."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with tarfile.open(path, "r:*") as tf:
            seen: set[str] = set()
            for _ in range(max_headers):
                member = tf.next()
                if member is None:
                    break
                name = member.name.lstrip("./").replace("\\", "/")
                if name in ("manifest.csv", "dataset_meta.json"):
                    seen.add(name)
                    if len(seen) == 2:
                        return True
    except (tarfile.TarError, OSError):
        return False
    return False


def _find_existing_dataset_tar(data_dir: Path, project_root: Path) -> Path | None:
    """Locate an existing dataset .tar/.tar.gz/.tgz bundle in data_dir (or project_root for default data_dir)."""
    search_dirs: list[Path] = []
    if data_dir.is_dir():
        search_dirs.append(data_dir)
    if data_dir.resolve() == (project_root / "data").resolve() and project_root.is_dir():
        if project_root.resolve() != data_dir.resolve():
            search_dirs.append(project_root)

    candidates: list[Path] = []
    seen_paths: set[Path] = set()
    for directory in search_dirs:
        for entry in sorted(directory.iterdir()):
            if not entry.is_file():
                continue
            low = entry.name.lower()
            if not low.endswith((".tar", ".tar.gz", ".tgz")):
                continue
            resolved = entry.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            if _is_dataset_bundle_tar(resolved):
                candidates.append(resolved)

    if not candidates:
        return None
    # Prefer canonical stage2 bundle name if present, else newest bundle.
    for preferred_name in ("roadcls_stage2.tar", "roadcls_stage2.tar.gz"):
        for cand in candidates:
            if cand.name.lower() == preferred_name:
                return cand
    candidates.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    return candidates[0]


def _print_next_steps(data_dir: Path) -> None:
    print(f"No prepared dataset manifest found at: {data_dir / 'manifest.csv'}", flush=True)
    print("Next steps (build.py never invents data or starts training):", flush=True)
    print("  1. Prepare dataset from raw sources:", flush=True)
    print("     python build.py --prepare --aihub-stage 1 --rdd-download", flush=True)
    print("  2. Or place a dataset bundle (.tar) in data/ or the project root and rerun `python build.py`,", flush=True)
    print("     or import explicitly: python build.py --import-dataset <BUNDLE_PATH>", flush=True)


def _execute_data_actions(args: argparse.Namespace, set_step: Any = None) -> int:
    """Execute requested data actions in-process and return exit code."""
    def mark(name: str) -> None:
        if set_step is not None:
            set_step(name)

    from roadcls.progress import ProgressReporter
    progress = ProgressReporter(0 if args.quiet else (2 if args.verbose else 1))

    mark("data initialization")
    do_import = args.import_dataset is not None
    do_prepare = args.prepare or _has_data_source_options(args)
    do_export = args.export_bundle is not None
    do_verify = args.verify_data
    manifest_path = args.data_dir / "manifest.csv"

    if not any((do_import, do_prepare, do_export, do_verify)):
        if manifest_path.is_file():
            do_verify = True
        else:
            auto_tar = _find_existing_dataset_tar(args.data_dir, ROOT)
            if auto_tar is not None:
                progress.info(f"Detected existing dataset bundle: {auto_tar}")
                args.import_dataset = auto_tar
                do_import = True
            elif args.data_only:
                raise RuntimeError(
                    f"No dataset manifest found at {manifest_path} and no dataset bundle (.tar) was detected. "
                    "Pass `--prepare` (with source flags) or `--import-dataset <PATH>`."
                )
            else:
                _print_next_steps(args.data_dir)
                return 0

    if do_import:
        mark("dataset import")
        from roadcls.bundle import import_bundle, verify_dataset_integrity

        progress.info(f"Importing dataset bundle {args.import_dataset} -> {args.data_dir}")
        import_result = import_bundle(
            args.import_dataset,
            args.data_dir,
            expected_dataset_id=args.expected_dataset_id,
            progress=progress,
        )
        _assert_result_ok(import_result, "dataset import")

        mark("dataset verification")
        progress.info(f"Verifying imported dataset at {args.data_dir}...")
        verify_result = verify_dataset_integrity(
            args.data_dir,
            check_hashes=True,
            check_readable=args.verify_data,
            progress=progress,
        )
        _assert_result_ok(verify_result, "dataset verification")
        print(json.dumps(verify_result, indent=2, ensure_ascii=False, default=str), flush=True)
        do_verify = False

    if do_prepare:
        mark("dataset preparation")
        from roadcls.prepare import PrepareConfig, prepare_dataset

        cfg_kwargs: dict[str, Any] = {
            "workers": args.workers,
            "verbosity": 0 if args.quiet else (2 if args.verbose else 1),
            "prefetch": not args.no_prefetch,
            "data_dir": args.data_dir,
            "seed": args.seed,
            "short_side": args.short_side,
            "jpeg_quality": args.jpeg_quality,
            "upscale_small": args.upscale_small,
            "force_stage": args.force_stage,
            "rdd_download": args.rdd_download,
        }
        optional_fields = {
            "aihub_labels_dir": args.aihub_labels_dir,
            "aihub_zips_dir": args.aihub_zips_dir,
            "aihub_filekeys": args.aihub_filekeys,
            "aihub_stage": args.aihub_stage,
            "rdd_dir": args.rdd_dir,
            "min_pothole_area": args.min_pothole_area,
            "max_per_drive": args.max_per_drive,
        }
        for key, value in optional_fields.items():
            if value is not None:
                cfg_kwargs[key] = value

        cfg = PrepareConfig(**cfg_kwargs)
        if not args.quiet:
            print(f"Preparing dataset in {args.data_dir}...", file=sys.stderr, flush=True)
        prep_result = prepare_dataset(cfg)
        _assert_result_ok(prep_result, "dataset preparation")
        print(json.dumps(prep_result, indent=2, ensure_ascii=False, default=str), flush=True)

    if do_verify:
        mark("dataset verification")
        from roadcls.bundle import verify_dataset_integrity

        progress.info(f"Verifying dataset integrity at {args.data_dir}...")
        verify_result = verify_dataset_integrity(
            args.data_dir,
            check_hashes=True,
            check_readable=args.verify_data,
            progress=progress,
        )
        _assert_result_ok(verify_result, "dataset verification")
        if args.expected_dataset_id is not None and isinstance(verify_result, dict):
            actual_id = verify_result.get("dataset_id")
            if actual_id != args.expected_dataset_id:
                raise RuntimeError(
                    f"Dataset ID mismatch: expected '{args.expected_dataset_id}', found '{actual_id}'."
                )
        print(json.dumps(verify_result, indent=2, ensure_ascii=False, default=str), flush=True)

    if do_export:
        mark("bundle export")
        from roadcls.bundle import export_bundle

        progress.info(f"Exporting dataset bundle from {args.data_dir} -> {args.export_bundle}")
        export_result = export_bundle(args.data_dir, args.export_bundle, progress=progress)
        _assert_result_ok(export_result, "bundle export")
        print(json.dumps(export_result, indent=2, ensure_ascii=False, default=str), flush=True)

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    mode = parser.add_argument_group("Mode options")
    mode.add_argument("--env-only", action="store_true", help="Only set up and verify .venv, then exit.")
    mode.add_argument("--data-only", action="store_true", help="Skip environment setup and run data steps only.")
    mode.add_argument("--verify-data", action="store_true", help="Verify manifest, hashes, and image readability.")
    mode.add_argument("--prepare", action="store_true", help="Prepare dataset from AIHub / RDD2022 sources.")
    mode.add_argument("--export-bundle", type=Path, metavar="PATH", help="Export prepared dataset bundle archive.")
    mode.add_argument("--import-dataset", type=Path, metavar="PATH", help="Import prepared dataset bundle archive.")
    mode.add_argument("--expected-dataset-id", type=str, metavar="ID", help="Expected dataset ID when importing/verifying.")
    mode.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)

    env = parser.add_argument_group("Environment options")
    env.add_argument(
        "--torch-backend",
        default="auto",
        help="auto (driver + Python wheel detection), cpu, or a CUDA tag such as cu128.",
    )
    env.add_argument(
        "--python",
        dest="python_choice",
        help="Interpreter for a new .venv: version such as 3.12 or path to python executable.",
    )
    env.add_argument(
        "--recreate-venv",
        action="store_true",
        help="Delete and rebuild .venv (required when switching Python version).",
    )
    env.add_argument(
        "--upgrade",
        action="store_true",
        help="Upgrade PyTorch/torchvision and requirements inside existing .venv.",
    )
    env.add_argument(
        "--with-jupyter",
        action="store_true",
        help="Also install notebook/visualization packages from requirements-notebooks.txt.",
    )
    env.add_argument(
        "--no-cache-dir",
        action="store_true",
        help="Pass --no-cache-dir to pip install commands.",
    )
    env.add_argument(
        "--pip-cache-dir",
        type=Path,
        help="Explicit pip cache directory passed via --cache-dir.",
    )
    env.add_argument(
        "--prefetch-model",
        action="store_true",
        help="Prefetch google/vit-base-patch16-224 weights inside .venv after verification.",
    )

    data = parser.add_argument_group("Data options")
    data.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Prepared dataset root directory.",
    )
    data.add_argument("--workers", type=int, default=0, help="Local image workers (0: auto, capped at 8; 1: serial).")
    data.add_argument("--no-prefetch", action="store_true", help="Disable download/local-processing overlap.")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("-v", "--verbose", action="store_true", help="Show detailed cache and file logs.")
    output.add_argument("-q", "--quiet", action="store_true", help="Suppress intermediate data progress; keep results and errors.")
    data.add_argument("--aihub-labels-dir", type=Path, help="Directory containing AIHub annotation ZIPs.")
    data.add_argument("--aihub-zips-dir", type=Path, help="Directory containing AIHub raw image ZIPs/TARs.")
    data.add_argument(
        "--aihub-filekeys",
        action="append",
        default=None,
        help="AIHub filekey(s) to download/process (comma-separated or repeated).",
    )
    data.add_argument("--aihub-stage", type=int, help="AIHub download stage preset (1..4).")
    data.add_argument("--rdd-dir", type=Path, help="Local RDD2022 dataset directory.")
    data.add_argument("--rdd-download", action="store_true", help="Download RDD2022 via Kaggle if missing.")
    data.add_argument("--seed", type=int, default=123, help="Random seed for deterministic split/sampling.")
    data.add_argument("--min-pothole-area", type=float, help="Minimum pothole bbox area ratio (0..1).")
    data.add_argument("--max-per-drive", type=int, help="Maximum sampled frames per AIHub drive.")
    data.add_argument("--short-side", type=int, default=448, help="Target resized JPEG short side in pixels.")
    data.add_argument("--jpeg-quality", type=int, default=92, help="Output JPEG quality (1..100).")
    data.add_argument("--upscale-small", action="store_true", help="Upscale images smaller than --short-side.")
    data.add_argument("--force-stage", action="store_true", help="Re-run preparation stages ignoring cached stage markers.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        validate_backend(args.torch_backend)
        args.aihub_filekeys = _parse_filekeys(args.aihub_filekeys)
    except ValueError as exc:
        parser.error(str(exc))

    if args.workers < 0:
        parser.error("--workers must be >= 0")
    if args.env_only and args.data_only:
        parser.error("--env-only and --data-only cannot be combined")
    if args.no_cache_dir and args.pip_cache_dir is not None:
        parser.error("--no-cache-dir and --pip-cache-dir cannot be combined")
    if args.env_only and _has_explicit_data_action(args):
        parser.error("--env-only cannot be combined with data actions (--prepare/--verify-data/--import-dataset/--export-bundle)")
    if args.import_dataset is not None and (args.prepare or _has_data_source_options(args)):
        parser.error("--import-dataset cannot be combined with --prepare or raw data source options")

    # Resolve paths against caller's CWD before any delegated subprocess executes under ROOT.
    args.data_dir = args.data_dir.resolve()
    args.export_bundle = _resolve_optional_path(args.export_bundle)
    args.import_dataset = _resolve_optional_path(args.import_dataset)
    args.aihub_labels_dir = _resolve_optional_path(args.aihub_labels_dir)
    args.aihub_zips_dir = _resolve_optional_path(args.aihub_zips_dir)
    args.rdd_dir = _resolve_optional_path(args.rdd_dir)
    args.pip_cache_dir = _resolve_optional_path(args.pip_cache_dir)

    step_holder = ["environment setup"]

    def set_step(name: str) -> None:
        step_holder[0] = name

    try:
        if not args.data_only:
            state = setup_environment(
                ENV_ROOT,
                backend=args.torch_backend,
                python_choice=args.python_choice,
                recreate_venv=args.recreate_venv,
                upgrade=args.upgrade,
                with_jupyter=args.with_jupyter,
                no_cache_dir=args.no_cache_dir,
                pip_cache_dir=args.pip_cache_dir,
                prefetch_model=args.prefetch_model,
            )
            _print_env_summary(state)
            if args.env_only:
                return 0

        manifest_exists = (args.data_dir / "manifest.csv").is_file()
        has_explicit = _has_explicit_data_action(args)
        if not has_explicit and not manifest_exists:
            auto_tar = _find_existing_dataset_tar(args.data_dir, ROOT)
            if auto_tar is not None:
                print(
                    f"Detected existing dataset bundle: {auto_tar} -> importing into {args.data_dir}",
                    flush=True,
                )
                args.import_dataset = auto_tar
                has_explicit = True
            elif args.data_only:
                set_step("data initialization")
                raise RuntimeError(
                    f"No dataset manifest found at {args.data_dir / 'manifest.csv'} and no dataset bundle (.tar) was detected. "
                    "Pass `--prepare` (with source flags) or `--import-dataset <PATH>`."
                )
            else:
                _print_next_steps(args.data_dir)
                return 0

        venv_py = venv_python_path(ROOT)
        if not args.in_process and not _running_in_venv(ROOT) and venv_py.is_file():
            set_step("delegated data execution in .venv")
            delegated_cmd = [str(venv_py), str(Path(__file__).resolve()), *_build_delegated_data_args(args)]
            proc = subprocess.run(delegated_cmd, cwd=ROOT, check=False)
            return proc.returncode if proc.returncode != 0 else 0

        return _execute_data_actions(args, set_step)

    except subprocess.CalledProcessError as exc:
        print(
            f"[ERROR] Step '{step_holder[0]}' failed (exit {exc.returncode}): {exc.cmd}\n"
            "Remediation: inspect the command output above, check `.venv` with `python build.py --env-only`, "
            "or verify data inputs.",
            file=sys.stderr,
        )
        return exc.returncode if exc.returncode > 0 else 1
    except (ImportError, ModuleNotFoundError) as exc:
        venv_py = venv_python_path(ROOT)
        hint = (
            "Run `python build.py --env-only` first so `.venv` dependencies are installed."
            if not venv_py.is_file()
            else f"Verify `roadcls` modules and `.venv` packages at {venv_py}."
        )
        print(
            f"[ERROR] Step '{step_holder[0]}' failed due to missing module/dependency: {exc}\n"
            f"Remediation: {hint}",
            file=sys.stderr,
        )
        return 1
    except (OSError, RuntimeError, ValueError, URLError) as exc:
        print(
            f"[ERROR] Step '{step_holder[0]}' failed: {exc}\n"
            "Remediation: address the cause above and rerun `python build.py`.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print(f"[ERROR] Interrupted during '{step_holder[0]}'.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())

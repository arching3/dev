"""Bounded sequential acquisition overlapping one local processing stage."""
from __future__ import annotations

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path

from roadcls import aihub_client as client


def ordered_map(function, items, workers):
    """Bound memory and preserve submission order regardless of completion order."""
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="prepare") as pool:
        pending = deque()
        try:
            for _ in range(workers * 2):
                item = next(iterator, None)
                if item is None:
                    break
                pending.append(pool.submit(function, item))
            while pending:
                yield pending.popleft().result()
                item = next(iterator, None)
                if item is not None:
                    pending.append(pool.submit(function, item))
        finally:
            for future in pending:
                future.cancel()


def pipeline(items, acquire, *, can_prefetch, on_close=None):
    """Yield in order; retain at most current and next acquisition.

    The caller owns local processing between yields. No producer queue can grow
    behind it. Closing the generator joins the sole outstanding download.
    """
    items = list(items)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="download") as pool:
        pending = None
        try:
            for index, item in enumerate(items):
                result = pending.result() if pending is not None else acquire(item)
                pending = None
                if index + 1 < len(items) and can_prefetch(item, items[index + 1]):
                    pending = pool.submit(acquire, items[index + 1])
                yield item, result
        finally:
            if on_close is not None:
                on_close()
            if pending is not None:
                pending.cancel()


def _valid_zip(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as zf:
            return bool(zf.namelist()) and zf.testzip() is None
    except (OSError, EOFError, zipfile.BadZipFile):
        return False


def ensure_annotations(remotes, root: Path, get_key, progress):
    """Reconcile each expected archive, even when a subset already exists."""
    root.mkdir(parents=True, exist_ok=True)
    markers = root / ".done"
    markers.mkdir(exist_ok=True)
    remotes = list(remotes)
    existing = sorted(root.rglob("*.zip"))
    key = None
    progress.stage(f"AIHub annotation cache: {len(remotes)} expected archives")
    for index, remote in enumerate(remotes, 1):
        marker = markers / str(remote.filekey)
        candidates = []
        if marker.is_file():
            try:
                for rel in json.loads(marker.read_text(encoding="utf-8"))["outputs"]:
                    path = (root / rel).resolve()
                    if path.is_relative_to(root.resolve()):
                        candidates.append(path)
            except (OSError, ValueError, TypeError, KeyError):
                pass  # Legacy 'ok' markers are hints, never proof of completion.
        if not candidates:
            matches = [p for p in existing if p.name == Path(remote.path).name]
            exact = [p for p in matches if p.as_posix().endswith(remote.path)]
            unique_name = sum(Path(r.path).name == Path(remote.path).name for r in remotes) == 1
            candidates = exact or (matches if unique_name and len(matches) == 1 else [])
        progress.info(f"[{index}/{len(remotes)}] annotation filekey={remote.filekey} {remote.path}")
        if candidates and all(_valid_zip(p) for p in candidates):
            progress.info("  verified local archive; skipping download")
            continue
        if key is None:
            key = get_key()
        ok, free = client.check_disk_space(root, max(1, int(remote.size_bytes * 2.5)))
        if not ok:
            raise OSError(f"Insufficient disk space for {remote.path}: available {client.human_bytes(free)}")
        target = root / f"download_{remote.filekey}.tar"
        client.download_tar(remote, key, target, progress=progress)
        outputs = client.extract_and_merge(target, root, progress=progress)
        zips = [p for p in outputs if p.suffix.lower() == ".zip"]
        if not zips or not all(_valid_zip(p) for p in zips):
            raise RuntimeError(f"Invalid extracted annotation archive: {remote.path}")
        client.atomic_write_text(marker, json.dumps({"outputs": [p.relative_to(root).as_posix() for p in zips]}))
        target.unlink(missing_ok=True)
        existing = sorted(root.rglob("*.zip"))
    return sorted(root.rglob("*.zip"))

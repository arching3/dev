"""AIHub OpenAPI client and safe archive extraction utilities."""

from __future__ import annotations

import ntpath
import os
import re
import shutil
import stat
import tarfile
import tempfile
import time
from http.client import IncompleteRead
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from roadcls.progress import ProgressReporter, ensure_progress

try:
    from roadcls.config import ROOT, atomic_write_text
except ModuleNotFoundError:
    # Allow lightweight CLI scripts (e.g. scripts/aihub.py) to run before torch/.venv is installed.
    ROOT = Path(__file__).resolve().parents[1]

    def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding=encoding,
                newline="",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

DATASET_KEY = 179
API_VERSION = "0.6"
INFO_URL = "https://api.aihub.or.kr/info/{key}.do"
DOWNLOAD_URL = "https://api.aihub.or.kr/down/{ver}/{key}.do?fileSn={filekeys}"
USER_AGENT = "curl/8.0"
DEFAULT_OUT = ROOT / "data" / "aihub"
DEFAULT_TREE_CACHE = ROOT / "scripts" / f"aihub_{DATASET_KEY}_tree.txt"

ENTRY_RE = re.compile(r"^(?P<prefix>.*?)[├└]─(?P<name>.+?)\s*$")
FILE_RE = re.compile(r"^(?P<name>.+?)\s*\|\s*(?P<size>[\d.]+\s*[KMGT]?B)\s*\|\s*(?P<key>\d+)$")
SIZE_RE = re.compile(r"^\s*(?P<number>[\d.]+)\s*(?P<unit>[KMGT]?B)\s*$")
PART_RE = re.compile(r"^(?P<base>.+)\.part(?P<n>\d+)$")
UNITS = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}

_ERROR_PREFIXES = (
    b"<!doctype",
    b"<html",
    b"<?xml",
    b"<error",
    b"{",
    b"[",
    b"error",
    b"invalid",
    b"unauthorized",
    b"forbidden",
)


@dataclass(frozen=True)
class RemoteFile:
    """Metadata entry parsed from the AIHub file tree API."""

    path: str
    size: str
    filekey: int

    @property
    def size_bytes(self) -> float:
        match = SIZE_RE.match(self.size)
        if not match:
            raise ValueError(f"Invalid size format: {self.size!r}")
        return float(match.group("number")) * UNITS[match.group("unit")]


def human_bytes(nbytes: float) -> str:
    """Format byte count into human-readable units."""
    value = float(nbytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def load_api_key(project_root: Path = ROOT) -> str:
    """Load AIHUB_APIKEY strictly from os.environ or project_root/.env."""
    key = os.environ.get("AIHUB_APIKEY", "").strip()
    if key:
        return key
    env_file = Path(project_root) / ".env"
    if env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            name, sep, value = line.partition("=")
            if sep and name.strip() == "AIHUB_APIKEY":
                candidate = value.strip().strip("'\"")
                if candidate:
                    return candidate
    raise RuntimeError(
        "AIHub API key not found. Set AIHUB_APIKEY in the environment or project .env file."
    )


def parse_tree(text: str) -> list[RemoteFile]:
    """Parse AIHub tree text into RemoteFile entries using tree branch indentation."""
    stack: list[tuple[int, str]] = []
    files: list[RemoteFile] = []
    for line in text.splitlines():
        match = ENTRY_RE.match(line)
        if not match:
            continue
        column = len(match.group("prefix"))
        name = match.group("name")
        while stack and stack[-1][0] >= column:
            stack.pop()
        file_match = FILE_RE.match(name)
        if file_match:
            parts = [node_name for _, node_name in stack[2:]] + [file_match.group("name").strip()]
            files.append(
                RemoteFile(
                    path="/".join(parts),
                    size=file_match.group("size").strip(),
                    filekey=int(file_match.group("key")),
                )
            )
        else:
            stack.append((column, name))
    if not files:
        raise RuntimeError("Failed to parse AIHub file tree response.")
    return files


def fetch_tree(
    dataset_key: int = DATASET_KEY,
    *,
    allow_cache: bool = True,
    cache_path: Path | None = None,
    timeout: int = 60,
) -> tuple[str, str, int | None]:
    """Fetch file tree text and report source kind ('api', 'api_error_body', or 'cache')."""
    request = Request(INFO_URL.format(key=dataset_key), headers={"User-Agent": USER_AGENT})
    last_status: int | None = None
    try:
        with urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            last_status = int(status) if status is not None else 200
            text = response.read().decode("utf-8", errors="replace")
        parse_tree(text)
        if cache_path is not None:
            existing = cache_path.read_text(encoding="utf-8") if cache_path.is_file() else None
            if existing != text:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(cache_path, text)
        return text, "api", last_status
    except HTTPError as exc:
        http_code = int(exc.code)
        body = ""
        try:
            raw = exc.read()
            body = raw.decode("utf-8", errors="replace") if raw else ""
        except OSError:
            body = ""
        if body:
            try:
                parse_tree(body)
                return body, "api_error_body", http_code
            except RuntimeError:
                pass
        if allow_cache and cache_path is not None and cache_path.is_file():
            cached = cache_path.read_text(encoding="utf-8")
            parse_tree(cached)
            return cached, "cache", http_code
        raise RuntimeError(f"AIHub file tree API request failed (HTTP {http_code}).") from exc
    except (OSError, RuntimeError, ValueError):
        if allow_cache and cache_path is not None and cache_path.is_file():
            cached = cache_path.read_text(encoding="utf-8")
            parse_tree(cached)
            return cached, "cache", last_status
        raise


def select_files(
    files: Sequence[RemoteFile],
    pattern: str | None = None,
    keys: Sequence[int] | None = None,
) -> list[RemoteFile]:
    """Filter RemoteFile entries by regex pattern and/or explicit filekey list."""
    selected = list(files)
    if pattern:
        regex = re.compile(pattern)
        selected = [f for f in selected if regex.search(f.path)]
    if keys:
        wanted = {int(k) for k in keys}
        known = {f.filekey for f in files}
        missing = sorted(wanted - known)
        if missing:
            raise ValueError(f"Unknown AIHub filekeys not in tree: {missing}")
        selected = [f for f in selected if f.filekey in wanted]
    return selected


def check_disk_space(path: Path, required_bytes: int) -> tuple[bool, int]:
    """Check free disk space on the nearest existing ancestor of path."""
    if required_bytes < 0:
        raise ValueError("required_bytes must be non-negative.")
    probe = Path(path).resolve()
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    usage = shutil.disk_usage(probe)
    return (usage.free >= required_bytes, int(usage.free))


def _looks_like_text_error(path: Path) -> bool:
    """Return True if path begins with HTML, JSON, XML, or plain-text error signatures."""
    if not path.is_file():
        return False
    with open(path, "rb") as fh:
        head = fh.read(4096)
    if not head:
        return True
    stripped = head.lstrip().lower()
    if any(stripped.startswith(prefix) for prefix in _ERROR_PREFIXES):
        return True
    # Small payloads under 1 MB with no NUL bytes and only printable UTF-8 text are non-tar errors.
    if path.stat().st_size < 1024 * 1024 and b"\x00" not in head:
        try:
            head.decode("utf-8")
            return True
        except UnicodeDecodeError:
            return False
    return False


def _validate_tar_payload(path: Path, remote_path: str) -> None:
    """Verify downloaded payload is a valid tar archive rather than an API error body."""
    if not path.is_file() or path.stat().st_size == 0:
        if path.exists():
            path.unlink()
        raise RuntimeError(f"Downloaded tar is empty ({remote_path}).")

    size = path.stat().st_size
    if _looks_like_text_error(path) or not tarfile.is_tarfile(path):
        preview = ""
        if size < 1024 * 1024:
            preview = path.read_text("utf-8", errors="replace")[:300].strip()
        path.unlink()
        detail = f": {preview}" if preview else ""
        raise RuntimeError(f"Download response is not a valid tar archive ({remote_path}){detail}")

    try:
        with tarfile.open(path, "r:*") as tf:
            tf.getmembers()
    except (tarfile.TarError, EOFError, OSError) as exc:
        path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded tar archive is corrupt or truncated ({remote_path}): {exc}") from exc


def download_tar(
    remote: RemoteFile,
    api_key: str,
    dest: Path,
    *,
    dataset_key: int = DATASET_KEY,
    timeout: int = 120,
    progress: ProgressReporter | None = None,
    retries: int = 5,
    retry_delay: float = 2.0,
    cancel_event=None,
) -> Path:
    """Reuse completed archives; retry transient errors using the on-disk Range offset."""
    reporter = ensure_progress(progress)
    dest = Path(dest)
    if dest.is_file() and tarfile.is_tarfile(dest):
        try:
            _validate_tar_payload(dest, remote.path)
        except RuntimeError:
            pass
        else:
            reporter.info(f"Reusing completed TAR: {dest.name}")
            return dest
    for attempt in range(retries + 1):
        try:
            return _download_tar_attempt(remote, api_key, dest, dataset_key=dataset_key,
                                         timeout=timeout, progress=reporter, cancel_event=cancel_event)
        except HTTPError as exc:
            if exc.code not in {408, 429, 500, 502, 503, 504}:
                raise RuntimeError(f"AIHub download failed (HTTP {exc.code}) for {remote.path}") from exc
            error = exc
            exc.close()
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            error = exc
        if attempt == retries:
            raise RuntimeError(f"AIHub download failed after {attempt + 1} attempts: {remote.path}") from error
        delay = min(60.0, retry_delay * 2 ** attempt)
        reporter.warn(f"Retry {attempt + 1}/{retries}: {remote.path}; {type(error).__name__}; wait {delay:g}s, then resume")
        if cancel_event is not None:
            if cancel_event.wait(delay):
                raise InterruptedError("AIHub download cancelled; partial transfer retained")
        else:
            time.sleep(delay)
    raise AssertionError("unreachable")


def _download_tar_attempt(
    remote: RemoteFile, api_key: str, dest: Path, *, dataset_key: int,
    timeout: int, progress: ProgressReporter, cancel_event=None,
) -> Path:
    """Download a single AIHub filekey tar with HTTP Range resume and error-body rejection."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(f"{dest.name}.part")

    # Migrate any existing partial dest file (non-error) to .part so Range resume continues cleanly.
    if not part_path.exists() and dest.exists() and dest.stat().st_size > 0:
        if _looks_like_text_error(dest):
            dest.unlink()
        else:
            os.replace(dest, part_path)

    url = DOWNLOAD_URL.format(ver=API_VERSION, key=dataset_key, filekeys=remote.filekey)
    done = part_path.stat().st_size if part_path.exists() else 0
    headers = {"apikey": api_key, "User-Agent": USER_AGENT}
    if done > 0:
        headers["Range"] = f"bytes={done}-"

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("AIHub download cancelled; partial transfer retained")
    try:
        response = urlopen(Request(url, headers=headers), timeout=timeout)
    except HTTPError as exc:
        if exc.code == 416 and part_path.exists():
            _validate_tar_payload(part_path, remote.path)
            os.replace(part_path, dest)
            return dest
        if exc.code in {408, 429, 500, 502, 503, 504}:
            raise
        try:
            body = exc.read().decode("utf-8", errors="replace")[:300].strip()
        except OSError:
            body = ""
        raise RuntimeError(
            f"AIHub download failed (HTTP {exc.code}) for {remote.path}"
            + (f": {body}" if body else "")
        ) from exc

    with response:
        content_type = (response.headers.get("Content-Type") or "").lower()
        if any(tok in content_type for tok in ("text/html", "application/json", "text/plain")):
            preview = response.read(512).decode("utf-8", errors="replace").strip()
            part_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"AIHub download returned {content_type!r} instead of tar ({remote.path}): {preview}"
            )

        if done > 0 and response.status != 206:
            done = 0

        content_length = response.headers.get("Content-Length")
        remaining = int(content_length) if content_length and content_length.isdigit() else None
        if remaining is not None and remaining > 0:
            ok, free = check_disk_space(part_path.parent, remaining)
            if not ok:
                raise OSError(
                    f"Insufficient disk space to download {remote.path}: "
                    f"need {human_bytes(remaining)}, available {human_bytes(free)}"
                )

        total = (remaining + done) if remaining is not None else None
        with progress.bar(
                total=total,
                initial=done,
                unit="B",
                unit_scale=True,
                desc=Path(remote.path).name,
                leave=False,
            ) as bar:
            with open(part_path, "ab" if done > 0 else "wb") as fh:
                received = 0
                while chunk := response.read(1 << 20):
                    fh.write(chunk)
                    received += len(chunk)
                    bar.update(len(chunk))
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("AIHub download cancelled; partial transfer retained")
                if remaining is not None and received != remaining:
                    raise ConnectionError(f"Incomplete AIHub transfer: {received}/{remaining} bytes")

    _validate_tar_payload(part_path, remote.path)
    os.replace(part_path, dest)
    return dest


def _validate_archive_member_path(member_name: str, out_root: Path) -> Path | None:
    """Validate an archive member path stays strictly inside out_root; return dest or None for '.'."""
    if not member_name or "\x00" in member_name:
        raise ValueError(f"Unsafe archive member name: {member_name!r}")
    if member_name.startswith(("/", "\\")):
        raise ValueError(f"Absolute archive member path rejected: {member_name!r}")
    if ntpath.splitdrive(member_name)[0] or PureWindowsPath(member_name).drive or PurePosixPath(member_name).is_absolute():
        raise ValueError(f"Drive-prefixed or absolute archive member path rejected: {member_name!r}")

    segments = [seg for seg in re.split(r"[/\\]+", member_name) if seg]
    for seg in segments:
        if seg == ".." or ":" in seg:
            raise ValueError(f"Path traversal or unsafe segment rejected: {member_name!r}")

    clean_parts = [seg for seg in segments if seg != "."]
    if not clean_parts:
        return None
    dest = out_root.joinpath(*clean_parts)
    resolved = dest.resolve()
    if resolved == out_root or not resolved.is_relative_to(out_root):
        raise ValueError(f"Archive member escapes destination directory: {member_name!r}")
    return dest


def _assert_no_symlink_ancestors(dest: Path, out_root: Path) -> None:
    """Verify no existing ancestor directory between out_root and dest is a symlink."""
    cur = dest.parent
    while cur != out_root:
        if cur.is_symlink():
            raise ValueError(f"Symlink ancestor directory rejected during extraction: {cur}")
        if cur.parent == cur:
            break
        cur = cur.parent


def _validate_tar_link_target(member: tarfile.TarInfo, dest: Path, out_root: Path) -> Path:
    """Validate symlink or hardlink target does not escape out_root."""
    linkname = member.linkname
    if not linkname or "\x00" in linkname:
        raise ValueError(f"Empty or invalid link target in tar: {member.name!r}")
    if linkname.startswith(("/", "\\")) or ntpath.splitdrive(linkname)[0] or PureWindowsPath(linkname).drive:
        raise ValueError(f"Unsafe absolute/drive link target rejected: {member.name!r} -> {linkname!r}")

    if member.islnk():
        target = _validate_archive_member_path(linkname, out_root)
        if target is None:
            raise ValueError(f"Invalid hardlink target rejected: {member.name!r} -> {linkname!r}")
        return target

    # Symlink target is relative to the symlink's parent directory.
    link_parts = [seg for seg in re.split(r"[/\\]+", linkname) if seg]
    if any(":" in seg for seg in link_parts):
        raise ValueError(f"Unsafe symlink target rejected: {member.name!r} -> {linkname!r}")
    resolved_target = (dest.parent.joinpath(*link_parts)).resolve()
    if not resolved_target.is_relative_to(out_root):
        raise ValueError(f"Symlink escapes destination directory: {member.name!r} -> {linkname!r}")
    return resolved_target


def safe_extract_tar(tar_path: Path, out_dir: Path, *, progress: ProgressReporter | None = None) -> list[Path]:
    """Extract a tar archive into out_dir while strictly rejecting path traversal and escaping links."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_root = out_dir.resolve()

    extracted: list[Path] = []
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        validated: list[tuple[tarfile.TarInfo, Path | None]] = []

        # Validate every member before writing anything to disk.
        for member in members:
            if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                raise ValueError(f"Special device/FIFO tar entry rejected: {member.name!r}")
            dest = _validate_archive_member_path(member.name, out_root)
            if member.issym() or member.islnk():
                if dest is None:
                    raise ValueError(f"Link targeting root directory rejected: {member.name!r}")
                _validate_tar_link_target(member, dest, out_root)
            validated.append((member, dest))

        for member, dest in ensure_progress(progress).track(validated, desc="Extract TAR entries"):
            if dest is None:
                continue
            if member.isdir():
                _assert_no_symlink_ancestors(dest / "_probe", out_root)
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            _assert_no_symlink_ancestors(dest, out_root)
            if not dest.resolve().is_relative_to(out_root):
                raise ValueError(f"Resolved path escapes destination directory: {member.name!r}")

            if member.isfile():
                src_fh = tf.extractfile(member)
                if src_fh is None:
                    raise ValueError(f"Unable to read tar member payload: {member.name!r}")
                with src_fh, open(dest, "wb") as out_fh:
                    _copy_progress(src_fh, out_fh, progress, "Extract payload", member.size)
                extracted.append(dest)
            elif member.islnk():
                target = _validate_tar_link_target(member, dest, out_root)
                if target.exists():
                    if dest.exists():
                        dest.unlink()
                    os.link(target, dest)
                    extracted.append(dest)
            elif member.issym():
                _validate_tar_link_target(member, dest, out_root)
                if dest.exists() or dest.is_symlink():
                    dest.unlink()
                os.symlink(member.linkname, dest)
                extracted.append(dest)
    return extracted


def safe_extract_zip(
    zip_path: Path,
    out_dir: Path,
    members: Sequence[str] | None = None,
    progress: ProgressReporter | None = None,
) -> list[Path]:
    """Extract zip members into out_dir after validating all paths against out_dir.resolve()."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_root = out_dir.resolve()

    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        if members is None:
            infos = zf.infolist()
        else:
            infos = [zf.getinfo(name) for name in members]

        validated: list[tuple[zipfile.ZipInfo, Path | None]] = []
        for info in infos:
            dest = _validate_archive_member_path(info.filename, out_root)
            mode = (info.external_attr >> 16) & 0o170000
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symlink entry in zip archive rejected: {info.filename!r}")
            validated.append((info, dest))

        for info, dest in ensure_progress(progress).track(validated, desc="Extract ZIP entries"):
            if dest is None:
                continue
            if info.is_dir():
                _assert_no_symlink_ancestors(dest / "_probe", out_root)
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            _assert_no_symlink_ancestors(dest, out_root)
            if not dest.resolve().is_relative_to(out_root):
                raise ValueError(f"Resolved zip member escapes destination directory: {info.filename!r}")
            with zf.open(info, "r") as src_fh, open(dest, "wb") as out_fh:
                _copy_progress(src_fh, out_fh, progress, "Extract payload", info.file_size)
            extracted.append(dest)
    return extracted


def merge_part_files(src_dir: Path, out_dir: Path, *, progress: ProgressReporter | None = None) -> list[Path]:
    """Concatenate <name>.part<N> chunks in numeric order into out_dir and move regular files."""
    src_root = Path(src_dir).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    part_groups: dict[Path, list[tuple[int, Path]]] = {}
    plain_files: dict[Path, Path] = {}

    for item in sorted(src_root.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(src_root)
        match = PART_RE.match(item.name)
        if match:
            target_rel = rel.with_name(match.group("base"))
            part_num = int(match.group("n"))
            part_groups.setdefault(target_rel, []).append((part_num, item))
        else:
            plain_files[rel] = item

    overlap = set(part_groups) & set(plain_files)
    if overlap:
        raise ValueError(f"Ambiguous split and non-split files for same target: {sorted(map(str, overlap))}")

    results: list[Path] = []
    for rel, parts in ensure_progress(progress).track(sorted(part_groups.items()), desc="Merge split archives"):
        final = (out_root / rel).resolve()
        if not final.is_relative_to(out_root):
            raise ValueError(f"Merged target escapes output directory: {rel}")
        final.parent.mkdir(parents=True, exist_ok=True)
        seen_nums = [n for n, _ in parts]
        if len(seen_nums) != len(set(seen_nums)):
            raise ValueError(f"Duplicate part numbers found for {rel}: {sorted(seen_nums)}")
        with tempfile.NamedTemporaryFile(dir=final.parent, prefix=f".{final.name}_", suffix=".tmp", delete=False) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            try:
                for _, part_path in sorted(parts, key=lambda pair: pair[0]):
                    with open(part_path, "rb") as src_fh:
                        _copy_progress(src_fh, tmp_fh, progress, f"Merge {part_path.name}", part_path.stat().st_size)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
            except Exception:
                tmp_fh.close()
                tmp_path.unlink(missing_ok=True)
                raise
        os.replace(tmp_path, final)
        results.append(final)

    for rel, src_file in sorted(plain_files.items()):
        final = (out_root / rel).resolve()
        if not final.is_relative_to(out_root):
            raise ValueError(f"Moved file escapes output directory: {rel}")
        final.parent.mkdir(parents=True, exist_ok=True)
        if src_file.resolve() != final:
            if final.exists():
                final.unlink()
            shutil.move(str(src_file), str(final))
        results.append(final)

    return results


def extract_and_merge(tar_path: Path, out_dir: Path, *, progress: ProgressReporter | None = None) -> list[Path]:
    """Safely extract tar_path into a temporary workspace and merge .partN chunks into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".aihub_extract_") as tmp:
        tmp_path = Path(tmp)
        safe_extract_tar(tar_path, tmp_path, progress=progress)
        return merge_part_files(tmp_path, out_dir, progress=progress)


def _copy_progress(source, target, progress, description, total):
    reporter = ensure_progress(progress)
    if total < 16 * 1024 * 1024 and not reporter.is_verbose:
        shutil.copyfileobj(source, target, 1 << 20)
        return
    with reporter.bar(total=total, desc=description, unit="B", unit_scale=True, position=2) as bar:
        while chunk := source.read(1 << 20):
            target.write(chunk)
            bar.update(len(chunk))

"""Thread-safe progress bar and verbosity-aware console logging utilities.

Zero heavy dependencies (stdlib + optional tqdm) so build.py and scripts/aihub.py
can import this module even outside a full ML virtual environment.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

try:
    from tqdm import tqdm as _tqdm  # type: ignore[import-not-found]
except ImportError:
    _tqdm = None


_PRINT_LOCK = threading.RLock()


def default_worker_count(workers: int | None = None, *, cap: int = 8) -> int:
    """Resolve worker thread count (0 or None -> auto CPU-based up to cap)."""
    if workers is None or workers <= 0:
        cpu = os.cpu_count() or 2
        return max(1, min(cap, cpu))
    return max(1, int(workers))


def _format_qty(value: float, unit: str, unit_scale: bool) -> str:
    if not unit_scale:
        if float(value).is_integer():
            return f"{int(value)}{unit}"
        return f"{value:.1f}{unit}"
    v = float(value)
    for prefix in ("", "K", "M", "G", "T"):
        if abs(v) < 1024.0:
            if prefix == "":
                return f"{v:.0f}{unit}"
            return f"{v:.1f}{prefix}{unit}"
        v /= 1024.0
    return f"{v:.1f}P{unit}"


class _NullBar:
    """No-op progress bar handle used in quiet mode."""

    def update(self, n: int | float = 1) -> None:
        return None

    def set_postfix_str(self, s: str, refresh: bool = True) -> None:
        return None

    def set_description(self, desc: str, refresh: bool = True) -> None:
        return None

    def close(self) -> None:
        return None


class _LineBar:
    """Clean periodic line-based progress bar for non-TTY logs or environments without tqdm."""

    def __init__(
        self,
        *,
        total: int | float | None,
        initial: int | float,
        desc: str,
        unit: str,
        unit_scale: bool,
        stream: Any,
        min_interval: float = 4.0,
    ) -> None:
        self.total = total
        self.n = float(initial)
        self._initial = float(initial)
        self.desc = desc
        self.unit = unit
        self.unit_scale = unit_scale
        self.stream = stream
        self.min_interval = min_interval
        self._start = time.monotonic()
        self._last_emit = self._start
        self._last_pct = -1
        self._postfix = ""
        self._closed = False
        self._emit(force=True)

    def _emit(self, *, force: bool = False) -> None:
        now = time.monotonic()
        pct = int((self.n / self.total) * 100) if (self.total and self.total > 0) else -1
        if not force:
            time_ok = (now - self._last_emit) >= self.min_interval
            pct_ok = pct >= 0 and (pct - self._last_pct) >= 10
            if not (time_ok or pct_ok):
                return
        self._last_emit = now
        if pct >= 0:
            self._last_pct = pct
        elapsed = max(0.001, now - self._start)
        rate = (self.n - self._initial) / elapsed
        cur_str = _format_qty(self.n, self.unit, self.unit_scale)
        rate_str = _format_qty(rate, f"{self.unit}/s", self.unit_scale)
        if self.total and self.total > 0:
            tot_str = _format_qty(self.total, self.unit, self.unit_scale)
            pct_clamped = min(100.0, (self.n / self.total) * 100.0)
            eta = max(0, self.total - self.n) / rate if rate > 0 else 0
            msg = f"  {self.desc}: {cur_str}/{tot_str} ({pct_clamped:.1f}%, {rate_str}, elapsed {elapsed:.0f}s, ETA {eta:.0f}s)"
        else:
            msg = f"  {self.desc}: {cur_str} ({rate_str})"
        if self._postfix:
            msg += f" [{self._postfix}]"
        with _PRINT_LOCK:
            print(msg, file=self.stream, flush=True)

    def update(self, n: int | float = 1) -> None:
        if self._closed:
            return
        self.n += float(n)
        self._emit(force=False)

    def set_postfix_str(self, s: str, refresh: bool = True) -> None:
        self._postfix = str(s)

    def set_description(self, desc: str, refresh: bool = True) -> None:
        self.desc = str(desc)

    def close(self) -> None:
        if not self._closed:
            self._emit(force=True)
            self._closed = True


class _TqdmBarWrapper:
    """Thin thread-safe wrapper around tqdm."""

    def __init__(self, bar: Any) -> None:
        self._bar = bar
        self._closed = False

    def update(self, n: int | float = 1) -> None:
        if not self._closed:
            with _PRINT_LOCK:
                self._bar.update(n)

    def set_postfix_str(self, s: str, refresh: bool = True) -> None:
        if not self._closed:
            with _PRINT_LOCK:
                self._bar.set_postfix_str(s, refresh=refresh)

    def set_description(self, desc: str, refresh: bool = True) -> None:
        if not self._closed:
            with _PRINT_LOCK:
                self._bar.set_description(desc, refresh=refresh)

    def close(self) -> None:
        if not self._closed:
            with _PRINT_LOCK:
                self._bar.close()
                self._closed = True


class ProgressReporter:
    """Thread-safe progress and structured stage logger.

    verbosity:
      0 -> quiet (suppress stage/info logs and progress bars; warnings/errors only)
      1 -> normal (stage headers, [i/N] item progress, progress bars, summaries)
      2 -> verbose (normal + per-file cache hits, part merges, exclusion breakdowns)
    """

    def __init__(self, verbosity: int = 1, stream: Any | None = None) -> None:
        self.verbosity = max(0, int(verbosity))
        self.stream = stream if stream is not None else sys.stderr
        self._is_tty = bool(getattr(self.stream, "isatty", lambda: False)())

    @property
    def enabled(self) -> bool:
        return self.verbosity >= 1

    @property
    def is_verbose(self) -> bool:
        return self.verbosity >= 2

    def _write_line(self, message: str) -> None:
        with _PRINT_LOCK:
            if _tqdm is not None and self._is_tty:
                _tqdm.write(message, file=self.stream)
            else:
                print(message, file=self.stream, flush=True)

    def stage(self, title: str) -> None:
        if self.verbosity >= 1:
            self._write_line(f"\n==> {title}")

    def info(self, message: str) -> None:
        if self.verbosity >= 1:
            self._write_line(message)

    def detail(self, message: str) -> None:
        if self.verbosity >= 2:
            self._write_line(f"    {message}")

    def warn(self, message: str) -> None:
        self._write_line(f"[WARN] {message}")

    def track(self, items: Any, *, desc: str, total: int | None = None, unit: str = "files") -> Iterator[Any]:
        if total is None and hasattr(items, "__len__"):
            total = len(items)
        with self.bar(total=total, desc=desc, unit=unit, position=1) as bar:
            for item in items:
                yield item
                bar.update(1)

    @contextmanager
    def bar(
        self,
        *,
        total: int | float | None = None,
        initial: int | float = 0,
        desc: str = "",
        unit: str = "it",
        unit_scale: bool = False,
        position: int = 0,
        leave: bool = False,
    ) -> Iterator[Any]:
        if self.verbosity <= 0:
            yield _NullBar()
            return

        if _tqdm is not None and self._is_tty:
            with _PRINT_LOCK:
                raw_bar = _tqdm(
                    total=total,
                    initial=initial,
                    desc=desc,
                    unit=unit,
                    unit_scale=unit_scale,
                    unit_divisor=1024 if unit == "B" else 1000,
                    position=position,
                    leave=leave,
                    file=self.stream,
                    dynamic_ncols=True,
                    mininterval=0.25,
                )
            handle: Any = _TqdmBarWrapper(raw_bar)
        else:
            handle = _LineBar(
                total=total,
                initial=initial,
                desc=desc,
                unit=unit,
                unit_scale=unit_scale,
                stream=self.stream,
            )

        try:
            yield handle
        finally:
            handle.close()


def ensure_progress(progress: ProgressReporter | None, *, verbosity: int = 1) -> ProgressReporter:
    """Return provided ProgressReporter or construct one with requested verbosity."""
    if progress is not None:
        return progress
    return ProgressReporter(verbosity=verbosity)

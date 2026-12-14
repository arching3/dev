"""ngrok tunnel for the web demo: settings from env/.env, startup, and a large console banner.

Uses the official ngrok Python SDK (`pip install ngrok`), so no separate ngrok CLI is needed.
Secrets (NGROK_AUTHTOKEN) are read from os.environ or the project .env and never printed.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import shutil
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
TRUE_VALUES = {"1", "true", "yes", "on"}
log = logging.getLogger("roadcls.tunnel")


def read_dotenv(project_root: Path = ROOT) -> dict[str, str]:
    """Parse KEY=VALUE pairs from project_root/.env (comments, `export`, quotes allowed)."""
    env_file = Path(project_root) / ".env"
    try:
        content = env_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    values: dict[str, str] = {}
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, sep, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if sep and key.strip() and value:
            values[key.strip()] = value
    return values


@dataclass(frozen=True)
class NgrokSettings:
    enabled: bool
    authtoken: str | None = None
    domain: str | None = None

    @classmethod
    def load(cls, enabled: bool | None = None, project_root: Path = ROOT) -> "NgrokSettings":
        """os.environ takes precedence over .env; an explicit `enabled` (CLI flag) overrides both."""
        dotenv = read_dotenv(project_root)

        def get(name: str) -> str | None:
            value = os.environ.get(name, "").strip() or dotenv.get(name, "").strip()
            return value or None

        if enabled is None:
            enabled = (get("NGROK_ENABLED") or "").lower() in TRUE_VALUES
        return cls(enabled=enabled, authtoken=get("NGROK_AUTHTOKEN"), domain=get("NGROK_DOMAIN"))


def start_tunnel(port: int, settings: NgrokSettings, host: str = "127.0.0.1"):
    """Open an HTTPS ngrok endpoint forwarding to host:port. Returns the SDK listener."""
    if not settings.authtoken:
        raise RuntimeError(
            "NGROK_AUTHTOKEN이 없습니다. .env 또는 환경변수에 설정하세요 "
            "(https://dashboard.ngrok.com/get-started/your-authtoken)."
        )
    try:
        import ngrok
    except ImportError as exc:
        raise RuntimeError("ngrok 패키지가 없습니다: pip install -r requirements-demo.txt") from exc
    target = "localhost" if host in ("0.0.0.0", "::", "") else host
    options = {"authtoken": settings.authtoken}
    if settings.domain:
        options["domain"] = settings.domain
    return ngrok.forward(f"{target}:{port}", **options)


def stop_tunnel(listener) -> None:
    """Close an active ngrok listener cleanly (handles sync close, async close, and ngrok 1.x SDK)."""
    import asyncio
    import inspect

    # In ngrok Python SDK 1.x, Listener.close() is an async coroutine while ngrok.disconnect(url)
    # is the synchronous shutdown API. Prefer disconnect(url) for real SDK Listener instances.
    try:
        import ngrok
        listener_cls = getattr(ngrok, "Listener", None)
        if listener_cls is not None and isinstance(listener, listener_cls):
            url = listener.url() if callable(getattr(listener, "url", None)) else None
            disconnect = getattr(ngrok, "disconnect", None)
            if url and callable(disconnect):
                res = disconnect(url)
                if inspect.isawaitable(res):
                    asyncio.run(res)
                return
    except Exception:  # noqa: BLE001 - fall back to listener.close()
        log.debug("ngrok.disconnect failed; falling back to listener.close()", exc_info=True)

    try:
        close_fn = getattr(listener, "close", None)
        if callable(close_fn):
            res = close_fn()
            if inspect.isawaitable(res):
                asyncio.run(res)
    except Exception:  # noqa: BLE001 - shutdown must not fail on tunnel cleanup
        log.debug("ngrok listener close failed", exc_info=True)


# 5-row block font for the banner title.
_FONT = {
    "N": ["█   █", "██  █", "█ █ █", "█  ██", "█   █"],
    "G": [" ████", "█    ", "█  ██", "█   █", " ████"],
    "R": ["████ ", "█   █", "████ ", "█  █ ", "█   █"],
    "O": [" ███ ", "█   █", "█   █", "█   █", " ███ "],
    "K": ["█   █", "█  █ ", "███  ", "█  █ ", "█   █"],
    "T": ["█████", "  █  ", "  █  ", "  █  ", "  █  "],
    "U": ["█   █", "█   █", "█   █", "█   █", " ███ "],
    "E": ["█████", "█    ", "████ ", "█    ", "█████"],
    "L": ["█    ", "█    ", "█    ", "█    ", "█████"],
    " ": ["   ", "   ", "   ", "   ", "   "],
}


def _big(text: str) -> list[str]:
    return ["  ".join(_FONT[ch][row] for ch in text) for row in range(5)]


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _center(text: str, width: int) -> str:
    gap = max(width - _width(text), 0)
    return " " * (gap // 2) + text + " " * (gap - gap // 2)


def _supports_color(stream) -> bool:
    if os.environ.get("NO_COLOR") or not hasattr(stream, "isatty") or not stream.isatty():
        return False
    if os.name == "nt":
        os.system("")  # enable VT escape processing on the Windows console
    return True


def banner(url: str, local_url: str, *, color: bool = False, width: int | None = None) -> str:
    """Large, framed banner that makes the public tunnel URL impossible to miss in the log."""
    width = width or shutil.get_terminal_size((100, 24)).columns
    title = _big("NGROK TUNNEL") if width >= 80 else _big("NGROK")
    lines = [
        *title,
        "",
        "▶▶▶  PUBLIC URL  ◀◀◀",
        "",
        url,
        "",
        f"local  →  {local_url}",
        "이 주소로 외부에서 웹 시연에 접속합니다 (Ctrl+C로 종료하면 터널도 닫힙니다)",
    ]
    inner = max(_width(line) for line in lines) + 8
    bold, accent, reset = ("\033[1m", "\033[1;30;43m", "\033[0m") if color else ("", "", "")
    out = ["", "█" * (inner + 4), "█" + " " * (inner + 2) + "█"]
    for line in lines:
        padded = _center(line, inner)
        if line == url:
            padded = accent + padded + reset + bold
        out.append(f"█ {bold}{padded}{reset} █")
    out += ["█" + " " * (inner + 2) + "█", "█" * (inner + 4), ""]
    return "\n".join(out)


_ASCII_FALLBACK = str.maketrans({"█": "#", "▶": ">", "◀": "<", "→": ">"})


def announce(url: str, local_url: str) -> None:
    """Print the banner to stderr (uvicorn's log stream) and record the URL in the log."""
    stream = sys.stderr
    text = banner(url, local_url, color=_supports_color(stream))
    try:
        text.encode(getattr(stream, "encoding", None) or "utf-8")
    except (UnicodeEncodeError, LookupError):
        text = text.translate(_ASCII_FALLBACK)  # e.g. cp949 consoles cannot encode block glyphs
    print(text, file=stream, flush=True)
    log.warning("ngrok tunnel URL: %s", url)

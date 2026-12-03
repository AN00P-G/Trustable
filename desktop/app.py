"""Trustable desktop app (Windows / macOS / Linux).

Owns the local classifier server, opens a native dashboard, and can launch
Chromium browsers with the companion extension preloaded (no manual
"Load unpacked" step).

Flow:
    1. If a Trustable server is already answering on the port, reuse it.
    2. Otherwise start the Flask server in a background (daemon) thread and warm
       up the model.
    3. Wait for ``/health`` to go green.
    4. Open a pywebview window (or fall back to the system browser on Linux
       when GTK/Qt bindings are missing).

From the dashboard: pick a browser and click Launch — Chrome/Edge/Brave opens
with ``--load-extension`` pointing at the bundled widget.

Run from a source checkout::

    uv sync --extra desktop
    uv run desktop/app.py
"""

from __future__ import annotations

import os
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

# Force loopback only — never bind the classifier to a public interface.
_raw_host = os.environ.get("TRUSTABLE_HOST", "127.0.0.1").strip() or "127.0.0.1"
HOST = "127.0.0.1" if _raw_host not in {"127.0.0.1", "localhost", "::1"} else (
    "127.0.0.1" if _raw_host == "localhost" else _raw_host
)
if _raw_host not in {"127.0.0.1", "localhost", "::1"}:
    print(
        f"Refusing non-loopback TRUSTABLE_HOST={_raw_host!r}; binding 127.0.0.1",
        flush=True,
    )
PORT = int(os.environ.get("TRUSTABLE_PORT", "8000"))
BASE_URL = f"http://127.0.0.1:{PORT}" if HOST in {"127.0.0.1", "::1"} else f"http://{HOST}:{PORT}"
HEALTH_URL = f"{BASE_URL}/health"
WINDOW_TITLE = "Trustable"


def _src_dir() -> Path:
    """Directory containing server.py / dashboard.py (dev + frozen)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass) / "phishing_src"
    return Path(__file__).resolve().parent.parent / "phishing_agent" / "src"


def _health_ok(timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _start_server() -> None:
    """Import the Flask app, optionally warm the model, and serve (blocking)."""
    src = str(_src_dir())
    if src not in sys.path:
        sys.path.insert(0, src)

    import model_pack  # noqa: WPS433
    import server  # noqa: WPS433  (imports torch/transformers; heavy, lazy on purpose)

    if model_pack.discover_and_apply():
        print("Model pack detected — loading…", flush=True)
        try:
            server.get_explainer()
            print(f"Model ready. Serving dashboard on {BASE_URL}", flush=True)
        except Exception as exc:
            print(f"Model load failed ({exc}); dashboard can reinstall.", flush=True)
    else:
        print(
            "No model pack detected — open the dashboard and choose the "
            f"trustable-model-v{model_pack.read_version()}.tar.gz file "
            "(SHA verified + extracted automatically).",
            flush=True,
        )
        print(f"Serving dashboard on {BASE_URL}", flush=True)
    server.app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True,
        use_reloader=False,
    )


def _ensure_server() -> None:
    """Start the server unless one is already running on the port."""
    if _health_ok(timeout=0.5):
        print(f"Reusing existing Trustable server at {BASE_URL}", flush=True)
        return

    t = threading.Thread(target=_start_server, name="trustable-server", daemon=True)
    t.start()


def _wait_for_health(max_wait: float = 120.0) -> bool:
    """Block until /health responds (server can start without a model pack)."""
    deadline = time.time() + max_wait
    dots = 0
    while time.time() < deadline:
        if _health_ok():
            print("\nServer is up.", flush=True)
            return True
        dots = (dots % 3) + 1
        print("\rWaiting for server" + "." * dots + "   ", end="", flush=True)
        time.sleep(0.5)
    print("\nTimed out waiting for the server.", flush=True)
    return False


def _linux_webview_hint() -> str:
    return (
        "Native window needs a webview backend on Linux.\n"
        "  Arch/Zen:  sudo pacman -S python-gobject webkit2gtk-4.1\n"
        "  Debian/Ubuntu: sudo apt install python3-gi gir1.2-webkit2-4.1\n"
        "Or: uv add --optional desktop PyQt6  (then re-run).\n"
        f"Opening the dashboard in your browser instead: {BASE_URL}"
    )


def _run_browser_fallback() -> int:
    print(_linux_webview_hint(), flush=True)
    try:
        webbrowser.open(BASE_URL)
    except Exception as exc:
        print(f"Could not open browser automatically: {exc}", flush=True)
        print(f"Open {BASE_URL} manually.", flush=True)
    print("Trustable is running. Press Ctrl+C to stop.", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    return 0


def _open_ui() -> int:
    """Open pywebview; fall back to the system browser if backends are missing."""
    try:
        import webview
    except ImportError:
        print("pywebview is not installed. Run: uv sync --extra desktop", flush=True)
        return _run_browser_fallback()

    try:
        webview.create_window(
            WINDOW_TITLE,
            BASE_URL,
            width=1040,
            height=820,
            min_size=(640, 520),
        )
        webview.start()
        return 0
    except Exception as exc:
        # Missing gi / qtpy on Linux is the common case.
        name = type(exc).__name__
        msg = str(exc)
        if (
            "GTK" in msg
            or "QT" in msg
            or "gi" in msg
            or "qtpy" in msg
            or name == "WebViewException"
        ):
            return _run_browser_fallback()
        raise


def main() -> int:
    _ensure_server()
    if not _wait_for_health():
        return 1
    return _open_ui()


if __name__ == "__main__":
    raise SystemExit(main())

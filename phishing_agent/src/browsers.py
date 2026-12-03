"""Discover Chromium-family browsers and launch them with the Trustable extension.

Uses a dedicated ``--user-data-dir`` profile plus ``--load-extension`` so the
sticky widget appears without a manual "Load unpacked" step.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def app_data_dir() -> Path:
    env = os.environ.get("TRUSTABLE_DATA_DIR")
    if env:
        path = Path(env)
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        path = base / "Trustable"
    elif sys.platform == "darwin":
        path = Path.home() / "Library" / "Application Support" / "Trustable"
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        path = Path(xdg) if xdg else Path.home() / ".local" / "share"
        path = path / "trustable"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_path() -> Path:
    return app_data_dir() / "desktop_settings.json"


def load_settings() -> dict[str, Any]:
    path = settings_path()
    if not path.exists():
        return {"selected_browsers": [], "explain_depth": "balanced"}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"selected_browsers": [], "explain_depth": "balanced"}


def save_settings(data: dict[str, Any]) -> dict[str, Any]:
    path = settings_path()
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def extension_dir() -> Path:
    """Locate bundled my_extension (source checkout or PyInstaller)."""
    env = os.environ.get("TRUSTABLE_EXTENSION_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "extension"
        if cand.is_dir():
            return cand
    # phishing_agent/src/browsers.py -> repo_root/my_extension
    return Path(__file__).resolve().parents[2] / "my_extension"


def _which(name: str) -> str | None:
    return shutil.which(name)


def _exists(path: str | Path) -> bool:
    return Path(path).expanduser().exists()


def discover_browsers() -> list[dict[str, Any]]:
    """Return available Chromium-family browsers on this machine."""
    system = platform.system()
    candidates: list[tuple[str, str, list[str]]] = []

    if system == "Darwin":
        candidates = [
            (
                "chrome",
                "Google Chrome",
                [
                    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                ],
            ),
            (
                "edge",
                "Microsoft Edge",
                [
                    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                ],
            ),
            (
                "brave",
                "Brave",
                [
                    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
                ],
            ),
            (
                "chromium",
                "Chromium",
                [
                    "/Applications/Chromium.app/Contents/MacOS/Chromium",
                ],
            ),
        ]
    elif system == "Windows":
        local = os.environ.get("LOCALAPPDATA", "")
        pf = os.environ.get("PROGRAMFILES", r"C:\Program Files")
        pf86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
        candidates = [
            (
                "chrome",
                "Google Chrome",
                [
                    str(Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe"),
                    str(Path(pf86) / "Google" / "Chrome" / "Application" / "chrome.exe"),
                    str(Path(local) / "Google" / "Chrome" / "Application" / "chrome.exe"),
                ],
            ),
            (
                "edge",
                "Microsoft Edge",
                [
                    str(Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
                    str(Path(pf86) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
                ],
            ),
            (
                "brave",
                "Brave",
                [
                    str(
                        Path(pf)
                        / "BraveSoftware"
                        / "Brave-Browser"
                        / "Application"
                        / "brave.exe"
                    ),
                    str(
                        Path(local)
                        / "BraveSoftware"
                        / "Brave-Browser"
                        / "Application"
                        / "brave.exe"
                    ),
                ],
            ),
        ]
    else:
        # Linux / other Unix
        candidates = [
            (
                "chrome",
                "Google Chrome",
                [
                    "google-chrome",
                    "google-chrome-stable",
                    "chrome",
                ],
            ),
            (
                "chromium",
                "Chromium",
                [
                    "chromium",
                    "chromium-browser",
                ],
            ),
            (
                "edge",
                "Microsoft Edge",
                [
                    "microsoft-edge",
                    "microsoft-edge-stable",
                ],
            ),
            (
                "brave",
                "Brave",
                [
                    "brave-browser",
                    "brave",
                ],
            ),
        ]

    found: list[dict[str, Any]] = []
    for key, label, paths in candidates:
        resolved = None
        for p in paths:
            if "/" in p or (os.name == "nt" and ("\\" in p or ":" in p)):
                if _exists(p):
                    resolved = str(Path(p))
                    break
            else:
                w = _which(p)
                if w:
                    resolved = w
                    break
        if resolved:
            found.append({"id": key, "name": label, "path": resolved, "available": True})
    return found


def profile_dir(browser_id: str) -> Path:
    path = app_data_dir() / "profiles" / browser_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def validate_launch_url(url: str | None) -> tuple[bool, str]:
    """Allow only http(s) launch URLs; reject flags and dangerous schemes."""
    if url is None or url == "":
        return True, ""
    u = str(url).strip()
    if not u:
        return True, ""
    if u.startswith("-"):
        return False, "url must not look like a CLI flag"
    lower = u.lower()
    if lower.startswith(("file:", "javascript:", "data:", "vbscript:", "about:")):
        return False, "url scheme not allowed"
    if not (lower.startswith("http://") or lower.startswith("https://")):
        return False, "url must be http or https"
    return True, ""


def launch_browser(browser_id: str, url: str | None = None) -> dict[str, Any]:
    """Launch a browser with the Trustable extension preloaded."""
    browsers = {b["id"]: b for b in discover_browsers()}
    browser = browsers.get(browser_id)
    if not browser:
        return {"ok": False, "error": f"browser not found: {browser_id}"}

    ok, err = validate_launch_url(url)
    if not ok:
        return {"ok": False, "error": err}

    ext = extension_dir()
    if not (ext / "manifest.json").exists():
        return {"ok": False, "error": f"extension missing at {ext}"}

    profile = profile_dir(browser_id)
    cmd = [
        browser["path"],
        f"--user-data-dir={profile}",
        f"--load-extension={ext}",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    if url:
        cmd.append(url)

    try:
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        return {"ok": False, "error": str(exc)}

    settings = load_settings()
    selected = list(settings.get("selected_browsers") or [])
    if browser_id not in selected:
        selected.append(browser_id)
        settings["selected_browsers"] = selected
        save_settings(settings)

    return {
        "ok": True,
        "browser": browser,
        "profile": str(profile),
        "extension": str(ext),
    }

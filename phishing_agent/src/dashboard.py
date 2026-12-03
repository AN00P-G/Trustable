"""Dashboard support for the Trustable desktop app.

Keeps an in-memory, thread-safe ring buffer of the most recent classifications
produced by the browser extension (via ``/classify``) and exposes them to the
desktop app through a small set of Flask routes:

- ``GET /``                 -> the dashboard page (``desktop/web/index.html``)
- ``GET /web/<path>``       -> static dashboard assets (css/js/png)
- ``GET /history?since=ID`` -> JSON list of records after ``ID`` (polling)
- ``GET /events``           -> Server-Sent Events stream of new records (live)
- ``GET /config``           -> current (env-overridable) configuration knobs
- ``GET /browsers``         -> discover Chromium browsers on this machine
- ``POST /browsers/launch`` -> launch a browser with the Trustable extension
- ``GET/POST /settings``    -> desktop settings (selected browsers, explain depth)

History is in-process; overrides/cache/settings live on disk via ``store`` /
``browsers``.
"""

from __future__ import annotations

import itertools
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import auth
import browsers
import config
from flask import Blueprint, Response, jsonify, request, send_from_directory


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def _resolve_web_dir() -> Path:
    """Locate the dashboard's static assets in dev and frozen (PyInstaller) runs."""
    # 1. Explicit override.
    env = os.environ.get("TRUSTABLE_WEB_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    # 2. PyInstaller bundle: assets are added under <_MEIPASS>/web.
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "web"
        if cand.is_dir():
            return cand
    # 3. Source checkout: phishing_agent/src/dashboard.py -> repo_root/desktop/web
    return Path(__file__).resolve().parents[2] / "desktop" / "web"


WEB_DIR = _resolve_web_dir()

# --------------------------------------------------------------------------- #
# History ring buffer + live subscribers
# --------------------------------------------------------------------------- #
MAX_HISTORY = 200

_lock = threading.Lock()
_history: deque[dict[str, Any]] = deque(maxlen=MAX_HISTORY)
_id_counter = itertools.count(1)
# Each live /events client registers a Queue here; new records are fanned out.
_subscribers: set[queue.Queue] = set()
# Simple heartbeat so the dashboard can show whether the extension is active.
_last_classify_ts: float = 0.0


def record(url: str, prediction: str, trust_score: float, reasons: list) -> dict:
    """Append a classification to the history ring and notify live clients."""
    global _last_classify_ts
    item = {
        "id": next(_id_counter),
        "ts": time.time(),
        "url": url or "",
        "prediction": prediction,
        "trust_score": round(float(trust_score), 4),
        "reasons": reasons or [],
    }
    with _lock:
        _history.append(item)
        _last_classify_ts = item["ts"]
        subscribers = list(_subscribers)
    for q in subscribers:
        try:
            q.put_nowait(item)
        except queue.Full:
            pass
    return item


def _history_since(since_id: int) -> list[dict]:
    with _lock:
        return [it for it in _history if it["id"] > since_id]


def _config_snapshot() -> dict[str, Any]:
    return {
        "model_name": config.MODEL_NAME,
        "explain_methods": list(config.EXPLAIN_METHODS),
        "max_tokens": config.MAX_TOKENS,
        "lime_text_samples": config.LIME_TEXT_SAMPLES,
        "lime_tabular_samples": config.LIME_TABULAR_SAMPLES,
        "shap_text_max_evals": config.SHAP_TEXT_MAX_EVALS,
        "shap_kernel_nsamples": config.SHAP_KERNEL_NSAMPLES,
        "explain_top_k": config.EXPLAIN_TOP_K,
        "max_reasons": config.MAX_REASONS,
        "html_max_chars": config.HTML_MAX_CHARS,
        "cache_ttl_seconds": config.CACHE_TTL_SECONDS,
        "extension_dir": str(browsers.extension_dir()),
        "model_pack_version": config.MODEL_PACK_VERSION,
    }


# --------------------------------------------------------------------------- #
# Blueprint
# --------------------------------------------------------------------------- #
dash_bp = Blueprint("dashboard", __name__)


@dash_bp.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@dash_bp.get("/web/<path:filename>")
def web_asset(filename: str):
    return send_from_directory(WEB_DIR, filename)


@dash_bp.get("/history")
@auth.require_token
def history():
    try:
        since = int(request.args.get("since", "0"))
    except (TypeError, ValueError):
        since = 0
    with _lock:
        last_ts = _last_classify_ts
    return jsonify(
        {
            "items": _history_since(since),
            "last_classify_ts": last_ts,
            "server_ts": time.time(),
        }
    )


@dash_bp.get("/config")
@auth.require_token
def get_config():
    return jsonify(_config_snapshot())


@dash_bp.get("/browsers")
@auth.require_token
def list_browsers():
    settings = browsers.load_settings()
    selected = set(settings.get("selected_browsers") or [])
    items = browsers.discover_browsers()
    for item in items:
        item["selected"] = item["id"] in selected
    return jsonify(
        {
            "items": items,
            "extension_dir": str(browsers.extension_dir()),
            "settings": settings,
        }
    )


@dash_bp.post("/browsers/launch")
@auth.require_token
def launch_browser():
    payload = request.get_json(force=True, silent=True) or {}
    browser_id = payload.get("id") or payload.get("browser_id") or ""
    if not browser_id:
        return jsonify({"error": "missing browser id"}), 400
    known = {b["id"] for b in browsers.discover_browsers()}
    if browser_id not in known:
        return jsonify({"error": f"browser not found: {browser_id}"}), 400
    raw_url = payload.get("url")
    if raw_url:
        ok, err = browsers.validate_launch_url(raw_url)
        if not ok:
            return jsonify({"error": err}), 400
    result = browsers.launch_browser(browser_id, url=raw_url or None)
    status = 200 if result.get("ok") else 400
    return jsonify(result), status


@dash_bp.get("/settings")
@auth.require_token
def get_settings():
    return jsonify(browsers.load_settings())


@dash_bp.post("/settings")
@auth.require_token
def post_settings():
    payload = request.get_json(force=True, silent=True) or {}
    current = browsers.load_settings()
    if "selected_browsers" in payload:
        known = {b["id"] for b in browsers.discover_browsers()}
        current["selected_browsers"] = [
            b for b in list(payload["selected_browsers"] or []) if b in known
        ]
    if "explain_depth" in payload:
        depth = payload["explain_depth"]
        if depth in ("fast", "balanced", "deep"):
            current["explain_depth"] = depth
            if depth == "fast":
                config.EXPLAIN_METHODS = ("lime",)
            elif depth == "deep":
                config.EXPLAIN_METHODS = ("lime", "shap")
            else:
                config.EXPLAIN_METHODS = ("lime",)
    browsers.save_settings(current)
    return jsonify(current)


@dash_bp.get("/events")
@auth.require_token
def events():
    """Server-Sent Events: emit a priming snapshot, then live records.

    Requires the server to run with ``threaded=True`` (one thread per client).
    Auth is checked once at connect time via ``require_token``.
    """

    def stream():
        q: queue.Queue = queue.Queue(maxsize=256)
        with _lock:
            backlog = list(_history)
            _subscribers.add(q)
        try:
            yield f"event: snapshot\ndata: {json.dumps(backlog)}\n\n"
            while True:
                try:
                    item = q.get(timeout=15)
                    yield f"event: record\ndata: {json.dumps(item)}\n\n"
                except queue.Empty:
                    yield ": keep-alive\n\n"
        finally:
            with _lock:
                _subscribers.discard(q)

    resp = Response(stream(), mimetype="text/event-stream")
    resp.headers["Cache-Control"] = "no-cache"
    resp.headers["X-Accel-Buffering"] = "no"
    resp.headers["Connection"] = "keep-alive"
    return resp

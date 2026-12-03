"""Localhost API auth, CORS allowlisting, and simple rate limiting."""

from __future__ import annotations

import secrets
import threading
import time
from functools import wraps
from pathlib import Path
from typing import Callable

from flask import Request, jsonify, request

from store import data_dir

TOKEN_HEADER = "X-Trustable-Token"
TOKEN_FILENAME = "api_token"

# Dashboard origins only (extension uses background fetch = no Origin / null).
ALLOWED_ORIGINS = frozenset(
    {
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    }
)

_token_lock = threading.Lock()
_token: str | None = None

# Simple per-key token bucket for expensive explain calls.
_rl_lock = threading.Lock()
_rl_buckets: dict[str, list[float]] = {}
EXPLAIN_RATE_PER_MIN = 12


def token_path() -> Path:
    return data_dir() / TOKEN_FILENAME


def get_or_create_token() -> str:
    """Load or create the local API token (persisted under the app data dir)."""
    global _token
    with _token_lock:
        if _token:
            return _token
        path = token_path()
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()
            if value:
                _token = value
                return _token
        value = secrets.token_urlsafe(32)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value + "\n", encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
        _token = value
        return _token


def _client_is_loopback(req: Request) -> bool:
    addr = (req.remote_addr or "").strip()
    return addr in {"127.0.0.1", "::1", "localhost"}


def check_token(req: Request | None = None) -> bool:
    req = req or request
    expected = get_or_create_token()
    got = (req.headers.get(TOKEN_HEADER) or "").strip()
    # EventSource cannot set custom headers; allow ?token= for /events only
    # when the caller is loopback.
    if not got and _client_is_loopback(req):
        got = (req.args.get("token") or "").strip()
    if not got:
        return False
    return secrets.compare_digest(got, expected)


def require_token(fn: Callable):
    """Decorator: reject requests missing a valid local API token."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not check_token():
            return jsonify({"error": "unauthorized"}), 401
        return fn(*args, **kwargs)

    return wrapper


def apply_cors(response, req: Request | None = None):
    """Reflect only allowlisted dashboard origins. No Private-Network header."""
    req = req or request
    origin = (req.headers.get("Origin") or "").strip()
    if origin in ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Headers"] = (
            f"Content-Type, {TOKEN_HEADER}"
        )
        response.headers["Access-Control-Allow-Methods"] = (
            "GET, POST, DELETE, OPTIONS"
        )
    return response


def allow_explain(key: str) -> bool:
    """Token-bucket: at most EXPLAIN_RATE_PER_MIN explain calls per key / minute."""
    now = time.time()
    window = 60.0
    with _rl_lock:
        bucket = _rl_buckets.setdefault(key, [])
        bucket[:] = [t for t in bucket if now - t < window]
        if len(bucket) >= EXPLAIN_RATE_PER_MIN:
            return False
        bucket.append(now)
        return True


def is_loopback_request(req: Request | None = None) -> bool:
    return _client_is_loopback(req or request)


MAX_CLASSIFY_BODY_BYTES = 2_500_000  # ~2.5 MB JSON envelope

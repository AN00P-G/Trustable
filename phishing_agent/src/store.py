"""Persistent overrides + result cache for the Trustable classifier.

Lives under the OS user-data directory (or ``TRUSTABLE_DATA_DIR``) so packaged
builds can write even when the app bundle is read-only.

Overrides
    User can mark an origin (or exact URL) as safe to suppress false positives.
    Checked before the model and before the content cache.

Result cache
    Keyed by ``normalize(url) + sha256(html)``. Same URL + unchanged content
    returns the prior prediction/reasons without re-running the model.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse


def data_dir() -> Path:
    override = os.environ.get("TRUSTABLE_DATA_DIR")
    if override:
        path = Path(override)
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        path = base / "Trustable"
    elif sys_platform_is_darwin():
        path = Path.home() / "Library" / "Application Support" / "Trustable"
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        path = Path(xdg) if xdg else Path.home() / ".local" / "share"
        path = path / "trustable"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sys_platform_is_darwin() -> bool:
    import sys

    return sys.platform == "darwin"


def db_path() -> Path:
    return data_dir() / "trustable.sqlite3"


def content_hash(html: str) -> str:
    return hashlib.sha256((html or "").encode("utf-8", "ignore")).hexdigest()


def origin_of(url: str) -> str:
    try:
        p = urlparse(url)
        if not p.scheme or not p.netloc:
            return (url or "").rstrip("/")
        host = p.netloc.lower()
        if p.scheme == "https" and host.endswith(":443"):
            host = host[:-4]
        elif p.scheme == "http" and host.endswith(":80"):
            host = host[:-3]
        return f"{p.scheme}://{host}"
    except Exception:
        return (url or "").rstrip("/")


def normalize_url(url: str) -> str:
    return (url or "").strip()


class Store:
    """Thread-safe SQLite store for overrides and classify results."""

    def __init__(self, path: Path | None = None, cache_ttl_seconds: int = 7 * 24 * 3600):
        self.path = path or db_path()
        self.cache_ttl_seconds = cache_ttl_seconds
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Open a connection and always close it.

        ``with sqlite3.connect(...)`` only commits/rollbacks; it does *not*
        close the handle. Leaving it open locks the DB file on Windows and
        breaks temp-dir cleanup in CI.
        """
        conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock:
            with self._connection() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS overrides (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        scope TEXT NOT NULL,          -- 'origin' | 'exact'
                        key TEXT NOT NULL UNIQUE,      -- origin or exact url
                        verdict TEXT NOT NULL,         -- 'safe' | 'phishing'
                        note TEXT,
                        created_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS result_cache (
                        cache_key TEXT PRIMARY KEY,
                        url TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        prediction TEXT NOT NULL,
                        trust_score REAL NOT NULL,
                        reasons_json TEXT NOT NULL,
                        created_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_overrides_key ON overrides(key);
                    """
                )

    # ------------------------------------------------------------------ overrides
    def add_override(
        self,
        url: str,
        verdict: str = "safe",
        scope: str = "origin",
        note: str = "",
    ) -> dict[str, Any]:
        scope = "exact" if scope == "exact" else "origin"
        key = normalize_url(url) if scope == "exact" else origin_of(url)
        verdict = "phishing" if verdict == "phishing" else "safe"
        now = time.time()
        with self._lock:
            with self._connection() as conn:
                conn.execute(
                    """
                    INSERT INTO overrides (scope, key, verdict, note, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        scope=excluded.scope,
                        verdict=excluded.verdict,
                        note=excluded.note,
                        created_at=excluded.created_at
                    """,
                    (scope, key, verdict, note or "", now),
                )
                row = conn.execute(
                    "SELECT id, scope, key, verdict, note, created_at FROM overrides WHERE key=?",
                    (key,),
                ).fetchone()
                return dict(row)

    def remove_override(self, override_id: int) -> bool:
        with self._lock:
            with self._connection() as conn:
                cur = conn.execute("DELETE FROM overrides WHERE id=?", (override_id,))
                return cur.rowcount > 0

    def clear_overrides(self) -> int:
        with self._lock:
            with self._connection() as conn:
                cur = conn.execute("DELETE FROM overrides")
                return cur.rowcount

    def list_overrides(self) -> list[dict[str, Any]]:
        with self._lock:
            with self._connection() as conn:
                rows = conn.execute(
                    "SELECT id, scope, key, verdict, note, created_at FROM overrides ORDER BY created_at DESC"
                ).fetchall()
                return [dict(r) for r in rows]

    def lookup_override(self, url: str) -> dict[str, Any] | None:
        exact = normalize_url(url)
        origin = origin_of(url)
        with self._lock:
            with self._connection() as conn:
                row = conn.execute(
                    "SELECT id, scope, key, verdict, note, created_at FROM overrides WHERE key=?",
                    (exact,),
                ).fetchone()
                if row is None and origin != exact:
                    row = conn.execute(
                        "SELECT id, scope, key, verdict, note, created_at FROM overrides WHERE key=?",
                        (origin,),
                    ).fetchone()
                return dict(row) if row else None

    # ------------------------------------------------------------------ cache
    def cache_get(self, url: str, html: str) -> dict[str, Any] | None:
        key = f"{normalize_url(url)}::{content_hash(html)}"
        now = time.time()
        with self._lock:
            with self._connection() as conn:
                row = conn.execute(
                    "SELECT * FROM result_cache WHERE cache_key=?", (key,)
                ).fetchone()
                if row is None:
                    return None
                if self.cache_ttl_seconds > 0 and (now - float(row["created_at"])) > self.cache_ttl_seconds:
                    conn.execute("DELETE FROM result_cache WHERE cache_key=?", (key,))
                    return None
                return {
                    "prediction": row["prediction"],
                    "trust_score": float(row["trust_score"]),
                    "reasons": json.loads(row["reasons_json"]),
                    "content_hash": row["content_hash"],
                }

    def cache_put(
        self,
        url: str,
        html: str,
        prediction: str,
        trust_score: float,
        reasons: list,
    ) -> None:
        ch = content_hash(html)
        key = f"{normalize_url(url)}::{ch}"
        now = time.time()
        with self._lock:
            with self._connection() as conn:
                conn.execute(
                    """
                    INSERT INTO result_cache
                        (cache_key, url, content_hash, prediction, trust_score, reasons_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        prediction=excluded.prediction,
                        trust_score=excluded.trust_score,
                        reasons_json=excluded.reasons_json,
                        created_at=excluded.created_at
                    """,
                    (
                        key,
                        normalize_url(url),
                        ch,
                        prediction,
                        float(trust_score),
                        json.dumps(reasons or []),
                        now,
                    ),
                )

    def cache_clear(self) -> int:
        with self._lock:
            with self._connection() as conn:
                cur = conn.execute("DELETE FROM result_cache")
                return cur.rowcount


_store: Store | None = None
_store_lock = threading.Lock()


def get_store() -> Store:
    global _store
    with _store_lock:
        if _store is None:
            from config import CACHE_TTL_SECONDS

            _store = Store(cache_ttl_seconds=CACHE_TTL_SECONDS)
        return _store

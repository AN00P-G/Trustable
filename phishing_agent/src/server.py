"""Flask API serving the phishing agent to the browser extension / desktop app.

Accepts ``{"url": ..., "html": ...}`` (preferred) or a ``{"text": ...}`` fallback
and returns::

    {
        "prediction":  "phishing" | "safe",
        "trust_score": 0.0 .. 1.0,          # 1 - P(phish)
        "reasons": [ {"text", "strength", "direction"} , ... ],
        "source": "model" | "cache" | "user_override"
    }

Sensitive routes require ``X-Trustable-Token`` (see ``auth.py``). CORS is
restricted to the local dashboard origins; the extension talks via its
background service worker (no page-origin CORS).
"""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path

import auth
import config
import dashboard
import model_pack
from explain import Explainer
from flask import Flask, jsonify, make_response, request
from store import get_store

# Large enough for a local model-pack upload; classify has its own tighter check.
MAX_MODEL_PACK_BYTES = 3 * 1024 * 1024 * 1024

app = Flask(__name__)
app.register_blueprint(dashboard.dash_bp)
app.config["MAX_CONTENT_LENGTH"] = MAX_MODEL_PACK_BYTES

# Load the model + explainer once when first needed (or after install).
_explainer: Explainer | None = None
_explainer_lock = threading.Lock()

# Ensure a token exists as soon as the app module loads.
auth.get_or_create_token()
# Prefer an already-installed pack under the OS data dir.
model_pack.discover_and_apply()


class ModelNotReady(RuntimeError):
    """Raised when classify is asked to run without an installed pack."""


def get_explainer() -> Explainer:
    global _explainer
    with _explainer_lock:
        if _explainer is None:
            # Re-resolve pack paths at call time (install may have happened
            # after this process started — Win/macOS/Linux).
            if not model_pack.discover_and_apply():
                raise ModelNotReady(model_pack.missing_files_message())
            _explainer = Explainer()
        return _explainer


def reset_explainer() -> None:
    global _explainer
    with _explainer_lock:
        _explainer = None


def _warm_model_async() -> None:
    def _run() -> None:
        try:
            get_explainer()
            print("Model warm-up complete.", flush=True)
        except Exception as exc:
            print(f"Model warm-up failed: {exc}", flush=True)

    threading.Thread(target=_run, name="trustable-model-warm", daemon=True).start()


@app.after_request
def add_cors_headers(response):
    return auth.apply_cors(response)


@app.route("/classify", methods=["OPTIONS"])
@app.route("/overrides", methods=["OPTIONS"])
@app.route("/overrides/<int:override_id>", methods=["OPTIONS"])
@app.route("/cache", methods=["OPTIONS"])
@app.route("/session", methods=["OPTIONS"])
@app.route("/browsers", methods=["OPTIONS"])
@app.route("/browsers/launch", methods=["OPTIONS"])
@app.route("/settings", methods=["OPTIONS"])
@app.route("/history", methods=["OPTIONS"])
@app.route("/events", methods=["OPTIONS"])
@app.route("/config", methods=["OPTIONS"])
@app.route("/model/status", methods=["OPTIONS"])
@app.route("/model/install", methods=["OPTIONS"])
def cors_preflight(**_kwargs):
    return make_response("", 204)


@app.get("/health")
def health():
    ready = model_pack.discover_and_apply()
    return jsonify(
        {
            "status": "ok",
            "model": config.MODEL_NAME,
            "model_ready": ready,
            "model_pack_version": model_pack.read_version(),
        }
    )


@app.get("/model/status")
def model_status():
    """Public local status used by the dashboard install gate."""
    return jsonify(model_pack.status())


@app.post("/model/install")
@auth.require_token
def model_install():
    """Install a model pack from an uploaded .tar.gz or a local filesystem path.

    The archive is SHA256-verified against the pinned digest, then extracted
    into the OS app-data directory. The user never extracts manually.
    """
    archive_path: Path | None = None
    cleanup: Path | None = None
    force = False

    if request.files.get("pack"):
        upload = request.files["pack"]
        name = (upload.filename or "pack.tar.gz").strip()
        if not name.lower().endswith((".tar.gz", ".tgz")):
            return jsonify({"error": "expected a .tar.gz model pack"}), 400
        force = (request.form.get("force") or "").lower() in {"1", "true", "yes"}
        tmp = tempfile.NamedTemporaryFile(prefix="trustable-pack-", suffix=".tar.gz", delete=False)
        cleanup = Path(tmp.name)
        try:
            upload.save(tmp)
        finally:
            tmp.close()
        archive_path = cleanup
    else:
        payload = request.get_json(force=True, silent=True) or {}
        path_str = (payload.get("path") or "").strip()
        force = bool(payload.get("force"))
        if not path_str:
            return jsonify(
                {
                    "error": "provide multipart field 'pack' or JSON {\"path\": \".../trustable-model-v….tar.gz\"}",
                }
            ), 400
        archive_path = Path(path_str).expanduser()
        if not archive_path.is_file():
            return jsonify({"error": f"file not found: {archive_path}"}), 400

    try:
        dest = model_pack.install_from_archive(archive_path, force=force)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"install failed: {exc}"}), 500
    finally:
        if cleanup is not None:
            try:
                cleanup.unlink(missing_ok=True)
            except OSError:
                pass

    reset_explainer()
    _warm_model_async()
    return jsonify({"ok": True, "install_dir": str(dest), **model_pack.status()})


@app.get("/session")
def session_token():
    """Return the API token to loopback clients only (dashboard + extension SW)."""
    if not auth.is_loopback_request():
        return jsonify({"error": "forbidden"}), 403
    return jsonify({"token": auth.get_or_create_token()})


def _want_explain(payload: dict) -> bool:
    q = request.args.get("explain")
    if q is not None:
        return q not in ("0", "false", "False", "no")
    if "explain" in payload:
        return bool(payload.get("explain"))
    return config.CLASSIFY_EXPLAIN_DEFAULT


def _override_response(url: str, ov: dict) -> dict:
    verdict = ov["verdict"]
    trust = 1.0 if verdict == "safe" else 0.0
    reason = {
        "text": (
            "You marked this site as safe"
            if verdict == "safe"
            else "You marked this site as risky"
        ),
        "strength": "high",
        "direction": "safe" if verdict == "safe" else "risky",
    }
    return {
        "prediction": verdict,
        "trust_score": trust,
        "reasons": [reason],
        "source": "user_override",
        "override": {
            "id": ov["id"],
            "scope": ov["scope"],
            "key": ov["key"],
        },
    }


@app.post("/classify")
@auth.require_token
def classify():
    content_length = request.content_length
    if content_length is not None and content_length > auth.MAX_CLASSIFY_BODY_BYTES:
        return jsonify({"error": "payload too large"}), 413

    payload = request.get_json(force=True, silent=True) or {}
    url = payload.get("url", "") or ""
    html = payload.get("html", "") or ""
    text = payload.get("text", "") or ""

    if not html and not url and not text:
        return jsonify({"error": "missing url/html/text"}), 400

    if len(html) > config.HTML_MAX_CHARS:
        html = html[: config.HTML_MAX_CHARS]

    # Fallback: only visible text provided (no HTML to parse).
    if not html and text:
        html = f"<html><body>{text}</body></html>"

    store = get_store()

    # 1) User overrides
    ov = store.lookup_override(url) if url else None
    if ov is not None:
        out = _override_response(url, ov)
        print(
            f"[classify] url={url[:60]!r} -> {out['prediction']} (user_override)",
            flush=True,
        )
        dashboard.record(
            url=url,
            prediction=out["prediction"],
            trust_score=out["trust_score"],
            reasons=out["reasons"],
        )
        return jsonify(out)

    # 2) Disk cache
    cached = store.cache_get(url, html)
    if cached is not None:
        out = {
            "prediction": cached["prediction"],
            "trust_score": round(float(cached["trust_score"]), 4),
            "reasons": cached["reasons"],
            "source": "cache",
        }
        print(
            f"[classify] url={url[:60]!r} -> {out['prediction']} "
            f"trust={out['trust_score']:.4f} (cache)",
            flush=True,
        )
        dashboard.record(
            url=url,
            prediction=out["prediction"],
            trust_score=out["trust_score"],
            reasons=out["reasons"],
        )
        return jsonify(out)

    # 3) Model (+ optional explanations)
    do_explain = _want_explain(payload)
    if do_explain:
        rl_key = request.remote_addr or "local"
        if not auth.allow_explain(rl_key):
            return jsonify({"error": "explain rate limit exceeded"}), 429

    try:
        explainer = get_explainer()
    except ModelNotReady:
        return jsonify(
            {
                "error": "model not installed",
                "model": model_pack.status(),
            }
        ), 503
    except Exception as exc:
        print(f"[classify] model load/init failed: {exc}", flush=True)
        return jsonify({"error": f"model load failed: {exc}"}), 500
    if do_explain:
        result = explainer.explain(url, html)
    else:
        result = explainer.predict_only(url, html)
        result = {
            "prediction": result["prediction"],
            "trust_score": result["trust_score"],
            "reasons": [],
        }

    out = {
        "prediction": result["prediction"],
        "trust_score": round(float(result["trust_score"]), 4),
        "reasons": result.get("reasons") or [],
        "source": "model",
    }

    if do_explain:
        store.cache_put(
            url=url,
            html=html,
            prediction=out["prediction"],
            trust_score=out["trust_score"],
            reasons=out["reasons"],
        )

    print(
        f"[classify] url={url[:60]!r} -> {out['prediction']} "
        f"trust={out['trust_score']:.4f} reasons={len(out['reasons'])} "
        f"explain={int(do_explain)}",
        flush=True,
    )

    dashboard.record(
        url=url,
        prediction=out["prediction"],
        trust_score=out["trust_score"],
        reasons=out["reasons"],
    )
    return jsonify(out)


@app.get("/overrides")
@auth.require_token
def list_overrides():
    return jsonify({"items": get_store().list_overrides()})


@app.post("/overrides")
@auth.require_token
def add_override():
    payload = request.get_json(force=True, silent=True) or {}
    url = payload.get("url", "") or ""
    if not url:
        return jsonify({"error": "missing url"}), 400
    verdict = payload.get("verdict", "safe") or "safe"
    scope = payload.get("scope", "origin") or "origin"
    note = (payload.get("note", "") or "")[:500]
    item = get_store().add_override(url=url, verdict=verdict, scope=scope, note=note)
    return jsonify(item), 201


@app.delete("/overrides/<int:override_id>")
@auth.require_token
def delete_override(override_id: int):
    ok = get_store().remove_override(override_id)
    if not ok:
        return jsonify({"error": "not found"}), 404
    return jsonify({"ok": True})


@app.delete("/overrides")
@auth.require_token
def clear_overrides():
    n = get_store().clear_overrides()
    return jsonify({"deleted": n})


@app.delete("/cache")
@auth.require_token
def clear_cache():
    n = get_store().cache_clear()
    return jsonify({"deleted": n})


if __name__ == "__main__":
    if model_pack.discover_and_apply():
        print("Loading phishing model...")
        get_explainer()
        print("Ready. Serving on http://127.0.0.1:8000")
    else:
        print(
            "No model pack detected — install via the dashboard or "
            "`POST /model/install`. Serving on http://127.0.0.1:8000",
            flush=True,
        )
    app.run(host="127.0.0.1", port=8000, debug=False, threaded=True)

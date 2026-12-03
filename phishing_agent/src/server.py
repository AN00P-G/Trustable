"""Flask API serving the phishing agent to the browser extension / desktop app.

Accepts ``{"url": ..., "html": ...}`` (preferred) or a ``{"text": ...}`` fallback
and returns::

    {
        "prediction":  "phishing" | "safe",
        "trust_score": 0.0 .. 1.0,          # 1 - P(phish)
        "reasons": [ {"text", "strength", "direction"} , ... ],
        "source": "model" | "cache" | "user_override"
    }

Lookup order for ``/classify``:
    1. User overrides (origin / exact URL)
    2. Persistent disk cache (url + content-hash)
    3. Model (+ optional explanations)

``explain=0`` (query or JSON body) returns a fast prediction without SHAP/LIME;
the widget can then request a full explain pass.
"""

from __future__ import annotations

import config
import dashboard
import model_pack
from explain import Explainer
from flask import Flask, jsonify, make_response, request
from store import get_store

app = Flask(__name__)
app.register_blueprint(dashboard.dash_bp)

# Load the model + explainer once at startup.
_explainer: Explainer | None = None


def get_explainer() -> Explainer:
    global _explainer
    if _explainer is None:
        model_pack.ensure_model(download=True)
        _explainer = Explainer()
    return _explainer


@app.after_request
def add_cors_headers(response):
    response.headers.add("Access-Control-Allow-Origin", "*")
    response.headers.add("Access-Control-Allow-Headers", "Content-Type")
    response.headers.add(
        "Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"
    )
    response.headers.add("Access-Control-Allow-Private-Network", "true")
    return response


@app.route("/classify", methods=["OPTIONS"])
@app.route("/overrides", methods=["OPTIONS"])
@app.route("/overrides/<int:override_id>", methods=["OPTIONS"])
@app.route("/cache", methods=["OPTIONS"])
def cors_preflight(**_kwargs):
    return make_response("", 204)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": config.MODEL_NAME})


def _want_explain(payload: dict) -> bool:
    # Query string wins, then JSON body, then config default.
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
def classify():
    payload = request.get_json(force=True, silent=True) or {}
    url = payload.get("url", "") or ""
    html = payload.get("html", "") or ""
    text = payload.get("text", "") or ""

    if not html and not url and not text:
        return jsonify({"error": "missing url/html/text"}), 400

    # Fallback: only visible text provided (no HTML to parse). Wrap it so the
    # feature extractor still runs (numeric features will be near-empty).
    if not html and text:
        html = f"<html><body>{text}</body></html>"

    store = get_store()

    # 1) User overrides (false-positive / trusted sites).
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

    # 2) Disk cache: same URL + unchanged HTML.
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

    # 3) Model (+ optional explanations).
    explainer = get_explainer()
    do_explain = _want_explain(payload)
    if do_explain:
        result = explainer.explain(url, html)
    else:
        result = explainer.predict_only(url, html)
        # Drop heavy internals before responding.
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

    # Only persist full (explained) results so a fast hit isn't stuck without reasons.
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


# --------------------------------------------------------------------------- #
# Overrides API
# --------------------------------------------------------------------------- #
@app.get("/overrides")
def list_overrides():
    return jsonify({"items": get_store().list_overrides()})


@app.post("/overrides")
def add_override():
    payload = request.get_json(force=True, silent=True) or {}
    url = payload.get("url", "") or ""
    if not url:
        return jsonify({"error": "missing url"}), 400
    verdict = payload.get("verdict", "safe") or "safe"
    scope = payload.get("scope", "origin") or "origin"
    note = payload.get("note", "") or ""
    item = get_store().add_override(url=url, verdict=verdict, scope=scope, note=note)
    # Bust cache entries for this origin so the override wins immediately.
    # (Simple approach: leave cache; lookup_override runs first.)
    return jsonify(item), 201


@app.delete("/overrides/<int:override_id>")
def delete_override(override_id: int):
    ok = get_store().remove_override(override_id)
    if not ok:
        return jsonify({"error": "not found"}), 404
    return jsonify({"ok": True})


@app.delete("/overrides")
def clear_overrides():
    n = get_store().clear_overrides()
    return jsonify({"deleted": n})


# --------------------------------------------------------------------------- #
# Cache API
# --------------------------------------------------------------------------- #
@app.delete("/cache")
def clear_cache():
    n = get_store().cache_clear()
    return jsonify({"deleted": n})


if __name__ == "__main__":
    # Warm up the model before serving so the first request isn't slow.
    print("Loading phishing model...")
    get_explainer()
    print("Ready. Serving on http://127.0.0.1:8000")
    # threaded=True so the SSE /events stream can hold a connection per client
    # while other requests (e.g. /classify) are still served.
    app.run(host="127.0.0.1", port=8000, debug=False, threaded=True)

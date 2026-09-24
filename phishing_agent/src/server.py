"""Flask API serving the phishing agent to the browser extension.

Accepts ``{"url": ..., "html": ...}`` (preferred) or a ``{"text": ...}`` fallback
and returns the same schema the existing extension renders::

    {
        "prediction":   "spam" | "ham",   # phish -> spam, benign -> ham
        "trust_score":  0.0 .. 1.0,        # 1 - P(phish)
        "top_features": [ {"feature", "contribution", "label"} , ... ]
    }

positive ``contribution`` == phish-leaning (content.js negates for display).
"""

from __future__ import annotations

import config
from explain import Explainer
from flask import Flask, jsonify, make_response, request

app = Flask(__name__)

# Load the model + explainer once at startup.
_explainer: Explainer | None = None


def get_explainer() -> Explainer:
    global _explainer
    if _explainer is None:
        _explainer = Explainer()
    return _explainer


@app.after_request
def add_cors_headers(response):
    response.headers.add("Access-Control-Allow-Origin", "*")
    response.headers.add("Access-Control-Allow-Headers", "Content-Type")
    response.headers.add("Access-Control-Allow-Methods", "POST, OPTIONS")
    response.headers.add("Access-Control-Allow-Private-Network", "true")
    return response


@app.route("/classify", methods=["OPTIONS"])
def classify_options():
    return make_response("", 204)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": config.MODEL_NAME})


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

    explainer = get_explainer()
    result = explainer.explain(url, html)

    return jsonify(
        {
            "prediction": result["prediction"],
            "trust_score": round(float(result["trust_score"]), 4),
            "top_features": result["top_features"],
        }
    )


if __name__ == "__main__":
    # Warm up the model before serving so the first request isn't slow.
    print("Loading phishing model...")
    get_explainer()
    print("Ready. Serving on http://127.0.0.1:8000")
    app.run(host="127.0.0.1", port=8000, debug=False)

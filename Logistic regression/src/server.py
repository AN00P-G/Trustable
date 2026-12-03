"""Minimal API server to classify scraped text using the cached pipeline.

LEGACY — prefer phishing_agent/src/server.py. This server binds loopback only
and does not enable wildcard CORS / Private Network Access.
"""

from __future__ import annotations

from typing import Dict

from flask import Flask, jsonify, request, make_response

# Reuse the cached/loaded pipeline from model.py
from model import explain

app = Flask(__name__)


@app.route("/classify", methods=["OPTIONS"])
def classify_options():
    return make_response("", 204)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "legacy": True})


@app.post("/classify")
def classify() -> Dict[str, str]:
    # Loopback-only defense in depth (also bind 127.0.0.1 below).
    if request.remote_addr not in {"127.0.0.1", "::1"}:
        return jsonify({"error": "forbidden"}), 403
    payload = request.get_json(force=True, silent=True) or {}
    text = payload.get("text", "")
    if not text:
        return jsonify({"error": "missing text"}), 400

    result = explain(text)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
